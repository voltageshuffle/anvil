//! The open-addressing table under [`HashMap`](super::HashMap), [`HashSet`](super::HashSet) and their narrow
//! variants [`InsertMap`](super::InsertMap) / [`InsertSet`](super::InsertSet): a control-byte ("Swiss") table over
//! one allocation. The probe layout is the const parameter `W`, fixed by the map type the caller picks.
//!
//! Layout: `buckets` slots of `T`, then the control bytes (aligned to 32 by hand inside the allocation; at least one
//! iteration span, padded with `EMPTY`). A control byte is `EMPTY` (`0x80`), `DELETED` (`0x81`, a tombstone) or
//! the tag of a full slot: the top 8 bits of the hash, lifted (signed) to at least `0x82`. 254 tag values make a
//! false tag match half as likely as with 7-bit tags, and signed, one `vpcmpgtb` tells free from full. Bucket
//! bits are the low bits of the hash, the tag its top 8: a hasher must mix both ends (foldhash does; a
//! multiplicative hash of dense ids does too).
//!
//! - `W = 32`, aligned groups ([`HashMap`](super::HashMap)): a probe starts at the 32-slot group holding
//!   `hash & mask` and visits whole groups (triangular: +32, +96, ... slots), so a group is one aligned
//!   `vmovdqa`, a slot index is group start plus bit, and no control bytes are mirrored. Fewest instructions per
//!   lookup; consecutive inserts into a table of a few groups often load the group the previous insert just
//!   wrote, and that load waits for the byte store to commit (no store forwarding into a wider load).
//! - `W = 16`, unaligned windows ([`InsertMap`](super::InsertMap)): a probe reads the 16 control bytes from
//!   `hash & mask` on (one `vmovdqu`), then steps triangularly by windows (+16, +48, ...). The first 16 control
//!   bytes are mirrored after the last bucket, so a window that runs past the end reads the start; a write sets
//!   a byte and its mirror (two byte stores, the same address past the first 16 buckets). The next insert reads a
//!   window at a fresh hash-derived position, so it rarely overlaps the byte the previous one wrote, and a false
//!   tag match is half as likely per window. At least 16 buckets.
//! - A lookup compares the group with the tag (`vpcmpeqb` + `vpmovmskb`), confirms tag matches with `==`, and
//!   stops at the first group holding an `EMPTY`.
//! - Erase leaves `EMPTY` when no probe can have passed the slot, else a tombstone. Aligned: when its group holds
//!   an `EMPTY` (that group ends every probe reaching it); one group load, and tables of at most 32 buckets never
//!   keep tombstones. Windows: when the full run through the slot (the window before it and the one from it) is
//!   shorter than a window, so every window covering it holds an `EMPTY`; two loads.
//! - Aligned, an insert or erase writes its control byte with a byte store, except in a one-group table (up to 32
//!   buckets), which stores the whole group (load, blend, store): there every next insert or erase loads that
//!   group, and a group load overlapping an earlier byte store cannot be forwarded and waits for it to commit. In
//!   larger tables that collision is rarer and whole-group stores are slower. A growing table crosses the
//!   one-group size at run time, so this is a run-time test (predicted: it changes only on growth).
//! - Capacity is 7/8 of the buckets (`buckets - 1` below 8 buckets); 4 buckets is the minimum (16 for windows). A
//!   table with no allocation points at a static all-`EMPTY` span, so lookups need no emptiness branch.
//! - The table is 32 bytes: control bytes, slot 0, `mask` and two `u32` counters, free slots left before a rebuild
//!   and tombstones. The item count is derived from them, so an insert or erase updates one counter.
//! - Growth and tombstone cleanup rebuild into a fresh allocation (hashes are recomputed): same size when the
//!   items fit in half the capacity, otherwise double. A rebuild places items by per-group fill counts and does
//!   not load groups of the new control bytes (a group load right after a byte store into it stalls on store
//!   forwarding). Aligned, a group's count is its next free slot; windows count per aligned 16 slots and place an
//!   item at the later of its home and the count, inside its first window, probing only when that group is used
//!   up.
//! - Iteration walks the control bytes in slot order, two groups (one 64-bit mask) at a time: one
//!   group-boundary branch, a mispredict as the count per span varies, per 64 slots. Up to 32 buckets one group
//!   load starts it, masked to the buckets with windows (the mirror follows them). The order is a pure function of
//!   the insert/remove sequence and the hasher: deterministic with a fixed seed.
//! - Items must not be zero-sized (the slot index is recovered from the pointer by division).
//!
//! The hasher, `Eq` and `Drop` of the items must not panic while the table is rebuilt, cloned or cleared (no
//! unwinding in any profile; a test that unwinds there leaks or double-drops).

use crate::heap::{alloc, dealloc};
use core::alloc::Layout;
use core::arch::x86_64::{
    __m128i, __m256i, _mm_cmpeq_epi8, _mm_cmpgt_epi8, _mm_loadu_si128, _mm_movemask_epi8,
    _mm_set1_epi8, _mm256_blendv_epi8, _mm256_castsi128_si256, _mm256_castsi256_si128,
    _mm256_cmpeq_epi8, _mm256_cmpgt_epi8, _mm256_cvtsi256_si32, _mm256_load_si256,
    _mm256_movemask_epi8, _mm256_set1_epi8, _mm256_store_si256,
};
use core::clone::TrivialClone;
use core::marker::PhantomData;
use core::mem::{align_of, needs_drop, size_of};
use core::ptr::{self, NonNull};

/// Slots per control group of the aligned layout (one AVX2 register).
const GROUP: usize = 32;
/// Slots per probe window of the window layout (one SSE register), and the control bytes mirrored after the last
/// bucket.
const WINDOW: usize = 16;
/// Slots iteration steps over: two groups, one 64-bit mask, so a walk takes one group-boundary branch (a
/// mispredict, as the item count per span varies) per 64 slots. Control bytes span at least one.
const ITER_SPAN: usize = 2 * GROUP;
/// Control byte of a free slot that ends a probe. Signed, the specials are the two smallest bytes, so one
/// `pcmpgtb` tells free from full.
const EMPTY: u8 = 0x80;
/// Control byte of a tombstone.
const DELETED: u8 = 0x81;
/// The smallest tag, as `i8`.
const MIN_TAG: i8 = -126;

#[repr(C, align(32))]
struct EmptyGroup([u8; ITER_SPAN]);
/// What a table without an allocation points its control bytes at (one iteration span). Never written: an insert
/// into a table with `growth_left == 0` reserves first.
static EMPTY_GROUP: EmptyGroup = EmptyGroup([EMPTY; ITER_SPAN]);

/// Byte `i` is `i`: compared with a splat of a slot's index within its group, it selects that slot's byte.
#[repr(C, align(32))]
struct Iota([u8; GROUP]);
static IOTA: Iota = {
    let mut b = [0; GROUP];
    let mut i = 0;
    while i < GROUP {
        b[i] = i as u8;
        i += 1;
    }
    Iota(b)
};

/// The tag stored in the control byte of a full slot: the top 8 bits of the hash, lifted (signed) over `EMPTY`
/// and `DELETED`.
#[inline(always)]
fn tag(hash: u64) -> u8 {
    let t = (hash >> 56) as i8;
    if t < MIN_TAG {
        // 1 hash in 128: a branch instead of a select.
        core::hint::cold_path();
        return MIN_TAG as u8;
    }
    t as u8
}

#[inline(always)]
fn load_aligned(p: *const u8) -> __m256i {
    // SAFETY: callers pass a 32-aligned pointer with 32 readable bytes.
    unsafe { _mm256_load_si256(p.cast()) }
}

/// The probe pattern of `hash`: [`tag`] lifted, in every byte. The lift is a `vpmaxsb` with a splat; written as plain
/// intrinsics LLVM turns it into a scalar compare and select on the probe's dependency chain.
#[inline(always)]
fn tag_pattern(hash: u64) -> __m256i {
    // SAFETY: AVX2 (x86-64-v3 baseline).
    unsafe {
        let mut lifted = _mm256_set1_epi8((hash >> 56) as i8);
        core::arch::asm!(
            "vpmaxsb {l}, {l}, {m}",
            l = inout(ymm_reg) lifted,
            m = in(ymm_reg) _mm256_set1_epi8(MIN_TAG),
            options(pure, nomem, nostack, preserves_flags),
        );
        lifted
    }
}

/// The control bytes one probe step compares: an aligned 32-byte group (`W = 32`) or a 16-byte window at any
/// position (`W = 16`, the low lane; the high lane is never read).
#[derive(Clone, Copy)]
struct Group<const W: usize>(__m256i);

impl<const W: usize> Group<W> {
    /// The group at `p`: 32-aligned for `W = 32`, any address for `W = 16`; `W` readable bytes.
    #[inline(always)]
    fn load(p: *const u8) -> Self {
        if W == GROUP {
            Self(load_aligned(p))
        } else {
            // SAFETY: the caller keeps 16 bytes readable; SSE2 is the baseline. The high lane is undefined and unused.
            Self(unsafe { _mm256_castsi128_si256(_mm_loadu_si128(p.cast())) })
        }
    }

    #[inline(always)]
    fn narrow(self) -> __m128i {
        // SAFETY: a register cast.
        unsafe { _mm256_castsi256_si128(self.0) }
    }

    /// Bit `i` set when byte `i` equals the probe pattern (lowest lane of the pattern for windows).
    #[inline(always)]
    fn match_pattern(self, pattern: __m256i) -> u32 {
        // SAFETY: x86-64-v3 baseline (AVX2).
        unsafe {
            if W == GROUP {
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(self.0, pattern)) as u32
            } else {
                let p = _mm256_castsi256_si128(pattern);
                _mm_movemask_epi8(_mm_cmpeq_epi8(self.narrow(), p)) as u32
            }
        }
    }

    /// Bit `i` set when byte `i` is `EMPTY`.
    #[inline(always)]
    fn match_empty(self) -> u32 {
        // SAFETY: x86-64-v3 baseline (AVX2).
        unsafe {
            if W == GROUP {
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(self.0, _mm256_set1_epi8(EMPTY as i8)))
                    as u32
            } else {
                _mm_movemask_epi8(_mm_cmpeq_epi8(self.narrow(), _mm_set1_epi8(EMPTY as i8))) as u32
            }
        }
    }

    /// Bit `i` set when slot `i` is `EMPTY` or `DELETED`.
    #[inline(always)]
    fn match_free(self) -> u32 {
        // SAFETY: x86-64-v3 baseline (AVX2).
        unsafe {
            if W == GROUP {
                _mm256_movemask_epi8(_mm256_cmpgt_epi8(_mm256_set1_epi8(MIN_TAG), self.0)) as u32
            } else {
                _mm_movemask_epi8(_mm_cmpgt_epi8(_mm_set1_epi8(MIN_TAG), self.narrow())) as u32
            }
        }
    }
}

/// Bit `i` set when slot `i` is full.
#[inline(always)]
fn match_full(g: __m256i) -> u32 {
    // SAFETY: x86-64-v3 baseline (AVX2).
    unsafe { _mm256_movemask_epi8(_mm256_cmpgt_epi8(g, _mm256_set1_epi8(DELETED as i8))) as u32 }
}

/// Bit `i` set when slot `i` of the iteration span at `p` (aligned, [`ITER_SPAN`] readable bytes) is full.
#[inline(always)]
fn span_full(p: *const u8) -> u64 {
    // SAFETY: the caller's span is two aligned groups.
    let hi = match_full(load_aligned(unsafe { p.add(GROUP) }));
    match_full(load_aligned(p)) as u64 | (hi as u64) << 32
}

/// Sets `len` control bytes from `ctrl` (group-aligned, a multiple of [`GROUP`]) to `EMPTY`. The control bytes of
/// a table up to 64 buckets (`small`: one span, plus the mirror group with windows) are two or three stores,
/// where `write_bytes` calls `memset` through the PLT.
#[inline(always)]
unsafe fn fill_empty(ctrl: *mut u8, len: usize, small: usize) {
    debug_assert!((ctrl as usize).is_multiple_of(GROUP) && len.is_multiple_of(GROUP));
    if len == small {
        // SAFETY: `small` bytes (two or three aligned groups) the caller owns; AVX2 is the baseline.
        unsafe {
            let e = _mm256_set1_epi8(EMPTY as i8);
            _mm256_store_si256(ctrl.cast(), e);
            _mm256_store_si256(ctrl.add(GROUP).cast(), e);
            if small > ITER_SPAN {
                _mm256_store_si256(ctrl.add(ITER_SPAN).cast(), e);
            }
        }
    } else {
        // SAFETY: the caller owns `len` bytes from `ctrl`.
        unsafe { ptr::write_bytes(ctrl, EMPTY, len) };
    }
}

#[cold]
#[inline(never)]
pub(super) fn capacity_overflow() -> ! {
    panic!()
}

/// Items a table of `mask + 1` buckets holds before it grows: 7/8 of the buckets, one free below 8 (0 for the
/// allocation-free table, `mask == 0`).
#[inline(always)]
fn mask_to_capacity(mask: usize) -> usize {
    (mask + 1) - ((mask + 1) / 8).max(1)
}

/// Where [`RawTable::find_or_slot`] would put a new item: the slot and whether it is `EMPTY` (not a tombstone).
#[derive(Clone, Copy)]
pub(super) struct Slot {
    idx: usize,
    empty: bool,
}

/// The table; `W` is the probe layout ([module](self)): 32 for aligned groups, 16 for windows.
// 32 bytes (many small maps share fewer cache lines). The item count is derived (capacity - `growth_left` -
// `tombstones`): an insert or erase updates one counter in memory, not two. The slots run forwards from the
// allocation (a `lea` per item when iterating); running them backwards from `ctrl` would save the `data` field but
// slow iteration.
#[repr(C)]
pub(super) struct RawTable<T, const W: usize> {
    /// Control bytes, after the slots in the allocation.
    ctrl: NonNull<u8>,
    /// Slot 0, at the start of the allocation; slot `i` is `data.add(i)`. Dangling without an allocation.
    data: NonNull<T>,
    /// Buckets - 1; 0 only for the allocation-free table.
    mask: usize,
    /// Slots that may still go from `EMPTY` to full before a rebuild (buckets stay below 2^32).
    growth_left: u32,
    /// `DELETED` control bytes.
    tombstones: u32,
    marker: PhantomData<T>,
}

// SAFETY: the table owns its items like a `Vec<T>`.
unsafe impl<T: Send, const W: usize> Send for RawTable<T, W> {}
// SAFETY: shared access only reads items.
unsafe impl<T: Sync, const W: usize> Sync for RawTable<T, W> {}

impl<T, const W: usize> RawTable<T, W> {
    /// The fewest buckets of an allocated table: windows need one window of distinct slots.
    const MIN_BUCKETS: usize = if W == WINDOW { WINDOW } else { 4 };
    /// Control bytes past the iteration spans: the mirror of the first window, rounded to a group (windows).
    const TAIL: usize = if W == WINDOW { GROUP } else { 0 };

    #[inline]
    pub(super) const fn new() -> Self {
        const { assert!(size_of::<T>() != 0 && (W == GROUP || W == WINDOW)) };
        Self {
            ctrl: NonNull::from_ref(&EMPTY_GROUP).cast(),
            data: NonNull::dangling(),
            mask: 0,
            growth_left: 0,
            tombstones: 0,
            marker: PhantomData,
        }
    }

    pub(super) fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            Self::new()
        } else {
            Self::with_buckets(Self::capacity_to_buckets(cap))
        }
    }

    /// Buckets of the smallest table holding `cap` items (a power of two, at least [`Self::MIN_BUCKETS`]).
    #[inline]
    fn capacity_to_buckets(cap: usize) -> usize {
        let buckets = if cap < 4 {
            4
        } else if cap < 8 {
            8
        } else {
            cap.checked_mul(8)
                .unwrap_or_else(|| capacity_overflow())
                .div_ceil(7)
                .next_power_of_two()
        };
        if buckets > u32::MAX as usize {
            capacity_overflow();
        }
        buckets.max(Self::MIN_BUCKETS)
    }

    /// Control bytes of a table: one per bucket, at least one iteration span (smaller tables pad with `EMPTY`),
    /// then [`Self::TAIL`].
    #[inline(always)]
    fn ctrl_len(buckets: usize) -> usize {
        buckets.max(ITER_SPAN) + Self::TAIL
    }

    /// The allocation layout of a table: the slots, the control bytes and the bytes to align them (16 when the
    /// slots end 16-aligned, else up to 31). 16-byte alignment keeps tables of ordinary items on `malloc`'s fast
    /// path; the control bytes are aligned by hand.
    fn table_layout(buckets: usize) -> Layout {
        let slots = buckets.wrapping_mul(size_of::<T>());
        let slack = if slots.is_multiple_of(16) {
            GROUP - 16
        } else {
            GROUP - 1
        };
        let size = buckets
            .checked_mul(size_of::<T>())
            .and_then(|d| d.checked_add(Self::ctrl_len(buckets) + slack))
            .unwrap_or_else(|| capacity_overflow());
        Layout::from_size_align(size, align_of::<T>().max(16))
            .unwrap_or_else(|_| capacity_overflow())
    }

    /// A fresh allocated table, every slot `EMPTY`.
    #[inline]
    fn with_buckets(buckets: usize) -> Self {
        debug_assert!(buckets.is_power_of_two() && buckets >= Self::MIN_BUCKETS);
        let layout = Self::table_layout(buckets);
        // SAFETY: the layout has a non-zero size (control bytes).
        let base = unsafe { alloc(layout) };
        // SAFETY: the layout holds the slots, `ctrl_len` bytes after them and the bytes to align them, so the
        // aligned control bytes are in bounds.
        let ctrl = unsafe {
            let ctrl = base.add(buckets * size_of::<T>());
            let ctrl = ctrl.add(ctrl.align_offset(GROUP));
            fill_empty(ctrl, Self::ctrl_len(buckets), Self::ctrl_len(0));
            NonNull::new_unchecked(ctrl)
        };
        Self {
            ctrl,
            // SAFETY: the allocation starts with the slots.
            data: unsafe { NonNull::new_unchecked(base.cast()) },
            mask: buckets - 1,
            growth_left: mask_to_capacity(buckets - 1) as u32,
            tombstones: 0,
            marker: PhantomData,
        }
    }

    #[inline(always)]
    pub(super) fn len(&self) -> usize {
        mask_to_capacity(self.mask) - self.growth_left as usize - self.tombstones as usize
    }

    #[inline(always)]
    pub(super) fn capacity(&self) -> usize {
        mask_to_capacity(self.mask) - self.tombstones as usize
    }

    /// The slot pointer. `idx` must be below the bucket count.
    #[inline(always)]
    pub(super) unsafe fn bucket(&self, idx: usize) -> *mut T {
        debug_assert!(idx <= self.mask);
        // SAFETY: `idx` is a slot of the allocation.
        unsafe { self.data.as_ptr().add(idx) }
    }

    /// Slot index of a slot pointer.
    #[inline(always)]
    pub(super) unsafe fn index_of(&self, p: *const T) -> usize {
        (p as usize - self.data.as_ptr() as usize) / size_of::<T>()
    }

    #[inline(always)]
    unsafe fn ctrl(&self, idx: usize) -> *mut u8 {
        // SAFETY: callers stay inside the control bytes.
        unsafe { self.ctrl.as_ptr().add(idx) }
    }

    /// Writes the control byte of slot `idx`, and with windows its mirror (the same byte past the first window).
    #[inline(always)]
    unsafe fn set_ctrl(&mut self, idx: usize, value: u8) {
        // SAFETY: `idx` is a slot; the mirror of slot `i < 16` is `buckets + i`, inside the control bytes.
        unsafe {
            *self.ctrl(idx) = value;
            if W == WINDOW {
                *self.ctrl((idx.wrapping_sub(WINDOW) & self.mask) + WINDOW) = value;
            }
        }
    }

    /// Writes the control byte of a slot (`value` is the byte in every lane). Aligned, in a table of one group,
    /// where the next insert or remove loads this group again, as a store of the whole group: a byte store and
    /// then an overlapping group load cannot be forwarded, and the load waits for the store to commit. In a larger
    /// table that collision is rare and the byte store is fewer instructions.
    #[inline(always)]
    unsafe fn update_ctrl(&mut self, idx: usize, value: __m256i) {
        if W == GROUP && self.mask < GROUP {
            // SAFETY: a one-group table: group 0 is its control bytes; AVX2 is the baseline.
            unsafe {
                let sel = _mm256_cmpeq_epi8(
                    _mm256_load_si256(IOTA.0.as_ptr().cast()),
                    _mm256_set1_epi8((idx & (GROUP - 1)) as i8),
                );
                let new = _mm256_blendv_epi8(load_aligned(self.ctrl(0)), value, sel);
                _mm256_store_si256(self.ctrl(0).cast(), new);
            }
        } else {
            // SAFETY: `idx` is a slot.
            unsafe { self.set_ctrl(idx, _mm256_cvtsi256_si32(value) as u8) };
        }
    }

    /// The probe positions: group starts (aligned; a probe never wraps and a slot index is the start plus the
    /// bit) or every slot (windows).
    #[inline(always)]
    fn probe_mask(&self) -> usize {
        if W == GROUP {
            self.mask & !(GROUP - 1)
        } else {
            self.mask
        }
    }

    /// The first position of the probe sequence of `hash`.
    #[inline(always)]
    fn probe_start(&self, hash: u64) -> usize {
        hash as usize & self.probe_mask()
    }

    /// The control bytes a probe compares at `pos`.
    #[inline(always)]
    fn group(&self, pos: usize) -> Group<W> {
        // SAFETY: `pos` is a probe position: a group start inside the control bytes (aligned), or a slot with the
        // mirror after the last bucket (windows).
        Group::load(unsafe { self.ctrl(pos) })
    }

    /// The slot of bit `bit` of the group at `pos`: windows wrap past the last bucket.
    #[inline(always)]
    fn slot_at(&self, pos: usize, bit: u32) -> usize {
        if W == GROUP {
            pos + bit as usize
        } else {
            (pos + bit as usize) & self.mask
        }
    }

    /// The slot among `hits` (the tag matches of the group at `pos`) whose item satisfies `eq`, lowest first.
    #[inline(always)]
    fn find_in_group(
        &self,
        pos: usize,
        mut hits: u32,
        eq: &mut impl FnMut(&T) -> bool,
    ) -> Option<NonNull<T>> {
        while hits != 0 {
            // SAFETY: a matching tag marks a full slot; slots are never null.
            unsafe {
                let slot = self.bucket(self.slot_at(pos, hits.trailing_zeros()));
                if eq(&*slot) {
                    return Some(NonNull::new_unchecked(slot));
                }
            }
            hits &= hits - 1;
        }
        None
    }

    /// The slot of the item with `hash` for which `eq` holds.
    #[inline(always)]
    pub(super) fn find(&self, hash: u64, mut eq: impl FnMut(&T) -> bool) -> Option<NonNull<T>> {
        let pattern = tag_pattern(hash);
        let mask = self.probe_mask();
        let mut pos = self.probe_start(hash);
        let mut stride = 0;
        loop {
            let g = self.group(pos);
            if let Some(p) = self.find_in_group(pos, g.match_pattern(pattern), &mut eq) {
                return Some(p);
            }
            if g.match_empty() != 0 {
                return None;
            }
            stride += W;
            pos = (pos + stride) & mask;
        }
    }

    /// Like [`Self::find`], but a miss returns the slot a new item with `hash` goes to (the first free slot on its
    /// probe sequence), for [`Self::insert_at`].
    #[inline(always)]
    pub(super) fn find_or_slot(
        &self,
        hash: u64,
        mut eq: impl FnMut(&T) -> bool,
    ) -> Result<NonNull<T>, Slot> {
        let pattern = tag_pattern(hash);
        let mask = self.probe_mask();
        let mut pos = self.probe_start(hash);
        let mut stride = 0;
        loop {
            let g = self.group(pos);
            if let Some(p) = self.find_in_group(pos, g.match_pattern(pattern), &mut eq) {
                return Ok(p);
            }
            let empty = g.match_empty();
            if empty != 0 {
                // The probe ends here. In its first group the new item goes to the lowest free slot (a real
                // slot: padding bytes of tables below one group come last); past it an earlier group may have
                // had a tombstone.
                if stride == 0 {
                    let bit = g.match_free().trailing_zeros();
                    return Err(Slot {
                        idx: self.slot_at(pos, bit),
                        empty: empty >> bit & 1 != 0,
                    });
                }
                core::hint::cold_path();
                let idx = self.find_insert_slot(hash);
                // SAFETY: `idx` is a slot.
                let empty = unsafe { *self.ctrl(idx) } == EMPTY;
                return Err(Slot { idx, empty });
            }
            stride += W;
            pos = (pos + stride) & mask;
        }
    }

    /// The first `EMPTY` or `DELETED` slot on the probe sequence of `hash`. The table must have one.
    #[inline(always)]
    fn find_insert_slot(&self, hash: u64) -> usize {
        let mask = self.probe_mask();
        let mut pos = self.probe_start(hash);
        let mut stride = 0;
        loop {
            let free = self.group(pos).match_free();
            if free != 0 {
                // The lowest free bit is a real slot (padding comes last).
                return self.slot_at(pos, free.trailing_zeros());
            }
            stride += W;
            pos = (pos + stride) & mask;
        }
    }

    /// Stores `value` (whose key hashes to `hash`) in `idx`, a slot as returned by [`Self::find_or_slot`] on this
    /// unchanged table, and returns the slot it ended in. `hasher` rehashes the items if the table has to grow or
    /// drop tombstones.
    #[inline(always)]
    pub(super) fn insert_at(
        &mut self,
        slot: Slot,
        hash: u64,
        value: T,
        hasher: impl Fn(&T) -> u64,
    ) -> usize {
        let Slot {
            mut idx,
            empty: was_empty,
        } = slot;
        if was_empty {
            if self.growth_left == 0 {
                core::hint::cold_path();
                // SAFETY: the hasher is consistent with `hash`.
                unsafe { self.reserve_rehash(1, hasher) };
                // The rebuilt table has no tombstones: this slot is `EMPTY` too.
                idx = self.find_insert_slot(hash);
            }
            self.growth_left -= 1;
        } else {
            self.tombstones -= 1;
        }
        // SAFETY: `idx` is a free slot of the table.
        unsafe {
            self.update_ctrl(idx, tag_pattern(hash));
            self.bucket(idx).write(value);
        }
        idx
    }

    /// Makes room for `additional` more items without a rebuild.
    #[inline]
    pub(super) fn reserve(&mut self, additional: usize, hasher: impl Fn(&T) -> u64) {
        if additional > self.growth_left as usize {
            // SAFETY: the hasher is consistent with the stored hashes.
            unsafe { self.reserve_rehash(additional, hasher) };
        }
    }

    #[cold]
    #[inline(never)]
    unsafe fn reserve_rehash(&mut self, additional: usize, hasher: impl Fn(&T) -> u64) {
        let items = self.len();
        let need = items
            .checked_add(additional)
            .unwrap_or_else(|| capacity_overflow());
        let full = mask_to_capacity(self.mask);
        let buckets = if need <= full / 2 {
            self.mask + 1
        } else {
            Self::capacity_to_buckets(need.max(full + 1))
        };
        let mut new = Self::with_buckets(buckets);
        // SAFETY: `new` is empty and has room for every item.
        unsafe {
            if W == GROUP {
                self.rebuild_aligned(&mut new, &hasher);
            } else {
                self.rebuild_windows(&mut new, &hasher);
            }
        }
        new.growth_left -= items as u32;
        core::mem::swap(self, &mut new);
        // `new` is the old allocation: free it without dropping the moved items.
        new.growth_left = mask_to_capacity(new.mask) as u32;
        new.tombstones = 0;
    }

    /// Moves the items into `new` (aligned, empty, room for them all) without reading its control bytes.
    unsafe fn rebuild_aligned(&self, new: &mut Self, hasher: &impl Fn(&T) -> u64) {
        // Without erasures a group fills from its first slot, so its fill count is its next free slot. Counting
        // keeps the control bytes write-only here: loading a group right after a byte store into it cannot be
        // store-forwarded and stalls, and consecutive items of one old group land in the same two new groups.
        let groups = (new.mask + 1).div_ceil(GROUP);
        let mut small = [0u8; 256];
        let mut large = crate::vec::Vec::new();
        let fill: &mut [u8] = if groups <= small.len() {
            &mut small[..groups]
        } else {
            large.resize(groups, 0u8);
            &mut large
        };
        for p in self.iter() {
            // SAFETY: `iter` yields full slots; `new` has room (it is at least as large as the items), so the
            // probe finds a group that is not full (a table below one group never fills it: capacity < buckets).
            unsafe {
                let hash = hasher(&*p);
                let mut pos = new.probe_start(hash);
                let mut stride = 0;
                let idx = loop {
                    let count = fill.get_unchecked_mut(pos / GROUP);
                    if (*count as usize) < GROUP {
                        let idx = pos + *count as usize;
                        *count += 1;
                        break idx;
                    }
                    stride += GROUP;
                    pos = (pos + stride) & new.probe_mask();
                };
                new.set_ctrl(idx, tag(hash));
                ptr::copy_nonoverlapping(p, new.bucket(idx), 1);
            }
        }
    }

    /// Moves the items into `new` (windows, empty, room for them all), mostly without loading a window of its
    /// control bytes (a window load right after a byte store into it stalls on store forwarding). Each aligned
    /// 16-slot group of `new` has a fill cursor (its next slot to hand out, as an offset): an item goes to the
    /// later of its home and its home group's cursor, a slot of its first window (where a lookup always looks).
    /// When the group is used up, or the slot was taken by such an item (a byte load, which forwards), it goes to
    /// the first free slot of its probe sequence instead.
    unsafe fn rebuild_windows(&self, new: &mut Self, hasher: &impl Fn(&T) -> u64) {
        let groups = (new.mask + 1) / WINDOW;
        let mut small = [0u8; 256];
        let mut large = crate::vec::Vec::new();
        let fill: &mut [u8] = if groups <= small.len() {
            &mut small[..groups]
        } else {
            large.resize(groups, 0u8);
            &mut large
        };
        for p in self.iter() {
            // SAFETY: `iter` yields full slots; `new` has room for every item; `home / WINDOW < groups`.
            unsafe {
                let hash = hasher(&*p);
                let home = hash as usize & new.mask;
                let cursor = fill.get_unchecked_mut(home / WINDOW);
                let offset = (home % WINDOW).max(*cursor as usize);
                let at = home - home % WINDOW + offset;
                let idx = if offset < WINDOW && *new.ctrl(at) == EMPTY {
                    *cursor = offset as u8 + 1;
                    at
                } else {
                    new.find_insert_slot(hash)
                };
                new.set_ctrl(idx, tag(hash));
                ptr::copy_nonoverlapping(p, new.bucket(idx), 1);
            }
        }
    }

    /// Whether erasing slot `idx` must leave a tombstone: some probe may have passed it ([module](self)).
    #[inline(always)]
    fn erase_needs_tombstone(&self, idx: usize) -> bool {
        if W == GROUP {
            // A probe passing a group with no `EMPTY` goes on to the next: keep a tombstone there. A group that has
            // an `EMPTY` already ends every probe reaching it, so no item behind it can depend on this slot.
            self.group(idx & !(GROUP - 1)).match_empty() == 0
        } else {
            // The full run before the slot (from the window ending at it) and from it (the slot is still full):
            // a window of 16 without an `EMPTY` covers the slot when the run is a window long.
            let before = self
                .group(idx.wrapping_sub(WINDOW) & self.mask)
                .match_empty() as u16;
            let after = self.group(idx).match_empty() as u16;
            before.leading_zeros() + after.trailing_zeros() >= WINDOW as u32
        }
    }

    /// Marks `idx` free after its item was moved out or dropped.
    #[inline(always)]
    pub(super) unsafe fn erase_ctrl(&mut self, idx: usize) {
        let value = if self.erase_needs_tombstone(idx) {
            self.tombstones += 1;
            DELETED
        } else {
            self.growth_left += 1;
            EMPTY
        };
        // SAFETY: `idx` is a slot of the table.
        unsafe { self.update_ctrl(idx, _mm256_set1_epi8(value as i8)) };
    }

    /// Moves the item out of the full slot `p`.
    #[inline(always)]
    pub(super) unsafe fn remove(&mut self, p: NonNull<T>) -> T {
        // SAFETY: `p` is a full slot of this table.
        unsafe {
            let value = p.read();
            self.erase_ctrl(self.index_of(p.as_ptr()));
            value
        }
    }

    /// Keeps the items for which `f` holds.
    pub(super) fn retain(&mut self, mut f: impl FnMut(&mut T) -> bool) {
        for p in self.iter() {
            // SAFETY: `iter` yields full slots; erasing one only touches its own control byte (and its mirror,
            // which the iterator never reads), and the iterator has loaded this span already.
            unsafe {
                if !f(&mut *p) {
                    let idx = self.index_of(p);
                    ptr::drop_in_place(p);
                    self.erase_ctrl(idx);
                }
            }
        }
    }

    /// Drops the items and frees every slot.
    pub(super) fn clear(&mut self) {
        if needs_drop::<T>() {
            for p in self.iter() {
                // SAFETY: full slot.
                unsafe { ptr::drop_in_place(p) };
            }
        }
        self.clear_no_drop();
    }

    /// Frees every slot; the items were moved out or dropped.
    pub(super) fn clear_no_drop(&mut self) {
        if self.growth_left as usize != mask_to_capacity(self.mask) || self.tombstones != 0 {
            // SAFETY: the control bytes span `ctrl_len`.
            unsafe {
                fill_empty(
                    self.ctrl.as_ptr(),
                    Self::ctrl_len(self.mask + 1),
                    Self::ctrl_len(0),
                )
            };
        }
        self.tombstones = 0;
        self.growth_left = mask_to_capacity(self.mask) as u32;
    }

    #[inline]
    pub(super) fn iter(&self) -> RawIter<T> {
        let ctrl = self.ctrl.as_ptr();
        let bits = if self.mask < GROUP {
            // Up to 32 buckets the first group holds every slot: the second group of the span is padding. Past the
            // last bucket come padding (aligned) or the mirror (windows).
            let bits = match_full(load_aligned(ctrl)) as u64;
            if W == GROUP {
                bits
            } else {
                bits & (u64::MAX >> (63 - self.mask))
            }
        } else {
            span_full(ctrl)
        };
        RawIter {
            data: self.data.as_ptr(),
            next_ctrl: ctrl.wrapping_add(ITER_SPAN),
            bits,
            items: self.len() - bits.count_ones() as usize,
        }
    }

    pub(super) fn into_iter(self) -> RawIntoIter<T> {
        let me = core::mem::ManuallyDrop::new(self);
        let alloc = (me.mask != 0).then(|| {
            let layout = Self::table_layout(me.mask + 1);
            (me.data.cast::<u8>(), layout)
        });
        RawIntoIter {
            iter: me.iter(),
            alloc,
        }
    }
}

impl<T: Clone, const W: usize> Clone for RawTable<T, W> {
    #[inline]
    fn clone(&self) -> Self {
        self.clone_table()
    }
}

/// How a table clones: item by item, or for `Copy` items as one copy of the slots and control bytes.
trait CloneTable {
    fn clone_table(&self) -> Self;
}

impl<T: TrivialClone, const W: usize> CloneTable for RawTable<T, W> {
    fn clone_table(&self) -> Self {
        if self.mask == 0 {
            return Self::new();
        }
        let mut new = Self::with_buckets(self.mask + 1);
        // SAFETY: the same geometry; the slots are plain bytes (full or not), the control bytes carry the tombstones.
        unsafe {
            ptr::copy_nonoverlapping(self.data.as_ptr(), new.data.as_ptr(), self.mask + 1);
            ptr::copy_nonoverlapping(
                self.ctrl.as_ptr(),
                new.ctrl.as_ptr(),
                Self::ctrl_len(self.mask + 1),
            );
        }
        new.tombstones = self.tombstones;
        new.growth_left = self.growth_left;
        new
    }
}

impl<T: Clone, const W: usize> CloneTable for RawTable<T, W> {
    default fn clone_table(&self) -> Self {
        if self.mask == 0 {
            return Self::new();
        }
        let mut new = Self::with_buckets(self.mask + 1);
        for p in self.iter() {
            // SAFETY: full slots; `new` has the same geometry, and the control bytes follow below.
            unsafe { new.bucket(self.index_of(p)).write((*p).clone()) };
        }
        // SAFETY: same geometry; carries the control bytes and tombstones over.
        unsafe {
            ptr::copy_nonoverlapping(
                self.ctrl.as_ptr(),
                new.ctrl.as_ptr(),
                Self::ctrl_len(self.mask + 1),
            )
        };
        new.tombstones = self.tombstones;
        new.growth_left = self.growth_left;
        new
    }
}

impl<T, const W: usize> Drop for RawTable<T, W> {
    fn drop(&mut self) {
        if self.mask == 0 {
            return;
        }
        // An empty count also covers a table whose items were moved out (the control bytes still say full).
        if needs_drop::<T>() && self.len() != 0 {
            for p in self.iter() {
                // SAFETY: full slot.
                unsafe { ptr::drop_in_place(p) };
            }
        }
        let layout = Self::table_layout(self.mask + 1);
        // SAFETY: allocated by `with_buckets` with this layout.
        unsafe { dealloc(self.data.as_ptr().cast(), layout) };
    }
}

/// Walks the full slots in slot order. Valid while the table's control bytes of spans not yet loaded are not
/// changed except by erasing the item just yielded.
pub(super) struct RawIter<T> {
    /// Slot 0 of the current iteration span.
    data: *mut T,
    next_ctrl: *const u8,
    /// Full slots of the current span not yet yielded.
    bits: u64,
    /// Full slots in the spans not loaded yet.
    items: usize,
}

impl<T> Clone for RawIter<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self { ..*self }
    }
}

impl<T> Iterator for RawIter<T> {
    type Item = *mut T;

    #[inline(always)]
    fn next(&mut self) -> Option<*mut T> {
        while self.bits == 0 {
            if self.items == 0 {
                return None;
            }
            // SAFETY: full slots are left in the spans ahead, so the next span is inside the table (control bytes
            // are whole spans up to the last bucket); control groups are aligned.
            unsafe {
                self.data = self.data.add(ITER_SPAN);
                self.bits = span_full(self.next_ctrl);
                self.next_ctrl = self.next_ctrl.add(ITER_SPAN);
            }
            self.items -= self.bits.count_ones() as usize;
        }
        let bit = self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        // SAFETY: `bit` is a full slot of the current span.
        Some(unsafe { self.data.add(bit) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.items + self.bits.count_ones() as usize;
        (n, Some(n))
    }
}

/// The consumed table: the remaining items and the allocation to free.
pub(super) struct RawIntoIter<T> {
    iter: RawIter<T>,
    alloc: Option<(NonNull<u8>, Layout)>,
}

// SAFETY: owns its items.
unsafe impl<T: Send> Send for RawIntoIter<T> {}
// SAFETY: shared access exposes nothing.
unsafe impl<T: Sync> Sync for RawIntoIter<T> {}

impl<T> Iterator for RawIntoIter<T> {
    type Item = T;

    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        // SAFETY: yielded slots are full and read once.
        self.iter.next().map(|p| unsafe { p.read() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<T> Drop for RawIntoIter<T> {
    fn drop(&mut self) {
        if needs_drop::<T>() {
            for p in &mut self.iter {
                // SAFETY: not yet yielded.
                unsafe { ptr::drop_in_place(p) };
            }
        }
        if let Some((base, layout)) = self.alloc {
            // SAFETY: allocated by `with_buckets` with this layout.
            unsafe { dealloc(base.as_ptr(), layout) };
        }
    }
}
