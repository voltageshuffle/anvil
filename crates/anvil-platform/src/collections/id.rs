//! [`IdMap`]: a hash map for keys that are one machine integer (ids, indices, handles, packed coordinates), where
//! the key is its own control byte.
//!
//! Layout: a power-of-two number of blocks, each a unit of `W` slots (8 for 32-bit keys, 4 for 64-bit keys): the
//! `W` keys (32 bytes, one AVX2 register), then the `W` values. A lookup multiplies the key by an odd constant
//! (`hash::id_hash`; the high bits are the hash), takes the block from the top bits, compares the block's keys with
//! the key in one `vpcmpeqd`/`vpcmpeqq` and, on a miss, with `EMPTY` to see whether the probe ends here. No tag, no
//! second array, no key comparison after the match: the hit is the key. For 4+4 and 8+8 byte pairs a block is one
//! 64-byte line (blocks are line-aligned), so a hit in a table far larger than the caches is one miss where a
//! control-byte table has two; a miss is a miss on that line too, where a control-byte table scans its small tag
//! array, so [`HashMap`](super::HashMap) wins on absent keys in tables that do not fit the cache.
//!
//! - Keys are [`IdKey`]s, anything that converts to and from a `u32` or `u64` (signed integers and signed pairs
//!   are biased so that `-1` is an ordinary key). A key is stored as `raw ^ K` (`K` the golden-ratio bits of the
//!   lane width, odd), so a zeroed allocation is an empty table (no initialisation pass, and a big table's pages
//!   are touched only when items land on them): stored `0` is `EMPTY`, stored `!0` is a tombstone, and the two raw
//!   values `K` and `!K` cannot be keys (`debug_assert`ed; looking one up is as wrong as inserting it). Ids,
//!   indices and the sentinels code uses (`0`, `MAX`, `MAX - 1`) never reach them; a table of hash values must
//!   keep clear of them. Iterators yield keys by value.
//! - Probing: the block holding the hash, then triangular steps over blocks. A probe ends at the first block with
//!   an `EMPTY` slot. A slot goes back to `EMPTY` on removal when its block holds another `EMPTY` (no probe ever
//!   went past this block), else it becomes a tombstone; a rebuild drops tombstones.
//! - Capacity is 5/8 of the slots (one slot less below 8): with four-slot blocks at a control-byte table's 7/8,
//!   random keys overflow a third of their blocks and probes get long. Growth and tombstone cleanup rebuild into
//!   a fresh allocation: same size when the items fit in half the capacity, else double. A rebuild places items
//!   by per-block fill counts and never reads the new key blocks (a vector load right after a scalar store into
//!   it stalls on store forwarding).
//! - The slots are not ordered by key: iteration order is a pure function of the insert/remove sequence.
//!
//! Assumes keys that differ in their low 32 bits at least (the multiply carries every key bit upwards only),
//! which ids, indices and bit-packed small fields do; keys that differ only in bits above the table's index bits
//! (a 64-bit key whose low 40 bits never change) collide. Use [`HashMap`](super::HashMap) for those.

use super::raw::capacity_overflow;
use crate::hash::id_hash;
use crate::heap::{alloc_zeroed, dealloc};
use core::alloc::Layout;
use core::arch::x86_64::{
    __m256i, _mm256_cmpeq_epi32, _mm256_cmpeq_epi64, _mm256_load_si256, _mm256_or_si256,
    _mm256_set1_epi32, _mm256_setzero_si256, _mm256_store_si256,
};
use core::clone::TrivialClone;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::mem::{align_of, needs_drop, size_of};
use core::ops::Index;
use core::ptr::{self, NonNull};

/// The raw integer a key is stored as: `u32` or `u64`.
pub trait Lane: Copy + Eq + sealed::Sealed {
    /// Slots per block.
    #[doc(hidden)]
    const W: usize;
    /// Marks a free slot: zero, so zeroed memory is a free table.
    #[doc(hidden)]
    const EMPTY: Self;
    /// Marks a removed slot that a probe passes.
    #[doc(hidden)]
    const DELETED: Self;
    /// The stored form of a key.
    #[doc(hidden)]
    fn enc(self) -> Self;
    /// The key of a stored form.
    #[doc(hidden)]
    fn dec(self) -> Self;
    #[doc(hidden)]
    fn hash(self) -> u64;
    #[doc(hidden)]
    fn splat(self) -> __m256i;
    /// Bit `i` set when lane `i` of the vectors is equal.
    #[doc(hidden)]
    fn eq(a: __m256i, b: __m256i) -> u32;
    /// Bit `i` set when lane `i` is neither `EMPTY` nor `DELETED`.
    #[doc(hidden)]
    fn full(g: __m256i) -> u32;
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
}

/// Bit `i` set when the sign bit of 32-bit lane `i` is. An asm block: LLVM rewrites `movemask != 0` into
/// `vextracti128` + `vpackssdw` + `vptest`, three more shuffle-port uops than the `vmovmskps` and `test`.
#[inline(always)]
fn movemask_ps(v: __m256i) -> u32 {
    let m: u32;
    // SAFETY: register-only AVX (x86-64-v3 baseline).
    unsafe {
        core::arch::asm!(
            "vmovmskps {m:e}, {v}",
            m = lateout(reg) m,
            v = in(ymm_reg) v,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    m
}

/// Bit `i` set when the sign bit of 64-bit lane `i` is; see [`movemask_ps`].
#[inline(always)]
fn movemask_pd(v: __m256i) -> u32 {
    let m: u32;
    // SAFETY: register-only AVX (x86-64-v3 baseline).
    unsafe {
        core::arch::asm!(
            "vmovmskpd {m:e}, {v}",
            m = lateout(reg) m,
            v = in(ymm_reg) v,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    m
}

impl Lane for u32 {
    const W: usize = 8;
    const EMPTY: Self = 0;
    const DELETED: Self = !0;

    #[inline(always)]
    fn enc(self) -> Self {
        self ^ 0x9e37_79b9
    }

    #[inline(always)]
    fn dec(self) -> Self {
        self ^ 0x9e37_79b9
    }

    #[inline(always)]
    fn hash(self) -> u64 {
        id_hash(self as u64)
    }

    #[inline(always)]
    fn splat(self) -> __m256i {
        let out: __m256i;
        // SAFETY: register and stack read only (AVX2, x86-64-v3 baseline). The key goes through the stack and a
        // load broadcast: `vmovd` + `vpbroadcastd` are two shuffle-port uops, the load none.
        unsafe {
            core::arch::asm!(
                "vpbroadcastd {o}, dword ptr [{p}]",
                o = lateout(ymm_reg) out,
                p = in(reg) &self,
                options(pure, readonly, nostack, preserves_flags),
            );
        }
        out
    }

    #[inline(always)]
    fn eq(a: __m256i, b: __m256i) -> u32 {
        // SAFETY: x86-64-v3 baseline (AVX2).
        unsafe { movemask_ps(_mm256_cmpeq_epi32(a, b)) }
    }

    #[inline(always)]
    fn full(g: __m256i) -> u32 {
        // SAFETY: x86-64-v3 baseline (AVX2).
        unsafe {
            let free = _mm256_or_si256(
                _mm256_cmpeq_epi32(g, _mm256_setzero_si256()),
                _mm256_cmpeq_epi32(g, _mm256_set1_epi32(-1)),
            );
            !movemask_ps(free) & 0xff
        }
    }
}

impl Lane for u64 {
    const W: usize = 4;
    const EMPTY: Self = 0;
    const DELETED: Self = !0;

    #[inline(always)]
    fn enc(self) -> Self {
        self ^ 0x9e37_79b9_7f4a_7c15
    }

    #[inline(always)]
    fn dec(self) -> Self {
        self ^ 0x9e37_79b9_7f4a_7c15
    }

    #[inline(always)]
    fn hash(self) -> u64 {
        id_hash(self)
    }

    #[inline(always)]
    fn splat(self) -> __m256i {
        let out: __m256i;
        // SAFETY: as in the 32-bit lane.
        unsafe {
            core::arch::asm!(
                "vpbroadcastq {o}, qword ptr [{p}]",
                o = lateout(ymm_reg) out,
                p = in(reg) &self,
                options(pure, readonly, nostack, preserves_flags),
            );
        }
        out
    }

    #[inline(always)]
    fn eq(a: __m256i, b: __m256i) -> u32 {
        // SAFETY: x86-64-v3 baseline (AVX2).
        unsafe { movemask_pd(_mm256_cmpeq_epi64(a, b)) }
    }

    #[inline(always)]
    fn full(g: __m256i) -> u32 {
        // SAFETY: x86-64-v3 baseline (AVX2).
        unsafe {
            let free = _mm256_or_si256(
                _mm256_cmpeq_epi64(g, _mm256_setzero_si256()),
                _mm256_cmpeq_epi64(g, _mm256_set1_epi32(-1)),
            );
            !movemask_pd(free) & 0xf
        }
    }
}

/// A type usable as an [`IdMap`] key: it converts to and from a `u32` or `u64`, losslessly and one to one.
pub trait IdKey: Copy + Eq {
    type Raw: Lane;
    fn to_raw(self) -> Self::Raw;
    fn from_raw(raw: Self::Raw) -> Self;
}

macro_rules! id_keys {
    ($($t:ty => $raw:ty),* $(,)?) => {$(
        impl IdKey for $t {
            type Raw = $raw;
            #[inline(always)]
            fn to_raw(self) -> $raw {
                self as $raw
            }
            #[inline(always)]
            fn from_raw(raw: $raw) -> Self {
                raw as Self
            }
        }
    )*};
}
id_keys!(u32 => u32, u64 => u64, usize => u64);

/// Signed integers go through a flipped sign bit, so small negative keys such as `-1` stay ordinary keys.
macro_rules! id_signed {
    ($($t:ty => $raw:ty),* $(,)?) => {$(
        impl IdKey for $t {
            type Raw = $raw;
            #[inline(always)]
            fn to_raw(self) -> $raw {
                self as $raw ^ (1 << (<$raw>::BITS - 1))
            }
            #[inline(always)]
            fn from_raw(raw: $raw) -> Self {
                (raw ^ (1 << (<$raw>::BITS - 1))) as Self
            }
        }
    )*};
}
id_signed!(i32 => u32, i64 => u64, isize => u64);

macro_rules! id_pairs {
    ($($t:ty => $raw:ty, $half:ty, $bits:expr, $flip:expr),* $(,)?) => {$(
        impl IdKey for ($t, $t) {
            type Raw = $raw;
            #[inline(always)]
            fn to_raw(self) -> $raw {
                ((self.0 as $half as $raw) | (self.1 as $half as $raw) << $bits) ^ $flip
            }
            #[inline(always)]
            fn from_raw(raw: $raw) -> Self {
                let raw = raw ^ $flip;
                (raw as $half as $t, (raw >> $bits) as $half as $t)
            }
        }
        impl IdKey for [$t; 2] {
            type Raw = $raw;
            #[inline(always)]
            fn to_raw(self) -> $raw {
                <($t, $t)>::to_raw((self[0], self[1]))
            }
            #[inline(always)]
            fn from_raw(raw: $raw) -> Self {
                let (a, b) = <($t, $t)>::from_raw(raw);
                [a, b]
            }
        }
    )*};
}
// A signed pair flips the sign bit of its second half, so (-1, -1) and the like stay ordinary keys.
id_pairs!(
    u32 => u64, u32, 32, 0,
    i32 => u64, u32, 32, 1 << 63,
    u16 => u32, u16, 16, 0,
);

/// The stored form of a key.
#[inline(always)]
fn enc<K: IdKey>(k: K) -> K::Raw {
    k.to_raw().enc()
}

/// The key of a stored form.
#[inline(always)]
fn dec<K: IdKey>(stored: K::Raw) -> K {
    K::from_raw(stored.dec())
}

/// The most bytes of a block ([`IdMap::STRIDE`]).
const MAX_STRIDE: usize = 4096;

#[repr(C, align(64))]
struct EmptyBlocks([u8; 2 * MAX_STRIDE]);
/// What a table without an allocation points at: two blocks (the smallest table has two, so `hash >> 63` is a block
/// without a mask) of `EMPTY` keys (zero in both lane widths). Never written: an insert into a table with no
/// growth left grows first.
static EMPTY_BLOCKS: EmptyBlocks = EmptyBlocks([0; 2 * MAX_STRIDE]);

/// A hash map from integer keys ([module](self)).
pub struct IdMap<K: IdKey, V> {
    /// Block 0; block `b` is `base + b * STRIDE`.
    base: NonNull<u8>,
    /// `64 - log2(blocks)`: `hash >> shift` is the home block.
    shift: u32,
    /// Blocks - 1.
    mask: usize,
    /// Free slots that may still go from `EMPTY` to full before a rebuild.
    growth_left: usize,
    items: usize,
    /// The allocation `base` lies in; null for the allocation-free table.
    alloc: *mut u8,
    marker: PhantomData<(K, V)>,
}

// SAFETY: the map owns its keys and values like a `Vec<(K, V)>`.
unsafe impl<K: IdKey + Send, V: Send> Send for IdMap<K, V> {}
// SAFETY: shared access only reads.
unsafe impl<K: IdKey + Sync, V: Sync> Sync for IdMap<K, V> {}

/// Items a table of `slots` slots holds before it grows.
#[inline(always)]
const fn slots_to_capacity(slots: usize) -> usize {
    if slots <= 8 { slots - 1 } else { slots / 8 * 5 }
}

impl<K: IdKey, V> IdMap<K, V> {
    const W: usize = <K::Raw as Lane>::W;
    const KEY: usize = size_of::<K::Raw>();
    /// Bytes of one block's values, padded so the next block's keys stay 32-aligned.
    const VALS: usize = (Self::W * size_of::<V>()).next_multiple_of(32);
    const STRIDE: usize = 32 + Self::VALS;
    const ASSERT: () = {
        assert!(align_of::<V>() <= 64);
        assert!(Self::STRIDE <= MAX_STRIDE);
    };

    #[inline]
    pub const fn new() -> Self {
        let () = Self::ASSERT;
        Self {
            base: NonNull::from_ref(&EMPTY_BLOCKS).cast(),
            shift: 63,
            mask: 1,
            growth_left: 0,
            items: 0,
            alloc: ptr::null_mut(),
            marker: PhantomData,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        if cap == 0 {
            Self::new()
        } else {
            Self::with_blocks(Self::capacity_to_blocks(cap))
        }
    }

    /// Blocks of the smallest table holding `cap` items.
    fn capacity_to_blocks(cap: usize) -> usize {
        let slots = cap
            .checked_mul(8)
            .unwrap_or_else(|| capacity_overflow())
            .div_ceil(5);
        let mut blocks = slots.div_ceil(Self::W).next_power_of_two().max(2);
        while slots_to_capacity(blocks * Self::W) < cap {
            blocks *= 2;
        }
        blocks
    }

    fn layout(blocks: usize) -> Layout {
        let size = blocks
            .checked_mul(Self::STRIDE)
            .and_then(|s| s.checked_add(48))
            .unwrap_or_else(|| capacity_overflow());
        Layout::from_size_align(size, 16).unwrap_or_else(|_| capacity_overflow())
    }

    /// A fresh allocated table, every key `EMPTY`.
    fn with_blocks(blocks: usize) -> Self {
        let () = Self::ASSERT;
        debug_assert!(blocks.is_power_of_two() && blocks >= 2);
        let layout = Self::layout(blocks);
        // SAFETY: the layout has a non-zero size.
        let alloc = unsafe { alloc_zeroed(layout) };
        // SAFETY: the layout holds 48 bytes beyond the blocks, which is the most aligning to a line can skip.
        let base = unsafe { alloc.add(alloc.align_offset(64)) };
        Self {
            // SAFETY: `base` is inside the non-null allocation.
            base: unsafe { NonNull::new_unchecked(base) },
            shift: 64 - blocks.trailing_zeros(),
            mask: blocks - 1,
            growth_left: slots_to_capacity(blocks * Self::W),
            items: 0,
            alloc,
            marker: PhantomData,
        }
    }

    /// Marks every slot free.
    fn clear_keys(&mut self) {
        let free = Self::splat_empty();
        for b in 0..=self.mask {
            // SAFETY: `b` is a block; blocks start 32-aligned.
            unsafe { _mm256_store_si256(self.block(b).cast(), free) };
        }
    }

    /// `EMPTY` in every lane (zero).
    #[inline(always)]
    fn splat_empty() -> __m256i {
        // SAFETY: x86-64-v3 baseline (AVX2).
        unsafe { _mm256_setzero_si256() }
    }

    /// `DELETED` in every lane (all ones).
    #[inline(always)]
    fn splat_deleted() -> __m256i {
        // SAFETY: x86-64-v3 baseline (AVX2).
        unsafe { _mm256_set1_epi32(-1) }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.items
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.items == 0
    }

    /// Items the map holds before it next grows.
    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.items + self.growth_left
    }

    /// The pointer to block `b`.
    #[inline(always)]
    fn block(&self, b: usize) -> *mut u8 {
        debug_assert!(b <= self.mask);
        // SAFETY: `b` is a block of the allocation.
        unsafe { self.base.as_ptr().add(b * Self::STRIDE) }
    }

    #[inline(always)]
    fn home(&self, hash: u64) -> usize {
        (hash >> self.shift) as usize
    }

    #[inline(always)]
    fn load(block: *const u8) -> __m256i {
        // SAFETY: blocks start 32-aligned.
        unsafe { _mm256_load_si256(block.cast()) }
    }

    /// The slot of `key` as (block pointer, lane).
    #[inline(always)]
    fn find(&self, key: K::Raw) -> Option<(*mut u8, usize)> {
        debug_assert!(key != <K::Raw as Lane>::EMPTY && key != <K::Raw as Lane>::DELETED);
        let pattern = key.splat();
        let empty = Self::splat_empty();
        let mut b = self.home(key.hash());
        let mut step = 0;
        loop {
            let blk = self.block(b);
            let g = Self::load(blk);
            let hit = <K::Raw as Lane>::eq(g, pattern);
            if hit != 0 {
                return Some((blk, hit.trailing_zeros() as usize));
            }
            if <K::Raw as Lane>::eq(g, empty) != 0 {
                return None;
            }
            step += 1;
            b = (b + step) & self.mask;
        }
    }

    /// The slot of `key` as `Ok`, or on a miss the slot a new `key` goes to (the first free slot of its probe
    /// sequence) as `Err`.
    #[inline(always)]
    fn find_or_slot(&self, key: K::Raw) -> Result<(*mut u8, usize), (*mut u8, usize)> {
        debug_assert!(key != <K::Raw as Lane>::EMPTY && key != <K::Raw as Lane>::DELETED);
        let pattern = key.splat();
        let empty = Self::splat_empty();
        let deleted = Self::splat_deleted();
        let mut b = self.home(key.hash());
        let mut step = 0;
        let mut slot: Option<(*mut u8, usize)> = None;
        loop {
            let blk = self.block(b);
            let g = Self::load(blk);
            let hit = <K::Raw as Lane>::eq(g, pattern);
            if hit != 0 {
                return Ok((blk, hit.trailing_zeros() as usize));
            }
            let e = <K::Raw as Lane>::eq(g, empty);
            if slot.is_none() {
                let free = e | <K::Raw as Lane>::eq(g, deleted);
                if free != 0 {
                    slot = Some((blk, free.trailing_zeros() as usize));
                }
            }
            if e != 0 {
                // SAFETY: the probe found a free slot at the latest in this block.
                return Err(unsafe { slot.unwrap_unchecked() });
            }
            step += 1;
            b = (b + step) & self.mask;
        }
    }

    /// The first free slot of `key`'s probe sequence. The table must have one.
    fn find_free(&self, key: K::Raw) -> (*mut u8, usize) {
        let empty = Self::splat_empty();
        let deleted = Self::splat_deleted();
        let mut b = self.home(key.hash());
        let mut step = 0;
        loop {
            let blk = self.block(b);
            let g = Self::load(blk);
            let free = <K::Raw as Lane>::eq(g, empty) | <K::Raw as Lane>::eq(g, deleted);
            if free != 0 {
                return (blk, free.trailing_zeros() as usize);
            }
            step += 1;
            b = (b + step) & self.mask;
        }
    }

    #[inline(always)]
    unsafe fn key_ptr(blk: *mut u8, lane: usize) -> *mut K::Raw {
        // SAFETY: `lane` is a slot of the block.
        unsafe { blk.add(lane * Self::KEY).cast() }
    }

    #[inline(always)]
    unsafe fn val_ptr(blk: *mut u8, lane: usize) -> *mut V {
        // SAFETY: the values follow the 32 key bytes.
        unsafe { blk.add(32).cast::<V>().add(lane) }
    }

    #[inline(always)]
    pub fn get(&self, key: &K) -> Option<&V> {
        // SAFETY: `find` returns a full slot.
        self.find(enc(*key))
            .map(|(blk, lane)| unsafe { &*Self::val_ptr(blk, lane) })
    }

    #[inline(always)]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        // SAFETY: `find` returns a full slot.
        self.find(enc(*key))
            .map(|(blk, lane)| unsafe { &mut *Self::val_ptr(blk, lane) })
    }

    #[inline(always)]
    pub fn contains_key(&self, key: &K) -> bool {
        self.find(enc(*key)).is_some()
    }

    /// Stores `value` under `key`; returns the previous value.
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let key = enc(key);
        match self.find_or_slot(key) {
            // SAFETY: `find_or_slot` returns a full slot.
            Ok((blk, lane)) => Some(core::mem::replace(
                unsafe { &mut *Self::val_ptr(blk, lane) },
                value,
            )),
            Err((blk, lane)) => {
                self.insert_at(key, blk, lane, value);
                None
            }
        }
    }

    /// Stores `value` under `key` in the free slot `lane` of `blk`, as returned by [`Self::find_or_slot`] on this
    /// unchanged table; returns the value's final address.
    #[inline(always)]
    fn insert_at(&mut self, key: K::Raw, mut blk: *mut u8, mut lane: usize, value: V) -> *mut V {
        // SAFETY: `lane` is a slot of `blk`.
        if unsafe { Self::key_ptr(blk, lane).read() } == <K::Raw as Lane>::EMPTY {
            if self.growth_left == 0 {
                self.reserve_rehash(1);
                // The rebuilt table has no tombstones: this slot is `EMPTY` too.
                (blk, lane) = self.find_free(key);
            }
            self.growth_left -= 1;
        }
        self.items += 1;
        // SAFETY: the slot is free.
        unsafe {
            Self::key_ptr(blk, lane).write(key);
            let v = Self::val_ptr(blk, lane);
            v.write(value);
            v
        }
    }

    /// Removes `key`; returns its value.
    #[inline]
    pub fn remove(&mut self, key: &K) -> Option<V> {
        self.remove_entry(key).map(|(_, v)| v)
    }

    #[inline]
    pub fn remove_entry(&mut self, key: &K) -> Option<(K, V)> {
        // SAFETY: `find` returns a full slot.
        self.find(enc(*key))
            .map(|(blk, lane)| unsafe { self.take(blk, lane) })
    }

    /// Moves the item out of the full slot and frees it.
    #[inline(always)]
    unsafe fn take(&mut self, blk: *mut u8, lane: usize) -> (K, V) {
        // SAFETY: the slot is full.
        unsafe {
            let k = dec::<K>(Self::key_ptr(blk, lane).read());
            let v = Self::val_ptr(blk, lane).read();
            self.erase(blk, lane);
            (k, v)
        }
    }

    /// Marks the slot free after its item was moved out or dropped.
    #[inline(always)]
    unsafe fn erase(&mut self, blk: *mut u8, lane: usize) {
        // A probe passing a block with no `EMPTY` goes on to the next: keep a tombstone there. A block that has an
        // `EMPTY` already ends every probe reaching it, so no item behind it can depend on this slot.
        let has_empty = <K::Raw as Lane>::eq(Self::load(blk), Self::splat_empty()) != 0;
        self.items -= 1;
        // SAFETY: `lane` is a slot of `blk`.
        unsafe {
            if has_empty {
                self.growth_left += 1;
                Self::key_ptr(blk, lane).write(<K::Raw as Lane>::EMPTY);
            } else {
                Self::key_ptr(blk, lane).write(<K::Raw as Lane>::DELETED);
            }
        }
    }

    /// Room for `additional` more items without growing.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        if additional > self.growth_left {
            self.reserve_rehash(additional);
        }
    }

    #[cold]
    #[inline(never)]
    fn reserve_rehash(&mut self, additional: usize) {
        let need = self
            .items
            .checked_add(additional)
            .unwrap_or_else(|| capacity_overflow());
        let full = if self.alloc.is_null() {
            0
        } else {
            slots_to_capacity((self.mask + 1) * Self::W)
        };
        let blocks = if need <= full / 2 && !self.alloc.is_null() {
            self.mask + 1
        } else {
            Self::capacity_to_blocks(need.max(full + 1))
        };
        let mut new = Self::with_blocks(blocks);
        // Without erasures a block fills from its first slot, so its fill count is its next free slot; counting
        // keeps the new key blocks write-only here.
        let mut small = [0u8; 256];
        let mut large = crate::vec::Vec::new();
        let fill: &mut [u8] = if blocks <= small.len() {
            &mut small[..blocks]
        } else {
            large.resize(blocks, 0u8);
            &mut large
        };
        for (blk, lane) in self.slots() {
            // SAFETY: `slots` yields full slots; `new` has room (it holds at least `need` items), so some block of
            // the probe is not full.
            unsafe {
                let key = Self::key_ptr(blk, lane).read();
                let mut b = new.home(key.hash());
                let mut step = 0;
                let to = loop {
                    let count = fill.get_unchecked_mut(b);
                    if (*count as usize) < Self::W {
                        let to = *count as usize;
                        *count += 1;
                        break (new.block(b), to);
                    }
                    step += 1;
                    b = (b + step) & new.mask;
                };
                Self::key_ptr(to.0, to.1).write(key);
                Self::val_ptr(to.0, to.1).write(Self::val_ptr(blk, lane).read());
            }
        }
        new.items = self.items;
        new.growth_left -= self.items;
        core::mem::swap(self, &mut new);
        // `new` is the old allocation: free it without dropping the moved items.
        new.items = 0;
    }

    /// Keeps the pairs for which `f` holds.
    pub fn retain(&mut self, mut f: impl FnMut(K, &mut V) -> bool) {
        for (blk, lane) in self.slots() {
            // SAFETY: `slots` yields full slots; erasing one only writes its own key, and the iterator has loaded
            // this block already.
            unsafe {
                let k = dec::<K>(Self::key_ptr(blk, lane).read());
                if !f(k, &mut *Self::val_ptr(blk, lane)) {
                    ptr::drop_in_place(Self::val_ptr(blk, lane));
                    self.erase(blk, lane);
                }
            }
        }
    }

    /// Removes every item and keeps the allocation.
    pub fn clear(&mut self) {
        if needs_drop::<V>() {
            for (blk, lane) in self.slots() {
                // SAFETY: full slot.
                unsafe { ptr::drop_in_place(Self::val_ptr(blk, lane)) };
            }
        }
        self.clear_no_drop();
    }

    /// Frees every slot; the values were moved out or dropped.
    fn clear_no_drop(&mut self) {
        if !self.alloc.is_null()
            && (self.items != 0 || self.growth_left != slots_to_capacity((self.mask + 1) * Self::W))
        {
            self.clear_keys();
        }
        self.items = 0;
        self.growth_left = if self.alloc.is_null() {
            0
        } else {
            slots_to_capacity((self.mask + 1) * Self::W)
        };
    }

    /// The full slots in slot order.
    #[inline]
    fn slots(&self) -> Slots<K, V> {
        let blocks = self.mask + 1;
        let bits = Self::full_chunk(self.base.as_ptr(), blocks.min(Self::CHUNK));
        Slots {
            chunk: self.base.as_ptr(),
            bits,
            blocks_left: blocks,
            left: self.items - bits.count_ones() as usize,
            marker: PhantomData,
        }
    }

    /// Blocks per iteration chunk: their full-slot bits fill one `u64`.
    const CHUNK: usize = 64 / Self::W;

    /// Bit `block * W + lane` set when the slot is full, for `n` blocks from `blk`: with no data-dependent branch,
    /// however sparse the blocks, so iteration pays one branch per 64 slots instead of one per block.
    #[inline(always)]
    fn full_chunk(blk: *const u8, n: usize) -> u64 {
        let mut bits = 0u64;
        for i in 0..n {
            // SAFETY: the caller keeps `n` inside the table.
            bits |= (Self::full_bits(unsafe { blk.add(i * Self::STRIDE) }) as u64) << (i * Self::W);
        }
        bits
    }

    /// Bit `i` set when slot `i` of the block is full.
    #[inline(always)]
    fn full_bits(blk: *const u8) -> u32 {
        <K::Raw as Lane>::full(Self::load(blk))
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            inner: self.slots(),
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        IterMut {
            inner: self.slots(),
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn keys(&self) -> Keys<'_, K, V> {
        Keys { inner: self.iter() }
    }

    #[inline]
    pub fn values(&self) -> Values<'_, K, V> {
        Values { inner: self.iter() }
    }

    #[inline]
    pub fn values_mut(&mut self) -> ValuesMut<'_, K, V> {
        ValuesMut {
            inner: self.iter_mut(),
        }
    }

    #[inline]
    pub fn into_keys(self) -> IntoKeys<K, V> {
        IntoKeys {
            inner: self.into_iter_inner(),
        }
    }

    #[inline]
    pub fn into_values(self) -> IntoValues<K, V> {
        IntoValues {
            inner: self.into_iter_inner(),
        }
    }

    /// Removes and yields every pair; the allocation stays.
    #[inline]
    pub fn drain(&mut self) -> Drain<'_, K, V> {
        Drain {
            iter: self.slots(),
            map: self,
        }
    }

    #[inline]
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        match self.find_or_slot(enc(key)) {
            Ok((blk, lane)) => Entry::Occupied(OccupiedEntry {
                map: self,
                blk,
                lane,
            }),
            Err((blk, lane)) => Entry::Vacant(VacantEntry {
                map: self,
                blk,
                lane,
                key,
            }),
        }
    }
}

impl<K: IdKey, V> Default for IdMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: IdKey, V> Drop for IdMap<K, V> {
    fn drop(&mut self) {
        if self.alloc.is_null() {
            return;
        }
        // `items == 0` also covers a table whose items were moved out (the keys still say full).
        if needs_drop::<V>() && self.items != 0 {
            for (blk, lane) in self.slots() {
                // SAFETY: full slot.
                unsafe { ptr::drop_in_place(Self::val_ptr(blk, lane)) };
            }
        }
        // SAFETY: allocated by `with_blocks` with this layout.
        unsafe { dealloc(self.alloc, Self::layout(self.mask + 1)) };
    }
}

impl<K: IdKey, V: Clone> Clone for IdMap<K, V> {
    #[inline]
    fn clone(&self) -> Self {
        self.clone_map()
    }
}

/// How a map clones: slot by slot, or for `Copy` values as one copy of the blocks.
trait CloneMap {
    fn clone_map(&self) -> Self;
}

impl<K: IdKey, V: TrivialClone> CloneMap for IdMap<K, V> {
    fn clone_map(&self) -> Self {
        if self.alloc.is_null() {
            return Self::new();
        }
        let mut new = Self::with_blocks(self.mask + 1);
        // SAFETY: the same geometry; keys, tombstones and values are plain bytes.
        unsafe {
            ptr::copy_nonoverlapping(
                self.base.as_ptr(),
                new.base.as_ptr(),
                (self.mask + 1) * Self::STRIDE,
            );
        }
        new.items = self.items;
        new.growth_left = self.growth_left;
        new
    }
}

impl<K: IdKey, V: Clone> CloneMap for IdMap<K, V> {
    default fn clone_map(&self) -> Self {
        if self.alloc.is_null() {
            return Self::new();
        }
        let mut new = Self::with_blocks(self.mask + 1);
        for b in 0..=self.mask {
            // SAFETY: the same geometry; the key vector carries tombstones over, and the values are cloned one by
            // one before the count is published, so a panicking clone drops exactly the copies made so far.
            unsafe { _mm256_store_si256(new.block(b).cast(), Self::load(self.block(b))) };
        }
        for (blk, lane) in self.slots() {
            // SAFETY: full slots; `new` has the same geometry (block offsets are equal).
            unsafe {
                let off = blk.offset_from(self.base.as_ptr());
                let to = new.base.as_ptr().offset(off);
                Self::val_ptr(to, lane).write((*Self::val_ptr(blk, lane)).clone());
                new.items += 1;
            }
        }
        new.growth_left = self.growth_left;
        new
    }
}

impl<K: IdKey, V: PartialEq> PartialEq for IdMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self
                .iter()
                .all(|(k, v)| other.get(&k).is_some_and(|w| *v == *w))
    }
}

impl<K: IdKey, V: Eq> Eq for IdMap<K, V> {}

impl<K: IdKey, V> Index<&K> for IdMap<K, V> {
    type Output = V;

    #[inline]
    fn index(&self, key: &K) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

impl<K: IdKey, V> FromIterator<(K, V)> for IdMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut map = Self::new();
        map.extend(iter);
        map
    }
}

impl<K: IdKey, V, const N: usize> From<[(K, V); N]> for IdMap<K, V> {
    fn from(items: [(K, V); N]) -> Self {
        items.into_iter().collect()
    }
}

impl<K: IdKey, V> Extend<(K, V)> for IdMap<K, V> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        let hint = iter.size_hint().0;
        self.reserve(if self.is_empty() {
            hint
        } else {
            hint.div_ceil(2)
        });
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

impl<'a, K: IdKey + 'a, V: Copy + 'a> Extend<(&'a K, &'a V)> for IdMap<K, V> {
    fn extend<I: IntoIterator<Item = (&'a K, &'a V)>>(&mut self, iter: I) {
        self.extend(iter.into_iter().map(|(k, v)| (*k, *v)));
    }
}

// ---- entries ----

/// A view of one key: present or not.
pub enum Entry<'a, K: IdKey, V> {
    Occupied(OccupiedEntry<'a, K, V>),
    Vacant(VacantEntry<'a, K, V>),
}

pub struct OccupiedEntry<'a, K: IdKey, V> {
    map: &'a mut IdMap<K, V>,
    blk: *mut u8,
    lane: usize,
}

pub struct VacantEntry<'a, K: IdKey, V> {
    map: &'a mut IdMap<K, V>,
    blk: *mut u8,
    lane: usize,
    key: K,
}

impl<'a, K: IdKey, V> Entry<'a, K, V> {
    #[inline]
    pub fn or_insert(self, default: V) -> &'a mut V {
        match self {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(default),
        }
    }

    #[inline]
    pub fn or_insert_with(self, default: impl FnOnce() -> V) -> &'a mut V {
        match self {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(default()),
        }
    }

    #[inline]
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        self.or_insert_with(V::default)
    }

    #[inline]
    pub fn and_modify(mut self, f: impl FnOnce(&mut V)) -> Self {
        if let Entry::Occupied(e) = &mut self {
            f(e.get_mut());
        }
        self
    }

    #[inline]
    pub fn key(&self) -> K {
        match self {
            Entry::Occupied(e) => e.key(),
            Entry::Vacant(e) => e.key(),
        }
    }
}

impl<'a, K: IdKey, V> OccupiedEntry<'a, K, V> {
    #[inline]
    pub fn key(&self) -> K {
        // SAFETY: the slot is full while the entry lives.
        dec(unsafe { IdMap::<K, V>::key_ptr(self.blk, self.lane).read() })
    }

    #[inline]
    pub fn get(&self) -> &V {
        // SAFETY: as in `key`.
        unsafe { &*IdMap::<K, V>::val_ptr(self.blk, self.lane) }
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut V {
        // SAFETY: as in `key`.
        unsafe { &mut *IdMap::<K, V>::val_ptr(self.blk, self.lane) }
    }

    #[inline]
    pub fn into_mut(self) -> &'a mut V {
        // SAFETY: as in `key`; the borrow of the map is `'a`.
        unsafe { &mut *IdMap::<K, V>::val_ptr(self.blk, self.lane) }
    }

    /// Replaces the value, returning the old one.
    #[inline]
    pub fn insert(&mut self, value: V) -> V {
        core::mem::replace(self.get_mut(), value)
    }

    #[inline]
    pub fn remove(self) -> V {
        self.remove_entry().1
    }

    #[inline]
    pub fn remove_entry(self) -> (K, V) {
        // SAFETY: as in `key`.
        unsafe { self.map.take(self.blk, self.lane) }
    }
}

impl<'a, K: IdKey, V> VacantEntry<'a, K, V> {
    #[inline]
    pub fn key(&self) -> K {
        self.key
    }

    #[inline]
    pub fn insert(self, value: V) -> &'a mut V {
        let v = self
            .map
            .insert_at(enc(self.key), self.blk, self.lane, value);
        // SAFETY: `insert_at` returns the new full slot; the borrow of the map is `'a`.
        unsafe { &mut *v }
    }
}

// ---- iterators ----

/// Walks the full slots in slot order. Valid while the keys of blocks not yet loaded are not changed except by
/// erasing the slot just yielded.
struct Slots<K: IdKey, V> {
    /// First block of the chunk `bits` describes.
    chunk: *mut u8,
    /// Full slots of the chunk not yet yielded, bit `block * W + lane`.
    bits: u64,
    /// Blocks from `chunk` on.
    blocks_left: usize,
    /// Full slots in the chunks not loaded yet.
    left: usize,
    marker: PhantomData<(K, V)>,
}

impl<K: IdKey, V> Clone for Slots<K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self { ..*self }
    }
}

impl<K: IdKey, V> Iterator for Slots<K, V> {
    /// (block, lane).
    type Item = (*mut u8, usize);

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        while self.bits == 0 {
            if self.left == 0 {
                return None;
            }
            // SAFETY: full slots are left in the chunks ahead, so the next chunk is inside the table.
            unsafe {
                self.chunk = self.chunk.add(IdMap::<K, V>::CHUNK * IdMap::<K, V>::STRIDE);
                self.blocks_left -= IdMap::<K, V>::CHUNK;
                self.bits = IdMap::<K, V>::full_chunk(
                    self.chunk,
                    self.blocks_left.min(IdMap::<K, V>::CHUNK),
                );
            }
            self.left -= self.bits.count_ones() as usize;
        }
        let bit = self.bits.trailing_zeros() as usize;
        self.bits &= self.bits - 1;
        // SAFETY: `bit` is a full slot of the chunk.
        let blk = unsafe {
            self.chunk
                .add(bit / IdMap::<K, V>::W * IdMap::<K, V>::STRIDE)
        };
        Some((blk, bit % IdMap::<K, V>::W))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.left + self.bits.count_ones() as usize;
        (n, Some(n))
    }
}

pub struct Iter<'a, K: IdKey, V> {
    inner: Slots<K, V>,
    marker: PhantomData<&'a V>,
}

// SAFETY: yields shared references only.
unsafe impl<K: IdKey + Sync, V: Sync> Send for Iter<'_, K, V> {}
// SAFETY: as above.
unsafe impl<K: IdKey + Sync, V: Sync> Sync for Iter<'_, K, V> {}

impl<K: IdKey, V> Clone for Iter<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            marker: PhantomData,
        }
    }
}

impl<'a, K: IdKey, V> Iterator for Iter<'a, K, V> {
    type Item = (K, &'a V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        // SAFETY: yielded slots are full and live for `'a`.
        self.inner.next().map(|(blk, lane)| unsafe {
            (
                dec(IdMap::<K, V>::key_ptr(blk, lane).read()),
                &*IdMap::<K, V>::val_ptr(blk, lane),
            )
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K: IdKey, V> ExactSizeIterator for Iter<'_, K, V> {}
impl<K: IdKey, V> FusedIterator for Iter<'_, K, V> {}

pub struct IterMut<'a, K: IdKey, V> {
    inner: Slots<K, V>,
    marker: PhantomData<&'a mut V>,
}

// SAFETY: yields keys by value and `&mut V`.
unsafe impl<K: IdKey + Send, V: Send> Send for IterMut<'_, K, V> {}
// SAFETY: nothing is reachable through `&IterMut`.
unsafe impl<K: IdKey + Sync, V: Sync> Sync for IterMut<'_, K, V> {}

impl<'a, K: IdKey, V> Iterator for IterMut<'a, K, V> {
    type Item = (K, &'a mut V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        // SAFETY: yielded slots are full, distinct and live for `'a`.
        self.inner.next().map(|(blk, lane)| unsafe {
            (
                dec(IdMap::<K, V>::key_ptr(blk, lane).read()),
                &mut *IdMap::<K, V>::val_ptr(blk, lane),
            )
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K: IdKey, V> ExactSizeIterator for IterMut<'_, K, V> {}
impl<K: IdKey, V> FusedIterator for IterMut<'_, K, V> {}

pub struct Keys<'a, K: IdKey, V> {
    inner: Iter<'a, K, V>,
}

impl<K: IdKey, V> Clone for Keys<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<'a, K: IdKey, V> Iterator for Keys<'a, K, V> {
    type Item = K;

    #[inline]
    fn next(&mut self) -> Option<K> {
        self.inner.next().map(|(k, _)| k)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K: IdKey, V> ExactSizeIterator for Keys<'_, K, V> {}
impl<K: IdKey, V> FusedIterator for Keys<'_, K, V> {}

pub struct Values<'a, K: IdKey, V> {
    inner: Iter<'a, K, V>,
}

impl<K: IdKey, V> Clone for Values<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<'a, K: IdKey, V> Iterator for Values<'a, K, V> {
    type Item = &'a V;

    #[inline]
    fn next(&mut self) -> Option<&'a V> {
        self.inner.next().map(|(_, v)| v)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K: IdKey, V> ExactSizeIterator for Values<'_, K, V> {}
impl<K: IdKey, V> FusedIterator for Values<'_, K, V> {}

pub struct ValuesMut<'a, K: IdKey, V> {
    inner: IterMut<'a, K, V>,
}

impl<'a, K: IdKey, V> Iterator for ValuesMut<'a, K, V> {
    type Item = &'a mut V;

    #[inline]
    fn next(&mut self) -> Option<&'a mut V> {
        self.inner.next().map(|(_, v)| v)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K: IdKey, V> ExactSizeIterator for ValuesMut<'_, K, V> {}
impl<K: IdKey, V> FusedIterator for ValuesMut<'_, K, V> {}

/// The consumed map: the remaining items, then the allocation is freed.
pub struct IntoIter<K: IdKey, V> {
    iter: Slots<K, V>,
    alloc: Option<(*mut u8, Layout)>,
}

// SAFETY: owns its items.
unsafe impl<K: IdKey + Send, V: Send> Send for IntoIter<K, V> {}
// SAFETY: shared access exposes nothing.
unsafe impl<K: IdKey + Sync, V: Sync> Sync for IntoIter<K, V> {}

impl<K: IdKey, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        // SAFETY: yielded slots are full and read once.
        self.iter.next().map(|(blk, lane)| unsafe {
            (
                dec(IdMap::<K, V>::key_ptr(blk, lane).read()),
                IdMap::<K, V>::val_ptr(blk, lane).read(),
            )
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<K: IdKey, V> ExactSizeIterator for IntoIter<K, V> {}
impl<K: IdKey, V> FusedIterator for IntoIter<K, V> {}

impl<K: IdKey, V> Drop for IntoIter<K, V> {
    fn drop(&mut self) {
        if needs_drop::<V>() {
            for (blk, lane) in &mut self.iter {
                // SAFETY: not yet yielded.
                unsafe { ptr::drop_in_place(IdMap::<K, V>::val_ptr(blk, lane)) };
            }
        }
        if let Some((alloc, layout)) = self.alloc {
            // SAFETY: allocated by `with_blocks` with this layout.
            unsafe { dealloc(alloc, layout) };
        }
    }
}

pub struct IntoKeys<K: IdKey, V> {
    inner: IntoIter<K, V>,
}

impl<K: IdKey, V> Iterator for IntoKeys<K, V> {
    type Item = K;

    #[inline]
    fn next(&mut self) -> Option<K> {
        self.inner.next().map(|(k, _)| k)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K: IdKey, V> ExactSizeIterator for IntoKeys<K, V> {}
impl<K: IdKey, V> FusedIterator for IntoKeys<K, V> {}

pub struct IntoValues<K: IdKey, V> {
    inner: IntoIter<K, V>,
}

impl<K: IdKey, V> Iterator for IntoValues<K, V> {
    type Item = V;

    #[inline]
    fn next(&mut self) -> Option<V> {
        self.inner.next().map(|(_, v)| v)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K: IdKey, V> ExactSizeIterator for IntoValues<K, V> {}
impl<K: IdKey, V> FusedIterator for IntoValues<K, V> {}

/// Yields and removes every pair; dropping it removes the rest.
pub struct Drain<'a, K: IdKey, V> {
    iter: Slots<K, V>,
    map: &'a mut IdMap<K, V>,
}

impl<K: IdKey, V> Iterator for Drain<'_, K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        // SAFETY: yielded slots are full and read once; `drop` resets the keys.
        self.iter.next().map(|(blk, lane)| unsafe {
            (
                dec(IdMap::<K, V>::key_ptr(blk, lane).read()),
                IdMap::<K, V>::val_ptr(blk, lane).read(),
            )
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<K: IdKey, V> ExactSizeIterator for Drain<'_, K, V> {}
impl<K: IdKey, V> FusedIterator for Drain<'_, K, V> {}

impl<K: IdKey, V> Drop for Drain<'_, K, V> {
    fn drop(&mut self) {
        if needs_drop::<V>() {
            for (blk, lane) in &mut self.iter {
                // SAFETY: not yet yielded.
                unsafe { ptr::drop_in_place(IdMap::<K, V>::val_ptr(blk, lane)) };
            }
        }
        self.map.clear_no_drop();
    }
}

impl<K: IdKey, V> IntoIterator for IdMap<K, V> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;

    #[inline]
    fn into_iter(self) -> IntoIter<K, V> {
        self.into_iter_inner()
    }
}

impl<K: IdKey, V> IdMap<K, V> {
    fn into_iter_inner(self) -> IntoIter<K, V> {
        let me = core::mem::ManuallyDrop::new(self);
        let alloc = (!me.alloc.is_null()).then(|| (me.alloc, IdMap::<K, V>::layout(me.mask + 1)));
        IntoIter {
            iter: me.slots(),
            alloc,
        }
    }
}

impl<'a, K: IdKey, V> IntoIterator for &'a IdMap<K, V> {
    type Item = (K, &'a V);
    type IntoIter = Iter<'a, K, V>;

    #[inline]
    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}

impl<'a, K: IdKey, V> IntoIterator for &'a mut IdMap<K, V> {
    type Item = (K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;

    #[inline]
    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}
