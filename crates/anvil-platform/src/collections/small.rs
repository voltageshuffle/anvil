//! [`SmallMap`]: a map of a few entries as two parallel arrays, keys then values, searched linearly. No hashing, no
//! control bytes, no tombstones: a lookup compares the key with every stored key (eight 32-bit or four 64-bit
//! keys per AVX2 compare for [`small_key!`](crate::small_key) types, a plain loop for the rest), which beats
//! hashing while the arrays are a few cache lines. Meant for up to about 16 entries (32 for integer keys); the
//! cost grows with the entry count, so use [`HashMap`](super::HashMap) or [`IdMap`](super::IdMap) beyond that.
//!
//! - One allocation holds the keys (zeroed, 32 bytes of padding after them so a vector load at any stored index
//!   stays inside), then the values. It grows by doubling from 4 entries; a map with no entries owns nothing.
//! - Insertion appends; removal moves the last entry into the hole, so iteration is in insertion order until the
//!   first removal and arbitrary but deterministic afterwards. `retain` and `drain` yield in storage order.
//! - Keys must not be zero-sized and `V` must have alignment at most 32.
//!
//! API: the part of the usual map surface the engine uses (`get`, `insert`, `remove`, `entry`, `retain`, `iter`,
//! ...), built with `default()` / `with_capacity`; there is no hasher parameter.

use crate::heap::{alloc_zeroed, dealloc};
use core::alloc::Layout;
use core::arch::x86_64::{
    __m256i, _mm256_cmpeq_epi8, _mm256_cmpeq_epi32, _mm256_cmpeq_epi64, _mm256_loadu_si256,
    _mm256_movemask_epi8, _mm256_set1_epi8, _mm256_set1_epi32, _mm256_set1_epi64x,
};
use core::clone::TrivialClone;
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::mem::{align_of, needs_drop, size_of};
use core::ops::Index;
use core::ptr;

/// A key type a [`SmallMap`] searches for.
pub trait SmallKey: Copy + Eq {
    /// The index of the first of the `len` keys at `keys` equal to `key`.
    ///
    /// # Safety
    /// `keys` holds `len` keys, with 32 readable bytes after the last (a vector load at any index below `len` stays
    /// inside the allocation).
    #[inline(always)]
    unsafe fn position(keys: *const Self, len: usize, key: &Self) -> Option<usize> {
        if len > 32 {
            // SAFETY: `i < len`.
            return (0..len).find(|&i| unsafe { *keys.add(i) } == *key);
        }
        // Up to 32 keys: every compare lands in one mask (no early exit, so no branch per key, and small keys
        // vectorise), then one branch for found or not.
        let mut m = 0u32;
        for i in 0..len {
            // SAFETY: `i < len`.
            m |= u32::from(unsafe { *keys.add(i) } == *key) << i;
        }
        (m != 0).then(|| m.trailing_zeros() as usize)
    }
}

/// Bit `i` set when 32-bit lane `i` of `a` equals that of `b`.
#[inline(always)]
fn eq32(a: __m256i, b: __m256i) -> u32 {
    let m: u32;
    // SAFETY: register-only AVX2 (x86-64-v3 baseline); an asm block keeps LLVM from rewriting the mask test.
    unsafe {
        let c = _mm256_cmpeq_epi32(a, b);
        core::arch::asm!(
            "vmovmskps {m:e}, {c}",
            m = lateout(reg) m,
            c = in(ymm_reg) c,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    m
}

/// Bit `i` set when 64-bit lane `i` of `a` equals that of `b`.
#[inline(always)]
fn eq64(a: __m256i, b: __m256i) -> u32 {
    let m: u32;
    // SAFETY: as in `eq32`.
    unsafe {
        let c = _mm256_cmpeq_epi64(a, b);
        core::arch::asm!(
            "vmovmskpd {m:e}, {c}",
            m = lateout(reg) m,
            c = in(ymm_reg) c,
            options(pure, nomem, nostack, preserves_flags),
        );
    }
    m
}

/// [`SmallKey::position`] over 32-bit keys, eight per compare. Up to 32 keys the compares land in one mask (the
/// branches on `len` are as steady as the map's size), so the only data-dependent branch is found or not.
#[inline(always)]
fn position32(keys: *const u8, len: usize, key: u32) -> Option<usize> {
    if len == 0 {
        return None;
    }
    if len > 32 {
        return position_wide::<4, 8>(keys, len, u64::from(key));
    }
    // SAFETY: x86-64-v3 baseline (AVX2).
    let pattern = unsafe { _mm256_set1_epi32(key as i32) };
    let load = |c: usize| {
        // SAFETY: a load at an index below `len` stays inside the allocation (padding).
        eq32(
            unsafe { _mm256_loadu_si256(keys.cast::<u32>().add(c * 8).cast()) },
            pattern,
        )
    };
    let mut m = load(0);
    if len > 8 {
        m |= load(1) << 8;
        if len > 16 {
            m |= load(2) << 16;
            if len > 24 {
                m |= load(3) << 24;
            }
        }
    }
    m &= u32::MAX >> (32 - len);
    (m != 0).then(|| m.trailing_zeros() as usize)
}

/// [`SmallKey::position`] over 64-bit keys, four per compare; see [`position32`].
#[inline(always)]
fn position64(keys: *const u8, len: usize, key: u64) -> Option<usize> {
    if len == 0 {
        return None;
    }
    if len > 16 {
        return position_wide::<8, 4>(keys, len, key);
    }
    // SAFETY: x86-64-v3 baseline (AVX2).
    let pattern = unsafe { _mm256_set1_epi64x(key as i64) };
    let load = |c: usize| {
        // SAFETY: as in `position32`.
        eq64(
            unsafe { _mm256_loadu_si256(keys.cast::<u64>().add(c * 4).cast()) },
            pattern,
        )
    };
    let mut m = load(0);
    if len > 4 {
        m |= load(1) << 4;
        if len > 8 {
            m |= load(2) << 8;
            if len > 12 {
                m |= load(3) << 12;
            }
        }
    }
    m &= u32::MAX >> (32 - len);
    (m != 0).then(|| m.trailing_zeros() as usize)
}

/// More keys than the vector paths take at once: one compare per `LANES` keys of `BYTES` bytes, exit on a hit.
#[inline(never)]
fn position_wide<const BYTES: usize, const LANES: usize>(
    keys: *const u8,
    len: usize,
    key: u64,
) -> Option<usize> {
    let mut i = 0;
    while i < len {
        // SAFETY: a load at an index below `len` stays inside the allocation (padding).
        let g = unsafe { _mm256_loadu_si256(keys.add(i * BYTES).cast()) };
        let mut m = if BYTES == 4 {
            // SAFETY: x86-64-v3 baseline (AVX2).
            eq32(g, unsafe { _mm256_set1_epi32(key as i32) })
        } else {
            // SAFETY: as above.
            eq64(g, unsafe { _mm256_set1_epi64x(key as i64) })
        };
        if len - i < LANES {
            m &= (1 << (len - i)) - 1;
        }
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += LANES;
    }
    None
}

/// [`SmallKey::position`] over 8-bit keys, 32 per compare (the whole map in one: up to 32 keys, else a loop).
#[inline(always)]
fn position8(keys: *const u8, len: usize, key: u8) -> Option<usize> {
    if len == 0 {
        return None;
    }
    // SAFETY: x86-64-v3 baseline (AVX2); a load at an index below `len` stays inside the allocation (padding).
    let m = unsafe {
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_loadu_si256(keys.cast()),
            _mm256_set1_epi8(key as i8),
        )) as u32
    };
    if len > 32 {
        return position_wide8(keys, len, key);
    }
    let m = m & (u32::MAX >> (32 - len));
    (m != 0).then(|| m.trailing_zeros() as usize)
}

#[inline(never)]
fn position_wide8(keys: *const u8, len: usize, key: u8) -> Option<usize> {
    // SAFETY: `i < len`.
    (0..len).find(|&i| unsafe { *keys.add(i) } == key)
}

/// Implements [`SmallKey`] with vector compares for types that are 1 (`u8`), 4 (`u32`) or 8 (`u64`) bytes of plain
/// data (a fieldless `repr(u8)` enum qualifies):
/// the type must have no padding and equal values must have equal bytes (integers, newtypes of one, pairs of
/// 32-bit or 16-bit integers).
#[macro_export]
macro_rules! small_key {
    ($($t:ty => $lane:ty),* $(,)?) => {$(
        impl $crate::collections::small::SmallKey for $t {
            #[inline(always)]
            unsafe fn position(keys: *const Self, len: usize, key: &Self) -> Option<usize> {
                const { assert!(core::mem::size_of::<$t>() == core::mem::size_of::<$lane>()) };
                // SAFETY: the macro's contract: `$t` is plain data of the size of the lane type.
                let raw = unsafe { core::ptr::from_ref(key).cast::<$lane>().read_unaligned() };
                $crate::collections::small::SmallLane::position(keys.cast::<u8>(), len, raw)
            }
        }
    )*};
}

/// What [`small_key!`] dispatches on: the lane integer.
#[doc(hidden)]
pub trait SmallLane {
    fn position(keys: *const u8, len: usize, key: Self) -> Option<usize>;
}

impl SmallLane for u8 {
    #[inline(always)]
    fn position(keys: *const u8, len: usize, key: u8) -> Option<usize> {
        position8(keys, len, key)
    }
}

impl SmallLane for u32 {
    #[inline(always)]
    fn position(keys: *const u8, len: usize, key: u32) -> Option<usize> {
        position32(keys, len, key)
    }
}

impl SmallLane for u64 {
    #[inline(always)]
    fn position(keys: *const u8, len: usize, key: u64) -> Option<usize> {
        position64(keys, len, key)
    }
}

small_key!(
    u8 => u8, i8 => u8, u32 => u32, i32 => u32, u64 => u64, i64 => u64, usize => u64, isize => u64
);

// Smaller integers, bool, char, strings and compound keys compare in a plain loop.
impl SmallKey for u16 {}
impl SmallKey for i16 {}
impl SmallKey for bool {}
impl SmallKey for char {}
impl SmallKey for u128 {}
impl SmallKey for &'static str {}
impl<A: SmallKey, B: SmallKey> SmallKey for (A, B) where (A, B): Copy + Eq {}
impl<A: SmallKey, B: SmallKey, C: SmallKey> SmallKey for (A, B, C) where (A, B, C): Copy + Eq {}
impl<A: SmallKey, B: SmallKey, C: SmallKey, D: SmallKey> SmallKey for (A, B, C, D) where
    (A, B, C, D): Copy + Eq
{
}
impl<T: SmallKey, const N: usize> SmallKey for [T; N] where [T; N]: Copy + Eq {}

/// Entries a map holds before it grows the first time.
const MIN_CAP: usize = 4;
/// Bytes after the keys: one vector load past the last key stays inside the allocation.
const PAD: usize = 32;

/// A map searched linearly ([module](self)).
pub struct SmallMap<K: SmallKey, V> {
    /// Keys; null before the first insert.
    keys: *mut K,
    /// Values, after the keys in the same allocation.
    vals: *mut V,
    len: u32,
    cap: u32,
    marker: PhantomData<(K, V)>,
}

// SAFETY: the map owns its keys and values like a `Vec<(K, V)>`.
unsafe impl<K: SmallKey + Send, V: Send> Send for SmallMap<K, V> {}
// SAFETY: shared access only reads.
unsafe impl<K: SmallKey + Sync, V: Sync> Sync for SmallMap<K, V> {}

impl<K: SmallKey, V> SmallMap<K, V> {
    const ASSERT: () = {
        assert!(size_of::<K>() != 0);
        assert!(align_of::<V>() <= 32);
        assert!(align_of::<K>() <= 32);
    };

    #[inline]
    pub const fn new() -> Self {
        let () = Self::ASSERT;
        Self {
            keys: ptr::null_mut(),
            vals: ptr::null_mut(),
            len: 0,
            cap: 0,
            marker: PhantomData,
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        let mut m = Self::new();
        if cap != 0 {
            m.regrow(cap.max(MIN_CAP));
        }
        m
    }

    /// The layout of an allocation for `cap` entries and the byte offset of its values.
    fn layout(cap: usize) -> (Layout, usize) {
        let vals = (cap * size_of::<K>() + PAD).next_multiple_of(32);
        let size = vals + cap * size_of::<V>();
        // SAFETY: the alignment is 32 and the size does not overflow for a table that fits in memory.
        (unsafe { Layout::from_size_align_unchecked(size, 32) }, vals)
    }

    /// Moves to an allocation of `cap` entries.
    #[cold]
    #[inline(never)]
    fn regrow(&mut self, cap: usize) {
        let (layout, vals) = Self::layout(cap);
        // SAFETY: the layout has a non-zero size (the padding).
        let base = unsafe { alloc_zeroed(layout) };
        let len = self.len as usize;
        if !self.keys.is_null() {
            // SAFETY: both allocations hold `len` keys and values; the old one is freed without dropping them.
            unsafe {
                ptr::copy_nonoverlapping(self.keys, base.cast(), len);
                ptr::copy_nonoverlapping(self.vals, base.add(vals).cast(), len);
                dealloc(self.keys.cast(), Self::layout(self.cap as usize).0);
            }
        }
        self.keys = base.cast();
        // SAFETY: `vals` is inside the allocation.
        self.vals = unsafe { base.add(vals).cast() };
        self.cap = cap as u32;
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline(always)]
    pub fn capacity(&self) -> usize {
        self.cap as usize
    }

    #[inline(always)]
    fn position(&self, key: &K) -> Option<usize> {
        // SAFETY: the allocation holds `len` keys and the padding.
        unsafe { K::position(self.keys, self.len as usize, key) }
    }

    #[inline(always)]
    pub fn get(&self, key: &K) -> Option<&V> {
        // SAFETY: `position` returns a stored index.
        self.position(key).map(|i| unsafe { &*self.vals.add(i) })
    }

    #[inline(always)]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        // SAFETY: as in `get`.
        self.position(key)
            .map(|i| unsafe { &mut *self.vals.add(i) })
    }

    #[inline(always)]
    pub fn contains_key(&self, key: &K) -> bool {
        self.position(key).is_some()
    }

    /// Room for `additional` more entries without growing.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        let need = self.len as usize + additional;
        if need > self.cap as usize {
            self.regrow(need.next_power_of_two().max(MIN_CAP));
        }
    }

    /// Appends the pair; the key is not stored yet.
    #[inline(always)]
    fn push(&mut self, key: K, value: V) -> usize {
        if self.len == self.cap {
            self.regrow((self.cap as usize * 2).max(MIN_CAP));
        }
        let i = self.len as usize;
        // SAFETY: `i < cap`.
        unsafe {
            self.keys.add(i).write(key);
            self.vals.add(i).write(value);
        }
        self.len += 1;
        i
    }

    /// Stores `value` under `key`; returns the previous value (the stored key is kept).
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        match self.position(&key) {
            // SAFETY: `position` returns a stored index.
            Some(i) => Some(core::mem::replace(unsafe { &mut *self.vals.add(i) }, value)),
            None => {
                self.push(key, value);
                None
            }
        }
    }

    #[inline]
    pub fn remove(&mut self, key: &K) -> Option<V> {
        self.remove_entry(key).map(|(_, v)| v)
    }

    #[inline]
    pub fn remove_entry(&mut self, key: &K) -> Option<(K, V)> {
        // SAFETY: `position` returns a stored index.
        self.position(key).map(|i| unsafe { self.take(i) })
    }

    /// Moves the entry at `i` out; the last entry takes its place.
    #[inline(always)]
    unsafe fn take(&mut self, i: usize) -> (K, V) {
        let last = self.len as usize - 1;
        // SAFETY: `i <= last` are stored indices.
        unsafe {
            let k = self.keys.add(i).read();
            let v = self.vals.add(i).read();
            if i != last {
                self.keys.add(i).write(self.keys.add(last).read());
                self.vals.add(i).write(self.vals.add(last).read());
            }
            self.len -= 1;
            (k, v)
        }
    }

    /// Removes every entry and keeps the allocation.
    pub fn clear(&mut self) {
        let len = self.len as usize;
        self.len = 0;
        if needs_drop::<V>() {
            for i in 0..len {
                // SAFETY: stored value, dropped once.
                unsafe { ptr::drop_in_place(self.vals.add(i)) };
            }
        }
    }

    /// Keeps the pairs for which `f` holds.
    pub fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        let len = self.len as usize;
        let mut kept = 0;
        for i in 0..len {
            // SAFETY: `i < len`: stored entries; kept ones move down over the dropped.
            unsafe {
                if f(&*self.keys.add(i), &mut *self.vals.add(i)) {
                    if kept != i {
                        self.keys.add(kept).write(self.keys.add(i).read());
                        self.vals.add(kept).write(self.vals.add(i).read());
                    }
                    kept += 1;
                } else {
                    ptr::drop_in_place(self.vals.add(i));
                }
            }
        }
        self.len = kept as u32;
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            keys: self.keys,
            vals: self.vals,
            i: 0,
            len: self.len as usize,
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        IterMut {
            keys: self.keys,
            vals: self.vals,
            i: 0,
            len: self.len as usize,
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
            inner: self.into_iter(),
        }
    }

    #[inline]
    pub fn into_values(self) -> IntoValues<K, V> {
        IntoValues {
            inner: self.into_iter(),
        }
    }

    /// Removes and yields every pair; the allocation stays.
    #[inline]
    pub fn drain(&mut self) -> Drain<'_, K, V> {
        let len = self.len as usize;
        self.len = 0;
        Drain {
            iter: Iter {
                keys: self.keys,
                vals: self.vals,
                i: 0,
                len,
                marker: PhantomData,
            },
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        match self.position(&key) {
            Some(i) => Entry::Occupied(OccupiedEntry { map: self, i }),
            None => Entry::Vacant(VacantEntry { map: self, key }),
        }
    }
}

impl<K: SmallKey, V> Default for SmallMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: SmallKey, V> Drop for SmallMap<K, V> {
    fn drop(&mut self) {
        if self.keys.is_null() {
            return;
        }
        self.clear();
        // SAFETY: allocated by `regrow` with this layout.
        unsafe { dealloc(self.keys.cast(), Self::layout(self.cap as usize).0) };
    }
}

impl<K: SmallKey, V: Clone> Clone for SmallMap<K, V> {
    #[inline]
    fn clone(&self) -> Self {
        self.clone_map()
    }
}

/// How a map clones: entry by entry, or for `Copy` values as one copy of each array.
trait CloneMap {
    fn clone_map(&self) -> Self;
}

impl<K: SmallKey, V: TrivialClone> CloneMap for SmallMap<K, V> {
    fn clone_map(&self) -> Self {
        let mut new = Self::new();
        if self.len != 0 {
            new.regrow(self.cap as usize);
            // SAFETY: `new` has room for `cap >= len` entries; keys and values are plain data.
            unsafe {
                ptr::copy_nonoverlapping(self.keys, new.keys, self.len as usize);
                ptr::copy_nonoverlapping(self.vals, new.vals, self.len as usize);
            }
            new.len = self.len;
        }
        new
    }
}

impl<K: SmallKey, V: Clone> CloneMap for SmallMap<K, V> {
    default fn clone_map(&self) -> Self {
        let mut new = Self::new();
        if self.len != 0 {
            new.regrow(self.cap as usize);
            for (k, v) in self.iter() {
                // SAFETY: room for `cap` entries; counted one by one so a panicking clone drops what was copied.
                unsafe {
                    let i = new.len as usize;
                    new.keys.add(i).write(*k);
                    new.vals.add(i).write(v.clone());
                    new.len += 1;
                }
            }
        }
        new
    }
}

impl<K: SmallKey, V: PartialEq> PartialEq for SmallMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self
                .iter()
                .all(|(k, v)| other.get(k).is_some_and(|w| *v == *w))
    }
}

impl<K: SmallKey, V: Eq> Eq for SmallMap<K, V> {}

impl<K: SmallKey, V> Index<&K> for SmallMap<K, V> {
    type Output = V;

    #[inline]
    fn index(&self, key: &K) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

impl<K: SmallKey, V> FromIterator<(K, V)> for SmallMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut map = Self::new();
        map.extend(iter);
        map
    }
}

impl<K: SmallKey, V, const N: usize> From<[(K, V); N]> for SmallMap<K, V> {
    fn from(items: [(K, V); N]) -> Self {
        items.into_iter().collect()
    }
}

impl<K: SmallKey, V> Extend<(K, V)> for SmallMap<K, V> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        self.reserve(iter.size_hint().0);
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

impl<'a, K: SmallKey + 'a, V: Copy + 'a> Extend<(&'a K, &'a V)> for SmallMap<K, V> {
    fn extend<I: IntoIterator<Item = (&'a K, &'a V)>>(&mut self, iter: I) {
        self.extend(iter.into_iter().map(|(k, v)| (*k, *v)));
    }
}

// ---- entries ----

/// A view of one key: present or not.
pub enum Entry<'a, K: SmallKey, V> {
    Occupied(OccupiedEntry<'a, K, V>),
    Vacant(VacantEntry<'a, K, V>),
}

pub struct OccupiedEntry<'a, K: SmallKey, V> {
    map: &'a mut SmallMap<K, V>,
    i: usize,
}

pub struct VacantEntry<'a, K: SmallKey, V> {
    map: &'a mut SmallMap<K, V>,
    key: K,
}

impl<'a, K: SmallKey, V> Entry<'a, K, V> {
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
    pub fn key(&self) -> &K {
        match self {
            Entry::Occupied(e) => e.key(),
            Entry::Vacant(e) => e.key(),
        }
    }
}

impl<'a, K: SmallKey, V> OccupiedEntry<'a, K, V> {
    #[inline]
    pub fn key(&self) -> &K {
        // SAFETY: `i` is a stored index while the entry lives.
        unsafe { &*self.map.keys.add(self.i) }
    }

    #[inline]
    pub fn get(&self) -> &V {
        // SAFETY: as in `key`.
        unsafe { &*self.map.vals.add(self.i) }
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut V {
        // SAFETY: as in `key`.
        unsafe { &mut *self.map.vals.add(self.i) }
    }

    #[inline]
    pub fn into_mut(self) -> &'a mut V {
        // SAFETY: as in `key`; the borrow of the map is `'a`.
        unsafe { &mut *self.map.vals.add(self.i) }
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
        unsafe { self.map.take(self.i) }
    }
}

impl<'a, K: SmallKey, V> VacantEntry<'a, K, V> {
    #[inline]
    pub fn key(&self) -> &K {
        &self.key
    }

    #[inline]
    pub fn insert(self, value: V) -> &'a mut V {
        let i = self.map.push(self.key, value);
        // SAFETY: `push` returns the new stored index; the borrow of the map is `'a`.
        unsafe { &mut *self.map.vals.add(i) }
    }
}

// ---- iterators ----

pub struct Iter<'a, K, V> {
    keys: *const K,
    vals: *const V,
    i: usize,
    len: usize,
    marker: PhantomData<(&'a K, &'a V)>,
}

// SAFETY: yields shared references only.
unsafe impl<K: Sync, V: Sync> Send for Iter<'_, K, V> {}
// SAFETY: as above.
unsafe impl<K: Sync, V: Sync> Sync for Iter<'_, K, V> {}

impl<K, V> Clone for Iter<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self { ..*self }
    }
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.i == self.len {
            return None;
        }
        let i = self.i;
        self.i += 1;
        // SAFETY: `i < len`: a stored entry that lives for `'a`.
        Some(unsafe { (&*self.keys.add(i), &*self.vals.add(i)) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len - self.i;
        (n, Some(n))
    }
}

impl<K, V> ExactSizeIterator for Iter<'_, K, V> {}
impl<K, V> FusedIterator for Iter<'_, K, V> {}

pub struct IterMut<'a, K, V> {
    keys: *const K,
    vals: *mut V,
    i: usize,
    len: usize,
    marker: PhantomData<(&'a K, &'a mut V)>,
}

// SAFETY: yields `&K` and `&mut V`.
unsafe impl<K: Sync, V: Send> Send for IterMut<'_, K, V> {}
// SAFETY: nothing is reachable through `&IterMut`.
unsafe impl<K: Sync, V: Sync> Sync for IterMut<'_, K, V> {}

impl<'a, K, V> Iterator for IterMut<'a, K, V> {
    type Item = (&'a K, &'a mut V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.i == self.len {
            return None;
        }
        let i = self.i;
        self.i += 1;
        // SAFETY: `i < len`: a stored entry, distinct from every other yielded, borrowed for `'a`.
        Some(unsafe { (&*self.keys.add(i), &mut *self.vals.add(i)) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len - self.i;
        (n, Some(n))
    }
}

impl<K, V> ExactSizeIterator for IterMut<'_, K, V> {}
impl<K, V> FusedIterator for IterMut<'_, K, V> {}

pub struct Keys<'a, K, V> {
    inner: Iter<'a, K, V>,
}

impl<K, V> Clone for Keys<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<'a, K, V> Iterator for Keys<'a, K, V> {
    type Item = &'a K;

    #[inline]
    fn next(&mut self) -> Option<&'a K> {
        self.inner.next().map(|(k, _)| k)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> ExactSizeIterator for Keys<'_, K, V> {}
impl<K, V> FusedIterator for Keys<'_, K, V> {}

pub struct Values<'a, K, V> {
    inner: Iter<'a, K, V>,
}

impl<K, V> Clone for Values<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<'a, K, V> Iterator for Values<'a, K, V> {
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

impl<K, V> ExactSizeIterator for Values<'_, K, V> {}
impl<K, V> FusedIterator for Values<'_, K, V> {}

pub struct ValuesMut<'a, K, V> {
    inner: IterMut<'a, K, V>,
}

impl<'a, K, V> Iterator for ValuesMut<'a, K, V> {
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

impl<K, V> ExactSizeIterator for ValuesMut<'_, K, V> {}
impl<K, V> FusedIterator for ValuesMut<'_, K, V> {}

/// The consumed map: the remaining entries, then the allocation is freed.
pub struct IntoIter<K: SmallKey, V> {
    map: SmallMap<K, V>,
    i: usize,
}

impl<K: SmallKey, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        if self.i == self.map.len as usize {
            return None;
        }
        let i = self.i;
        self.i += 1;
        // SAFETY: `i < len`: read once; `drop` forgets the entries before `self.i`.
        Some(unsafe { (self.map.keys.add(i).read(), self.map.vals.add(i).read()) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.map.len as usize - self.i;
        (n, Some(n))
    }
}

impl<K: SmallKey, V> ExactSizeIterator for IntoIter<K, V> {}
impl<K: SmallKey, V> FusedIterator for IntoIter<K, V> {}

impl<K: SmallKey, V> Drop for IntoIter<K, V> {
    fn drop(&mut self) {
        let len = self.map.len as usize;
        // Entries before `i` were moved out: only the rest are dropped, by the map's own `drop`.
        if needs_drop::<V>() {
            for i in self.i..len {
                // SAFETY: not yet yielded.
                unsafe { ptr::drop_in_place(self.map.vals.add(i)) };
            }
        }
        self.map.len = 0;
    }
}

pub struct IntoKeys<K: SmallKey, V> {
    inner: IntoIter<K, V>,
}

impl<K: SmallKey, V> Iterator for IntoKeys<K, V> {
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

impl<K: SmallKey, V> ExactSizeIterator for IntoKeys<K, V> {}
impl<K: SmallKey, V> FusedIterator for IntoKeys<K, V> {}

pub struct IntoValues<K: SmallKey, V> {
    inner: IntoIter<K, V>,
}

impl<K: SmallKey, V> Iterator for IntoValues<K, V> {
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

impl<K: SmallKey, V> ExactSizeIterator for IntoValues<K, V> {}
impl<K: SmallKey, V> FusedIterator for IntoValues<K, V> {}

/// Yields and removes every pair; dropping it removes the rest.
pub struct Drain<'a, K, V> {
    iter: Iter<'a, K, V>,
    marker: PhantomData<&'a mut V>,
}

impl<K, V> Iterator for Drain<'_, K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        if self.iter.i == self.iter.len {
            return None;
        }
        let i = self.iter.i;
        self.iter.i += 1;
        // SAFETY: `i < len`: read once; the map's `len` is already zero.
        Some(unsafe { (self.iter.keys.add(i).read(), self.iter.vals.add(i).read()) })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<K, V> ExactSizeIterator for Drain<'_, K, V> {}
impl<K, V> FusedIterator for Drain<'_, K, V> {}

impl<K, V> Drop for Drain<'_, K, V> {
    fn drop(&mut self) {
        if needs_drop::<V>() {
            for i in self.iter.i..self.iter.len {
                // SAFETY: not yet yielded.
                unsafe { ptr::drop_in_place(self.iter.vals.add(i).cast_mut()) };
            }
        }
    }
}

impl<K: SmallKey, V> IntoIterator for SmallMap<K, V> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;

    #[inline]
    fn into_iter(self) -> IntoIter<K, V> {
        IntoIter { map: self, i: 0 }
    }
}

impl<'a, K: SmallKey, V> IntoIterator for &'a SmallMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;

    #[inline]
    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}

impl<'a, K: SmallKey, V> IntoIterator for &'a mut SmallMap<K, V> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;

    #[inline]
    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}
