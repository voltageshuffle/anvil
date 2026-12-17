//! [`HashMap`]: a [`RawTable`](super::raw) of `(K, V)` pairs plus a [`BuildHasher`]. Lookups hash the key once
//! (`hash_one`; string keys of the engine's hashers call the byte hash directly, see `KeyHash`) and compare
//! control-byte tags a group at a time; see `raw` for the table.
//!
//! API: `with_hasher`, `with_capacity_and_hasher`, `default()`; `get` / `get_mut` / `get_key_value` /
//! `contains_key` / `insert` / `remove` / `remove_entry` / `entry` (with `or_insert*`, `and_modify`, `or_default`)
//! / `retain` / `reserve` / `clear` / `drain` and the iterators. `new()` and `with_capacity()` do not exist.
//! `insert` of an existing key keeps the stored key and replaces the value.
//!
//! Iteration order is the slot order of the table, a pure function of the insert/remove sequence and the hasher
//! (stable with a fixed seed). `retain` and `drain` yield in that order.

use super::raw::{RawIntoIter, RawIter, RawTable, Slot};
use crate::hash::{FixedState, NameState, hash_bytes, hash_name};
use core::borrow::Borrow;
use core::hash::{BuildHasher, Hash};
use core::iter::FusedIterator;
use core::marker::PhantomData;
use core::ops::Index;
use core::ptr::NonNull;

/// How a map hashes a key: `hash_one`, except string keys under [`FixedState`] and [`NameState`] call
/// [`hash_bytes`] / [`hash_name`] (the same values) directly. Through `Hash`, LLVM leaves the string hash out of
/// line and passes the hasher state through memory.
trait KeyHash<Q: ?Sized> {
    fn key_hash(&self, key: &Q) -> u64;
}

impl<S: BuildHasher, Q: Hash + ?Sized> KeyHash<Q> for S {
    #[inline(always)]
    default fn key_hash(&self, key: &Q) -> u64 {
        self.hash_one(key)
    }
}

macro_rules! string_key_hash {
    ($state:ty, $f:ident) => {
        impl KeyHash<str> for $state {
            #[inline(always)]
            fn key_hash(&self, key: &str) -> u64 {
                $f(key.as_bytes())
            }
        }

        impl KeyHash<&str> for $state {
            #[inline(always)]
            fn key_hash(&self, key: &&str) -> u64 {
                $f(key.as_bytes())
            }
        }

        impl KeyHash<crate::string::String> for $state {
            #[inline(always)]
            fn key_hash(&self, key: &crate::string::String) -> u64 {
                $f(key.as_bytes())
            }
        }

        impl KeyHash<[u8]> for $state {
            #[inline(always)]
            fn key_hash(&self, key: &[u8]) -> u64 {
                $f(key)
            }
        }
    };
}

string_key_hash!(FixedState, hash_bytes);
string_key_hash!(NameState, hash_name);

/// The key comparison of lookups: `==`, except string keys compare inline ([`bytes_eq`]) instead of calling
/// `memcmp`, whose call and size dispatch dominate a hit on a name or resource path.
pub(super) trait KeyEq {
    fn key_eq(&self, other: &Self) -> bool;
}

impl<T: PartialEq + ?Sized> KeyEq for T {
    #[inline(always)]
    default fn key_eq(&self, other: &Self) -> bool {
        self == other
    }
}

impl KeyEq for str {
    #[inline(always)]
    fn key_eq(&self, other: &str) -> bool {
        bytes_eq(self.as_bytes(), other.as_bytes())
    }
}

impl KeyEq for &str {
    #[inline(always)]
    fn key_eq(&self, other: &Self) -> bool {
        bytes_eq(self.as_bytes(), other.as_bytes())
    }
}

impl KeyEq for crate::string::String {
    #[inline(always)]
    fn key_eq(&self, other: &Self) -> bool {
        bytes_eq(self.as_bytes(), other.as_bytes())
    }
}

impl KeyEq for [u8] {
    #[inline(always)]
    fn key_eq(&self, other: &Self) -> bool {
        bytes_eq(self, other)
    }
}

/// `a == b` with overlapping loads and no loop up to 96 bytes: 32 to 96 bytes are three 32-byte blocks at 0,
/// `(n - 32) / 2` and `n - 32` (no branch on where in that range the length falls), shorter ones two
/// overlapping words. Longer slices go to `memcmp`.
#[inline(always)]
fn bytes_eq(a: &[u8], b: &[u8]) -> bool {
    use core::arch::x86_64::{
        _mm256_loadu_si256, _mm256_or_si256, _mm256_testz_si256, _mm256_xor_si256,
    };
    let n = a.len();
    if n != b.len() {
        return false;
    }
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    // SAFETY: every load lies inside both slices (`n` bytes each); AVX2 is the baseline.
    unsafe {
        let w = |p: *const u8, at: usize| p.add(at).cast::<u64>().read_unaligned();
        if n >= 32 {
            if n > 96 {
                return a == b;
            }
            let (m, e) = ((n - 32) / 2, n - 32);
            let d = |at: usize| {
                _mm256_xor_si256(
                    _mm256_loadu_si256(pa.add(at).cast()),
                    _mm256_loadu_si256(pb.add(at).cast()),
                )
            };
            let x = _mm256_or_si256(_mm256_or_si256(d(0), d(m)), d(e));
            _mm256_testz_si256(x, x) != 0
        } else if n >= 16 {
            ((w(pa, 0) ^ w(pb, 0))
                | (w(pa, 8) ^ w(pb, 8))
                | (w(pa, n - 16) ^ w(pb, n - 16))
                | (w(pa, n - 8) ^ w(pb, n - 8)))
                == 0
        } else if n >= 8 {
            ((w(pa, 0) ^ w(pb, 0)) | (w(pa, n - 8) ^ w(pb, n - 8))) == 0
        } else {
            a == b
        }
    }
}

/// A hash map over [`BuildHasher`] `S`; `W` is the probe layout ([`raw`](super::raw)): 32 for aligned groups
/// ([`HashMap`](super::HashMap)), 16 for windows ([`InsertMap`](super::InsertMap)).
pub struct HashMap<K, V, S, const W: usize = 32> {
    table: RawTable<(K, V), W>,
    hasher: S,
}

impl<K, V, S, const W: usize> HashMap<K, V, S, W> {
    #[inline]
    pub const fn with_hasher(hasher: S) -> Self {
        Self {
            table: RawTable::new(),
            hasher,
        }
    }

    #[inline]
    pub fn with_capacity_and_hasher(capacity: usize, hasher: S) -> Self {
        Self {
            table: RawTable::with_capacity(capacity),
            hasher,
        }
    }

    #[inline]
    pub fn hasher(&self) -> &S {
        &self.hasher
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.table.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.table.len() == 0
    }

    /// Items the map holds before it next grows.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.table.capacity()
    }

    /// Removes every item and keeps the allocation.
    #[inline]
    pub fn clear(&mut self) {
        self.table.clear();
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            inner: self.table.iter(),
            marker: PhantomData,
        }
    }

    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        IterMut {
            inner: self.table.iter(),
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

    /// Removes and yields every item; the allocation stays.
    #[inline]
    pub fn drain(&mut self) -> Drain<'_, K, V, W> {
        Drain {
            iter: self.table.iter(),
            table: &mut self.table,
        }
    }

    /// Keeps the pairs for which `f` holds.
    #[inline]
    pub fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        self.table.retain(|(k, v)| f(k, v));
    }
}

impl<K: Eq + Hash, V, S: BuildHasher, const W: usize> HashMap<K, V, S, W> {
    /// Room for `additional` more items without growing.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        let hasher = &self.hasher;
        self.table.reserve(additional, |t| hasher.key_hash(&t.0));
    }

    #[inline]
    fn find<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> Option<NonNull<(K, V)>>
    where
        K: Borrow<Q>,
    {
        let hash = self.hasher.key_hash(key);
        self.table.find(hash, |t| key.key_eq(t.0.borrow()))
    }

    #[inline]
    pub fn get<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        // SAFETY: `find` returns a full slot.
        self.find(key).map(|p| unsafe { &(*p.as_ptr()).1 })
    }

    #[inline]
    pub fn get_key_value<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> Option<(&K, &V)>
    where
        K: Borrow<Q>,
    {
        // SAFETY: `find` returns a full slot.
        self.find(key).map(|p| unsafe {
            let t = &*p.as_ptr();
            (&t.0, &t.1)
        })
    }

    #[inline]
    pub fn get_mut<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        // SAFETY: `find` returns a full slot.
        self.find(key).map(|p| unsafe { &mut (*p.as_ptr()).1 })
    }

    #[inline]
    pub fn contains_key<Q: Hash + Eq + ?Sized>(&self, key: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.find(key).is_some()
    }

    /// Stores `value` under `key`; returns the previous value (the stored key is kept).
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let hash = self.hasher.key_hash(&key);
        match self.table.find_or_slot(hash, |t| key.key_eq(&t.0)) {
            // SAFETY: `find_or_slot` returns a full slot.
            Ok(p) => Some(core::mem::replace(unsafe { &mut (*p.as_ptr()).1 }, value)),
            Err(slot) => {
                let hasher = &self.hasher;
                self.table
                    .insert_at(slot, hash, (key, value), |t| hasher.key_hash(&t.0));
                None
            }
        }
    }

    #[inline]
    pub fn remove<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        self.remove_entry(key).map(|(_, v)| v)
    }

    #[inline]
    pub fn remove_entry<Q: Hash + Eq + ?Sized>(&mut self, key: &Q) -> Option<(K, V)>
    where
        K: Borrow<Q>,
    {
        // SAFETY: `find` returns a full slot.
        self.find(key).map(|p| unsafe { self.table.remove(p) })
    }

    #[inline]
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V, S, W> {
        let hash = self.hasher.key_hash(&key);
        match self.table.find_or_slot(hash, |t| key.key_eq(&t.0)) {
            Ok(bucket) => Entry::Occupied(OccupiedEntry { map: self, bucket }),
            Err(slot) => Entry::Vacant(VacantEntry {
                map: self,
                hash,
                slot,
                key,
            }),
        }
    }
}

impl<K, V, S: Default, const W: usize> Default for HashMap<K, V, S, W> {
    #[inline]
    fn default() -> Self {
        Self::with_hasher(S::default())
    }
}

impl<K: Clone, V: Clone, S: Clone, const W: usize> Clone for HashMap<K, V, S, W> {
    fn clone(&self) -> Self {
        Self {
            table: self.table.clone(),
            hasher: self.hasher.clone(),
        }
    }
}

impl<K: Eq + Hash, V: PartialEq, S: BuildHasher, const W: usize> PartialEq for HashMap<K, V, S, W> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self
                .iter()
                .all(|(k, v)| other.get(k).is_some_and(|w| *v == *w))
    }
}

impl<K: Eq + Hash, V: Eq, S: BuildHasher, const W: usize> Eq for HashMap<K, V, S, W> {}

impl<K, Q, V, S, const W: usize> Index<&Q> for HashMap<K, V, S, W>
where
    K: Eq + Hash + Borrow<Q>,
    Q: Eq + Hash + ?Sized,
    S: BuildHasher,
{
    type Output = V;

    #[inline]
    fn index(&self, key: &Q) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

impl<K: Eq + Hash, V, S: BuildHasher + Default, const W: usize> FromIterator<(K, V)>
    for HashMap<K, V, S, W>
{
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut map = Self::default();
        map.extend(iter);
        map
    }
}

impl<K: Eq + Hash, V, S: BuildHasher + Default, const N: usize, const W: usize> From<[(K, V); N]>
    for HashMap<K, V, S, W>
{
    fn from(items: [(K, V); N]) -> Self {
        items.into_iter().collect()
    }
}

impl<K: Eq + Hash, V, S: BuildHasher, const W: usize> Extend<(K, V)> for HashMap<K, V, S, W> {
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

impl<'a, K: Eq + Hash + Copy, V: Copy, S: BuildHasher, const W: usize> Extend<(&'a K, &'a V)>
    for HashMap<K, V, S, W>
{
    fn extend<I: IntoIterator<Item = (&'a K, &'a V)>>(&mut self, iter: I) {
        self.extend(iter.into_iter().map(|(k, v)| (*k, *v)));
    }
}

// ---- entries ----

/// A view of one key: present or not.
pub enum Entry<'a, K, V, S, const W: usize = 32> {
    Occupied(OccupiedEntry<'a, K, V, S, W>),
    Vacant(VacantEntry<'a, K, V, S, W>),
}

pub struct OccupiedEntry<'a, K, V, S, const W: usize = 32> {
    map: &'a mut HashMap<K, V, S, W>,
    bucket: NonNull<(K, V)>,
}

pub struct VacantEntry<'a, K, V, S, const W: usize = 32> {
    map: &'a mut HashMap<K, V, S, W>,
    hash: u64,
    slot: Slot,
    key: K,
}

impl<'a, K: Eq + Hash, V, S: BuildHasher, const W: usize> Entry<'a, K, V, S, W> {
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

impl<'a, K, V, S, const W: usize> OccupiedEntry<'a, K, V, S, W> {
    #[inline]
    pub fn key(&self) -> &K {
        // SAFETY: `bucket` is a full slot while the entry lives.
        unsafe { &(*self.bucket.as_ptr()).0 }
    }

    #[inline]
    pub fn get(&self) -> &V {
        // SAFETY: as in `key`.
        unsafe { &(*self.bucket.as_ptr()).1 }
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut V {
        // SAFETY: as in `key`.
        unsafe { &mut (*self.bucket.as_ptr()).1 }
    }

    #[inline]
    pub fn into_mut(self) -> &'a mut V {
        // SAFETY: as in `key`; the borrow of the map is `'a`.
        unsafe { &mut (*self.bucket.as_ptr()).1 }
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
        unsafe { self.map.table.remove(self.bucket) }
    }
}

impl<'a, K: Eq + Hash, V, S: BuildHasher, const W: usize> VacantEntry<'a, K, V, S, W> {
    #[inline]
    pub fn key(&self) -> &K {
        &self.key
    }

    #[inline]
    pub fn insert(self, value: V) -> &'a mut V {
        let map = self.map;
        let hasher = &map.hasher;
        let idx = map
            .table
            .insert_at(self.slot, self.hash, (self.key, value), |t| {
                hasher.key_hash(&t.0)
            });
        // SAFETY: `insert` returns the new full slot; the borrow of the map is `'a`.
        unsafe { &mut (*map.table.bucket(idx)).1 }
    }
}

// ---- iterators ----

pub struct Iter<'a, K, V> {
    inner: RawIter<(K, V)>,
    marker: PhantomData<(&'a K, &'a V)>,
}

// SAFETY: yields shared references only.
unsafe impl<K: Sync, V: Sync> Send for Iter<'_, K, V> {}
// SAFETY: as above.
unsafe impl<K: Sync, V: Sync> Sync for Iter<'_, K, V> {}

impl<K, V> Clone for Iter<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
            marker: PhantomData,
        }
    }
}

impl<'a, K, V> Iterator for Iter<'a, K, V> {
    type Item = (&'a K, &'a V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        // SAFETY: yielded slots are full and live for `'a`.
        self.inner.next().map(|p| unsafe {
            let t = &*p;
            (&t.0, &t.1)
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> ExactSizeIterator for Iter<'_, K, V> {}
impl<K, V> FusedIterator for Iter<'_, K, V> {}

pub struct IterMut<'a, K, V> {
    inner: RawIter<(K, V)>,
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
        // SAFETY: yielded slots are full, distinct and live for `'a`.
        self.inner.next().map(|p| unsafe {
            let t = &mut *p;
            (&t.0, &mut t.1)
        })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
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

pub struct IntoIter<K, V> {
    inner: RawIntoIter<(K, V)>,
}

impl<K, V> Iterator for IntoIter<K, V> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K, V> ExactSizeIterator for IntoIter<K, V> {}
impl<K, V> FusedIterator for IntoIter<K, V> {}

pub struct IntoKeys<K, V> {
    inner: IntoIter<K, V>,
}

impl<K, V> Iterator for IntoKeys<K, V> {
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

impl<K, V> ExactSizeIterator for IntoKeys<K, V> {}
impl<K, V> FusedIterator for IntoKeys<K, V> {}

pub struct IntoValues<K, V> {
    inner: IntoIter<K, V>,
}

impl<K, V> Iterator for IntoValues<K, V> {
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

impl<K, V> ExactSizeIterator for IntoValues<K, V> {}
impl<K, V> FusedIterator for IntoValues<K, V> {}

/// Yields and removes every pair; dropping it removes the rest.
pub struct Drain<'a, K, V, const W: usize = 32> {
    iter: RawIter<(K, V)>,
    table: &'a mut RawTable<(K, V), W>,
}

impl<K, V, const W: usize> Iterator for Drain<'_, K, V, W> {
    type Item = (K, V);

    #[inline]
    fn next(&mut self) -> Option<(K, V)> {
        // SAFETY: yielded slots are full and read once; `drop` resets the control bytes.
        self.iter.next().map(|p| unsafe { p.read() })
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

impl<K, V, const W: usize> ExactSizeIterator for Drain<'_, K, V, W> {}
impl<K, V, const W: usize> FusedIterator for Drain<'_, K, V, W> {}

impl<K, V, const W: usize> Drop for Drain<'_, K, V, W> {
    fn drop(&mut self) {
        if core::mem::needs_drop::<(K, V)>() {
            for p in &mut self.iter {
                // SAFETY: not yet yielded.
                unsafe { core::ptr::drop_in_place(p) };
            }
        }
        self.table.clear_no_drop();
    }
}

impl<K, V, S, const W: usize> IntoIterator for HashMap<K, V, S, W> {
    type Item = (K, V);
    type IntoIter = IntoIter<K, V>;

    #[inline]
    fn into_iter(self) -> IntoIter<K, V> {
        IntoIter {
            inner: self.table.into_iter(),
        }
    }
}

impl<'a, K, V, S, const W: usize> IntoIterator for &'a HashMap<K, V, S, W> {
    type Item = (&'a K, &'a V);
    type IntoIter = Iter<'a, K, V>;

    #[inline]
    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}

impl<'a, K, V, S, const W: usize> IntoIterator for &'a mut HashMap<K, V, S, W> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;

    #[inline]
    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}
