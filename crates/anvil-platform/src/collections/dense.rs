//! [`DenseMap`] and [`DenseSet`]: integer-keyed tables whose entries live in packed `Vec`s (keys in one, values in
//! the other) with an [`IdMap`] from key to position beside them. Iteration is a slice walk, so scanning a table
//! costs what scanning a `Vec` does; a lookup is the `IdMap` probe plus one load, so reads cost a little more
//! than [`IdMap`]'s, and a removal moves the last entry into the hole and fixes one index entry.
//!
//! Use it for tables that are walked every frame or every recompute and also probed by key: cooldowns, per-level
//! streaming state, per-entity caches that a system sweeps. Tables that are probed far more than walked belong in
//! [`IdMap`]; a handful of entries in [`SmallMap`](super::SmallMap).
//!
//! - Same keys and restrictions as [`IdMap`] ([`IdKey`], two reserved raw values that no id takes). Iterators yield
//!   keys by value.
//! - Insertion appends; removal moves the last entry into the hole. Iteration order is insertion order until the
//!   first removal and arbitrary but deterministic afterwards. `retain` keeps the order of the survivors.

use super::id::{IdKey, IdMap};
use crate::vec::Vec;
use core::iter::{FusedIterator, Zip};
use core::ops::Index;
use core::slice;

/// A map from integer keys with packed storage ([module](self)).
pub struct DenseMap<K: IdKey, V> {
    keys: Vec<K>,
    vals: Vec<V>,
    /// Key -> position in `keys` / `vals`.
    index: IdMap<K, u32>,
}

impl<K: IdKey, V> DenseMap<K, V> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            keys: Vec::new(),
            vals: Vec::new(),
            index: IdMap::new(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            keys: Vec::with_capacity(cap),
            vals: Vec::with_capacity(cap),
            index: IdMap::with_capacity(cap),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.keys.capacity().min(self.index.capacity())
    }

    #[inline(always)]
    fn position(&self, key: &K) -> Option<usize> {
        self.index.get(key).map(|&i| i as usize)
    }

    #[inline(always)]
    pub fn get(&self, key: &K) -> Option<&V> {
        // SAFETY: the index holds positions below `len`.
        self.position(key)
            .map(|i| unsafe { self.vals.get_unchecked(i) })
    }

    #[inline(always)]
    pub fn get_mut(&mut self, key: &K) -> Option<&mut V> {
        // SAFETY: as in `get`.
        self.position(key)
            .map(|i| unsafe { self.vals.get_unchecked_mut(i) })
    }

    #[inline(always)]
    pub fn contains_key(&self, key: &K) -> bool {
        self.index.contains_key(key)
    }

    /// Room for `additional` more entries without growing.
    pub fn reserve(&mut self, additional: usize) {
        self.keys.reserve(additional);
        self.vals.reserve(additional);
        self.index.reserve(additional);
    }

    /// Appends a pair whose key is not stored; returns its position.
    #[inline(always)]
    fn push(&mut self, key: K, value: V) -> usize {
        let i = self.keys.len();
        self.keys.push(key);
        self.vals.push(value);
        i
    }

    /// Stores `value` under `key`; returns the previous value.
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        let next = self.keys.len() as u32;
        match self.index.entry(key) {
            super::id::Entry::Occupied(e) => {
                let i = *e.get() as usize;
                // SAFETY: the index holds positions below `len`.
                Some(core::mem::replace(
                    unsafe { self.vals.get_unchecked_mut(i) },
                    value,
                ))
            }
            super::id::Entry::Vacant(e) => {
                e.insert(next);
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
        let i = self.index.remove(key)? as usize;
        Some(self.take(i))
    }

    /// Moves the entry at `i` out (its index entry is already gone); the last entry takes its place.
    #[inline(always)]
    fn take(&mut self, i: usize) -> (K, V) {
        let k = self.keys.swap_remove(i);
        let v = self.vals.swap_remove(i);
        if let Some(&moved) = self.keys.get(i)
            && let Some(slot) = self.index.get_mut(&moved)
        {
            *slot = i as u32;
        }
        (k, v)
    }

    /// Removes every entry and keeps the allocations.
    pub fn clear(&mut self) {
        self.index.clear();
        self.keys.clear();
        self.vals.clear();
    }

    /// Keeps the pairs for which `f` holds, in their order.
    pub fn retain(&mut self, mut f: impl FnMut(K, &mut V) -> bool) {
        let len = self.keys.len();
        let mut kept = 0;
        for r in 0..len {
            let k = self.keys[r];
            if f(k, &mut self.vals[r]) {
                if kept != r {
                    self.keys.swap(kept, r);
                    self.vals.swap(kept, r);
                    if let Some(slot) = self.index.get_mut(&k) {
                        *slot = kept as u32;
                    }
                }
                kept += 1;
            } else {
                self.index.remove(&k);
            }
        }
        self.keys.truncate(kept);
        self.vals.truncate(kept);
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, K, V> {
        Iter {
            keys: self.keys.iter(),
            vals: self.vals.iter(),
        }
    }

    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, K, V> {
        IterMut {
            keys: self.keys.iter(),
            vals: self.vals.iter_mut(),
        }
    }

    #[inline]
    pub fn keys(&self) -> core::iter::Copied<slice::Iter<'_, K>> {
        self.keys.iter().copied()
    }

    #[inline]
    pub fn values(&self) -> slice::Iter<'_, V> {
        self.vals.iter()
    }

    #[inline]
    pub fn values_mut(&mut self) -> slice::IterMut<'_, V> {
        self.vals.iter_mut()
    }

    #[inline]
    pub fn into_values(self) -> crate::vec::IntoIter<V> {
        self.vals.into_iter()
    }

    /// Removes and yields every pair; the allocations stay.
    #[inline]
    pub fn drain(&mut self) -> Zip<crate::vec::Drain<'_, K>, crate::vec::Drain<'_, V>> {
        self.index.clear();
        self.keys.drain(..).zip(self.vals.drain(..))
    }

    #[inline]
    pub fn entry(&mut self, key: K) -> Entry<'_, K, V> {
        match self.index.get(&key) {
            Some(&i) => Entry::Occupied(OccupiedEntry {
                map: self,
                i: i as usize,
            }),
            None => Entry::Vacant(VacantEntry { map: self, key }),
        }
    }
}

impl<K: IdKey, V> Default for DenseMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: IdKey, V: Clone> Clone for DenseMap<K, V> {
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            vals: self.vals.clone(),
            index: self.index.clone(),
        }
    }
}

impl<K: IdKey, V: PartialEq> PartialEq for DenseMap<K, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len()
            && self
                .iter()
                .all(|(k, v)| other.get(&k).is_some_and(|w| *v == *w))
    }
}

impl<K: IdKey, V: Eq> Eq for DenseMap<K, V> {}

impl<K: IdKey, V> Index<&K> for DenseMap<K, V> {
    type Output = V;

    #[inline]
    fn index(&self, key: &K) -> &V {
        self.get(key).expect("no entry found for key")
    }
}

impl<K: IdKey, V> FromIterator<(K, V)> for DenseMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut map = Self::new();
        map.extend(iter);
        map
    }
}

impl<K: IdKey, V, const N: usize> From<[(K, V); N]> for DenseMap<K, V> {
    fn from(items: [(K, V); N]) -> Self {
        items.into_iter().collect()
    }
}

impl<K: IdKey, V> Extend<(K, V)> for DenseMap<K, V> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        self.reserve(iter.size_hint().0);
        for (k, v) in iter {
            self.insert(k, v);
        }
    }
}

impl<'a, K: IdKey + 'a, V: Copy + 'a> Extend<(&'a K, &'a V)> for DenseMap<K, V> {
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
    map: &'a mut DenseMap<K, V>,
    i: usize,
}

pub struct VacantEntry<'a, K: IdKey, V> {
    map: &'a mut DenseMap<K, V>,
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
        self.map.keys[self.i]
    }

    #[inline]
    pub fn get(&self) -> &V {
        &self.map.vals[self.i]
    }

    #[inline]
    pub fn get_mut(&mut self) -> &mut V {
        &mut self.map.vals[self.i]
    }

    #[inline]
    pub fn into_mut(self) -> &'a mut V {
        &mut self.map.vals[self.i]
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
        let key = self.map.keys[self.i];
        self.map.index.remove(&key);
        self.map.take(self.i)
    }
}

impl<'a, K: IdKey, V> VacantEntry<'a, K, V> {
    #[inline]
    pub fn key(&self) -> K {
        self.key
    }

    #[inline]
    pub fn insert(self, value: V) -> &'a mut V {
        let i = self.map.push(self.key, value);
        self.map.index.insert(self.key, i as u32);
        &mut self.map.vals[i]
    }
}

// ---- iterators ----

pub struct Iter<'a, K, V> {
    keys: slice::Iter<'a, K>,
    vals: slice::Iter<'a, V>,
}

impl<K, V> Clone for Iter<'_, K, V> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            vals: self.vals.clone(),
        }
    }
}

impl<'a, K: Copy, V> Iterator for Iter<'a, K, V> {
    type Item = (K, &'a V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        Some((*self.keys.next()?, self.vals.next()?))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.keys.size_hint()
    }
}

impl<K: Copy, V> ExactSizeIterator for Iter<'_, K, V> {}
impl<K: Copy, V> FusedIterator for Iter<'_, K, V> {}

pub struct IterMut<'a, K, V> {
    keys: slice::Iter<'a, K>,
    vals: slice::IterMut<'a, V>,
}

impl<'a, K: Copy, V> Iterator for IterMut<'a, K, V> {
    type Item = (K, &'a mut V);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        Some((*self.keys.next()?, self.vals.next()?))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.keys.size_hint()
    }
}

impl<K: Copy, V> ExactSizeIterator for IterMut<'_, K, V> {}
impl<K: Copy, V> FusedIterator for IterMut<'_, K, V> {}

impl<K: IdKey, V> IntoIterator for DenseMap<K, V> {
    type Item = (K, V);
    type IntoIter = Zip<crate::vec::IntoIter<K>, crate::vec::IntoIter<V>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.keys.into_iter().zip(self.vals)
    }
}

impl<'a, K: IdKey, V> IntoIterator for &'a DenseMap<K, V> {
    type Item = (K, &'a V);
    type IntoIter = Iter<'a, K, V>;

    #[inline]
    fn into_iter(self) -> Iter<'a, K, V> {
        self.iter()
    }
}

impl<'a, K: IdKey, V> IntoIterator for &'a mut DenseMap<K, V> {
    type Item = (K, &'a mut V);
    type IntoIter = IterMut<'a, K, V>;

    #[inline]
    fn into_iter(self) -> IterMut<'a, K, V> {
        self.iter_mut()
    }
}

/// A set of integer keys with packed storage ([`DenseMap`] without values).
pub struct DenseSet<K: IdKey> {
    keys: Vec<K>,
    index: IdMap<K, u32>,
}

impl<K: IdKey> DenseSet<K> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            keys: Vec::new(),
            index: IdMap::new(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            keys: Vec::with_capacity(cap),
            index: IdMap::with_capacity(cap),
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    /// The values in storage order.
    #[inline(always)]
    pub fn as_slice(&self) -> &[K] {
        &self.keys
    }

    #[inline]
    pub fn clear(&mut self) {
        self.index.clear();
        self.keys.clear();
    }

    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.keys.reserve(additional);
        self.index.reserve(additional);
    }

    #[inline(always)]
    pub fn contains(&self, value: &K) -> bool {
        self.index.contains_key(value)
    }

    /// Adds `value`; false when it was already present.
    #[inline]
    pub fn insert(&mut self, value: K) -> bool {
        match self.index.entry(value) {
            super::id::Entry::Occupied(_) => false,
            super::id::Entry::Vacant(e) => {
                e.insert(self.keys.len() as u32);
                self.keys.push(value);
                true
            }
        }
    }

    /// Removes `value`; false when it was absent.
    #[inline]
    pub fn remove(&mut self, value: &K) -> bool {
        let Some(i) = self.index.remove(value) else {
            return false;
        };
        self.keys.swap_remove(i as usize);
        if let Some(&moved) = self.keys.get(i as usize)
            && let Some(slot) = self.index.get_mut(&moved)
        {
            *slot = i;
        }
        true
    }

    /// Removes and returns the last value (any value, cheaply).
    #[inline]
    pub fn pop(&mut self) -> Option<K> {
        let k = self.keys.pop()?;
        self.index.remove(&k);
        Some(k)
    }

    /// Keeps the values for which `f` holds, in their order.
    pub fn retain(&mut self, mut f: impl FnMut(K) -> bool) {
        let len = self.keys.len();
        let mut kept = 0;
        for r in 0..len {
            let k = self.keys[r];
            if f(k) {
                if kept != r {
                    self.keys.swap(kept, r);
                    if let Some(slot) = self.index.get_mut(&k) {
                        *slot = kept as u32;
                    }
                }
                kept += 1;
            } else {
                self.index.remove(&k);
            }
        }
        self.keys.truncate(kept);
    }

    #[inline]
    pub fn iter(&self) -> core::iter::Copied<slice::Iter<'_, K>> {
        self.keys.iter().copied()
    }

    /// Removes and yields every value; the allocations stay.
    #[inline]
    pub fn drain(&mut self) -> crate::vec::Drain<'_, K> {
        self.index.clear();
        self.keys.drain(..)
    }
}

impl<K: IdKey> Default for DenseSet<K> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: IdKey> Clone for DenseSet<K> {
    fn clone(&self) -> Self {
        Self {
            keys: self.keys.clone(),
            index: self.index.clone(),
        }
    }
}

impl<K: IdKey> PartialEq for DenseSet<K> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|k| other.contains(&k))
    }
}

impl<K: IdKey> Eq for DenseSet<K> {}

impl<K: IdKey> FromIterator<K> for DenseSet<K> {
    fn from_iter<I: IntoIterator<Item = K>>(iter: I) -> Self {
        let mut set = Self::new();
        set.extend(iter);
        set
    }
}

impl<K: IdKey, const N: usize> From<[K; N]> for DenseSet<K> {
    fn from(items: [K; N]) -> Self {
        items.into_iter().collect()
    }
}

impl<K: IdKey> Extend<K> for DenseSet<K> {
    fn extend<I: IntoIterator<Item = K>>(&mut self, iter: I) {
        let iter = iter.into_iter();
        self.reserve(iter.size_hint().0);
        for k in iter {
            self.insert(k);
        }
    }
}

impl<'a, K: IdKey + 'a> Extend<&'a K> for DenseSet<K> {
    fn extend<I: IntoIterator<Item = &'a K>>(&mut self, iter: I) {
        self.extend(iter.into_iter().copied());
    }
}

impl<K: IdKey> IntoIterator for DenseSet<K> {
    type Item = K;
    type IntoIter = crate::vec::IntoIter<K>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.keys.into_iter()
    }
}

impl<'a, K: IdKey> IntoIterator for &'a DenseSet<K> {
    type Item = K;
    type IntoIter = core::iter::Copied<slice::Iter<'a, K>>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
