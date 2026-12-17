//! [`SortedMap`] / [`SortedSet`]: ordered maps and sets as sorted arrays, in place of `alloc`'s B-trees. Keys sit
//! in their own [`Vec`] (values in a parallel one), so a lookup binary-searches a dense key array and iteration
//! walks it in order. Insert and remove shift the tail: O(n), which beats a B-tree's node walk for the sizes the
//! engine and game hold (tens of entries at run time; a few thousand in the generators). For large sets built in
//! bulk, collect (`FromIterator` sorts once, the last duplicate wins) instead of inserting one by one.

use crate::vec::{IntoIter as VecIntoIter, Vec};
use core::borrow::Borrow;
use core::cmp::Ordering;
use core::iter::Zip;
use core::ops::{Index, RangeBounds};
use core::slice;

/// An ordered map: keys sorted ascending, unique.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct SortedMap<K, V> {
    keys: Vec<K>,
    vals: Vec<V>,
}

impl<K, V> SortedMap<K, V> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            keys: Vec::new(),
            vals: Vec::new(),
        }
    }

    #[inline]
    pub fn with_capacity(n: usize) -> Self {
        Self {
            keys: Vec::with_capacity(n),
            vals: Vec::with_capacity(n),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.keys.clear();
        self.vals.clear();
    }

    /// The keys, ascending.
    #[inline]
    pub fn keys(&self) -> slice::Iter<'_, K> {
        self.keys.iter()
    }

    /// The values in key order.
    #[inline]
    pub fn values(&self) -> slice::Iter<'_, V> {
        self.vals.iter()
    }

    #[inline]
    pub fn values_mut(&mut self) -> slice::IterMut<'_, V> {
        self.vals.iter_mut()
    }

    #[inline]
    pub fn iter(&self) -> Zip<slice::Iter<'_, K>, slice::Iter<'_, V>> {
        self.keys.iter().zip(self.vals.iter())
    }

    #[inline]
    pub fn iter_mut(&mut self) -> Zip<slice::Iter<'_, K>, slice::IterMut<'_, V>> {
        self.keys.iter().zip(self.vals.iter_mut())
    }

    #[inline]
    pub fn into_values(self) -> VecIntoIter<V> {
        self.vals.into_iter()
    }

    /// Keeps the entries `f` accepts.
    pub fn retain(&mut self, mut f: impl FnMut(&K, &mut V) -> bool) {
        let mut w = 0;
        for r in 0..self.keys.len() {
            if f(&self.keys[r], &mut self.vals[r]) {
                self.keys.swap(w, r);
                self.vals.swap(w, r);
                w += 1;
            }
        }
        self.keys.truncate(w);
        self.vals.truncate(w);
    }
}

impl<K: Ord, V> SortedMap<K, V> {
    #[inline]
    fn find<Q: ?Sized + Ord>(&self, q: &Q) -> Result<usize, usize>
    where
        K: Borrow<Q>,
    {
        self.keys.binary_search_by(|k| k.borrow().cmp(q))
    }

    #[inline]
    pub fn get<Q: ?Sized + Ord>(&self, q: &Q) -> Option<&V>
    where
        K: Borrow<Q>,
    {
        self.find(q).ok().map(|i| &self.vals[i])
    }

    #[inline]
    pub fn get_mut<Q: ?Sized + Ord>(&mut self, q: &Q) -> Option<&mut V>
    where
        K: Borrow<Q>,
    {
        self.find(q).ok().map(|i| &mut self.vals[i])
    }

    #[inline]
    pub fn contains_key<Q: ?Sized + Ord>(&self, q: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.find(q).is_ok()
    }

    /// Sets `k` to `v`; returns the old value.
    pub fn insert(&mut self, k: K, v: V) -> Option<V> {
        match self.find(&k) {
            Ok(i) => Some(core::mem::replace(&mut self.vals[i], v)),
            Err(i) => {
                self.keys.insert(i, k);
                self.vals.insert(i, v);
                None
            }
        }
    }

    pub fn remove<Q: ?Sized + Ord>(&mut self, q: &Q) -> Option<V>
    where
        K: Borrow<Q>,
    {
        let i = self.find(q).ok()?;
        self.keys.remove(i);
        Some(self.vals.remove(i))
    }

    /// `k`'s slot, for reading, inserting or updating in one search.
    #[inline]
    pub fn entry(&mut self, k: K) -> Entry<'_, K, V> {
        let at = self.find(&k);
        Entry {
            map: self,
            key: k,
            at,
        }
    }

    /// The entries with keys in `r`, ascending.
    pub fn range<Q: ?Sized + Ord>(
        &self,
        r: impl RangeBounds<Q>,
    ) -> Zip<slice::Iter<'_, K>, slice::Iter<'_, V>>
    where
        K: Borrow<Q>,
    {
        use core::ops::Bound::*;
        let start = match r.start_bound() {
            Included(q) => self.keys.partition_point(|k| k.borrow() < q),
            Excluded(q) => self.keys.partition_point(|k| k.borrow() <= q),
            Unbounded => 0,
        };
        let end = match r.end_bound() {
            Included(q) => self.keys.partition_point(|k| k.borrow() <= q),
            Excluded(q) => self.keys.partition_point(|k| k.borrow() < q),
            Unbounded => self.keys.len(),
        };
        let end = end.max(start);
        self.keys[start..end]
            .iter()
            .zip(self.vals[start..end].iter())
    }
}

/// [`SortedMap::entry`]'s slot.
pub struct Entry<'a, K, V> {
    map: &'a mut SortedMap<K, V>,
    key: K,
    at: Result<usize, usize>,
}

impl<'a, K: Ord, V> Entry<'a, K, V> {
    #[inline]
    pub fn key(&self) -> &K {
        &self.key
    }

    /// The value, inserting `f()` if absent.
    #[inline]
    pub fn or_insert_with(self, f: impl FnOnce() -> V) -> &'a mut V {
        let i = match self.at {
            Ok(i) => i,
            Err(i) => {
                self.map.keys.insert(i, self.key);
                self.map.vals.insert(i, f());
                i
            }
        };
        &mut self.map.vals[i]
    }

    #[inline]
    pub fn or_insert(self, v: V) -> &'a mut V {
        self.or_insert_with(|| v)
    }

    #[inline]
    pub fn or_default(self) -> &'a mut V
    where
        V: Default,
    {
        self.or_insert_with(V::default)
    }

    /// Updates the value if present.
    #[inline]
    pub fn and_modify(self, f: impl FnOnce(&mut V)) -> Self {
        if let Ok(i) = self.at {
            f(&mut self.map.vals[i]);
        }
        self
    }
}

impl<K, V> Default for SortedMap<K, V> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord, Q: ?Sized + Ord, V> Index<&Q> for SortedMap<K, V>
where
    K: Borrow<Q>,
{
    type Output = V;
    #[inline]
    fn index(&self, q: &Q) -> &V {
        self.get(q).expect("SortedMap: no such key")
    }
}

impl<K: Ord, V> Extend<(K, V)> for SortedMap<K, V> {
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, it: I) {
        for (k, v) in it {
            self.insert(k, v);
        }
    }
}

impl<K: Ord, V> FromIterator<(K, V)> for SortedMap<K, V> {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(it: I) -> Self {
        let mut pairs: Vec<(K, V)> = it.into_iter().collect();
        // Stable: among equal keys the last inserted stays last, and keeps its value below.
        crate::slice::stable_sort(&mut pairs, &mut |a: &(K, V), b: &(K, V)| a.0 < b.0);
        let mut m = Self::with_capacity(pairs.len());
        for (k, v) in pairs {
            if m.keys.last().is_some_and(|l| *l == k) {
                *m.vals.last_mut().unwrap() = v;
            } else {
                m.keys.push(k);
                m.vals.push(v);
            }
        }
        m
    }
}

impl<K: Ord, V, const N: usize> From<[(K, V); N]> for SortedMap<K, V> {
    fn from(a: [(K, V); N]) -> Self {
        a.into_iter().collect()
    }
}

impl<'a, K, V> IntoIterator for &'a SortedMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = Zip<slice::Iter<'a, K>, slice::Iter<'a, V>>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, K, V> IntoIterator for &'a mut SortedMap<K, V> {
    type Item = (&'a K, &'a mut V);
    type IntoIter = Zip<slice::Iter<'a, K>, slice::IterMut<'a, V>>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<K, V> IntoIterator for SortedMap<K, V> {
    type Item = (K, V);
    type IntoIter = Zip<VecIntoIter<K>, VecIntoIter<V>>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.keys.into_iter().zip(self.vals)
    }
}

/// An ordered set: keys sorted ascending, unique.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct SortedSet<K> {
    keys: Vec<K>,
}

impl<K> SortedSet<K> {
    #[inline]
    pub const fn new() -> Self {
        Self { keys: Vec::new() }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.keys.clear();
    }

    #[inline]
    pub fn iter(&self) -> slice::Iter<'_, K> {
        self.keys.iter()
    }

    /// The keys as a sorted slice.
    #[inline]
    pub fn as_slice(&self) -> &[K] {
        &self.keys
    }

    #[inline]
    pub fn first(&self) -> Option<&K> {
        self.keys.first()
    }

    #[inline]
    pub fn last(&self) -> Option<&K> {
        self.keys.last()
    }

    #[inline]
    pub fn retain(&mut self, mut f: impl FnMut(&K) -> bool) {
        self.keys.retain(|k| f(k));
    }
}

impl<K: Ord> SortedSet<K> {
    #[inline]
    pub fn contains<Q: ?Sized + Ord>(&self, q: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.keys.binary_search_by(|k| k.borrow().cmp(q)).is_ok()
    }

    /// Adds `k`; false if present.
    pub fn insert(&mut self, k: K) -> bool {
        match self.keys.binary_search(&k) {
            Ok(_) => false,
            Err(i) => {
                self.keys.insert(i, k);
                true
            }
        }
    }

    pub fn remove<Q: ?Sized + Ord>(&mut self, q: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        match self.keys.binary_search_by(|k| k.borrow().cmp(q)) {
            Ok(i) => {
                self.keys.remove(i);
                true
            }
            Err(_) => false,
        }
    }

    /// The keys in `self` but not `o`, ascending.
    pub fn difference<'a>(&'a self, o: &'a Self) -> impl Iterator<Item = &'a K> + 'a {
        self.keys.iter().filter(move |k| !o.contains(*k))
    }

    /// The keys in both, ascending.
    pub fn intersection<'a>(&'a self, o: &'a Self) -> impl Iterator<Item = &'a K> + 'a {
        self.keys.iter().filter(move |k| o.contains(*k))
    }

    pub fn is_subset(&self, o: &Self) -> bool {
        self.keys.iter().all(|k| o.contains(k))
    }
}

impl<K> Default for SortedSet<K> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Ord> Extend<K> for SortedSet<K> {
    fn extend<I: IntoIterator<Item = K>>(&mut self, it: I) {
        for k in it {
            self.insert(k);
        }
    }
}

impl<'a, K: Ord + Copy + 'a> Extend<&'a K> for SortedSet<K> {
    fn extend<I: IntoIterator<Item = &'a K>>(&mut self, it: I) {
        for &k in it {
            self.insert(k);
        }
    }
}

impl<K: Ord> FromIterator<K> for SortedSet<K> {
    fn from_iter<I: IntoIterator<Item = K>>(it: I) -> Self {
        let mut keys: Vec<K> = it.into_iter().collect();
        keys.sort_unstable();
        keys.dedup();
        Self { keys }
    }
}

impl<K: Ord, const N: usize> From<[K; N]> for SortedSet<K> {
    fn from(a: [K; N]) -> Self {
        a.into_iter().collect()
    }
}

impl<'a, K> IntoIterator for &'a SortedSet<K> {
    type Item = &'a K;
    type IntoIter = slice::Iter<'a, K>;
    #[inline]
    fn into_iter(self) -> slice::Iter<'a, K> {
        self.keys.iter()
    }
}

impl<K> IntoIterator for SortedSet<K> {
    type Item = K;
    type IntoIter = VecIntoIter<K>;
    #[inline]
    fn into_iter(self) -> VecIntoIter<K> {
        self.keys.into_iter()
    }
}

impl<K: Ord> PartialOrd for SortedSet<K> {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

impl<K: Ord> Ord for SortedSet<K> {
    fn cmp(&self, o: &Self) -> Ordering {
        self.keys.as_slice().cmp(o.keys.as_slice())
    }
}
