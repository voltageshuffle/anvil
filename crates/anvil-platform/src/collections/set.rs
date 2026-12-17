//! [`HashSet`]: a [`HashMap`] with unit values (the pair is the key's size), same table, same iteration order
//! rules. `insert` of a present value keeps the stored one.

use super::map::{self, HashMap};
use core::borrow::Borrow;
use core::hash::{BuildHasher, Hash};
use core::iter::FusedIterator;

/// A hash set over [`BuildHasher`] `S`; `W` is the probe layout, as for [`HashMap`].
pub struct HashSet<K, S, const W: usize = 32> {
    map: HashMap<K, (), S, W>,
}

impl<K, S, const W: usize> HashSet<K, S, W> {
    #[inline]
    pub const fn with_hasher(hasher: S) -> Self {
        Self {
            map: HashMap::with_hasher(hasher),
        }
    }

    #[inline]
    pub fn with_capacity_and_hasher(capacity: usize, hasher: S) -> Self {
        Self {
            map: HashMap::with_capacity_and_hasher(capacity, hasher),
        }
    }

    #[inline]
    pub fn hasher(&self) -> &S {
        self.map.hasher()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.map.capacity()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.map.clear();
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, K> {
        Iter {
            inner: self.map.keys(),
        }
    }

    /// Removes and yields every value; the allocation stays.
    #[inline]
    pub fn drain(&mut self) -> Drain<'_, K, W> {
        Drain {
            inner: self.map.drain(),
        }
    }

    #[inline]
    pub fn retain(&mut self, mut f: impl FnMut(&K) -> bool) {
        self.map.retain(|k, _| f(k));
    }
}

impl<K: Eq + Hash, S: BuildHasher, const W: usize> HashSet<K, S, W> {
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.map.reserve(additional);
    }

    #[inline]
    pub fn contains<Q: Hash + Eq + ?Sized>(&self, value: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.map.contains_key(value)
    }

    #[inline]
    pub fn get<Q: Hash + Eq + ?Sized>(&self, value: &Q) -> Option<&K>
    where
        K: Borrow<Q>,
    {
        self.map.get_key_value(value).map(|(k, _)| k)
    }

    /// Adds `value`; false when it was already present.
    #[inline]
    pub fn insert(&mut self, value: K) -> bool {
        self.map.insert(value, ()).is_none()
    }

    /// Removes `value`; false when it was absent.
    #[inline]
    pub fn remove<Q: Hash + Eq + ?Sized>(&mut self, value: &Q) -> bool
    where
        K: Borrow<Q>,
    {
        self.map.remove(value).is_some()
    }

    #[inline]
    pub fn take<Q: Hash + Eq + ?Sized>(&mut self, value: &Q) -> Option<K>
    where
        K: Borrow<Q>,
    {
        self.map.remove_entry(value).map(|(k, _)| k)
    }
}

impl<K, S: Default, const W: usize> Default for HashSet<K, S, W> {
    #[inline]
    fn default() -> Self {
        Self::with_hasher(S::default())
    }
}

impl<K: Clone, S: Clone, const W: usize> Clone for HashSet<K, S, W> {
    fn clone(&self) -> Self {
        Self {
            map: self.map.clone(),
        }
    }
}

impl<K: Eq + Hash, S: BuildHasher, const W: usize> PartialEq for HashSet<K, S, W> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|k| other.contains(k))
    }
}

impl<K: Eq + Hash, S: BuildHasher, const W: usize> Eq for HashSet<K, S, W> {}

impl<K: Eq + Hash, S: BuildHasher + Default, const W: usize> FromIterator<K> for HashSet<K, S, W> {
    fn from_iter<I: IntoIterator<Item = K>>(iter: I) -> Self {
        let mut set = Self::default();
        set.extend(iter);
        set
    }
}

impl<K: Eq + Hash, S: BuildHasher + Default, const N: usize, const W: usize> From<[K; N]>
    for HashSet<K, S, W>
{
    fn from(items: [K; N]) -> Self {
        items.into_iter().collect()
    }
}

impl<K: Eq + Hash, S: BuildHasher, const W: usize> Extend<K> for HashSet<K, S, W> {
    fn extend<I: IntoIterator<Item = K>>(&mut self, iter: I) {
        self.map.extend(iter.into_iter().map(|k| (k, ())));
    }
}

impl<'a, K: Eq + Hash + Copy + 'a, S: BuildHasher, const W: usize> Extend<&'a K>
    for HashSet<K, S, W>
{
    fn extend<I: IntoIterator<Item = &'a K>>(&mut self, iter: I) {
        self.extend(iter.into_iter().copied());
    }
}

pub struct Iter<'a, K> {
    inner: map::Keys<'a, K, ()>,
}

impl<K> Clone for Iter<'_, K> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<'a, K> Iterator for Iter<'a, K> {
    type Item = &'a K;

    #[inline]
    fn next(&mut self) -> Option<&'a K> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K> ExactSizeIterator for Iter<'_, K> {}
impl<K> FusedIterator for Iter<'_, K> {}

pub struct IntoIter<K> {
    inner: map::IntoKeys<K, ()>,
}

impl<K> Iterator for IntoIter<K> {
    type Item = K;

    #[inline]
    fn next(&mut self) -> Option<K> {
        self.inner.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

impl<K> ExactSizeIterator for IntoIter<K> {}
impl<K> FusedIterator for IntoIter<K> {}

/// Yields and removes every value; dropping it removes the rest.
pub struct Drain<'a, K, const W: usize = 32> {
    inner: map::Drain<'a, K, (), W>,
}

impl<K, const W: usize> Iterator for Drain<'_, K, W> {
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

impl<K, const W: usize> ExactSizeIterator for Drain<'_, K, W> {}
impl<K, const W: usize> FusedIterator for Drain<'_, K, W> {}

impl<K, S, const W: usize> IntoIterator for HashSet<K, S, W> {
    type Item = K;
    type IntoIter = IntoIter<K>;

    #[inline]
    fn into_iter(self) -> IntoIter<K> {
        IntoIter {
            inner: self.map.into_keys(),
        }
    }
}

impl<'a, K, S, const W: usize> IntoIterator for &'a HashSet<K, S, W> {
    type Item = &'a K;
    type IntoIter = Iter<'a, K>;

    #[inline]
    fn into_iter(self) -> Iter<'a, K> {
        self.iter()
    }
}
