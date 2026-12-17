//! [`IdSet`]: an [`IdMap`] with unit values (a block is just its 32 key bytes), same table, same iteration order
//! rules and key restrictions. Iterators yield keys by value.

use super::id::{self, IdKey, IdMap};
use core::iter::FusedIterator;

/// A set of integer keys ([module](super::id)).
pub struct IdSet<K: IdKey> {
    map: IdMap<K, ()>,
}

impl<K: IdKey> IdSet<K> {
    #[inline]
    pub const fn new() -> Self {
        Self { map: IdMap::new() }
    }

    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            map: IdMap::with_capacity(capacity),
        }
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
    pub fn drain(&mut self) -> Drain<'_, K> {
        Drain {
            inner: self.map.drain(),
        }
    }

    #[inline]
    pub fn retain(&mut self, mut f: impl FnMut(K) -> bool) {
        self.map.retain(|k, _| f(k));
    }

    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        self.map.reserve(additional);
    }

    #[inline(always)]
    pub fn contains(&self, value: &K) -> bool {
        self.map.contains_key(value)
    }

    /// Adds `value`; false when it was already present.
    #[inline]
    pub fn insert(&mut self, value: K) -> bool {
        self.map.insert(value, ()).is_none()
    }

    /// Removes `value`; false when it was absent.
    #[inline]
    pub fn remove(&mut self, value: &K) -> bool {
        self.map.remove(value).is_some()
    }

    #[inline]
    pub fn take(&mut self, value: &K) -> Option<K> {
        self.map.remove_entry(value).map(|(k, _)| k)
    }
}

impl<K: IdKey> Default for IdSet<K> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: IdKey> Clone for IdSet<K> {
    fn clone(&self) -> Self {
        Self {
            map: self.map.clone(),
        }
    }
}

impl<K: IdKey> PartialEq for IdSet<K> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|k| other.contains(&k))
    }
}

impl<K: IdKey> Eq for IdSet<K> {}

impl<K: IdKey> FromIterator<K> for IdSet<K> {
    fn from_iter<I: IntoIterator<Item = K>>(iter: I) -> Self {
        let mut set = Self::new();
        set.extend(iter);
        set
    }
}

impl<K: IdKey, const N: usize> From<[K; N]> for IdSet<K> {
    fn from(items: [K; N]) -> Self {
        items.into_iter().collect()
    }
}

impl<K: IdKey> Extend<K> for IdSet<K> {
    fn extend<I: IntoIterator<Item = K>>(&mut self, iter: I) {
        self.map.extend(iter.into_iter().map(|k| (k, ())));
    }
}

impl<'a, K: IdKey + 'a> Extend<&'a K> for IdSet<K> {
    fn extend<I: IntoIterator<Item = &'a K>>(&mut self, iter: I) {
        self.extend(iter.into_iter().copied());
    }
}

pub struct Iter<'a, K: IdKey> {
    inner: id::Keys<'a, K, ()>,
}

impl<K: IdKey> Clone for Iter<'_, K> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<'a, K: IdKey> Iterator for Iter<'a, K> {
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

impl<K: IdKey> ExactSizeIterator for Iter<'_, K> {}
impl<K: IdKey> FusedIterator for Iter<'_, K> {}

pub struct IntoIter<K: IdKey> {
    inner: id::IntoKeys<K, ()>,
}

impl<K: IdKey> Iterator for IntoIter<K> {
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

impl<K: IdKey> ExactSizeIterator for IntoIter<K> {}
impl<K: IdKey> FusedIterator for IntoIter<K> {}

/// Yields and removes every value; dropping it removes the rest.
pub struct Drain<'a, K: IdKey> {
    inner: id::Drain<'a, K, ()>,
}

impl<K: IdKey> Iterator for Drain<'_, K> {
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

impl<K: IdKey> ExactSizeIterator for Drain<'_, K> {}
impl<K: IdKey> FusedIterator for Drain<'_, K> {}

impl<K: IdKey> IntoIterator for IdSet<K> {
    type Item = K;
    type IntoIter = IntoIter<K>;

    #[inline]
    fn into_iter(self) -> IntoIter<K> {
        IntoIter {
            inner: self.map.into_keys(),
        }
    }
}

impl<'a, K: IdKey> IntoIterator for &'a IdSet<K> {
    type Item = K;
    type IntoIter = Iter<'a, K>;

    #[inline]
    fn into_iter(self) -> Iter<'a, K> {
        self.iter()
    }
}
