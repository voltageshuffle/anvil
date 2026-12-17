//! [`SmallSet`]: a [`SmallMap`] with unit values, same search, same order rules and size assumptions.

use super::small::{self, SmallKey, SmallMap};
use core::iter::FusedIterator;

/// A set of a few values searched linearly ([module](super::small)).
pub struct SmallSet<K: SmallKey> {
    map: SmallMap<K, ()>,
}

impl<K: SmallKey> SmallSet<K> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            map: SmallMap::new(),
        }
    }

    #[inline]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            map: SmallMap::with_capacity(capacity),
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
    pub fn retain(&mut self, mut f: impl FnMut(&K) -> bool) {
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
}

impl<K: SmallKey> Default for SmallSet<K> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<K: SmallKey> Clone for SmallSet<K> {
    fn clone(&self) -> Self {
        Self {
            map: self.map.clone(),
        }
    }
}

impl<K: SmallKey> PartialEq for SmallSet<K> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|k| other.contains(k))
    }
}

impl<K: SmallKey> Eq for SmallSet<K> {}

impl<K: SmallKey> FromIterator<K> for SmallSet<K> {
    fn from_iter<I: IntoIterator<Item = K>>(iter: I) -> Self {
        let mut set = Self::new();
        set.extend(iter);
        set
    }
}

impl<K: SmallKey, const N: usize> From<[K; N]> for SmallSet<K> {
    fn from(items: [K; N]) -> Self {
        items.into_iter().collect()
    }
}

impl<K: SmallKey> Extend<K> for SmallSet<K> {
    fn extend<I: IntoIterator<Item = K>>(&mut self, iter: I) {
        self.map.extend(iter.into_iter().map(|k| (k, ())));
    }
}

impl<'a, K: SmallKey + 'a> Extend<&'a K> for SmallSet<K> {
    fn extend<I: IntoIterator<Item = &'a K>>(&mut self, iter: I) {
        self.extend(iter.into_iter().copied());
    }
}

pub struct Iter<'a, K: SmallKey> {
    inner: small::Keys<'a, K, ()>,
}

impl<K: SmallKey> Clone for Iter<'_, K> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: self.inner.clone(),
        }
    }
}

impl<'a, K: SmallKey> Iterator for Iter<'a, K> {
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

impl<K: SmallKey> ExactSizeIterator for Iter<'_, K> {}
impl<K: SmallKey> FusedIterator for Iter<'_, K> {}

pub struct IntoIter<K: SmallKey> {
    inner: small::IntoKeys<K, ()>,
}

impl<K: SmallKey> Iterator for IntoIter<K> {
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

impl<K: SmallKey> ExactSizeIterator for IntoIter<K> {}
impl<K: SmallKey> FusedIterator for IntoIter<K> {}

/// Yields and removes every value; dropping it removes the rest.
pub struct Drain<'a, K: SmallKey> {
    inner: small::Drain<'a, K, ()>,
}

impl<K: SmallKey> Iterator for Drain<'_, K> {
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

impl<K: SmallKey> ExactSizeIterator for Drain<'_, K> {}
impl<K: SmallKey> FusedIterator for Drain<'_, K> {}

impl<K: SmallKey> IntoIterator for SmallSet<K> {
    type Item = K;
    type IntoIter = IntoIter<K>;

    #[inline]
    fn into_iter(self) -> IntoIter<K> {
        IntoIter {
            inner: self.map.into_keys(),
        }
    }
}

impl<'a, K: SmallKey> IntoIterator for &'a SmallSet<K> {
    type Item = &'a K;
    type IntoIter = Iter<'a, K>;

    #[inline]
    fn into_iter(self) -> Iter<'a, K> {
        self.iter()
    }
}
