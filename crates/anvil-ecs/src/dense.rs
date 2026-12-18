//! [`IdMap`]: an insertion-ordered [`ComponentId`] -> value map kept as two parallel `Vec`s (keys apart, so a
//! lookup scans one contiguous id array). Required-component sets hold a few to a few dozen entries and are only
//! touched while components and bundles are registered, so a linear scan beats hashing and the keys stay in
//! insertion order for free. Order is the order of first insertion; replacing a value keeps its position; there is
//! no removal (the sets are only rebuilt). Lookups are `O(len)`: keep it off per-entity paths.

use anvil_platform::vec::Vec;

use crate::component::ComponentId;

/// Insertion-ordered map from [`ComponentId`] to `V`, looked up by linear scan.
#[derive(Clone)]
pub(crate) struct IdMap<V> {
    keys: Vec<ComponentId>,
    values: Vec<V>,
}

impl<V> Default for IdMap<V> {
    #[inline]
    fn default() -> Self {
        Self {
            keys: Vec::new(),
            values: Vec::new(),
        }
    }
}

impl<V> IdMap<V> {
    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    #[inline]
    pub(crate) fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
    }

    /// The keys in insertion order.
    #[inline]
    pub(crate) fn keys(&self) -> &[ComponentId] {
        &self.keys
    }

    /// `(key, value)` pairs in insertion order.
    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = (ComponentId, &V)> + '_ {
        self.keys.iter().copied().zip(self.values.iter())
    }

    #[inline]
    pub(crate) fn contains_key(&self, id: ComponentId) -> bool {
        self.keys.contains(&id)
    }

    /// Sets the value of `id`: replaces it in place when present, appends otherwise.
    #[inline]
    pub(crate) fn insert(&mut self, id: ComponentId, value: V) {
        match self.keys.iter().position(|&k| k == id) {
            Some(i) => self.values[i] = value,
            None => {
                self.keys.push(id);
                self.values.push(value);
            }
        }
    }

    /// Appends `id` unless already present; an existing value is kept.
    #[inline]
    pub(crate) fn insert_if_absent(&mut self, id: ComponentId, value: V) {
        if !self.keys.contains(&id) {
            self.keys.push(id);
            self.values.push(value);
        }
    }
}
