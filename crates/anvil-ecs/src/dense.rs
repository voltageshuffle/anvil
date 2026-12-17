//! Small insertion-ordered containers keyed by dense ids, used where the key space is a handful of
//! component or node ids.
//!
//! - [`IdMap`]: a [`ComponentId`] -> value map kept as two parallel `Vec`s (keys apart, so a lookup
//!   scans one contiguous id array). Required-component sets hold a few to a few dozen entries and are
//!   only touched while components and bundles are registered, so a linear scan beats hashing and the
//!   keys stay in insertion order for free. Order is the order of first insertion; replacing a value
//!   keeps its position; there is no removal (the sets are only rebuilt, never shrunk one entry at a time).
//! - [`Bits`]: a growable bit set over dense indices, for "seen" tests while merging id lists in
//!   insertion order (bundle registration, schedule group building).
//!
//! Behaviour notes: unlike a hash-indexed map, lookups are `O(len)`; callers must keep sets small
//! (they are bounded by the number of registered components) and off per-entity paths.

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

/// Growable bit set over dense `usize` indices; out-of-range bits read as unset.
#[derive(Default, Clone)]
pub(crate) struct Bits(Vec<u64>);

impl Bits {
    #[inline]
    pub(crate) fn contains(&self, bit: usize) -> bool {
        self.0
            .get(bit >> 6)
            .is_some_and(|word| (word >> (bit & 63)) & 1 != 0)
    }

    /// Sets `bit`, returning whether it was already set.
    #[inline]
    pub(crate) fn put(&mut self, bit: usize) -> bool {
        let word = bit >> 6;
        if word >= self.0.len() {
            self.0.resize(word + 1, 0);
        }
        let mask = 1u64 << (bit & 63);
        let was = self.0[word] & mask != 0;
        self.0[word] |= mask;
        was
    }

    /// Clears `bit`, which must be within the range already grown by [`Bits::put`].
    #[inline]
    pub(crate) fn remove(&mut self, bit: usize) {
        self.0[bit >> 6] &= !(1u64 << (bit & 63));
    }
}
