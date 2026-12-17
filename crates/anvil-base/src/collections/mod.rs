//! The engine's hash map and set defaulting to the fixed hasher ([`FixedHasher`]), and [`AlignedVec`].
//!
//! The aliases have no `new()` / `with_capacity()`: use `default()` and `with_capacity_and_hasher(n, Default::default())`.
//! The map has no raw-entry API: look up with `get`, then `insert`.

use crate::hash::FixedHasher;

pub use aligned_vec::AlignedVec;

pub mod aligned_vec;

/// A hash map hashing with [`FixedHasher`] unless told otherwise.
pub type HashMap<K, V, S = FixedHasher> = anvil_platform::collections::map::HashMap<K, V, S>;

/// A hash set hashing with [`FixedHasher`] unless told otherwise.
pub type HashSet<T, S = FixedHasher> = anvil_platform::collections::set::HashSet<T, S>;

/// The map's entries next to the [`HashMap`] alias.
pub mod hash_map {
    pub use super::HashMap;
    pub use anvil_platform::collections::map::Entry;
}
