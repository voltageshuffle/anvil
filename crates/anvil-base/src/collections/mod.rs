//! `hashbrown` maps and sets defaulting to the deterministic [`FixedHasher`](crate::hash::FixedHasher), and [`AlignedVec`].
//!
//! The aliases have no `new()` / `with_capacity()` (hashbrown offers those only for its default hasher): use
//! `default()` and `with_capacity_and_hasher(n, Default::default())`.

use crate::hash::FixedHasher;

pub use aligned_vec::AlignedVec;

pub mod aligned_vec;

/// A [`hashbrown::HashMap`] hashing with [`FixedHasher`] unless told otherwise.
pub type HashMap<K, V, S = FixedHasher> = hashbrown::HashMap<K, V, S>;

/// A [`hashbrown::HashSet`] hashing with [`FixedHasher`] unless told otherwise.
pub type HashSet<T, S = FixedHasher> = hashbrown::HashSet<T, S>;

/// `hashbrown`'s map iterators and entries next to the [`HashMap`] alias.
pub mod hash_map {
    pub use super::HashMap;
    pub use hashbrown::hash_map::{Entry, IntoIter, IntoKeys, Iter, IterMut, Keys};
}
