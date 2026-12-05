//! Hash maps and sets for trusted data.
//!
//! Keys come from the game's own data and ids, never untrusted input, so std's SipHash is not
//! needed. `clippy.toml` bans the std types; use these aliases instead.
//!
//! The hasher is [`foldhash::fast::FixedState`]: its fixed seed makes iteration order reproducible
//! across runs for the same insertion sequence, which the determinism tests rely on.
//!
//! Constructors: these maps have no `new()`/`with_capacity()` (those exist only for the default `RandomState`); use
//! `HashMap::default()` / `HashMap::with_capacity_and_hasher(n, Default::default())`. Sorted iteration
//! still wants `BTreeMap`/`BTreeSet`.
//!
//! Note: [`hashbrown`] tables (the SwissTable core std wraps), which work in `no_std`. Iteration order for
//! one insertion sequence is reproducible but need not match std's.

use core::hash::{BuildHasher, Hash};

pub use hashbrown::hash_map::Entry;

/// A [`hashbrown::HashMap`] with the engine's fast hasher.
pub type HashMap<K, V> = hashbrown::HashMap<K, V, foldhash::fast::FixedState>;

/// A [`hashbrown::HashSet`] with the engine's fast hasher.
pub type HashSet<K> = hashbrown::HashSet<K, foldhash::fast::FixedState>;

/// Hash one value with the engine's hasher: stable, process-local identity keys that are not
/// themselves map keys (e.g. an item instance's DoT owner id). Never saved.
pub fn hash_one<T: Hash>(value: T) -> u64 {
    foldhash::fast::FixedState::default().hash_one(value)
}

/// A fresh hasher of the engine's fast fixed-seed state: stamp several fields in order
/// (`field.hash(&mut h)` each, then `h.finish()`), where [`hash_one`]'s single value does not fit.
pub fn hasher() -> impl core::hash::Hasher {
    foldhash::fast::FixedState::default().build_hasher()
}
