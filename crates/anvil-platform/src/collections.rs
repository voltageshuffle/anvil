//! Hash maps and sets for trusted data: hashbrown over foldhash with a fixed seed, so iteration order is
//! reproducible for one insertion sequence. `clippy.toml` bans std's SipHash types.
//!
//! Build with `HashMap::default()` / `with_capacity_and_hasher(n, Default::default())`; `new()` and
//! `with_capacity()` exist only for the default `RandomState`.

/// A [`hashbrown::HashMap`] with the engine's fast hasher.
pub type HashMap<K, V> = hashbrown::HashMap<K, V, foldhash::fast::FixedState>;

/// A [`hashbrown::HashSet`] with the engine's fast hasher.
pub type HashSet<K> = hashbrown::HashSet<K, foldhash::fast::FixedState>;

pub use hashbrown::hash_map::Entry;

/// Hash one value with the engine's hasher: stable, process-local identity keys that are not
/// themselves map keys. Never saved.
#[inline]
pub fn hash_one<T: core::hash::Hash>(value: T) -> u64 {
    core::hash::BuildHasher::hash_one(&foldhash::fast::FixedState::default(), value)
}

/// A fresh hasher of the engine's fast fixed-seed state: stamp several fields in order
/// (`field.hash(&mut h)` each, then `h.finish()`), where [`hash_one`]'s single value does not fit.
#[inline]
pub fn hasher() -> impl core::hash::Hasher {
    core::hash::BuildHasher::build_hasher(&foldhash::fast::FixedState::default())
}
