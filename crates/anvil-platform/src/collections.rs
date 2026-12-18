//! Hash maps and sets for trusted data. Every choice that depends on the data (how keys hash, how a table probes)
//! is fixed by the type: the key type picks the hash at compile time, and the caller picks the table by what its
//! keys and its use are, with a one-line reason at the declaration. All use fixed seeds, so iteration order is
//! reproducible for one insertion sequence.
//!
//! | table | keys | entries and use | strength |
//! |-------|------|-----------------|----------|
//! | [`SmallMap`] / [`SmallSet`] | anything [`SmallKey`] (`Eq`; integers compare eight or four per instruction) | up to about 8 (16 for 32-bit keys) | no hashing: cheapest build, lookup and remove; cost grows with the count |
//! | [`IdMap`] / [`IdSet`] | one `u32`/`u64`-sized integer that is a dense or small id: indices, interned-name handles, entity ids, packed small pairs | any, best from a few to ~100k; hit-dominated | key is its own control byte: a hit is one cache line; iteration and absent keys in tables beyond the cache cost more than [`HashMap`]. Keys that are hashes or otherwise random 64-bit values crowd its four-slot blocks: absent keys cost up to twice a [`HashMap`]'s, so those take a hash table |
//! | [`DenseMap`] / [`DenseSet`] | as `IdMap` | any, a few to ~100k; walked as often as probed | packed `Vec`s plus an `IdMap` index: iteration is a slice walk, lookups cost one load more than `IdMap` |
//! | [`HashMap`] / [`HashSet`] | anything `Hash + Eq`: strings, structs, enums, tuples, hashes | any; built from empty, probed, removed from | control-byte table, aligned 32-slot groups (`raw`): fewest instructions per lookup, cheapest growth (a rebuild never reads the new control bytes), removal and iteration |
//! | [`InsertMap`] / [`InsertSet`] | as `HashMap` | tens to thousands, filled as often as read: cleared and refilled, or reserved up front, then one insert or `entry` per item | control-byte table probed by 16-slot windows at the hash's own position (`raw`): consecutive inserts rarely load the control bytes the previous one wrote, which a 32-slot group of a table of a few groups does (that load waits for the byte store to commit). Growth from empty and removal cost more than `HashMap`'s |
//! | [`NameMap`] | asset names, resource paths: strings of 33 to 96 bytes that differ within their last 64 | any, large name indexes | `HashMap` with [`NameState`]: a long key hashes its last 64 bytes, two thirds of the `crc32` steps and half the depth of `FixedState` |
//!
//! What stays decided at run time is inherent to the operation or to a table that changes size: comparing a key,
//! scanning a group, the length class of a variable-length string key (in `hash`), the enum variant of an enum key
//! (its `Hash` and `Eq`), and, in the aligned table, whether it is one group (up to 32 buckets: whole-group control
//! stores and a one-group iteration start), which a growing table crosses; [`SmallMap`]'s compare count grows with
//! its length the same way.
//!
//! Build the hash tables with `HashMap::default()` / `with_capacity_and_hasher(n, Default::default())`; the id and
//! small tables with `default()` / `with_capacity(n)`. The API is the part of the usual std/hashbrown surface the
//! engine uses; `IdMap` iterators yield keys by value. Items must not be zero-sized in [`HashMap`]. There is no
//! raw-entry API: look up with `get`, then `insert`. The hashers are in [`crate::hash`].

pub mod aligned_vec;
pub mod array_vec;
pub mod binary_heap;
pub mod dense;
pub mod deque;
pub mod id;
pub mod id_set;
pub mod map;
mod raw;
pub mod set;
pub mod small;
pub mod small_set;
pub mod sorted;

pub use aligned_vec::AlignedVec;
pub use array_vec::ArrayVec;
pub use binary_heap::BinaryHeap;
pub use dense::{DenseMap, DenseSet};
pub use deque::Deque;
pub use id::{IdKey, IdMap};
pub use id_set::IdSet;
pub use small::{SmallKey, SmallMap};
pub use small_set::SmallSet;
pub use sorted::{SortedMap, SortedSet};

use crate::hash::{FixedState, NameState};

/// A [`map::HashMap`] with the engine's fast hasher.
pub type HashMap<K, V> = map::HashMap<K, V, FixedState>;

/// A [`map::HashMap`] keyed by names (asset names, resource paths): [`NameState`] hashes a long key's last 64
/// bytes, so keys sharing those and their length all collide (correct, only slow).
pub type NameMap<K, V> = map::HashMap<K, V, NameState>;

/// A [`set::HashSet`] with the engine's fast hasher.
pub type HashSet<K> = set::HashSet<K, FixedState>;

/// A [`map::HashMap`] probed by 16-slot windows at the hash's own position (`raw`): for medium tables (tens to
/// thousands of entries) that are filled as often as they are read.
pub type InsertMap<K, V> = map::HashMap<K, V, FixedState, 16>;

/// A [`set::HashSet`] probed like [`InsertMap`].
pub type InsertSet<K> = set::HashSet<K, FixedState, 16>;

/// [`map::Entry`] of the engine's [`HashMap`].
pub type Entry<'a, K, V> = map::Entry<'a, K, V, FixedState>;

/// Hash one value with the engine's hasher: stable, process-local identity keys that are not
/// themselves map keys. Never saved.
#[inline]
pub fn hash_one<T: core::hash::Hash>(value: T) -> u64 {
    core::hash::BuildHasher::hash_one(&FixedState, value)
}

/// A fresh hasher of the engine's fast fixed-seed state: stamp several fields in order
/// (`field.hash(&mut h)` each, then `h.finish()`), where [`hash_one`]'s single value does not fit.
#[inline]
pub fn hasher() -> impl core::hash::Hasher {
    core::hash::BuildHasher::build_hasher(&FixedState)
}
