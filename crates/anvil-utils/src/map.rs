use core::any::TypeId;

use anvil_base::collections::HashMap;
use anvil_base::hash::NoOpHash;

/// The [`Entry`](anvil_base::collections::hash_map::Entry) type for [`TypeIdHashMap`].
pub use anvil_base::collections::hash_map::Entry as TypeIdHashMapEntry;

/// A specialized hash map type with a key of [`TypeId`].
pub type TypeIdHashMap<V> = HashMap<TypeId, V, NoOpHash>;
