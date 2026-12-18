use core::any::TypeId;

use anvil_platform::collections::map::HashMap;
use anvil_platform::hash::NoOpHash;

/// A specialized hash map type with a key of [`TypeId`].
pub type TypeIdHashMap<V> = HashMap<TypeId, V, NoOpHash>;
