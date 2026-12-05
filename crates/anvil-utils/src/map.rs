use core::any::TypeId;

use anvil_base::collections::HashMap;
use anvil_base::hash::NoOpHash;

/// A specialized hash map type with a key of [`TypeId`].
pub type TypeIdHashMap<V> = HashMap<TypeId, V, NoOpHash>;
