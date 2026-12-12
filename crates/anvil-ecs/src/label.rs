//! Schedule labels and system sets are `u32` ids. A label value maps to an id once, through a process-wide table
//! keyed by `(type, variant)`; schedules and graphs then compare and index by the integer. `#[derive(ScheduleLabel)]`
//! and `#[derive(SystemSet)]` accept unit structs and fieldless enums (the variant index is the second key); a type
//! carrying one `u32` can implement the trait by hand with [`register_set`] / [`register_schedule`].
//!
//! Set ids carry their kind in the top bits: [`SYSTEM_TYPE`] sets (one per system function, made by
//! [`type_set_id`]) and [`ANONYMOUS`] sets (made by a schedule for a shared run condition).

use alloc::vec::Vec;
use anvil_base::{collections::HashMap, hash::FixedHasher, sync::RwLock};
use core::any::TypeId;

pub const SYSTEM_TYPE: u32 = 1 << 30;
pub const ANONYMOUS: u32 = 1 << 31;

struct Table {
    ids: HashMap<(TypeId, u32), u32>,
    names: Vec<&'static str>,
}

/// One id space: ids are handed out in order of first use.
struct Space(RwLock<Table>);

impl Space {
    const fn new() -> Self {
        Self(RwLock::new(Table {
            ids: HashMap::with_hasher(FixedHasher::with_seed(0)),
            names: Vec::new(),
        }))
    }

    fn id(&self, ty: TypeId, variant: u32, name: &'static str) -> u32 {
        if let Some(&id) = self.0.read().ids.get(&(ty, variant)) {
            return id;
        }
        let mut table = self.0.write();
        let next = table.names.len() as u32;
        let id = *table.ids.entry((ty, variant)).or_insert(next);
        if id == next {
            table.names.push(name);
        }
        id
    }

    fn name(&self, id: u32) -> &'static str {
        self.0.read().names[id as usize]
    }
}

static SETS: Space = Space::new();
static SCHEDULES: Space = Space::new();
static SYSTEM_TYPES: Space = Space::new();

/// The id of variant `variant` of the set type `ty`; `name` is for diagnostics.
pub fn register_set(ty: TypeId, variant: u32, name: &'static str) -> u32 {
    SETS.id(ty, variant, name)
}

/// The id of variant `variant` of the schedule label type `ty`; `name` is for diagnostics.
pub fn register_schedule(ty: TypeId, variant: u32, name: &'static str) -> u32 {
    SCHEDULES.id(ty, variant, name)
}

/// The id of the system type set of function type `F`.
pub fn type_set_id<F: 'static>() -> u32 {
    SYSTEM_TYPE | SYSTEM_TYPES.id(TypeId::of::<F>(), 0, core::any::type_name::<F>())
}

/// A set's name for diagnostics.
pub fn set_name(id: u32) -> &'static str {
    if id & ANONYMOUS != 0 {
        "<anonymous set>"
    } else if id & SYSTEM_TYPE != 0 {
        SYSTEM_TYPES.name(id & !SYSTEM_TYPE)
    } else {
        SETS.name(id)
    }
}

/// A schedule label's name for diagnostics.
pub fn schedule_name(id: u32) -> &'static str {
    SCHEDULES.name(id)
}
