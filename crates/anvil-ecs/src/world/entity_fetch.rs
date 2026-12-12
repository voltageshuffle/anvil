use crate::{
    entity::{Entity, EntityNotSpawnedError},
    world::{EntityMut, EntityRef, unsafe_world_cell::UnsafeWorldCell},
};

pub struct EntityFetcher<'w> {
    cell: UnsafeWorldCell<'w>,
}

impl<'w> EntityFetcher<'w> {
    // SAFETY: The given `cell` has mutable access to all entities; No other references to entities exist at the same time.
    pub(crate) unsafe fn new(cell: UnsafeWorldCell<'w>) -> Self {
        Self { cell }
    }

    #[inline]
    pub fn get(&self, entity: Entity) -> Result<EntityRef<'_>, EntityNotSpawnedError> {
        // SAFETY: `&self` gives read access to all entities, and prevents mutable access.
        unsafe { fetch_ref(self.cell, entity) }
    }

    #[inline]
    pub fn get_mut(&mut self, entity: Entity) -> Result<EntityMut<'_>, EntityNotSpawnedError> {
        // SAFETY: `&mut self` gives mutable access to all entities, and prevents any other access.
        unsafe { fetch_deferred_mut(self.cell, entity) }
    }
}

/// # Safety
/// `cell` must have read access to `entity` and no mutable references to it may exist.
#[inline]
pub(crate) unsafe fn fetch_ref(
    cell: UnsafeWorldCell<'_>,
    entity: Entity,
) -> Result<EntityRef<'_>, EntityNotSpawnedError> {
    let ecell = cell.get_entity(entity)?;
    // SAFETY: caller ensures that the world cell has read-only access to the entity.
    Ok(unsafe { EntityRef::new(ecell) })
}

/// Non-structural mutable access.
/// # Safety
/// `cell` must have mutable access to `entity` and no other references to it may exist.
#[inline]
pub(crate) unsafe fn fetch_deferred_mut(
    cell: UnsafeWorldCell<'_>,
    entity: Entity,
) -> Result<EntityMut<'_>, EntityNotSpawnedError> {
    let ecell = cell.get_entity(entity)?;
    // SAFETY: caller ensures that the world cell has mutable access to the entity.
    Ok(unsafe { EntityMut::new(ecell) })
}
