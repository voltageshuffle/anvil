use crate::{
    entity::{Entity, EntityNotSpawnedError},
    world::{EntityMut, EntityRef, unsafe_world_cell::UnsafeWorldCell},
};

/// Non-structural access to the entities of a [`World`](crate::world::World): it cannot add or
/// remove components or spawn or despawn, so it is safe to hold next to other ECS data. Built by
/// [`World::entities_and_commands`](crate::world::World::entities_and_commands) or
/// [`DeferredWorld::entities_and_commands`](crate::world::DeferredWorld::entities_and_commands).
pub struct EntityFetcher<'w> {
    cell: UnsafeWorldCell<'w>,
}

impl<'w> EntityFetcher<'w> {
    // SAFETY:
    // - The given `cell` has mutable access to all entities.
    // - No other references to entities exist at the same time.
    pub(crate) unsafe fn new(cell: UnsafeWorldCell<'w>) -> Self {
        Self { cell }
    }

    /// Returns an [`EntityRef`] for `entity`.
    #[inline]
    pub fn get(&self, entity: Entity) -> Result<EntityRef<'_>, EntityNotSpawnedError> {
        // SAFETY: `&self` gives read access to all entities, and prevents mutable access.
        unsafe { fetch_ref(self.cell, entity) }
    }

    /// Returns an [`EntityMut`] for `entity`.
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
///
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
