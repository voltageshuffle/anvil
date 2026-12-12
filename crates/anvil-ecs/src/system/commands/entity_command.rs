//! The [`EntityCommand`] trait (implemented for closures) and the built-in commands used by [`EntityCommands`](crate::system::EntityCommands).

use crate::{
    bundle::{Bundle, InsertMode},
    component::{Component, ComponentId},
    entity::{Entity, EntityNotSpawnedError},
    system::Command,
    world::{EntityWorldMut, World},
};
use anvil_ptr::{OwningPtr, move_as_ptr};
use log::warn;

/// What a queued [`EntityCommand`] does when its entity no longer exists when the command applies.
#[derive(Clone, Copy)]
pub enum Missing {
    Panic,
    Warn,
    Ignore,
}

#[cold]
#[inline(never)]
fn report_missing(missing: Missing, error: EntityNotSpawnedError) {
    match missing {
        Missing::Panic => panic!("Encountered an error in an entity command: {error}"),
        Missing::Warn => warn!("Encountered an error in an entity command: {error}"),
        Missing::Ignore => {}
    }
}

/// A command executed for a given [`Entity`], queued with [`EntityCommands::queue`](crate::system::EntityCommands::queue).
pub trait EntityCommand: Send + 'static {
    fn apply(self, entity: EntityWorldMut);

    #[inline]
    fn with_entity(self, entity: Entity, missing: Missing) -> impl Command
    where
        Self: Sized,
    {
        move |world: &mut World| match world.get_entity_mut(entity) {
            Ok(entity) => self.apply(entity),
            Err(error) => report_missing(missing, error),
        }
    }
}

impl<F> EntityCommand for F
where
    F: FnOnce(EntityWorldMut) + Send + 'static,
{
    #[inline]
    fn apply(self, entity: EntityWorldMut) {
        self(entity)
    }
}

pub fn insert(bundle: impl Bundle, mode: InsertMode) -> impl EntityCommand {
    move |mut entity: EntityWorldMut| {
        move_as_ptr!(bundle);
        entity.insert_with_mode(bundle, mode);
    }
}

/// Adds a dynamic component to an entity.
/// # Safety
///
/// - [`ComponentId`] must be from the same world as the target entity.
/// - `T` must have the same layout as the one passed during `component_id` creation.
pub unsafe fn insert_by_id<T: Send + 'static>(
    component_id: ComponentId,
    value: T,
    mode: InsertMode,
) -> impl EntityCommand {
    move |mut entity: EntityWorldMut| {
        // SAFETY: `component_id` safety is ensured by the caller; `ptr` is valid within the `make` block.
        OwningPtr::make(value, |ptr| unsafe {
            entity.insert_by_id_with_mode(component_id, ptr, mode);
        });
    }
}

pub fn insert_with<T: Component, F>(component_fn: F, mode: InsertMode) -> impl EntityCommand
where
    F: FnOnce() -> T + Send + 'static,
{
    move |mut entity: EntityWorldMut| {
        if !(mode == InsertMode::Keep && entity.contains::<T>()) {
            let bundle = component_fn();
            move_as_ptr!(bundle);
            entity.insert_with_mode(bundle, mode);
        }
    }
}

pub fn remove<T: Bundle>() -> impl EntityCommand {
    move |mut entity: EntityWorldMut| {
        entity.remove::<T>();
    }
}

pub fn remove_by_id(component_id: ComponentId) -> impl EntityCommand {
    move |mut entity: EntityWorldMut| {
        entity.remove_by_id(component_id);
    }
}

pub fn despawn() -> impl EntityCommand {
    move |entity: EntityWorldMut| {
        entity.despawn();
    }
}
