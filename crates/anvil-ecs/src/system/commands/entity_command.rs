//! The [`EntityCommand`] trait (implemented for closures) and the built-in commands used by [`EntityCommands`](crate::system::EntityCommands).

use crate::{
    bundle::{Bundle, InsertMode},
    component::{Component, ComponentId},
    entity::{Entity, EntityNotSpawnedError},
    error::EntityCommandOutput,
    relationship::RelationshipHookMode,
    system::Command,
    world::{EntityWorldMut, World},
};
use anvil_ptr::{OwningPtr, move_as_ptr};

use anvil_base::sync::Arc;

/// A command executed for a given [`Entity`], queued with [`EntityCommands::queue`](crate::system::EntityCommands::queue).
pub trait EntityCommand: Send + 'static {
    /// The return type of [`apply`](EntityCommand::apply).
    type Out: EntityCommandOutput;

    /// Executes this command for the given [`Entity`].
    fn apply(self, entity: EntityWorldMut) -> Self::Out;

    /// Turns this into a [`Command`] that runs it on `entity`.
    #[inline]
    fn with_entity(self, entity: Entity) -> impl Command
    where
        Self: Sized,
    {
        move |world: &mut World| {
            let entity = world.get_entity_mut(entity)?;
            self.apply(entity).into_result()
        }
    }
}

/// An error that occurs when running an [`EntityCommand`] on a specific entity.
#[derive(thiserror::Error, Debug)]
pub enum EntityCommandError<E> {
    /// The entity this [`EntityCommand`] tried to run on could not be fetched.
    #[error(transparent)]
    EntityFetchError(#[from] EntityNotSpawnedError),
    /// An error that occurred while running the [`EntityCommand`].
    #[error("{0}")]
    CommandFailed(E),
}

impl<Out, F> EntityCommand for F
where
    F: FnOnce(EntityWorldMut) -> Out + Send + 'static,
    Out: EntityCommandOutput,
{
    type Out = Out;

    fn apply(self, entity: EntityWorldMut) -> Self::Out {
        self(entity)
    }
}

impl<Out, F> EntityCommand for Arc<F>
where
    F: Fn(EntityWorldMut) -> Out + Send + Sync + ?Sized + 'static,
    Out: EntityCommandOutput + 'static,
{
    type Out = Out;

    fn apply(self, entity: EntityWorldMut) -> Self::Out {
        self(entity)
    }
}

/// Adds the components in a [`Bundle`] to an entity.
pub fn insert(bundle: impl Bundle, mode: InsertMode) -> impl EntityCommand {
    move |mut entity: EntityWorldMut| {
        move_as_ptr!(bundle);
        entity.insert_with_mode(bundle, mode, RelationshipHookMode::Run);
    }
}

/// Adds a dynamic component to an entity.
///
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
        // SAFETY:
        // - `component_id` safety is ensured by the caller
        // - `ptr` is valid within the `make` block
        OwningPtr::make(value, |ptr| unsafe {
            entity.insert_by_id_with_mode(component_id, ptr, mode, RelationshipHookMode::Run);
        });
    }
}

/// Adds the component returned by `component_fn`, which only runs if the component is actually inserted.
pub fn insert_with<T: Component, F>(component_fn: F, mode: InsertMode) -> impl EntityCommand
where
    F: FnOnce() -> T + Send + 'static,
{
    move |mut entity: EntityWorldMut| {
        if !(mode == InsertMode::Keep && entity.contains::<T>()) {
            let bundle = component_fn();
            move_as_ptr!(bundle);
            entity.insert_with_mode(bundle, mode, RelationshipHookMode::Run);
        }
    }
}

/// Removes the components in a [`Bundle`] from an entity.
pub fn remove<T: Bundle>() -> impl EntityCommand {
    move |mut entity: EntityWorldMut| {
        entity.remove::<T>();
    }
}

/// Removes a dynamic component from an entity.
pub fn remove_by_id(component_id: ComponentId) -> impl EntityCommand {
    move |mut entity: EntityWorldMut| {
        entity.remove_by_id(component_id);
    }
}

/// Removes all components from an entity.
pub fn clear() -> impl EntityCommand {
    move |mut entity: EntityWorldMut| {
        entity.clear();
    }
}

/// Removes all components from an entity except those in the given [`Bundle`].
pub fn retain<T: Bundle>() -> impl EntityCommand {
    move |mut entity: EntityWorldMut| {
        entity.retain::<T>();
    }
}

/// Despawns an entity (and its descendants for despawning relationship targets such as `Children`).
pub fn despawn() -> impl EntityCommand {
    move |entity: EntityWorldMut| {
        entity.despawn();
    }
}
