pub mod command;
pub mod entity_command;

use anvil_ecs_macros::SystemParam;
use anvil_ptr::move_as_ptr;
pub use command::Command;
pub use entity_command::EntityCommand;

use core::marker::PhantomData;

use crate::{
    bundle::{Bundle, InsertMode},
    change_detection::Mut,
    component::{Component, ComponentId, Mutable},
    entity::{Entities, Entity, EntityAllocator, InvalidEntityError},
    error::{EngineError, ErrorContext, warn},
    event::{EntityEvent, Event},
    message::Message,
    observer::IntoObserver,
    resource::Resource,
    schedule::ScheduleLabel,
    system::{Deferred, IntoSystem, SystemInput},
    world::{CommandQueue, EntityWorldMut, FromWorld, World},
};

/// A [`Command`] queue to perform structural changes to the [`World`]; queued commands are applied in sequence
/// when [`ApplyDeferred`](crate::schedule::ApplyDeferred) runs.
///
/// A [`Command`] may return a [`Result`](crate::error::Result), passed to the fallback error handler (panics by
/// default, see [`FallbackErrorHandler`](crate::error::FallbackErrorHandler)) unless queued with
/// [`Commands::queue_handled`] or [`Commands::queue_silenced`].
#[derive(SystemParam)]
pub struct Commands<'w, 's> {
    // Must not be exposed as `&mut`: `apply()` could run commands before `World::command_queue_start`.
    queue: Deferred<'s, CommandQueue>,
    entities: &'w Entities,
    allocator: &'w EntityAllocator,
}

// SAFETY: All commands [`Command`] implement [`Send`]
unsafe impl Send for Commands<'_, '_> {}

// SAFETY: `Commands` never gives access to the inner commands.
unsafe impl Sync for Commands<'_, '_> {}

impl<'w, 's> Commands<'w, 's> {
    /// Returns a new `Commands` instance from a [`CommandQueue`] and a [`World`].
    pub fn new(queue: &'s mut CommandQueue, world: &'w World) -> Self {
        Self::new_from_entities(queue, &world.entity_allocator, &world.entities)
    }

    /// Returns a new `Commands` instance from a [`CommandQueue`] and an [`Entities`] reference.
    pub fn new_from_entities(
        queue: &'s mut CommandQueue,
        allocator: &'w EntityAllocator,
        entities: &'w Entities,
    ) -> Self {
        Self {
            queue: Deferred(queue),
            allocator,
            entities,
        }
    }

    /// Returns a [`Commands`] with a smaller lifetime.
    pub fn reborrow(&mut self) -> Commands<'w, '_> {
        Commands {
            queue: self.queue.reborrow(),
            allocator: self.allocator,
            entities: self.entities,
        }
    }

    /// Take all commands from `other` and append them to `self`, leaving `other` empty.
    pub fn append(&mut self, other: &mut CommandQueue) {
        self.queue.bytes.append(&mut other.bytes);
    }

    /// Spawns a new empty [`Entity`] and returns its [`EntityCommands`].
    pub fn spawn_empty(&mut self) -> EntityCommands<'_> {
        let entity = self.allocator.alloc();
        self.queue(move |world: &mut World| world.spawn_empty_at(entity).map(|_| ()));
        self.entity(entity)
    }

    /// Spawns a new [`Entity`] with the given components and returns its [`EntityCommands`].
    pub fn spawn<T: Bundle>(&mut self, bundle: T) -> EntityCommands<'_> {
        let entity = self.allocator.alloc();
        self.queue(move |world: &mut World| {
            move_as_ptr!(bundle);
            world.spawn_at(entity, bundle).map(|_| ())
        });
        self.entity(entity)
    }

    /// Returns the [`EntityCommands`] for the given [`Entity`]; the commands fail if it is despawned before they run.
    #[inline]
    pub fn entity(&mut self, entity: Entity) -> EntityCommands<'_> {
        EntityCommands {
            entity,
            commands: self.reborrow(),
        }
    }

    /// Returns the [`EntityCommands`] for the [`Entity`] if it is valid (it need not be spawned yet).
    ///
    /// # Errors
    ///
    /// Returns [`InvalidEntityError`] if the requested entity does not exist.
    #[inline]
    pub fn get_entity(&mut self, entity: Entity) -> Result<EntityCommands<'_>, InvalidEntityError> {
        let _location = self.entities.get(entity)?;
        Ok(EntityCommands {
            entity,
            commands: self.reborrow(),
        })
    }

    /// Pushes a [`Command`] (a struct implementing it, or a closure `FnOnce(&mut World)`) to the queue; an error
    /// result goes to the [fallback error handler](crate::error::FallbackErrorHandler).
    pub fn queue(&mut self, command: impl Command) {
        self.queue_internal(command.handle_error());
    }

    /// Pushes a [`Command`] to the queue; an error result goes to the given `error_handler`.
    pub fn queue_handled(
        &mut self,
        command: impl Command,
        error_handler: impl FnOnce(EngineError, ErrorContext) + Send + 'static,
    ) {
        self.queue_internal(command.handle_error_with(error_handler));
    }

    /// Pushes a generic [`Command`] to the queue like [`Commands::queue_handled`], but instead silently ignores any errors.
    pub fn queue_silenced(&mut self, command: impl Command) {
        self.queue_internal(command.ignore_error());
    }

    fn queue_internal(&mut self, command: impl Command<Out = ()>) {
        self.queue.push(command);
    }

    /// Inserts a [`Resource`] created with [`FromWorld`], unless it already exists when the command is applied.
    pub fn init_resource<R: Resource + FromWorld>(&mut self) {
        self.queue(command::init_resource::<R>());
    }

    /// Inserts a [`Resource`] into the [`World`], overwriting any previous value.
    pub fn insert_resource<R: Resource>(&mut self, resource: R) {
        self.queue(command::insert_resource(resource));
    }

    /// Removes the [`Resource`] `R` if it exists when the command is applied.
    pub fn remove_resource<R: Resource>(&mut self) {
        self.queue(command::remove_resource::<R>());
    }

    /// Runs `system` with `input` when the command is applied; see [`command::run_system_cached_with`].
    pub fn run_system_cached_with<I, M, S>(&mut self, system: S, input: I::Inner<'static>)
    where
        I: SystemInput + Send + 'static,
        I::Inner<'static>: Send,
        M: 'static,
        S: IntoSystem<I, (), M> + Send + 'static,
    {
        self.queue(command::run_system_cached_with(system, input));
    }

    /// Triggers the given [`Event`], which will run any [`Observer`]s watching for it.
    ///
    /// [`Observer`]: crate::observer::Observer
    pub fn trigger<'a>(&mut self, event: impl Event<Trigger<'a>: Default>) {
        self.queue(command::trigger(event));
    }

    /// Spawns an [`Observer`](crate::observer::Observer) and returns the [`EntityCommands`] associated
    /// with the entity that stores the observer.
    ///
    /// `observer` can be any system whose first parameter is [`On`].
    ///
    /// # Panics
    ///
    /// Panics if the given system is an exclusive system.
    ///
    /// [`On`]: crate::observer::On
    pub fn add_observer<M>(&mut self, observer: impl IntoObserver<M>) -> EntityCommands<'_> {
        self.spawn(observer.into_observer())
    }

    /// Writes a [`Message`]; exclusive world access, so prefer a [`MessageWriter`](crate::message::MessageWriter) when frequent.
    pub fn write_message<M: Message>(&mut self, message: M) -> &mut Self {
        self.queue(command::write_message(message));
        self
    }

    /// Runs the schedule for the given [`ScheduleLabel`]; a missing schedule is logged at `warn` level.
    pub fn run_schedule(&mut self, label: impl ScheduleLabel) {
        self.queue(command::run_schedule(label).handle_error_with(warn));
    }
}

/// Deferred commands that modify an [`Entity`]. Each checks at execution time that the entity exists and errors if
/// it does not; error handling works as for [`Commands`].
pub struct EntityCommands<'a> {
    pub(crate) entity: Entity,
    pub(crate) commands: Commands<'a, 'a>,
}

impl<'a> EntityCommands<'a> {
    /// Returns the [`Entity`] id of the entity.
    #[inline]
    #[must_use = "Omit the .id() call if you do not need to store the `Entity` identifier."]
    pub fn id(&self) -> Entity {
        self.entity
    }

    /// Returns an [`EntityCommands`] with a smaller lifetime.
    pub fn reborrow(&mut self) -> EntityCommands<'_> {
        EntityCommands {
            entity: self.entity,
            commands: self.commands.reborrow(),
        }
    }

    /// Gets an [`EntityEntryCommands`] for the [`Component`] `T`, to modify it or insert it if absent.
    pub fn entry<T: Component>(&mut self) -> EntityEntryCommands<'_, T> {
        EntityEntryCommands {
            entity_commands: self.reborrow(),
            marker: PhantomData,
        }
    }

    /// Adds a [`Bundle`] of components to the entity, overwriting existing values of the same components.
    pub fn insert(&mut self, bundle: impl Bundle) -> &mut Self {
        self.queue(entity_command::insert(bundle, InsertMode::Replace))
    }

    /// Like [`insert`](Self::insert), but keeps the old value of a component the entity already has.
    pub fn insert_if_new(&mut self, bundle: impl Bundle) -> &mut Self {
        self.queue(entity_command::insert(bundle, InsertMode::Keep))
    }

    /// Adds a dynamic [`Component`] to the entity, overwriting an existing value.
    ///
    /// # Safety
    ///
    /// - [`ComponentId`] must be from the same world as `self`.
    /// - `T` must have the same layout as the one passed during `component_id` creation.
    pub unsafe fn insert_by_id<T: Send + 'static>(
        &mut self,
        component_id: ComponentId,
        value: T,
    ) -> &mut Self {
        self.queue(
            // SAFETY:
            // - `ComponentId` safety is ensured by the caller.
            // - `T` safety is ensured by the caller.
            unsafe { entity_command::insert_by_id(component_id, value, InsertMode::Replace) },
        )
    }

    /// Like [`insert`](Self::insert), but ignores the error if the entity does not exist.
    pub fn try_insert(&mut self, bundle: impl Bundle) -> &mut Self {
        self.queue_silenced(entity_command::insert(bundle, InsertMode::Replace))
    }

    /// Like [`insert_if_new`](Self::insert_if_new), but ignores the error if the entity does not exist.
    pub fn try_insert_if_new(&mut self, bundle: impl Bundle) -> &mut Self {
        self.queue_silenced(entity_command::insert(bundle, InsertMode::Keep))
    }

    /// Removes the components of a [`Bundle`] the entity has; warns if the entity does not exist.
    pub fn remove<B: Bundle>(&mut self) -> &mut Self {
        self.queue_handled(entity_command::remove::<B>(), warn)
    }

    /// Like [`remove`](Self::remove), but silent if the entity does not exist.
    pub fn try_remove<B: Bundle>(&mut self) -> &mut Self {
        self.queue_silenced(entity_command::remove::<B>())
    }

    /// Removes a dynamic [`Component`] from the entity if it exists.
    ///
    /// # Panics
    ///
    /// Panics if the provided [`ComponentId`] does not exist in the [`World`].
    pub fn remove_by_id(&mut self, component_id: ComponentId) -> &mut Self {
        self.queue(entity_command::remove_by_id(component_id))
    }

    /// Removes all components associated with the entity.
    pub fn clear(&mut self) -> &mut Self {
        self.queue(entity_command::clear())
    }

    /// Despawns the entity (and its descendants for despawning [`RelationshipTarget`](crate::relationship::RelationshipTarget)s such as
    /// [`Children`](crate::hierarchy::Children)); warns if it does not exist.
    pub fn despawn(&mut self) {
        self.queue_handled(entity_command::despawn(), warn);
    }

    /// Like [`despawn`](Self::despawn), but silent if the entity does not exist.
    pub fn try_despawn(&mut self) {
        self.queue_silenced(entity_command::despawn());
    }

    /// Pushes an [`EntityCommand`] (a struct implementing it, or a closure on [`EntityWorldMut`]) to run on this
    /// entity; errors go to the [fallback error handler](crate::error::FallbackErrorHandler).
    pub fn queue(&mut self, command: impl EntityCommand) -> &mut Self {
        self.commands.queue(command.with_entity(self.entity));
        self
    }

    /// Like [`queue`](Self::queue), with a custom `error_handler`.
    pub fn queue_handled(
        &mut self,
        command: impl EntityCommand,
        error_handler: impl FnOnce(EngineError, ErrorContext) + Send + 'static,
    ) -> &mut Self {
        self.commands
            .queue_handled(command.with_entity(self.entity), error_handler);
        self
    }

    /// Like [`queue`](Self::queue), but ignores any error.
    pub fn queue_silenced(&mut self, command: impl EntityCommand) -> &mut Self {
        self.commands
            .queue_silenced(command.with_entity(self.entity));
        self
    }

    /// Removes all components except the given [`Bundle`] from the entity.
    pub fn retain<B: Bundle>(&mut self) -> &mut Self {
        self.queue(entity_command::retain::<B>())
    }

    /// Returns the underlying [`Commands`].
    pub fn commands(&mut self) -> Commands<'_, '_> {
        self.commands.reborrow()
    }

    /// Returns a mutable reference to the underlying [`Commands`].
    pub fn commands_mut(&mut self) -> &mut Commands<'a, 'a> {
        &mut self.commands
    }

    /// Triggers the [`EntityEvent`] returned by `event_fn` for this entity.
    pub fn trigger<'t, E: EntityEvent<Trigger<'t>: Default>>(
        &mut self,
        event_fn: impl FnOnce(Entity) -> E,
    ) -> &mut Self {
        let event = (event_fn)(self.entity);
        self.commands.trigger(event);
        self
    }
}

/// A wrapper around [`EntityCommands`] with convenience methods for working with a specified component type.
pub struct EntityEntryCommands<'a, T> {
    entity_commands: EntityCommands<'a>,
    marker: PhantomData<T>,
}

impl<'a, T: Component<Mutability = Mutable>> EntityEntryCommands<'a, T> {
    /// Modify the component `T` if it exists, using the function `modify`.
    pub fn and_modify(&mut self, modify: impl FnOnce(Mut<T>) + Send + Sync + 'static) -> &mut Self {
        self.entity_commands
            .queue(move |mut entity: EntityWorldMut| {
                if let Some(value) = entity.get_mut() {
                    modify(value);
                }
            });
        self
    }
}

impl<'a, T: Component> EntityEntryCommands<'a, T> {
    /// Returns an [`EntityEntryCommands`] with a smaller lifetime.
    pub fn reborrow(&mut self) -> EntityEntryCommands<'_, T> {
        EntityEntryCommands {
            entity_commands: self.entity_commands.reborrow(),
            marker: PhantomData,
        }
    }

    /// Inserts `default` if `T` is not already present.
    pub fn or_insert(&mut self, default: T) -> &mut Self {
        self.entity_commands.insert_if_new(default);
        self
    }

    /// Inserts the value returned from `default` if `T` is not already present (`default` only runs then).
    pub fn or_insert_with<F>(&mut self, default: F) -> &mut Self
    where
        F: FnOnce() -> T + Send + 'static,
    {
        self.entity_commands
            .queue(entity_command::insert_with(default, InsertMode::Keep));
        self
    }

    /// Inserts `T::default()` if `T` is not already present (it only runs then).
    pub fn or_default(&mut self) -> &mut Self
    where
        T: Default,
    {
        self.or_insert_with(T::default)
    }

    /// Returns the [`EntityCommands`] this entry came from, to keep chaining.
    pub fn entity(&mut self) -> EntityCommands<'_> {
        self.entity_commands.reborrow()
    }
}
