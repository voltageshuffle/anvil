//! Defines the [`World`] and APIs for accessing it directly.

pub(crate) mod command_queue;
mod deferred_world;
mod entity_access;
mod entity_fetch;
mod identifier;

pub mod error;
pub mod unsafe_world_cell;

pub use crate::{
    change_detection::{CHECK_TICK_THRESHOLD, Mut, Ref},
    world::command_queue::CommandQueue,
};
pub use deferred_world::DeferredWorld;
pub use entity_access::{EntityMut, EntityRef, EntityWorldMut};
pub use entity_fetch::EntityFetcher;
pub use identifier::WorldId;

use self::entity_fetch::fetch_ref;
use crate::{
    archetype::{ARCHETYPE_CREATED, ArchetypeCreated, Archetypes},
    bundle::{Bundle, BundleId, BundleInserter, BundleSpawner, Bundles, DynamicBundle, InsertMode},
    change_detection::{CheckChangeTicks, ComponentTicksMut, MutUntyped, Tick},
    component::{
        Component, ComponentId, ComponentIds, Components, ComponentsRegistrator, Mutable,
        RequiredComponentsError,
    },
    entity::{Entities, Entity, EntityAllocator, EntityNotSpawnedError, SpawnError},
    error::{ErrorHandler, FallbackErrorHandler},
    lifecycle::{
        ADD, AddEvent, DESPAWN, DISCARD, DespawnEvent, DiscardEvent, INSERT, InsertEvent, REMOVE,
        RemoveEvent, RemovedComponentMessages,
    },
    message::{Message, Messages},
    observer::Observers,
    query::{QueryData, QueryFilter, QueryState},
    relationship::RelationshipHookMode,
    resource::{IS_RESOURCE, IsResource, Resource, ResourceEntities},
    schedule::{Schedule, ScheduleLabel, Schedules},
    storage::Storages,
    system::Commands,
    world::{
        command_queue::CommandQueueRunner,
        error::{EntityDespawnError, TryRunScheduleError},
    },
};
use alloc::collections::VecDeque;
use anvil_base::{
    cell::SyncUnsafeCell,
    sync::atomic::{AtomicU32, Ordering},
};
use anvil_ptr::{MovingPtr, OwningPtr, move_as_ptr};
use anvil_utils::prelude::DebugName;
use core::{any::TypeId, fmt, mem::ManuallyDrop};
use log::warn;
use unsafe_world_cell::UnsafeWorldCell;

/// Stores and exposes operations on [entities](Entity), [components](Component), resources and
/// their metadata. Resources are unique instances of a type stored on an entity of their own;
/// non-send resources live outside the ECS and are main-thread only.
///
/// Use [`World::resource_scope`] or [`SystemState`](crate::system::SystemState) to mutate different
/// parts of the world simultaneously.
pub struct World {
    id: WorldId,
    pub(crate) entities: Entities,
    pub(crate) entity_allocator: EntityAllocator,
    pub(crate) components: Components,
    pub(crate) component_ids: ComponentIds,
    pub(crate) resource_entities: ResourceEntities,
    pub(crate) archetypes: Archetypes,
    pub(crate) storages: Storages,
    pub(crate) bundles: Bundles,
    pub(crate) observers: Observers,
    pub(crate) removed_components: RemovedComponentMessages,
    pub(crate) change_tick: AtomicU32,
    pub(crate) last_change_tick: Tick,
    pub(crate) last_check_tick: Tick,
    pub(crate) last_trigger_id: u32,
    /// The byte index in [`Self::command_queue`] at which unapplied command start.
    ///
    /// This is nonzero while running commands to allow the same buffer to be shared by nested commands.
    command_queue_start: usize,
    /// The world's command queue.
    ///
    /// This is stored inside a [`SyncUnsafeCell`] to allow mutable access to
    /// commands from an [`UnsafeWorldCell`] without being invalidated by `&World`
    /// references used for metadata.
    ///
    /// This must not be exposed as a `&mut` to untrusted code,
    /// as calling `apply()` on it could execute commands before [`Self::command_queue_start`].
    command_queue: SyncUnsafeCell<CommandQueue>,
}

impl Default for World {
    fn default() -> Self {
        let mut world = Self {
            id: WorldId::new(),
            entities: Entities::new(),
            entity_allocator: EntityAllocator::default(),
            components: Default::default(),
            resource_entities: Default::default(),
            archetypes: Archetypes::new(),
            storages: Default::default(),
            bundles: Default::default(),
            observers: Observers::default(),
            removed_components: Default::default(),
            // Default value is `1`, and `last_change_tick`s default to `0`, such that changes
            // are detected on first system runs and for direct world queries.
            change_tick: AtomicU32::new(1),
            last_change_tick: Tick::new(0),
            last_check_tick: Tick::new(0),
            last_trigger_id: 0,
            command_queue_start: 0,
            command_queue: SyncUnsafeCell::new(CommandQueue::silent()),
            component_ids: ComponentIds::default(),
        };
        world.bootstrap();
        world
    }
}

impl World {
    /// This performs initialization that _must_ happen for every [`World`] immediately upon creation (such as claiming specific component ids).
    /// This _must_ be run as part of constructing a [`World`], before it is returned to the caller.
    #[inline]
    fn bootstrap(&mut self) {
        // The order that we register these events is vital to ensure that the constants are correct!
        let on_add = self.register_event_key::<AddEvent>();
        assert_eq!(ADD, on_add);

        let on_insert = self.register_event_key::<InsertEvent>();
        assert_eq!(INSERT, on_insert);

        let on_discard = self.register_event_key::<DiscardEvent>();
        assert_eq!(DISCARD, on_discard);

        let on_remove = self.register_event_key::<RemoveEvent>();
        assert_eq!(REMOVE, on_remove);

        let on_despawn = self.register_event_key::<DespawnEvent>();
        assert_eq!(DESPAWN, on_despawn);

        let is_resource = self.register_component::<IsResource>();
        assert_eq!(IS_RESOURCE, is_resource);

        let archetype_created = self.register_event_key::<ArchetypeCreated>();
        assert_eq!(ARCHETYPE_CREATED, archetype_created);
    }
    /// Creates a new empty [`World`].
    #[inline]
    pub fn new() -> World {
        World::default()
    }

    /// Retrieves this [`World`]'s unique ID
    #[inline]
    pub fn id(&self) -> WorldId {
        self.id
    }

    /// Creates a new [`UnsafeWorldCell`] view with complete read+write access.
    #[inline]
    pub fn as_unsafe_world_cell(&mut self) -> UnsafeWorldCell<'_> {
        UnsafeWorldCell::new_mutable(self)
    }

    /// Creates a new [`UnsafeWorldCell`] view with only read access to everything.
    #[inline]
    pub fn as_unsafe_world_cell_readonly(&self) -> UnsafeWorldCell<'_> {
        UnsafeWorldCell::new_readonly(self)
    }

    /// Retrieves this world's [`Entities`] collection.
    #[inline]
    pub fn entities(&self) -> &Entities {
        &self.entities
    }

    /// Retrieves this world's [`EntityAllocator`] collection.
    #[inline]
    pub fn entity_allocator(&self) -> &EntityAllocator {
        &self.entity_allocator
    }

    /// Retrieves the number of [`Entities`] in the world.
    ///
    /// This is helpful as a diagnostic, but it can also be used effectively in tests.
    #[inline]
    pub fn entity_count(&self) -> u32 {
        self.entities.count_spawned()
    }

    /// Retrieves this world's [`Archetypes`] collection.
    #[inline]
    pub fn archetypes(&self) -> &Archetypes {
        &self.archetypes
    }

    /// Retrieves this world's [`Components`] collection.
    #[inline]
    pub fn components(&self) -> &Components {
        &self.components
    }

    /// Retrieves this world's [`ResourceEntities`].
    #[inline]
    pub fn resource_entities(&self) -> &ResourceEntities {
        &self.resource_entities
    }

    /// Prepares a [`ComponentsRegistrator`] for the world.
    #[inline]
    pub fn components_registrator(&mut self) -> ComponentsRegistrator<'_> {
        // SAFETY: These are from the same world.
        unsafe { ComponentsRegistrator::new(&mut self.components, &mut self.component_ids) }
    }

    /// Retrieves this world's [`Storages`] collection.
    #[inline]
    pub fn storages(&self) -> &Storages {
        &self.storages
    }

    /// Retrieves this world's [`Bundles`] collection.
    #[inline]
    pub fn bundles(&self) -> &Bundles {
        &self.bundles
    }

    /// Retrieves this world's [`RemovedComponentMessages`] collection
    #[inline]
    pub fn removed_components(&self) -> &RemovedComponentMessages {
        &self.removed_components
    }

    /// Retrieves this world's [`Observers`] list
    #[inline]
    pub fn observers(&self) -> &Observers {
        &self.observers
    }

    /// Creates a new [`Commands`] instance that writes to the world's command queue
    /// Use [`World::flush`] to apply all queued commands
    #[inline]
    pub fn commands(&mut self) -> Commands<'_, '_> {
        Commands::new_from_entities(
            self.command_queue.get_mut(),
            &self.entity_allocator,
            &self.entities,
        )
    }

    /// Registers a new [`Component`] type and returns the [`ComponentId`] created for it.
    ///
    /// # Usage Notes
    /// In most cases, you don't need to call this method directly since component registration
    /// happens automatically during system initialization.
    #[doc(alias = "register_resource")]
    pub fn register_component<T: Component>(&mut self) -> ComponentId {
        // This is a hot path, so return early to avoid the `Vec::new` in `ComponentsRegistrator`
        if let Some(id) = self.component_id::<T>() {
            return id;
        }

        self.components_registrator().register_component::<T>()
    }

    /// Registers `R` as a required component for `T`: when `T` is added to an entity, `R` is added
    /// with `R::default()` unless already provided. Must happen before `T` is first inserted.
    ///
    /// # Panics
    ///
    /// Panics if `R` is already a direct requirement of `T`, or if `T` has ever been added to an
    /// entity.
    pub fn register_required_components<T: Component, R: Component + Default>(&mut self) {
        let requiree = self.register_component::<T>();

        // Archetype edges are not updated when required components are added, so this is rejected.
        if !self.archetypes().component_index().get(requiree).is_empty() {
            panic!("{}", RequiredComponentsError::ArchetypeExists(requiree));
        }

        let required = self.register_component::<R>();

        // SAFETY: We just created the `required` and `requiree` components.
        unsafe {
            self.components
                .register_required_components::<R>(requiree, required, R::default)
        }
        .unwrap();
    }

    /// The [`ComponentId`] of `T` in this world, or [`None`] if `T` was not registered yet.
    #[inline]
    pub fn component_id<T: Component>(&self) -> Option<ComponentId> {
        self.components.component_id::<T>()
    }

    /// Returns an [`EntityRef`] for `entity`.
    ///
    /// # Panics
    ///
    /// If the entity does not exist; see [`World::get_entity`].
    #[inline]
    pub fn entity(&self, entity: Entity) -> EntityRef<'_> {
        match self.get_entity(entity) {
            Ok(res) => res,
            Err(err) => panic!("{err}"),
        }
    }

    /// Returns an [`EntityWorldMut`] for `entity`.
    ///
    /// # Panics
    ///
    /// If the entity does not exist; see [`World::get_entity_mut`].
    #[inline]
    pub fn entity_mut(&mut self, entity: Entity) -> EntityWorldMut<'_> {
        #[inline(never)]
        #[cold]
        fn panic_on_err(e: EntityNotSpawnedError) -> ! {
            panic!("{e}");
        }

        match self.get_entity_mut(entity) {
            Ok(fetched) => fetched,
            Err(e) => panic_on_err(e),
        }
    }

    /// Returns an [`EntityRef`] for `entity`, or an [`EntityNotSpawnedError`] if it does not exist.
    #[inline]
    pub fn get_entity(&self, entity: Entity) -> Result<EntityRef<'_>, EntityNotSpawnedError> {
        let cell = self.as_unsafe_world_cell_readonly();
        // SAFETY: `&self` gives read access to the entire world, and prevents mutable access.
        unsafe { fetch_ref(cell, entity) }
    }

    /// Returns an [`EntityWorldMut`] for `entity`, or an [`EntityNotSpawnedError`] if it does not exist.
    #[inline]
    pub fn get_entity_mut(
        &mut self,
        entity: Entity,
    ) -> Result<EntityWorldMut<'_>, EntityNotSpawnedError> {
        let location = self.entities.get_spawned(entity)?;
        // SAFETY: location was fetched from this world's `Entities`.
        Ok(unsafe { EntityWorldMut::new(self, entity, Some(location)) })
    }

    /// Simultaneously provides access to entity data and a command queue, which will be applied
    /// when the world is next flushed. See [`DeferredWorld::entities_and_commands`] for the deferred version.
    pub fn entities_and_commands(&mut self) -> (EntityFetcher<'_>, Commands<'_, '_>) {
        let cell = self.as_unsafe_world_cell();
        // SAFETY: `&mut self` gives mutable access to the entire world, and prevents simultaneous access.
        let fetcher = unsafe { EntityFetcher::new(cell) };
        // SAFETY:
        // - `&mut self` gives mutable access to the entire world, and prevents simultaneous access.
        // - Command queue access does not conflict with entity access.
        let commands = unsafe { cell.commands() };

        (fetcher, commands)
    }

    pub(crate) fn spawn_at<B: Bundle>(
        &mut self,
        entity: Entity,
        bundle: MovingPtr<'_, B>,
    ) -> Result<EntityWorldMut<'_>, SpawnError> {
        self.entities.check_can_spawn_at(entity)?;
        Ok(self.spawn_at_unchecked(entity, bundle))
    }

    /// Spawns `bundle` on `entity`; panics if the entity index is already constructed.
    pub(crate) fn spawn_at_unchecked<B: Bundle>(
        &mut self,
        entity: Entity,
        bundle: MovingPtr<'_, B>,
    ) -> EntityWorldMut<'_> {
        let change_tick = self.change_tick();
        let mut bundle_spawner = BundleSpawner::new::<B>(self, change_tick);
        let (bundle, entity_location) = bundle.partial_move(|bundle| {
            // SAFETY:
            // - `B` matches `bundle_spawner`'s type
            // -  `entity` is allocated but non-existent
            // - `B::Effect` is unconstrained, and `B::apply_effect` is called exactly once on the bundle after this call.
            // - This function ensures that the value pointed to by `bundle` must not be accessed for anything afterwards by consuming
            //   the `MovingPtr`. The value is otherwise only used to call `apply_effect` within this function, and the safety invariants
            //   of `DynamicBundle` ensure that only the elements that have not been moved out of by this call are accessed.
            unsafe { bundle_spawner.spawn_at::<B>(entity, bundle) }
        });

        let mut entity_location = Some(entity_location);

        if !self.command_queue_is_empty() {
            self.flush();
            entity_location = self.entities().get_spawned(entity).ok();
        }

        // SAFETY: The entity and location started as valid.
        // If they were changed by commands, the location was updated to match.
        let mut entity = unsafe { EntityWorldMut::new(self, entity, entity_location) };
        // SAFETY:
        // - This is called exactly once after `get_components` has been called in `spawn_non_existent`.
        // - `bundle` had it's `get_components` function called exactly once inside `spawn_non_existent`.
        unsafe { B::apply_effect(bundle, &mut entity) };
        entity
    }

    pub(crate) fn spawn_empty_at(
        &mut self,
        entity: Entity,
    ) -> Result<EntityWorldMut<'_>, SpawnError> {
        self.entities.check_can_spawn_at(entity)?;
        Ok(self.spawn_empty_at_unchecked(entity))
    }

    /// [`spawn_at_unchecked`](Self::spawn_at_unchecked) for the empty bundle.
    pub(crate) fn spawn_empty_at_unchecked(&mut self, entity: Entity) -> EntityWorldMut<'_> {
        // SAFETY: Locations are immediately made valid
        unsafe {
            let archetype = self.archetypes.empty_mut();
            // PERF: consider avoiding allocating entities in the empty archetype unless needed
            let table_row = self.storages.tables[archetype.table_id()].allocate(entity);
            // SAFETY: no components are allocated by archetype.allocate() because the archetype is
            // empty
            let location = archetype.allocate(entity, table_row);
            let was_at = self.entities.set_location(entity.index(), Some(location));
            assert!(
                was_at.is_none(),
                "Attempting to construct an empty entity, but it was already constructed."
            );

            EntityWorldMut::new(self, entity, Some(location))
        }
    }

    /// Spawns a new [`Entity`] with a given [`Bundle`] of [components](`Component`) and returns
    /// a corresponding [`EntityWorldMut`], which can be used to add components to the entity or
    /// retrieve its id.
    pub fn spawn<B: Bundle>(&mut self, bundle: B) -> EntityWorldMut<'_> {
        move_as_ptr!(bundle);
        self.spawn_ptr(bundle)
    }

    pub(crate) fn spawn_ptr<B: Bundle>(&mut self, bundle: MovingPtr<'_, B>) -> EntityWorldMut<'_> {
        let entity = self.entity_allocator.alloc();
        // This was just spawned from null, so it shouldn't panic.
        self.spawn_at_unchecked(entity, bundle)
    }

    /// Spawns an [`Entity`] with no components.
    pub fn spawn_empty(&mut self) -> EntityWorldMut<'_> {
        let entity = self.entity_allocator.alloc();
        // This was just spawned from null, so it shouldn't panic.
        self.spawn_empty_at_unchecked(entity)
    }

    /// Iterates every spawned entity, resource entities included.
    pub fn iter_entities(&self) -> impl Iterator<Item = EntityRef<'_>> + '_ {
        self.archetypes
            .archetypes
            .iter()
            .flat_map(|archetype| archetype.entities())
            .map(|e| self.entity(e.id()))
    }

    /// Retrieves a reference to the given `entity`'s [`Component`] of the given type.
    /// Returns `None` if the `entity` does not have a [`Component`] of the given type.
    #[inline]
    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        self.get_entity(entity).ok()?.get()
    }

    /// Retrieves a mutable reference to the given `entity`'s [`Component`] of the given type.
    /// Returns `None` if the `entity` does not have a [`Component`] of the given type.
    #[inline]
    pub fn get_mut<T: Component<Mutability = Mutable>>(
        &mut self,
        entity: Entity,
    ) -> Option<Mut<'_, T>> {
        self.get_entity_mut(entity).ok()?.into_mut()
    }

    /// Despawns `entity` with all its components (and, through relationships, e.g. its
    /// [`Children`](crate::hierarchy::Children)). Returns `false` and warns if it does not exist.
    #[inline]
    pub fn despawn(&mut self, entity: Entity) -> bool {
        if let Err(error) = self.try_despawn(entity) {
            warn!("{error}");
            false
        } else {
            true
        }
    }

    #[inline]
    pub(crate) fn try_despawn(&mut self, entity: Entity) -> Result<(), EntityDespawnError> {
        match self.get_entity_mut(entity) {
            Ok(entity) => {
                entity.despawn();
                Ok(())
            }
            Err(err) => Err(EntityDespawnError(err)),
        }
    }

    pub(crate) fn despawn_no_free_no_flush(
        &mut self,
        entity: Entity,
    ) -> Result<Entity, EntityDespawnError> {
        let mut entity = self.get_entity_mut(entity).map_err(EntityDespawnError)?;
        entity.despawn_no_free_no_flush();
        Ok(entity.id())
    }

    /// [`Despawns`](Self::despawn) all entities matching a specific [`QueryFilter`] and condition.
    #[inline]
    pub fn despawn_all_where<D: QueryData, F: QueryFilter>(
        &mut self,
        mut cond: impl FnMut(D::Item<'_>) -> bool,
    ) {
        let mut query = self.query_filtered::<(Entity, D), F>();
        let mut query = query.iter_mut(self);

        let mut entities_to_despawn = VecDeque::new();

        for (entity, data) in &mut query {
            if cond(data) {
                // We want to despawn the entities backwards since we're
                // less likely to leave holes.
                entities_to_despawn.push_front(entity);
            }
        }
        // We have to explicitly drop the query to release the world borrow.
        drop(query);

        // This part of the closure does not need to be generic.
        // Compiling it once saves a bit of compile time.
        fn despawn_entities(world: &mut World, mut entities_to_despawn: VecDeque<Entity>) {
            entities_to_despawn.retain_mut(|entity| {
                // The despawn bumps the generation; the new handle is what gets freed.
                let Ok(despawned) = world.despawn_no_free_no_flush(*entity) else {
                    return false;
                };
                *entity = despawned;

                // Check if the entity wasn't already freed or reconstructed.
                matches!(world.entities.get(despawned), Ok(None))
            });

            let (head, tail) = entities_to_despawn.as_slices();

            world.entity_allocator.free_many(head);
            world.entity_allocator.free_many(tail);

            world.flush();
        }

        despawn_entities(self, entities_to_despawn);
    }

    /// Clears the removed-component tracking and advances the change tick baseline, so change
    /// detection outside systems (e.g. via [`World::get_mut()`]) starts a new round. `App::update`
    /// calls it every frame.
    pub fn clear_trackers(&mut self) {
        self.removed_components.update();
        self.last_change_tick = self.increment_change_tick();
    }

    /// Returns a [`QueryState`] for the given [`QueryData`]; keep and reuse it.
    #[inline]
    pub fn query<D: QueryData>(&mut self) -> QueryState<D, ()> {
        self.query_filtered::<D, ()>()
    }

    /// Returns a [`QueryState`] for the given filtered [`QueryData`].
    #[inline]
    pub fn query_filtered<D: QueryData, F: QueryFilter>(&mut self) -> QueryState<D, F> {
        QueryState::new(self)
    }

    /// Entities that had a `T` removed since the last call to [`World::clear_trackers`].
    pub fn removed<T: Component>(&self) -> impl Iterator<Item = Entity> + '_ {
        self.components
            .get_valid_id(TypeId::of::<T>())
            .and_then(|component_id| self.removed_components.get(component_id))
            .map(|removed| removed.iter_current_update_messages().cloned())
            .into_iter()
            .flatten()
            .map(Into::into)
    }

    fn insert_resource_if_not_exists<R: Resource>(
        &mut self,
        func: impl FnOnce(&mut World) -> R,
    ) -> (ComponentId, EntityWorldMut<'_>) {
        let resource_id = self.register_component::<R>();

        if let Some(entity) = self.resource_entities.get(resource_id) {
            let entity_ref = self.get_entity(entity).expect("ResourceCache is in sync");
            if !entity_ref.contains_id(resource_id) {
                let resource = func(self);
                move_as_ptr!(resource);
                self.entity_mut(entity).insert_with_mode(
                    resource,
                    InsertMode::Replace,
                    RelationshipHookMode::Run,
                );
            }
            return (resource_id, self.entity_mut(entity));
        }

        let resource = func(self);
        move_as_ptr!(resource);
        let entity_mut = self.spawn_ptr(resource); // ResourceCache is updated automatically
        (resource_id, entity_mut)
    }

    /// Initializes a resource with [`FromWorld::from_world`] (any [`Default`] type implements it)
    /// unless it exists, and returns its [`ComponentId`].
    #[inline]
    pub fn init_resource<R: Resource + FromWorld>(&mut self) -> ComponentId {
        self.insert_resource_if_not_exists(R::from_world).0
    }

    /// Inserts a resource, overwriting an existing one of the same type.
    #[inline]
    pub fn insert_resource<R: Resource>(&mut self, value: R) {
        let component_id = self.components_registrator().register_component::<R>();
        OwningPtr::make(value, |ptr| {
            // SAFETY: component_id was just initialized and corresponds to resource of type R.
            unsafe {
                self.insert_resource_by_id(component_id, ptr);
            }
        });
    }

    /// Initializes non-send data with [`FromWorld::from_world`] unless it exists, and returns its
    /// [`ComponentId`]. Must be called on the main thread.
    #[inline]
    pub fn init_non_send<R: 'static + FromWorld>(&mut self) -> ComponentId {
        let component_id = self.components_registrator().register_non_send::<R>();
        if self
            .storages
            .non_sends
            .get(component_id)
            .is_none_or(|data| !data.is_present())
        {
            let value = R::from_world(self);
            OwningPtr::make(value, |ptr| {
                // SAFETY: component_id was just initialized and corresponds to resource of type R.
                unsafe {
                    self.insert_non_send_by_id(component_id, ptr);
                }
            });
        }
        component_id
    }

    /// Inserts non-send data (`!Send`; systems using it run on the main thread). Panics if a value
    /// is present and this is not the thread that inserted it.
    #[inline]
    pub fn insert_non_send<R: 'static>(&mut self, value: R) {
        let component_id = self.components_registrator().register_non_send::<R>();
        OwningPtr::make(value, |ptr| {
            // SAFETY: component_id was just initialized and corresponds to the data of type R.
            unsafe {
                self.insert_non_send_by_id(component_id, ptr);
            }
        });
    }

    /// Removes the resource of type `R` and returns it, if it exists.
    #[inline]
    pub fn remove_resource<R: Resource>(&mut self) -> Option<R> {
        let resource_id = self.components.get_valid_id(TypeId::of::<R>())?;
        let entity = self.resource_entities.get(resource_id)?;
        self.get_entity_mut(entity)
            .expect("ResourceCache is in sync")
            .take::<R>()
    }

    /// Untyped [`remove_resource`](Self::remove_resource); `true` if a resource was removed.
    pub fn remove_resource_by_id(&mut self, component_id: ComponentId) -> bool {
        if let Some(entity) = self.resource_entities.get(component_id)
            && let Ok(mut entity_mut) = self.get_entity_mut(entity)
            && entity_mut.contains_id(component_id)
        {
            entity_mut.remove_by_id(component_id);
            true
        } else {
            false
        }
    }

    /// Removes non-send data of type `R` and returns it, if present. Panics if called from a
    /// thread other than the one that inserted it.
    #[inline]
    pub fn remove_non_send<R: 'static>(&mut self) -> Option<R> {
        let component_id = self.components.get_valid_id(TypeId::of::<R>())?;
        let ptr = self.storages.non_sends.get_mut(component_id)?.remove()?;
        // SAFETY: `component_id` was looked up from the type `R`.
        unsafe { Some(ptr.read::<R>()) }
    }

    /// Gets a reference to the non-send data of type `R`; panics if it does not exist.
    #[inline]
    pub fn non_send<R: 'static>(&self) -> &R {
        // SAFETY: `&self` gives read access and excludes mutable borrows of the world.
        match unsafe { self.as_unsafe_world_cell_readonly().get_non_send() } {
            Some(x) => x,
            None => panic!(
                "Requested non-send resource {} does not exist in the `World`.",
                DebugName::type_name::<R>()
            ),
        }
    }

    /// Returns `true` if a resource of type `R` exists. Otherwise returns `false`.
    #[inline]
    pub fn contains_resource<R: Resource>(&self) -> bool {
        self.components
            .get_valid_id(TypeId::of::<R>())
            .is_some_and(|component_id| self.contains_resource_by_id(component_id))
    }

    /// Every resource with its id, info and change ticks; for diagnostics.
    #[cfg(feature = "debug")]
    pub fn iter_resources(
        &self,
    ) -> impl Iterator<
        Item = (
            ComponentId,
            &crate::component::ComponentInfo,
            crate::change_detection::ComponentTicks,
        ),
    > {
        (0..self.components.len()).filter_map(|i| {
            let component_id = ComponentId::new(i);
            let entity = self.resource_entities.get(component_id)?;
            let info = self.components.get_info(component_id)?;
            let cell = self
                .as_unsafe_world_cell_readonly()
                .get_entity(entity)
                .ok()?;
            // SAFETY: `&self` gives read access to every component.
            let ticks = unsafe { cell.get_change_ticks_by_id(component_id) }?;
            Some((component_id, info, ticks))
        })
    }

    /// Returns `true` if a resource with provided `component_id` exists. Otherwise returns `false`.
    #[inline]
    pub fn contains_resource_by_id(&self, component_id: ComponentId) -> bool {
        if let Some(entity) = self.resource_entities.get(component_id)
            && let Ok(entity_ref) = self.get_entity(entity)
        {
            return entity_ref.contains_id(component_id);
        }
        false
    }

    /// Gets a reference to the resource of the given type; panics if it does not exist (see
    /// [`get_resource`](World::get_resource)).
    #[inline]
    pub fn resource<R: Resource>(&self) -> &R {
        match self.get_resource() {
            Some(x) => x,
            None => panic!(
                "Requested resource {} does not exist in the `World`.
                Did you forget to add it using `app.insert_resource` / `app.init_resource`?
                Resources are also implicitly added via `app.add_message`,
                and can be added by plugins.",
                DebugName::type_name::<R>()
            ),
        }
    }

    /// Gets a mutable reference to the resource of the given type; panics if it does not exist
    /// (see [`get_resource_mut`](World::get_resource_mut)).
    #[inline]
    pub fn resource_mut<R: Resource<Mutability = Mutable>>(&mut self) -> Mut<'_, R> {
        match self.get_resource_mut() {
            Some(x) => x,
            None => panic!(
                "Requested resource {} does not exist in the `World`.
                Did you forget to add it using `app.insert_resource` / `app.init_resource`?
                Resources are also implicitly added via `app.add_message`,
                and can be added by plugins.",
                DebugName::type_name::<R>()
            ),
        }
    }

    /// Gets a reference to the resource of the given type if it exists
    #[inline]
    pub fn get_resource<R: Resource>(&self) -> Option<&R> {
        // SAFETY:
        // - `as_unsafe_world_cell_readonly` gives permission to access everything immutably
        // - `&self` ensures nothing in world is borrowed mutably
        unsafe { self.as_unsafe_world_cell_readonly().get_resource() }
    }

    /// Gets a mutable reference to the resource of the given type if it exists
    #[inline]
    pub fn get_resource_mut<R: Resource<Mutability = Mutable>>(&mut self) -> Option<Mut<'_, R>> {
        // SAFETY:
        // - `as_unsafe_world_cell` gives permission to access everything mutably
        // - `&mut self` ensures nothing in world is borrowed
        unsafe { self.as_unsafe_world_cell().get_resource_mut() }
    }

    /// Gets a mutable reference to the resource of type `T` if it exists,
    /// otherwise initializes the resource by calling its [`FromWorld`]
    /// implementation.
    pub fn get_resource_or_init<R: Resource<Mutability = Mutable> + FromWorld>(
        &mut self,
    ) -> Mut<'_, R> {
        let (_, entity) = self.insert_resource_if_not_exists(R::from_world);
        entity.into_mut::<R>().expect("Resource must exist")
    }

    /// Temporarily removes resource `R`, runs `f` with it and the rest of the [`World`], then
    /// re-adds it (also with `SystemState` for more complex access patterns). Panics if `R` does
    /// not exist.
    pub fn resource_scope<R: Resource, U>(&mut self, f: impl FnOnce(&mut World, Mut<R>) -> U) -> U {
        self.try_resource_scope(f)
            .unwrap_or_else(|| panic!("resource does not exist: {}", DebugName::type_name::<R>()))
    }

    /// [`resource_scope`](Self::resource_scope) returning `None` if `R` does not exist.
    pub fn try_resource_scope<R: Resource, U>(
        &mut self,
        f: impl FnOnce(&mut World, Mut<R>) -> U,
    ) -> Option<U> {
        let last_change_tick = self.last_change_tick();
        let change_tick = self.change_tick();

        let component_id = self.components.valid_component_id::<R>()?;
        let entity = self.resource_entities.get(component_id)?;
        let mut entity_mut = self.get_entity_mut(entity).ok()?;

        let mut ticks = entity_mut.get_change_ticks::<R>()?;
        let value = entity_mut.take::<R>()?;

        // Reinserts the resource when dropped at the end of the scope.
        struct ReinsertGuard<'a, R: Resource> {
            world: &'a mut World,
            entity: Entity,
            component_id: ComponentId,
            value: ManuallyDrop<R>,
        }
        impl<R: Resource> Drop for ReinsertGuard<'_, R> {
            fn drop(&mut self) {
                // take ownership of the value first so it'll get dropped if we return early
                // SAFETY: drop semantics ensure that `self.value` will never be accessed again after this call
                let value = unsafe { ManuallyDrop::take(&mut self.value) };

                let Ok(mut entity_mut) = self.world.get_entity_mut(self.entity) else {
                    return;
                };

                // in debug mode, raise a panic if user code re-inserted a resource of this type within the scope.
                // resource insertion usually indicates a logic error in user code, which is useful to catch at dev time,
                // however it does not inherently lead to corrupted state, so we avoid introducing an unnecessary crash
                // for production builds.
                if entity_mut.contains_id(self.component_id) {
                    #[cfg(debug_assertions)]
                    {
                        // if we're already panicking, log an error instead of panicking, as double-panics result in an abort

                        panic!(
                            "Resource `{}` was inserted during a call to World::resource_scope, which may result in unexpected behavior.\n\
                               In release builds, the value inserted will be overwritten at the end of the scope.",
                            DebugName::type_name::<R>()
                        );
                    }
                    #[cfg(not(debug_assertions))]
                    {
                        #[cold]
                        #[inline(never)]
                        fn warn_reinsert(resource_name: &str) {
                            warn!(
                                "Resource `{resource_name}` was inserted during a call to World::resource_scope: the inserted value will be overwritten.",
                            );
                        }

                        warn_reinsert(&DebugName::type_name::<R>());
                    }
                }

                move_as_ptr!(value);

                // See EntityWorldMut::insert_with_mode for the original code.
                // This is copied here to update the change ticks. This way we can ensure that the commands
                // ran during self.flush(), interact with the correct ticks on the resource component.
                {
                    let location = entity_mut.location();
                    // SAFETY:
                    // - We update the entity location like in `EntityWorldMut::insert_with_mode`.
                    let world = unsafe { entity_mut.world_mut() };
                    let tick = world.change_tick();
                    // SAFETY:
                    // - `location.archetype_id` is part of a valid `EntityLocation`.
                    let mut bundle_inserter =
                        unsafe { BundleInserter::new::<R>(world, location.archetype_id, tick) };
                    // SAFETY:
                    // - `location` matches current entity and thus must currently exist in the source
                    //   archetype for this inserter and its location within the archetype.
                    // - `T` matches the type used to create the `BundleInserter`.
                    // - `apply_effect` is called exactly once after this function.
                    // - The value pointed at by `bundle` is not accessed for anything other than `apply_effect`
                    //   and the caller ensures that the value is not accessed or dropped after this function
                    //   returns.
                    let (bundle, _) = value.partial_move(|bundle| unsafe {
                        bundle_inserter.insert(
                            self.entity,
                            location,
                            bundle,
                            InsertMode::Replace,
                            RelationshipHookMode::Run,
                        )
                    });
                    entity_mut.update_location();

                    // SAFETY: We update the entity location afterwards.
                    unsafe { entity_mut.world_mut() }.flush();

                    entity_mut.update_location();
                    // SAFETY:
                    // - This is called exactly once after the `BundleInsert::insert` call before returning to safe code.
                    // - `bundle` points to the same `B` that `BundleInsert::insert` was called on.
                    unsafe { R::apply_effect(bundle, &mut entity_mut) };
                }
            }
        }

        let mut guard = ReinsertGuard {
            world: self,
            entity,
            component_id,
            value: ManuallyDrop::new(value),
        };

        let value_mut = Mut {
            value: &mut *guard.value,
            ticks: ComponentTicksMut {
                added: &mut ticks.added,
                changed: &mut ticks.changed,
                last_run: last_change_tick,
                this_run: change_tick,
                summary_tick: None,
            },
        };

        let result = f(guard.world, value_mut);

        Some(result)
    }

    /// Writes a [`Message`]; logs an error if `Messages<M>` is not registered.
    #[inline]
    pub fn write_message<M: Message>(&mut self, message: M) {
        let Some(mut messages) = self.get_resource_mut::<Messages<M>>() else {
            log::error!(
                "Unable to send message `{}`\n\tMessages must be added to the app with `add_message()`\n\t  ",
                DebugName::type_name::<M>()
            );
            return;
        };
        messages.write(message);
    }

    /// Untyped [`World::insert_resource`].
    ///
    /// # Safety
    /// The value referenced by `value` must be valid for the given [`ComponentId`] of this world.
    #[inline]
    pub unsafe fn insert_resource_by_id(
        &mut self,
        component_id: ComponentId,
        value: OwningPtr<'_>,
    ) {
        // if the resource already exists, we replace it on the same entity
        let mut entity_mut = if let Some(entity) = self.resource_entities.get(component_id) {
            self.get_entity_mut(entity)
                .expect("ResourceCache is in sync")
        } else {
            self.spawn_empty()
        };
        // SAFETY: pointer valid for this component id per precondition
        unsafe {
            entity_mut.insert_by_id_with_mode(
                component_id,
                value,
                InsertMode::Replace,
                RelationshipHookMode::Run,
            )
        };
    }

    /// Untyped [`World::insert_non_send`].
    ///
    /// # Safety
    /// The value referenced by `value` must be valid for the given [`ComponentId`] of this world.
    #[inline]
    unsafe fn insert_non_send_by_id(&mut self, component_id: ComponentId, value: OwningPtr<'_>) {
        let change_tick = self.change_tick();

        self.flush_components();
        let resource = self
            .storages
            .non_sends
            .initialize_with(component_id, &self.components);
        // SAFETY: `value` is valid for `component_id`, ensured by caller
        unsafe {
            resource.insert(value, change_tick);
        }
    }

    /// Applies any commands in the world's internal [`CommandQueue`].
    /// This does not apply commands from any systems, only those stored in the world.
    ///
    /// # Panics
    /// This will panic if any of the queued commands are [`spawn`](Commands::spawn).
    /// If this is possible, you should instead use [`flush`](Self::flush).
    pub(crate) fn flush_commands(&mut self) {
        if self.command_queue_is_empty() {
            return;
        }

        // Prevent nested calls to `flush_commands()` from accessing the commands being run now.
        // Set `command_queue_start` to the end of the buffer,
        // and use a RAII type to set it back when done.
        struct Guard<'a> {
            world: &'a mut World,
            start: usize,
        }
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                // Return `command_queue_start` to its original value.
                // `CommandQueueRunner` will have set `len()` to `start`,
                // so this will result in a zero-length queue.
                debug_assert_eq!(self.world.command_queue.get_mut().len(), self.start);
                self.world.command_queue_start = self.start;
            }
        }

        let start = self.command_queue_start;
        let end = self.command_queue.get_mut().len();
        let guard = Guard { world: self, start };
        guard.world.command_queue_start = end;

        // SAFETY:
        // * The world's command queue is always returned
        // * `start` was set by a call to `flush_commands` to equal `end`,
        //   so any new commands started there
        // * `command_queue_start = end` prevents nested calls from accessing commands between `start` and `command_queue.len`
        let mut runner = unsafe {
            CommandQueueRunner::new(
                &mut *guard.world,
                |world| world.command_queue.get_mut(),
                start,
            )
        };
        runner.run(|world| Some(world));
    }

    /// Returns false if there are any commands in the queue.
    ///
    /// This must be used instead of [`CommandQueue::is_empty`]
    /// to ignore any commands earlier than [`Self::command_queue_start`].
    fn command_queue_is_empty(&mut self) -> bool {
        self.command_queue_start >= self.command_queue.get_mut().len()
    }

    /// Applies any queued component registration.
    pub(crate) fn flush_components(&mut self) {
        self.components_registrator().apply_queued_registrations();
    }

    /// Flushes queued entities and commands.
    ///
    /// Queued entities will be spawned, and then commands will be applied.
    #[inline]
    pub fn flush(&mut self) {
        self.flush_components();
        self.flush_commands();
    }

    /// Increments the world's change tick and returns the old value.
    #[inline]
    pub fn increment_change_tick(&mut self) -> Tick {
        let change_tick = self.change_tick.get_mut();
        let prev_tick = *change_tick;
        *change_tick = change_tick.wrapping_add(1);
        Tick::new(prev_tick)
    }

    /// Reads the current change tick (atomically; prefer [`change_tick()`](Self::change_tick) with `&mut`).
    #[inline]
    pub fn read_change_tick(&self) -> Tick {
        let tick = self.change_tick.load(Ordering::Acquire);
        Tick::new(tick)
    }

    /// Reads the current change tick without atomic synchronization.
    #[inline]
    pub fn change_tick(&mut self) -> Tick {
        let tick = *self.change_tick.get_mut();
        Tick::new(tick)
    }

    /// Inside an exclusive system, the [`Tick`] of its last run; otherwise of the last
    /// [`World::clear_trackers`].
    #[inline]
    pub fn last_change_tick(&self) -> Tick {
        self.last_change_tick
    }

    /// The id of the last fired event, so observers don't trigger twice for the same event.
    #[inline]
    pub(crate) fn last_trigger_id(&self) -> u32 {
        self.last_trigger_id
    }

    /// Clamps all change ticks older than [`MAX_CHANGE_AGE`](crate::change_detection::MAX_CHANGE_AGE),
    /// so [`Tick`] overflow gives no false positives, and triggers [`CheckChangeTicks`]. Does nothing
    /// (returns `None`) until [`CHECK_TICK_THRESHOLD`] ticks passed since the previous pass.
    pub fn check_change_ticks(&mut self) -> Option<CheckChangeTicks> {
        let change_tick = self.change_tick();
        if change_tick.relative_to(self.last_check_tick).get() < CHECK_TICK_THRESHOLD {
            return None;
        }

        let check = CheckChangeTicks(change_tick);

        let Storages {
            ref mut tables,
            ref mut sparse_sets,
            ref mut non_sends,
        } = self.storages;

        tables.check_change_ticks(check);
        sparse_sets.check_change_ticks(check);
        non_sends.check_change_ticks(check);

        if let Some(mut schedules) = self.get_resource_mut::<Schedules>() {
            schedules.check_change_ticks(check);
        }

        self.trigger(check);
        self.flush();

        self.last_check_tick = change_tick;

        Some(check)
    }

    /// Clears all entities (resources are entities too) and non-send data. Every [`Entity`] and
    /// resource fetch is invalid afterwards, including the engine's own resources.
    pub fn clear_all(&mut self) {
        self.storages.tables.clear();
        self.storages.sparse_sets.clear_entities();
        self.archetypes.clear_entities();
        self.entities.clear_spawned(&mut self.entity_allocator);
        self.resource_entities = Default::default();
        self.observers = Default::default();
        self.removed_components.clear();
        self.storages.non_sends.clear();
    }

    pub(crate) fn register_bundle_info<B: Bundle>(&mut self) -> BundleId {
        // This is a hot path, so return early to avoid the `Vec::new` in `ComponentsRegistrator`
        if let Some(bundle_id) = self.bundles.get_id(TypeId::of::<B>()) {
            return bundle_id;
        }

        // SAFETY: These come from the same world. `Self.components_registrator` can't be used since we borrow other fields too.
        let mut registrator =
            unsafe { ComponentsRegistrator::new(&mut self.components, &mut self.component_ids) };

        // SAFETY: `registrator`, `self.storages` and `self.bundles` all come from this world.
        unsafe {
            self.bundles
                .register_info::<B>(&mut registrator, &mut self.storages)
        }
    }

    /// Convenience method for accessing the world's fallback error handler,
    /// which can be overwritten with [`FallbackErrorHandler`].
    #[inline]
    pub fn fallback_error_handler(&self) -> ErrorHandler {
        self.get_resource::<FallbackErrorHandler>()
            .copied()
            .unwrap_or_default()
            .0
    }
}

impl World {
    /// Untyped [`World::get_resource_mut`].
    #[inline]
    pub fn get_resource_mut_by_id(&mut self, component_id: ComponentId) -> Option<MutUntyped<'_>> {
        // SAFETY:
        // - `&mut self` ensures that all accessed data is unaliased
        // - `as_unsafe_world_cell` provides mutable permission to the whole world
        unsafe {
            self.as_unsafe_world_cell()
                .get_resource_mut_by_id(component_id)
        }
    }
}

// Schedule-related methods
impl World {
    /// Adds the specified [`Schedule`] to the world, replacing any with the same
    /// [label](Schedule::label), and initializing the [`Schedules`] resource if needed.
    pub fn add_schedule(&mut self, schedule: Schedule) {
        let mut schedules = self.get_resource_or_init::<Schedules>();
        schedules.insert(schedule);
    }

    /// Runs the [`Schedule`] associated with the `label` a single time, or returns a
    /// [`TryRunScheduleError`] if it does not exist. The schedule is taken out of [`Schedules`]
    /// while it runs.
    pub fn try_run_schedule(
        &mut self,
        label: impl ScheduleLabel,
    ) -> Result<(), TryRunScheduleError> {
        let label = label.intern();
        let Some(mut schedule) = self
            .get_resource_mut::<Schedules>()
            .and_then(|mut s| s.remove(label))
        else {
            return Err(TryRunScheduleError(label));
        };

        schedule.run(self);

        if self.resource_mut::<Schedules>().insert(schedule).is_some() {
            warn!(
                "Schedule `{label:?}` was inserted while it was running: its value has been overwritten"
            );
        }

        Ok(())
    }

    /// Runs the [`Schedule`] associated with the `label` a single time.
    ///
    /// # Panics
    ///
    /// If the requested schedule does not exist.
    pub fn run_schedule(&mut self, label: impl ScheduleLabel) {
        self.try_run_schedule(label)
            .unwrap_or_else(|e| panic!("{e}"));
    }
}

impl fmt::Debug for World {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        // SAFETY: `UnsafeWorldCell` requires that this must only access metadata.
        // Accessing any data stored in the world would be unsound.
        f.debug_struct("World")
            .field("id", &self.id)
            .field("entity_count", &self.entities.count_spawned())
            .field("archetype_count", &self.archetypes.len())
            .field("component_count", &self.components.len())
            .finish()
    }
}

// SAFETY: all methods on the world ensure that non-send resources are only accessible on the main thread
unsafe impl Send for World {}
// SAFETY: all methods on the world ensure that non-send resources are only accessible on the main thread
unsafe impl Sync for World {}

/// Creates an instance of the type this trait is implemented for
/// using data from the supplied [`World`].
///
/// This can be helpful for complex initialization or context-aware defaults.
///
/// [`FromWorld`] is automatically implemented for any type implementing [`Default`]
/// and may also be derived for:
/// - any struct whose fields all implement `FromWorld`
/// - any enum where one variant has the attribute `#[from_world]`
pub trait FromWorld {
    /// Creates `Self` using data from the given [`World`].
    fn from_world(world: &mut World) -> Self;
}

impl<T: Default> FromWorld for T {
    /// Creates `Self` using [`default()`](`Default::default`).
    fn from_world(_world: &mut World) -> Self {
        T::default()
    }
}
