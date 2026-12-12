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
    archetype::Archetypes,
    bundle::{Bundle, BundleId, BundleSpawner, Bundles},
    change_detection::{CheckChangeTicks, ComponentTicksMut, MutUntyped, Tick},
    component::{
        Component, ComponentId, ComponentIds, Components, ComponentsRegistrator, Mutable,
        RequiredComponentsError,
    },
    entity::{Entities, Entity, EntityAllocator, EntityNotSpawnedError, SpawnError},
    lifecycle::RemovedComponentMessages,
    message::{Message, Messages},
    observer::Observers,
    query::{QueryData, QueryFilter, QueryState},
    resource::Resource,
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

pub struct World {
    id: WorldId,
    pub(crate) entities: Entities,
    pub(crate) entity_allocator: EntityAllocator,
    pub(crate) components: Components,
    pub(crate) component_ids: ComponentIds,
    pub(crate) archetypes: Archetypes,
    pub(crate) storages: Storages,
    pub(crate) bundles: Bundles,
    pub(crate) observers: Observers,
    pub(crate) removed_components: RemovedComponentMessages,
    pub(crate) change_tick: AtomicU32,
    pub(crate) last_change_tick: Tick,
    pub(crate) last_check_tick: Tick,
    command_queue_start: usize,
    command_queue: SyncUnsafeCell<CommandQueue>,
}

impl Default for World {
    fn default() -> Self {
        Self {
            id: WorldId::new(),
            entities: Entities::new(),
            entity_allocator: EntityAllocator::default(),
            components: Default::default(),
            archetypes: Archetypes::new(),
            storages: Default::default(),
            bundles: Default::default(),
            observers: Observers::default(),
            removed_components: Default::default(),
            change_tick: AtomicU32::new(1),
            last_change_tick: Tick::new(0),
            last_check_tick: Tick::new(0),
            command_queue_start: 0,
            command_queue: SyncUnsafeCell::new(CommandQueue::silent()),
            component_ids: ComponentIds::default(),
        }
    }
}

impl World {
    #[inline]
    pub fn new() -> World {
        World::default()
    }

    #[inline]
    pub fn id(&self) -> WorldId {
        self.id
    }

    #[inline]
    pub fn as_unsafe_world_cell(&mut self) -> UnsafeWorldCell<'_> {
        UnsafeWorldCell::new_mutable(self)
    }

    #[inline]
    pub fn as_unsafe_world_cell_readonly(&self) -> UnsafeWorldCell<'_> {
        UnsafeWorldCell::new_readonly(self)
    }

    #[inline]
    pub fn entities(&self) -> &Entities {
        &self.entities
    }

    #[inline]
    pub fn archetypes(&self) -> &Archetypes {
        &self.archetypes
    }

    #[inline]
    pub fn components(&self) -> &Components {
        &self.components
    }

    #[inline]
    pub fn components_registrator(&mut self) -> ComponentsRegistrator<'_> {
        // SAFETY: These are from the same world.
        unsafe { ComponentsRegistrator::new(&mut self.components, &mut self.component_ids) }
    }

    #[inline]
    pub fn storages(&self) -> &Storages {
        &self.storages
    }

    #[inline]
    pub fn bundles(&self) -> &Bundles {
        &self.bundles
    }

    #[inline]
    pub fn commands(&mut self) -> Commands<'_, '_> {
        Commands::new_from_entities(
            self.command_queue.get_mut(),
            &self.entity_allocator,
            &self.entities,
        )
    }

    #[doc(alias = "register_resource")]
    pub fn register_component<T: Component>(&mut self) -> ComponentId {
        if let Some(id) = self.component_id::<T>() {
            return id;
        }

        self.components_registrator().register_component::<T>()
    }

    pub fn register_required_components<T: Component, R: Component + Default>(&mut self) {
        let requiree = self.register_component::<T>();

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

    #[inline]
    pub fn component_id<T: Component>(&self) -> Option<ComponentId> {
        self.components.component_id::<T>()
    }

    #[inline]
    pub fn entity(&self, entity: Entity) -> EntityRef<'_> {
        match self.get_entity(entity) {
            Ok(res) => res,
            Err(err) => panic!("{err}"),
        }
    }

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

    #[inline]
    pub fn get_entity(&self, entity: Entity) -> Result<EntityRef<'_>, EntityNotSpawnedError> {
        let cell = self.as_unsafe_world_cell_readonly();
        // SAFETY: `&self` gives read access to the entire world, and prevents mutable access.
        unsafe { fetch_ref(cell, entity) }
    }

    #[inline]
    pub fn get_entity_mut(
        &mut self,
        entity: Entity,
    ) -> Result<EntityWorldMut<'_>, EntityNotSpawnedError> {
        let location = self.entities.get_spawned(entity)?;
        // SAFETY: location was fetched from this world's `Entities`.
        Ok(unsafe { EntityWorldMut::new(self, entity, Some(location)) })
    }

    pub(crate) fn spawn_at<B: Bundle>(
        &mut self,
        entity: Entity,
        bundle: MovingPtr<'_, B>,
    ) -> Result<EntityWorldMut<'_>, SpawnError> {
        self.entities.check_can_spawn_at(entity)?;
        Ok(self.spawn_at_unchecked(entity, bundle))
    }

    pub(crate) fn spawn_at_unchecked<B: Bundle>(
        &mut self,
        entity: Entity,
        bundle: MovingPtr<'_, B>,
    ) -> EntityWorldMut<'_> {
        let change_tick = self.change_tick();
        let mut bundle_spawner = BundleSpawner::new::<B>(self, change_tick);
        let (bundle, entity_location) = bundle.partial_move(|bundle| {
            // SAFETY: `B` matches `bundle_spawner`'s type; `entity` is allocated but non-existent.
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
        // SAFETY: This is called exactly once after `get_components` has been called in `spawn_non_existent`.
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

    pub(crate) fn spawn_empty_at_unchecked(&mut self, entity: Entity) -> EntityWorldMut<'_> {
        // SAFETY: Locations are immediately made valid
        unsafe {
            let archetype = self.archetypes.empty_mut();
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

    pub fn spawn<B: Bundle>(&mut self, bundle: B) -> EntityWorldMut<'_> {
        move_as_ptr!(bundle);
        self.spawn_ptr(bundle)
    }

    pub(crate) fn spawn_ptr<B: Bundle>(&mut self, bundle: MovingPtr<'_, B>) -> EntityWorldMut<'_> {
        let entity = self.entity_allocator.alloc();
        self.spawn_at_unchecked(entity, bundle)
    }

    pub fn spawn_empty(&mut self) -> EntityWorldMut<'_> {
        let entity = self.entity_allocator.alloc();
        self.spawn_empty_at_unchecked(entity)
    }

    pub fn iter_entities(&self) -> impl Iterator<Item = EntityRef<'_>> + '_ {
        self.archetypes
            .archetypes
            .iter()
            .flat_map(|archetype| archetype.entities())
            .map(|e| self.entity(e.id()))
    }

    #[inline]
    pub fn get<T: Component>(&self, entity: Entity) -> Option<&T> {
        self.get_entity(entity).ok()?.get()
    }

    #[inline]
    pub fn get_mut<T: Component<Mutability = Mutable>>(
        &mut self,
        entity: Entity,
    ) -> Option<Mut<'_, T>> {
        self.get_entity_mut(entity).ok()?.into_mut()
    }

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
                entities_to_despawn.push_front(entity);
            }
        }
        drop(query);

        fn despawn_entities(world: &mut World, mut entities_to_despawn: VecDeque<Entity>) {
            entities_to_despawn.retain_mut(|entity| {
                let Ok(despawned) = world.despawn_no_free_no_flush(*entity) else {
                    return false;
                };
                *entity = despawned;

                matches!(world.entities.get(despawned), Ok(None))
            });

            let (head, tail) = entities_to_despawn.as_slices();

            world.entity_allocator.free_many(head);
            world.entity_allocator.free_many(tail);

            world.flush();
        }

        despawn_entities(self, entities_to_despawn);
    }

    pub fn clear_trackers(&mut self) {
        self.removed_components.update();
        self.last_change_tick = self.increment_change_tick();
    }

    #[inline]
    pub fn query<D: QueryData>(&mut self) -> QueryState<D, ()> {
        self.query_filtered::<D, ()>()
    }

    #[inline]
    pub fn query_filtered<D: QueryData, F: QueryFilter>(&mut self) -> QueryState<D, F> {
        QueryState::new(self)
    }

    /// The component id and dense slot index of resource `R`, registered on first use.
    #[inline]
    pub fn register_resource<R: Resource>(&mut self) -> (ComponentId, u32) {
        let component_id = self.register_component::<R>();
        let index = self
            .storages
            .resources
            .register(component_id, &self.components);
        (component_id, index)
    }

    /// Stores `value` in slot `index`.
    /// # Safety
    /// `value` must be valid for the resource type of slot `index`.
    #[inline]
    unsafe fn insert_resource_at(&mut self, index: u32, value: OwningPtr<'_>) {
        let change_tick = self.change_tick();
        // SAFETY: per the caller.
        unsafe {
            self.storages
                .resources
                .get_mut(index)
                .insert(value, change_tick)
        };
    }

    fn insert_resource_if_not_exists<R: Resource>(
        &mut self,
        func: impl FnOnce(&mut World) -> R,
    ) -> (ComponentId, u32) {
        let (component_id, index) = self.register_resource::<R>();
        if !self.storages.resources.get(index).is_present() {
            let value = func(self);
            OwningPtr::make(value, |ptr| {
                // SAFETY: slot `index` is `R`'s.
                unsafe { self.insert_resource_at(index, ptr) };
            });
        }
        (component_id, index)
    }

    #[inline]
    pub fn init_resource<R: Resource + FromWorld>(&mut self) -> ComponentId {
        self.insert_resource_if_not_exists(R::from_world).0
    }

    #[inline]
    pub fn insert_resource<R: Resource>(&mut self, value: R) {
        let (_, index) = self.register_resource::<R>();
        OwningPtr::make(value, |ptr| {
            // SAFETY: slot `index` is `R`'s.
            unsafe { self.insert_resource_at(index, ptr) };
        });
    }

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

    #[inline]
    pub fn remove_resource<R: Resource>(&mut self) -> Option<R> {
        let component_id = self.components.get_valid_id(TypeId::of::<R>())?;
        let index = self.storages.resources.index_of(component_id)?;
        let ptr = self.storages.resources.get_mut(index).remove()?;
        // SAFETY: the slot of `R`'s component id holds an `R`.
        Some(unsafe { ptr.read::<R>() })
    }

    /// Drops the resource of `component_id` in place; `false` when it was absent.
    pub fn remove_resource_by_id(&mut self, component_id: ComponentId) -> bool {
        self.storages
            .resources
            .index_of(component_id)
            .is_some_and(|index| self.storages.resources.get_mut(index).drop_value())
    }

    #[inline]
    pub fn remove_non_send<R: 'static>(&mut self) -> Option<R> {
        let component_id = self.components.get_valid_id(TypeId::of::<R>())?;
        let ptr = self.storages.non_sends.get_mut(component_id)?.remove()?;
        // SAFETY: `component_id` was looked up from the type `R`.
        unsafe { Some(ptr.read::<R>()) }
    }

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

    #[inline]
    pub fn contains_resource<R: Resource>(&self) -> bool {
        self.components
            .get_valid_id(TypeId::of::<R>())
            .is_some_and(|component_id| self.contains_resource_by_id(component_id))
    }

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
        self.storages
            .resources
            .iter()
            .filter(|data| data.is_present())
            .filter_map(|data| {
                let info = self.components.get_info(data.component_id())?;
                Some((data.component_id(), info, data.ticks()))
            })
    }

    #[inline]
    pub fn contains_resource_by_id(&self, component_id: ComponentId) -> bool {
        self.storages
            .resources
            .index_of(component_id)
            .is_some_and(|index| self.storages.resources.get(index).is_present())
    }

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

    #[inline]
    pub fn get_resource<R: Resource>(&self) -> Option<&R> {
        // SAFETY: `as_unsafe_world_cell_readonly` gives permission to access everything immutably.
        unsafe { self.as_unsafe_world_cell_readonly().get_resource() }
    }

    #[inline]
    pub fn get_resource_mut<R: Resource<Mutability = Mutable>>(&mut self) -> Option<Mut<'_, R>> {
        // SAFETY: `as_unsafe_world_cell` gives permission to access everything mutably; `&mut self` ensures nothing in world is borrowed.
        unsafe { self.as_unsafe_world_cell().get_resource_mut() }
    }

    pub fn get_resource_or_init<R: Resource<Mutability = Mutable> + FromWorld>(
        &mut self,
    ) -> Mut<'_, R> {
        self.insert_resource_if_not_exists(R::from_world);
        self.get_resource_mut().expect("Resource must exist")
    }

    pub fn resource_scope<R: Resource, U>(&mut self, f: impl FnOnce(&mut World, Mut<R>) -> U) -> U {
        self.try_resource_scope(f)
            .unwrap_or_else(|| panic!("resource does not exist: {}", DebugName::type_name::<R>()))
    }

    /// Takes the resource out of its slot, runs `f` with it and the world, and puts it back as a fresh insert
    /// (`Added` and `Changed` at the tick of the put-back).
    pub fn try_resource_scope<R: Resource, U>(
        &mut self,
        f: impl FnOnce(&mut World, Mut<R>) -> U,
    ) -> Option<U> {
        let last_change_tick = self.last_change_tick();
        let change_tick = self.change_tick();

        let component_id = self.components.valid_component_id::<R>()?;
        let index = self.storages.resources.index_of(component_id)?;
        let slot = self.storages.resources.get_mut(index);
        let mut ticks = slot.ticks();
        // SAFETY: the slot of `R`'s component id holds an `R`.
        let value = unsafe { slot.remove()?.read::<R>() };

        struct ReinsertGuard<'a, R: Resource> {
            world: &'a mut World,
            index: u32,
            value: ManuallyDrop<R>,
        }
        impl<R: Resource> Drop for ReinsertGuard<'_, R> {
            fn drop(&mut self) {
                // take ownership of the value first so it'll get dropped if we return early
                // SAFETY: drop semantics ensure that `self.value` will never be accessed again after this call
                let value = unsafe { ManuallyDrop::take(&mut self.value) };
                let tick = self.world.change_tick();
                let slot = self.world.storages.resources.get_mut(self.index);

                if slot.is_present() {
                    #[cfg(debug_assertions)]
                    {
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

                OwningPtr::make(value, |ptr| {
                    // SAFETY: the slot is `R`'s.
                    unsafe { slot.insert(ptr, tick) };
                });
                self.world.flush();
            }
        }

        let mut guard = ReinsertGuard {
            world: self,
            index,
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
    /// # Safety
    /// The value referenced by `value` must be valid for the given [`ComponentId`] of this world.
    #[inline]
    pub unsafe fn insert_resource_by_id(
        &mut self,
        component_id: ComponentId,
        value: OwningPtr<'_>,
    ) {
        let index = self
            .storages
            .resources
            .register(component_id, &self.components);
        // SAFETY: the pointer is valid for this component id per the precondition.
        unsafe { self.insert_resource_at(index, value) };
    }

    /// Untyped [`World::insert_non_send`].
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

    pub(crate) fn flush_commands(&mut self) {
        if self.command_queue_is_empty() {
            return;
        }

        struct Guard<'a> {
            world: &'a mut World,
            start: usize,
        }
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                debug_assert_eq!(self.world.command_queue.get_mut().len(), self.start);
                self.world.command_queue_start = self.start;
            }
        }

        let start = self.command_queue_start;
        let end = self.command_queue.get_mut().len();
        let guard = Guard { world: self, start };
        guard.world.command_queue_start = end;

        // SAFETY: The world's command queue is always returned.
        let mut runner = unsafe {
            CommandQueueRunner::new(
                &mut *guard.world,
                |world| world.command_queue.get_mut(),
                start,
            )
        };
        runner.run(|world| Some(world));
    }

    fn command_queue_is_empty(&mut self) -> bool {
        self.command_queue_start >= self.command_queue.get_mut().len()
    }

    pub(crate) fn flush_components(&mut self) {
        self.components_registrator().apply_queued_registrations();
    }

    #[inline]
    pub fn flush(&mut self) {
        self.flush_components();
        self.flush_commands();
    }

    #[inline]
    pub fn increment_change_tick(&mut self) -> Tick {
        let change_tick = self.change_tick.get_mut();
        let prev_tick = *change_tick;
        *change_tick = change_tick.wrapping_add(1);
        Tick::new(prev_tick)
    }

    #[inline]
    pub fn read_change_tick(&self) -> Tick {
        let tick = self.change_tick.load(Ordering::Acquire);
        Tick::new(tick)
    }

    #[inline]
    pub fn change_tick(&mut self) -> Tick {
        let tick = *self.change_tick.get_mut();
        Tick::new(tick)
    }

    #[inline]
    pub fn last_change_tick(&self) -> Tick {
        self.last_change_tick
    }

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
            ref mut resources,
        } = self.storages;

        tables.check_change_ticks(check);
        sparse_sets.check_change_ticks(check);
        non_sends.check_change_ticks(check);
        resources.check_change_ticks(check);

        if let Some(mut schedules) = self.get_resource_mut::<Schedules>() {
            schedules.check_change_ticks(check);
        }

        self.flush();

        self.last_check_tick = change_tick;

        Some(check)
    }

    pub fn clear_all(&mut self) {
        self.storages.tables.clear();
        self.storages.sparse_sets.clear_entities();
        self.archetypes.clear_entities();
        self.entities.clear_spawned(&mut self.entity_allocator);
        self.storages.resources.clear();
        self.observers = Default::default();
        self.removed_components.clear();
        self.storages.non_sends.clear();
    }

    pub(crate) fn register_bundle_info<B: Bundle>(&mut self) -> BundleId {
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
}

impl World {
    #[inline]
    pub fn get_resource_mut_by_id(&mut self, component_id: ComponentId) -> Option<MutUntyped<'_>> {
        // SAFETY: `&mut self` ensures that all accessed data is unaliased.
        unsafe {
            self.as_unsafe_world_cell()
                .get_resource_mut_by_id(component_id)
        }
    }
}

impl World {
    pub fn add_schedule(&mut self, schedule: Schedule) {
        let mut schedules = self.get_resource_or_init::<Schedules>();
        schedules.insert(schedule);
    }

    pub fn try_run_schedule(
        &mut self,
        label: impl ScheduleLabel,
    ) -> Result<(), TryRunScheduleError> {
        self.try_run_schedule_id(label.schedule_id())
    }

    /// Runs the schedule with label id `id`: it leaves its [`Schedules`] slot while it runs, so systems may
    /// add to the others.
    pub fn try_run_schedule_id(&mut self, id: u32) -> Result<(), TryRunScheduleError> {
        let Some(mut schedule) = self
            .get_resource_mut::<Schedules>()
            .and_then(|mut schedules| schedules.take(id))
        else {
            return Err(TryRunScheduleError(id));
        };

        schedule.run(self);

        if self.resource_mut::<Schedules>().insert(schedule).is_some() {
            warn!(
                "Schedule `{}` was inserted while it was running: its value has been overwritten",
                crate::label::schedule_name(id)
            );
        }

        Ok(())
    }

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

pub trait FromWorld {
    fn from_world(world: &mut World) -> Self;
}

impl<T: Default> FromWorld for T {
    fn from_world(_world: &mut World) -> Self {
        T::default()
    }
}
