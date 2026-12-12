//! Contains types that allow disjoint mutable access to a [`World`].

use super::{Mut, World, WorldId};
use crate::{
    archetype::{Archetype, Archetypes},
    bundle::Bundles,
    change_detection::{ComponentTickCells, ComponentTicks, ComponentTicksMut, MutUntyped, Tick},
    component::{ComponentId, Components, Mutable, StorageType},
    entity::{Entities, Entity, EntityAllocator, EntityLocation, EntityNotSpawnedError},
    lifecycle::RemovedComponentMessages,
    observer::Observers,
    prelude::Component,
    resource::Resource,
    storage::{ComponentSparseSet, Storages, Table},
    system::Commands,
};
use anvil_base::sync::atomic::Ordering;
use anvil_ptr::Ptr;
use core::{any::TypeId, cell::UnsafeCell, fmt::Debug, marker::PhantomData, ptr::NonNull};

#[derive(Copy, Clone)]
pub struct UnsafeWorldCell<'w> {
    ptr: NonNull<World>,
    #[cfg(debug_assertions)]
    allows_mutable_access: bool,
    _marker: PhantomData<(&'w World, &'w UnsafeCell<World>)>,
}

// SAFETY: `&World` and `&mut World` are both `Send`
unsafe impl Send for UnsafeWorldCell<'_> {}
// SAFETY: `&World` and `&mut World` are both `Sync`
unsafe impl Sync for UnsafeWorldCell<'_> {}

impl<'w> From<&'w mut World> for UnsafeWorldCell<'w> {
    fn from(value: &'w mut World) -> Self {
        value.as_unsafe_world_cell()
    }
}

impl<'w> From<&'w World> for UnsafeWorldCell<'w> {
    fn from(value: &'w World) -> Self {
        value.as_unsafe_world_cell_readonly()
    }
}

impl<'w> UnsafeWorldCell<'w> {
    #[inline]
    pub(crate) fn new_readonly(world: &'w World) -> Self {
        Self {
            ptr: NonNull::from_ref(world),
            #[cfg(debug_assertions)]
            allows_mutable_access: false,
            _marker: PhantomData,
        }
    }

    #[inline]
    pub(crate) fn new_mutable(world: &'w mut World) -> Self {
        Self {
            ptr: NonNull::from_mut(world),
            #[cfg(debug_assertions)]
            allows_mutable_access: true,
            _marker: PhantomData,
        }
    }

    #[cfg_attr(debug_assertions, inline(never), track_caller)]
    #[cfg_attr(not(debug_assertions), inline(always))]
    pub(crate) fn assert_allows_mutable_access(self) {
        #[cfg(debug_assertions)]
        debug_assert!(
            self.allows_mutable_access,
            "mutating world data via `World::as_unsafe_world_cell_readonly` is forbidden"
        );
    }

    /// Gets a mutable reference to the whole [`World`].
    /// # Safety
    /// - `self` must come from [`World::as_unsafe_world_cell`] (not the readonly variant) and have
    ///   permission to the whole world.
    /// - The returned `&mut World` must be unique: no other borrow of the world or access to its data
    ///   (including safe accessors such as [`UnsafeWorldCell::archetypes`]) may exist meanwhile,
    ///   except borrows of data the world holds behind a pointer (e.g. into an archetype) as long as
    ///   the `&mut World` is never used to dereference that pointer.
    #[inline]
    pub unsafe fn world_mut(mut self) -> &'w mut World {
        self.assert_allows_mutable_access();
        // SAFETY: caller ensures the created `&mut World` is the only borrow of world
        unsafe { self.ptr.as_mut() }
    }

    /// Gets a reference to the [`&World`](World) this [`UnsafeWorldCell`] belongs to.
    /// # Safety
    /// - must have permission to access the whole world immutably
    /// - there must be no live exclusive borrows of world data
    /// - there must be no live exclusive borrow of world
    #[inline]
    pub unsafe fn world(self) -> &'w World {
        // SAFETY: caller ensures there is no `&mut World` this makes it okay to make a `&World`.
        unsafe { self.unsafe_world() }
    }

    /// Gets a reference to the [`World`] this [`UnsafeWorldCell`] belong to.
    /// # Safety
    /// - must only be used to access world metadata
    #[inline]
    pub unsafe fn world_metadata(self) -> &'w World {
        // SAFETY: caller ensures that returned reference is not used to violate aliasing rules
        unsafe { self.unsafe_world() }
    }

    /// Like [`UnsafeWorldCell::world`] but allows live mutable borrows of components and resources;
    /// # Safety
    /// - must not be used in a way that would conflict with any
    ///   live exclusive borrows of world data
    #[inline]
    unsafe fn unsafe_world(self) -> &'w World {
        // SAFETY: caller ensures that the returned `&World` is not used in a way that would conflict with any existing mutable borrows of world data.
        unsafe { self.ptr.as_ref() }
    }

    #[inline]
    pub fn id(self) -> WorldId {
        // SAFETY: we only access world metadata
        unsafe { self.world_metadata() }.id()
    }

    #[inline]
    pub fn entities(self) -> &'w Entities {
        // SAFETY: we only access world metadata
        &unsafe { self.world_metadata() }.entities
    }

    #[inline]
    pub fn entity_allocator(self) -> &'w EntityAllocator {
        // SAFETY: we only access world metadata
        &unsafe { self.world_metadata() }.entity_allocator
    }

    #[inline]
    pub fn archetypes(self) -> &'w Archetypes {
        // SAFETY: we only access world metadata
        &unsafe { self.world_metadata() }.archetypes
    }

    #[inline]
    pub fn components(self) -> &'w Components {
        // SAFETY: we only access world metadata
        &unsafe { self.world_metadata() }.components
    }

    pub fn removed_components(self) -> &'w RemovedComponentMessages {
        // SAFETY: we only access world metadata
        &unsafe { self.world_metadata() }.removed_components
    }

    /// # Safety
    /// No other reference to the world's observers may exist.
    #[inline]
    pub(crate) unsafe fn observers_mut(self) -> &'w mut Observers {
        // SAFETY: upheld by the caller; observers are separate from every component and resource.
        unsafe { &mut (*self.ptr.as_ptr()).observers }
    }

    #[inline]
    pub fn bundles(self) -> &'w Bundles {
        // SAFETY: we only access world metadata
        &unsafe { self.world_metadata() }.bundles
    }

    #[inline]
    pub fn change_tick(self) -> Tick {
        // SAFETY: we only access world metadata
        unsafe { self.world_metadata() }.read_change_tick()
    }

    #[inline]
    pub fn last_change_tick(self) -> Tick {
        // SAFETY: we only access world metadata
        unsafe { self.world_metadata() }.last_change_tick()
    }

    #[inline]
    pub fn increment_change_tick(self) -> Tick {
        // SAFETY: we only access world metadata
        let change_tick = unsafe { &self.world_metadata().change_tick };
        // ANVIL-PATCH: systems run one at a time on one thread, so a load and a store do what `fetch_add` does
        // without the locked instruction.
        let tick = change_tick.load(Ordering::Relaxed);
        change_tick.store(tick.wrapping_add(1), Ordering::Relaxed);
        Tick::new(tick)
    }

    /// Provides unchecked access to the internal data stores of the [`World`].
    /// # Safety
    ///
    /// The caller must ensure that this is only used to access world data
    /// that this [`UnsafeWorldCell`] is allowed to.
    /// As always, any mutable access to a component must not exist at the same
    /// time as any other accesses to that same component.
    #[inline]
    pub unsafe fn storages(self) -> &'w Storages {
        // SAFETY: The caller promises to only access world data allowed by this instance.
        &unsafe { self.unsafe_world() }.storages
    }

    #[inline]
    pub fn get_entity(self, entity: Entity) -> Result<UnsafeEntityCell<'w>, EntityNotSpawnedError> {
        let location = self.entities().get_spawned(entity)?;
        Ok(UnsafeEntityCell::new(
            self,
            entity,
            location,
            self.last_change_tick(),
            self.change_tick(),
        ))
    }

    /// Gets a reference to the resource of the given type if it exists
    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeWorldCell`] has permission to access the resource
    /// - no mutable reference to the resource exists at the same time
    #[inline]
    pub unsafe fn get_resource<R: Resource>(self) -> Option<&'w R> {
        let component_id = self.components().get_valid_id(TypeId::of::<R>())?;
        // SAFETY: caller ensures `self` has permission to access the resource
        //  caller also ensure that no mutable reference to the resource exists
        unsafe {
            self.get_resource_by_id(component_id)
                // SAFETY: `component_id` was obtained from the type ID of `R`.
                .map(|ptr| ptr.deref::<R>())
        }
    }

    /// Untyped [`UnsafeWorldCell::get_resource`].
    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeWorldCell`] has permission to access the resource
    /// - no mutable reference to the resource exists at the same time
    #[inline]
    pub unsafe fn get_resource_by_id(self, component_id: ComponentId) -> Option<Ptr<'w>> {
        // SAFETY: the resource store is metadata-sized; the caller's access rules cover the slot's value.
        let index = unsafe { self.storages() }
            .resources
            .index_of(component_id)?;
        // SAFETY: per the preconditions.
        unsafe { self.get_resource_at(index) }.map(|(value, _)| value)
    }

    /// Gets a mutable reference to the resource of the given type if it exists
    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeWorldCell`] has permission to access the resource mutably
    /// - no other references to the resource exist at the same time
    #[inline]
    pub unsafe fn get_resource_mut<R: Resource<Mutability = Mutable>>(self) -> Option<Mut<'w, R>> {
        self.assert_allows_mutable_access();
        let component_id = self.components().get_valid_id(TypeId::of::<R>())?;
        // SAFETY: caller ensures `self` has permission to access the resource mutably.
        unsafe {
            self.get_resource_mut_by_id(component_id)
                .map(|ptr| ptr.with_type::<R>())
        }
    }

    /// Untyped [`UnsafeWorldCell::get_resource_mut`].
    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeWorldCell`] has permission to access the resource mutably
    /// - no other references to the resource exist at the same time
    #[inline]
    pub unsafe fn get_resource_mut_by_id(
        self,
        component_id: ComponentId,
    ) -> Option<MutUntyped<'w>> {
        // SAFETY: the resource store is metadata-sized; the caller's access rules cover the slot's value.
        let index = unsafe { self.storages() }
            .resources
            .index_of(component_id)?;
        // SAFETY: per the preconditions.
        unsafe { self.get_resource_mut_at(index) }
    }

    /// The resource in dense slot `index`, mutably; `None` when absent or not [`Mutable`].
    /// # Safety
    /// The caller must have permission to access the resource mutably, with no other references to it, and
    /// `index` must come from this world's resource store.
    #[inline]
    pub(crate) unsafe fn get_resource_mut_at(self, index: u32) -> Option<MutUntyped<'w>> {
        // SAFETY: the resource store is metadata-sized; the caller's access rules cover the slot's value.
        if !unsafe { self.storages() }.resources.get(index).is_mutable() {
            return None;
        }
        // SAFETY: per the preconditions; mutability checked above.
        unsafe { self.get_resource_mut_at_mutable(index) }
    }

    /// [`Self::get_resource_mut_at`] for a slot already known to be [`Mutable`] (typed `ResMut` fetches).
    /// # Safety
    /// As [`Self::get_resource_mut_at`], and the resource's type must have `Mutability = Mutable`.
    #[inline]
    pub(crate) unsafe fn get_resource_mut_at_mutable(self, index: u32) -> Option<MutUntyped<'w>> {
        self.assert_allows_mutable_access();
        // SAFETY: per the preconditions.
        let data = unsafe { self.storages() }.resources.get(index);
        debug_assert!(data.is_mutable());
        let (value, cells) = data.get_with_ticks()?;
        Some(MutUntyped {
            // SAFETY: uniqueness per the preconditions; the world lifetime bounds `MutUntyped`.
            value: unsafe { value.assert_unique() },
            // SAFETY: `cells` are the resource's own ticks.
            ticks: unsafe {
                ComponentTicksMut::from_tick_cells(
                    cells,
                    self.last_change_tick(),
                    self.change_tick(),
                )
            },
        })
    }

    /// The resource in dense slot `index` and its ticks.
    /// # Safety
    /// The caller must have permission to read the resource, with no mutable references to it, and `index` must
    /// come from this world's resource store.
    #[inline]
    pub(crate) unsafe fn get_resource_at(
        self,
        index: u32,
    ) -> Option<(Ptr<'w>, ComponentTickCells<'w>)> {
        // SAFETY: per the preconditions.
        unsafe { self.storages() }
            .resources
            .get(index)
            .get_with_ticks()
    }

    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeWorldCell`] has permission to access the resource mutably
    /// - no mutable references to the resource exist at the same time
    #[inline]
    pub(crate) unsafe fn get_non_send_with_ticks(
        self,
        component_id: ComponentId,
    ) -> Option<(Ptr<'w>, ComponentTickCells<'w>)> {
        // SAFETY: caller ensures there is no `&mut World`; caller ensures there are no mutable borrows of this resource.
        unsafe { self.storages() }
            .non_sends
            .get(component_id)?
            .get_with_ticks()
    }

    /// Gets a reference to the non-send data of type `R` if it exists.
    /// # Safety
    /// The caller must have permission to read the data and no mutable reference to it may exist.
    #[inline]
    pub unsafe fn get_non_send<R: 'static>(self) -> Option<&'w R> {
        let component_id = self.components().get_valid_id(TypeId::of::<R>())?;
        // SAFETY: per the caller; `component_id` is that of `R`.
        unsafe {
            self.get_non_send_with_ticks(component_id)
                .map(|(ptr, _)| ptr.deref::<R>())
        }
    }

    /// Creates a [`Commands`] instance that pushes to the world's command queue
    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeWorldCell`] has permission to access the queue mutably
    /// - no references to the queue exist at the same time
    pub(crate) unsafe fn commands(self) -> Commands<'w, 'w> {
        self.assert_allows_mutable_access();
        // SAFETY: caller ensures there are no existing references; caller ensures that we have permission to access the queue.
        let command_queue = unsafe { &mut *(*self.ptr.as_ptr()).command_queue.get() };

        Commands::new_from_entities(command_queue, self.entity_allocator(), self.entities())
    }
}

impl Debug for UnsafeWorldCell<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter) -> core::fmt::Result {
        // SAFETY: World's Debug implementation only accesses metadata.
        Debug::fmt(unsafe { self.world_metadata() }, f)
    }
}

#[derive(Copy, Clone)]
pub struct UnsafeEntityCell<'w> {
    world: UnsafeWorldCell<'w>,
    entity: Entity,
    location: EntityLocation,
    last_run: Tick,
    this_run: Tick,
}

impl<'w> UnsafeEntityCell<'w> {
    #[inline]
    pub(crate) fn new(
        world: UnsafeWorldCell<'w>,
        entity: Entity,
        location: EntityLocation,
        last_run: Tick,
        this_run: Tick,
    ) -> Self {
        UnsafeEntityCell {
            world,
            entity,
            location,
            last_run,
            this_run,
        }
    }

    #[inline]
    #[must_use = "Omit the .id() call if you do not need to store the `Entity` identifier."]
    pub fn id(self) -> Entity {
        self.entity
    }

    #[inline]
    pub fn location(self) -> EntityLocation {
        self.location
    }

    #[inline]
    pub fn archetype(self) -> &'w Archetype {
        &self.world.archetypes()[self.location.archetype_id]
    }

    #[inline]
    pub fn world(self) -> UnsafeWorldCell<'w> {
        self.world
    }

    #[inline]
    pub fn contains<T: Component>(self) -> bool {
        self.contains_type_id(TypeId::of::<T>())
    }

    #[inline]
    pub fn contains_id(self, component_id: ComponentId) -> bool {
        self.archetype().contains(component_id)
    }

    #[inline]
    pub fn contains_type_id(self, type_id: TypeId) -> bool {
        let Some(id) = self.world.components().get_id(type_id) else {
            return false;
        };
        self.contains_id(id)
    }

    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeEntityCell`] has permission to access the component
    /// - no other mutable references to the component exist at the same time
    #[inline]
    pub unsafe fn get<T: Component>(self) -> Option<&'w T> {
        let component_id = self.world.components().get_valid_id(TypeId::of::<T>())?;
        // SAFETY: `storage_type` is correct (T component_id + T::STORAGE_TYPE); `location` is valid; proper aliasing is promised by caller.
        unsafe {
            get_component(
                self.world,
                component_id,
                T::STORAGE_TYPE,
                self.entity,
                self.location,
            )
            // SAFETY: returned component is of type T
            .map(|value| value.deref::<T>())
        }
    }

    /// Retrieves the change ticks for the given component. This can be useful for implementing change
    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeEntityCell`] has permission to access the component
    /// - no other mutable references to the component exist at the same time
    #[inline]
    pub unsafe fn get_change_ticks<T: Component>(self) -> Option<ComponentTicks> {
        let component_id = self.world.components().get_valid_id(TypeId::of::<T>())?;

        // SAFETY: entity location is valid; proper world access is promised by caller.
        unsafe {
            get_ticks(
                self.world,
                component_id,
                T::STORAGE_TYPE,
                self.entity,
                self.location,
            )
        }
    }

    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeEntityCell`] has permission to access the component mutably
    /// - no other references to the component exist at the same time
    #[inline]
    pub unsafe fn get_mut<T: Component<Mutability = Mutable>>(self) -> Option<Mut<'w, T>> {
        // SAFETY: trait bound `T: Component<Mutability = Mutable>` ensures component is mutable; same safety requirements.
        unsafe { self.get_mut_assume_mutable() }
    }

    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeEntityCell`] has permission to access the component mutably
    /// - no other references to the component exist at the same time
    /// - the component `T` is mutable
    #[inline]
    pub unsafe fn get_mut_assume_mutable<T: Component>(self) -> Option<Mut<'w, T>> {
        // SAFETY: same safety requirements
        unsafe { self.get_mut_using_ticks_assume_mutable(self.last_run, self.this_run) }
    }

    /// # Safety
    /// It is the caller's responsibility to ensure that
    /// - the [`UnsafeEntityCell`] has permission to access the component mutably
    /// - no other references to the component exist at the same time
    /// - The component `T` is mutable
    #[inline]
    pub(crate) unsafe fn get_mut_using_ticks_assume_mutable<T: Component>(
        &self,
        last_change_tick: Tick,
        change_tick: Tick,
    ) -> Option<Mut<'w, T>> {
        self.world.assert_allows_mutable_access();

        let component_id = self.world.components().get_valid_id(TypeId::of::<T>())?;

        // SAFETY: `storage_type` is correct; `location` is valid; aliasing rules are ensured by caller.
        unsafe {
            get_component_and_ticks(
                self.world,
                component_id,
                T::STORAGE_TYPE,
                self.entity,
                self.location,
            )
            .map(|(value, cells)| {
                Mut {
                    // SAFETY: returned component is of type T
                    value: value.assert_unique().deref_mut::<T>(),
                    ticks: ComponentTicksMut::from_tick_cells(cells, last_change_tick, change_tick),
                }
            })
        }
    }
}

impl<'w> UnsafeWorldCell<'w> {
    #[inline]
    /// # Safety
    /// - the returned `Table` is only used in ways that this [`UnsafeWorldCell`] has permission for.
    /// - the returned `Table` is only used in ways that would not conflict with any existing borrows of world data.
    unsafe fn fetch_table(self, location: EntityLocation) -> Option<&'w Table> {
        // SAFETY: caller ensures returned data is not misused and we have not created any borrows of component/resource data.
        unsafe { self.storages().tables.get(location.table_id) }
    }

    #[inline]
    /// # Safety
    /// - the returned `ComponentSparseSet` is only used in ways that this [`UnsafeWorldCell`] has permission for.
    /// - the returned `ComponentSparseSet` is only used in ways that would not conflict with any existing
    ///   borrows of world data.
    unsafe fn fetch_sparse_set(self, component_id: ComponentId) -> Option<&'w ComponentSparseSet> {
        // SAFETY: caller ensures returned data is not misused and we have not created any borrows
        // of component/resource data
        unsafe { self.storages() }.sparse_sets.get(component_id)
    }
}

/// Get an untyped pointer to a particular [`Component`] on a particular [`Entity`] in the provided [`World`].
/// # Safety
/// - `location` must refer to an archetype that contains `entity`
///   the archetype
/// - `component_id` must be valid
/// - `storage_type` must accurately reflect where the components for `component_id` are stored.
/// - the caller must ensure that no aliasing rules are violated
#[inline]
unsafe fn get_component(
    world: UnsafeWorldCell<'_>,
    component_id: ComponentId,
    storage_type: StorageType,
    entity: Entity,
    location: EntityLocation,
) -> Option<Ptr<'_>> {
    // SAFETY: caller ensure aliasing rules; archetypes only store valid table_rows.
    unsafe {
        match storage_type {
            StorageType::Table => world
                .fetch_table(location)?
                .get_component(component_id, location.table_row),
            StorageType::SparseSet => world.fetch_sparse_set(component_id)?.get(entity),
        }
    }
}

/// Get an untyped pointer to a particular [`Component`] and its [`ComponentTicks`]
/// # Safety
/// - `location` must refer to an archetype that contains `entity`
/// - `component_id` must be valid
/// - `storage_type` must accurately reflect where the components for `component_id` are stored.
/// - the caller must ensure that no aliasing rules are violated
#[inline]
unsafe fn get_component_and_ticks(
    world: UnsafeWorldCell<'_>,
    component_id: ComponentId,
    storage_type: StorageType,
    entity: Entity,
    location: EntityLocation,
) -> Option<(Ptr<'_>, ComponentTickCells<'_>)> {
    match storage_type {
        StorageType::Table => {
            // SAFETY: caller upholds aliasing rules
            let table = unsafe { world.fetch_table(location)? };
            let col = table.get_column(component_id)?;
            let row = location.table_row;

            // SAFETY: the row is valid because `location` came from a live entity, and the caller ensures
            // aliasing rules
            Some(unsafe {
                (
                    col.get_data_unchecked(row),
                    ComponentTickCells {
                        added: col.get_added_tick_unchecked(row),
                        changed: col.get_changed_tick_unchecked(row),
                        summary_tick: col.get_summary_tick(),
                    },
                )
            })
        }
        StorageType::SparseSet => {
            // SAFETY: caller upholds aliasing rules
            unsafe { world.fetch_sparse_set(component_id) }?.get_with_ticks(entity)
        }
    }
}

/// Get the [`ComponentTicks`] on a particular [`Entity`]
/// # Safety
/// - `location` must refer to an archetype that contains `entity`
///   the archetype
/// - `component_id` must be valid
/// - `storage_type` must accurately reflect where the components for `component_id` are stored.
/// - the caller must ensure that no aliasing rules are violated
#[inline]
unsafe fn get_ticks(
    world: UnsafeWorldCell<'_>,
    component_id: ComponentId,
    storage_type: StorageType,
    entity: Entity,
    location: EntityLocation,
) -> Option<ComponentTicks> {
    // SAFETY: caller ensure aliasing rules; archetypes only store valid table_rows.
    unsafe {
        match storage_type {
            StorageType::Table => {
                let table = world.fetch_table(location)?;
                table.get_ticks_unchecked(component_id, location.table_row)
            }
            StorageType::SparseSet => world.fetch_sparse_set(component_id)?.get_ticks(entity),
        }
    }
}
