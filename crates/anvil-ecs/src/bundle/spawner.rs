use core::ptr::NonNull;

use anvil_ptr::{ConstNonNull, MovingPtr};

use crate::{
    archetype::{Archetype, ArchetypeId, SpawnBundleStatus},
    bundle::{Bundle, BundleId, BundleInfo, DynamicBundle, InsertMode},
    change_detection::Tick,
    entity::{Entity, EntityLocation},
    observer::INSERT,
    storage::{Table, TableRow},
    world::{World, unsafe_world_cell::UnsafeWorldCell},
};

// SAFETY: We have exclusive world access so our pointers can't be invalidated externally
pub(crate) struct BundleSpawner<'w> {
    world: UnsafeWorldCell<'w>,
    bundle_info: ConstNonNull<BundleInfo>,
    table: NonNull<Table>,
    archetype: NonNull<Archetype>,
    change_tick: Tick,
}

impl<'w> BundleSpawner<'w> {
    #[inline]
    pub fn new<T: Bundle>(world: &'w mut World, change_tick: Tick) -> Self {
        let bundle_id = world.register_bundle_info::<T>();

        // SAFETY: we initialized this bundle_id in `init_info`
        unsafe { Self::new_with_id(world, bundle_id, change_tick) }
    }

    /// Creates a new [`BundleSpawner`].
    /// # Safety
    /// Caller must ensure that `bundle_id` exists in `world.bundles`
    // ANVIL-PATCH: shared by every bundle type's `new` (binary size).
    #[inline(never)]
    pub(crate) unsafe fn new_with_id(
        world: &'w mut World,
        bundle_id: BundleId,
        change_tick: Tick,
    ) -> Self {
        // SAFETY: bundle exists per precondition
        let bundle_info = unsafe { world.bundles.get_unchecked(bundle_id) };
        // SAFETY: retrieved from same world in previous line
        let new_archetype_id = unsafe {
            bundle_info.insert_bundle_into_archetype(
                &mut world.archetypes,
                &mut world.storages,
                &world.components,
                &world.observers,
                ArchetypeId::EMPTY,
            )
        };

        let archetype = &mut world.archetypes[new_archetype_id];
        let table = &mut world.storages.tables[archetype.table_id()];
        Self {
            bundle_info: bundle_info.into(),
            table: table.into(),
            archetype: archetype.into(),
            change_tick,
            world: world.as_unsafe_world_cell(),
        }
    }

    /// # Safety
    /// - `entity` must be allocated (but non-existent),
    /// - `T` must match this [`BundleSpawner`]'s type
    /// - If `T::Effect: !NoBundleEffect.`, then [`apply_effect`](crate::bundle::DynamicBundle::apply_effect) must  be called exactly once on `bundle`
    ///   after this function returns before returning to safe code.
    /// - The value pointed to by `bundle` must not be accessed for anything other than [`apply_effect`](crate::bundle::DynamicBundle::apply_effect)
    ///   or dropped.
    #[inline]
    pub unsafe fn spawn_at<T: DynamicBundle>(
        &mut self,
        entity: Entity,
        bundle: MovingPtr<'_, T>,
    ) -> EntityLocation {
        // ANVIL-PATCH: only the component writes are per bundle type; `alloc_row` and `finish_spawn` are shared.
        // SAFETY: entity is allocated and non-existent (caller); its components are written below.
        let (table_row, location) = unsafe { self.alloc_row(entity) };
        // SAFETY: We do not make any structural changes to the archetype graph through self.world so these pointers always remain valid
        let bundle_info = unsafe { self.bundle_info.as_ref() };
        {
            // SAFETY: exclusive world access; reference does not outlife this block
            let table = unsafe { self.table.as_mut() };
            // SAFETY: has read+write perms, not used to access tables or archetypes, dropped after this block
            let sparse_sets = unsafe { &mut self.world.world_mut().storages.sparse_sets };
            // SAFETY: bundle component status is always added, as entity previously didn't exist per precondition.
            unsafe {
                bundle_info.write_components(
                    table,
                    sparse_sets,
                    &SpawnBundleStatus,
                    bundle_info.required_component_constructors.iter(),
                    entity,
                    table_row,
                    self.change_tick,
                    bundle,
                    InsertMode::Replace,
                );
            }
        }
        // SAFETY: the components at `location` were just written.
        unsafe { self.finish_spawn(entity, location) };
        location
    }

    /// The table row and archetype slot of a new `entity`.
    ///
    /// # Safety
    /// `entity` is allocated but non-existent; its components are written at the returned row before
    /// [`Self::finish_spawn`].
    #[inline(never)]
    unsafe fn alloc_row(&mut self, entity: Entity) -> (TableRow, EntityLocation) {
        // SAFETY: exclusive world access; reference does not outlife this fn
        let table = unsafe { self.table.as_mut() };
        // SAFETY: exclusive world access; reference does not outlife this fn
        let archetype = unsafe { self.archetype.as_mut() };
        // SAFETY: Component data will be written
        let table_row = unsafe { table.allocate(entity) };
        // SAFETY: row was just allocated & component data will be written
        let location = unsafe { archetype.allocate(entity, table_row) };
        (table_row, location)
    }

    /// Records `entity` at `location` and runs the bundle's insert hooks and observers.
    ///
    /// # Safety
    /// `entity`'s components were written at `location` ([`Self::alloc_row`]).
    #[inline(never)]
    unsafe fn finish_spawn(&mut self, entity: Entity, location: EntityLocation) {
        // SAFETY: Entity was just spawned at this location; has read+write perms on entities only
        unsafe {
            self.world
                .world_mut()
                .entities
                .set_location(entity.index(), Some(location));
        }
        // SAFETY: We do not make any structural changes to the archetype graph through self.world so these pointers always remain valid
        let bundle_info = unsafe { self.bundle_info.as_ref() };
        // SAFETY: We have no outstanding mutable references to world as they were dropped
        let mut deferred_world = unsafe { self.world.into_deferred() };
        // SAFETY: `DeferredWorld` cannot provide mutable access to `Archetypes`.
        let archetype = unsafe { self.archetype.as_ref() };
        // SAFETY: All components in the bundle are guaranteed to exist in the World
        // as they must be initialized before creating the BundleInfo.
        unsafe {
            deferred_world.trigger_on_insert(
                archetype,
                entity,
                bundle_info.iter_contributed_components(),
            );
            if archetype.has_insert_observer() {
                deferred_world.trigger_observers(
                    INSERT,
                    entity,
                    bundle_info.iter_contributed_components(),
                );
            }
        };
    }
}
