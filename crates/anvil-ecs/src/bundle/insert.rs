use alloc::vec::Vec;
use anvil_ptr::{ConstNonNull, MovingPtr};
use core::ptr::NonNull;

use crate::{
    archetype::{Archetype, ArchetypeAfterBundleInsert, ArchetypeId, Archetypes, ComponentStatus},
    bundle::{ArchetypeMoveType, Bundle, BundleId, BundleInfo, DynamicBundle, InsertMode},
    change_detection::Tick,
    component::{Components, StorageType},
    entity::{Entity, EntityLocation},
    observer::{INSERT, Observers},
    query::DebugCheckedUnwrap as _,
    storage::{SparseSets, Storages, Table},
    world::{World, unsafe_world_cell::UnsafeWorldCell},
};

// SAFETY: We have exclusive world access so our pointers can't be invalidated externally
pub(crate) struct BundleInserter<'w> {
    world: UnsafeWorldCell<'w>,
    bundle_info: ConstNonNull<BundleInfo>,
    archetype_after_insert: ConstNonNull<ArchetypeAfterBundleInsert>,
    archetype: NonNull<Archetype>,
    archetype_move_type: ArchetypeMoveType,
    change_tick: Tick,
}

impl<'w> BundleInserter<'w> {
    /// # Safety
    /// - `archetype_id` must correspond to a valid archetype in `world`.
    #[inline]
    pub(crate) unsafe fn new<T: Bundle>(
        world: &'w mut World,
        archetype_id: ArchetypeId,
        change_tick: Tick,
    ) -> Self {
        let bundle_id = world.register_bundle_info::<T>();

        // SAFETY: We just ensured this bundle exists
        unsafe { Self::new_with_id(world, archetype_id, bundle_id, change_tick) }
    }

    /// Creates a new [`BundleInserter`].
    /// # Safety
    /// - `bundle_id` must correspond to an existing bundle in `world`.
    /// - `archetype_id` must correspond to a valid archetype in `world`.
    // ANVIL-PATCH: shared by every bundle type's `new` (binary size).
    #[inline(never)]
    pub(crate) unsafe fn new_with_id(
        world: &'w mut World,
        archetype_id: ArchetypeId,
        bundle_id: BundleId,
        change_tick: Tick,
    ) -> Self {
        // SAFETY: bundle exists per precondition
        let bundle_info = unsafe { world.bundles.get_unchecked(bundle_id) };
        // SAFETY: same world
        let new_archetype_id = unsafe {
            bundle_info.insert_bundle_into_archetype(
                &mut world.archetypes,
                &mut world.storages,
                &world.components,
                &world.observers,
                archetype_id,
            )
        };

        // SAFETY: The caller ensures `archetype_id` is valid; `new_archetype_id` was just created or fetched from the archetype graph.
        let (archetype, new_archetype) = unsafe {
            world
                .archetypes
                .get_maybe_disjoint_mut(archetype_id, new_archetype_id)
        };

        // SAFETY: The edge is assured to be initialized when we called insert_bundle_into_archetype
        let archetype_after_insert = unsafe {
            archetype
                .edges()
                .get_archetype_after_bundle_insert_internal(bundle_id)
                .debug_checked_unwrap()
                .into()
        };

        let archetype_move_type = if let Some(new_archetype) = new_archetype {
            if archetype.table_id() == new_archetype.table_id() {
                ArchetypeMoveType::NewArchetypeSameTable {
                    new_archetype: new_archetype.into(),
                }
            } else {
                ArchetypeMoveType::NewArchetypeNewTable {
                    new_archetype: new_archetype.into(),
                }
            }
        } else {
            ArchetypeMoveType::SameArchetype
        };

        Self {
            archetype: archetype.into(),
            archetype_after_insert,
            bundle_info: bundle_info.into(),
            archetype_move_type,
            change_tick,
            world: world.as_unsafe_world_cell(),
        }
    }

    // A non-generic prelude to insert used to minimize duplicated monomorphized code.
    // In combination with after_insert, this can reduce compile time of engine by 10%.
    // We inline in release to avoid a minor perf loss.
    // ANVIL-PATCH: one shared copy instead of one per bundle type (binary size).
    #[inline(never)]
    unsafe fn before_insert<'a>(
        entity: Entity,
        location: EntityLocation,
        insert_mode: InsertMode,
        mut archetype: NonNull<Archetype>,
        archetype_after_insert: &ArchetypeAfterBundleInsert,
        world: &'a UnsafeWorldCell<'w>,
        archetype_move_type: &'a mut ArchetypeMoveType,
        change_tick: Tick,
    ) -> (
        &'a Archetype,
        EntityLocation,
        &'a mut SparseSets,
        &'a mut Table,
    ) {
        // SAFETY: All components in the bundle are guaranteed to exist in the World
        // as they must be initialized before creating the BundleInfo.
        unsafe {
            // SAFETY: Mutable references do not alias and will be dropped after this block
            let mut deferred_world = world.into_deferred();

            if insert_mode == InsertMode::Replace {
                let archetype = archetype.as_ref();
                deferred_world.trigger_on_discard(
                    archetype,
                    entity,
                    archetype_after_insert.existing().iter().copied(),
                );
            }
        }

        // SAFETY: Archetype gets borrowed when running the on_discard observers above.
        let archetype = unsafe { archetype.as_mut() };

        match archetype_move_type {
            ArchetypeMoveType::SameArchetype => {
                let (sparse_sets, table) = {
                    // SAFETY: has read+write perms, we do not use the `&mut World` to access archetypes, world ref will be dropped after this block
                    let world = unsafe { world.world_mut() };
                    (
                        &mut world.storages.sparse_sets,
                        &mut world.storages.tables[archetype.table_id()],
                    )
                };

                (&*archetype, location, sparse_sets, table)
            }
            ArchetypeMoveType::NewArchetypeSameTable { new_archetype } => {
                // SAFETY: Points to valid archetype, doesn't conflict with other references, will not outlive `BundleInserter::insert`
                let new_archetype = unsafe { new_archetype.as_mut() };

                let (sparse_sets, table, entities) = {
                    // SAFETY: has read+write perms, we do not use the `&mut World` to access archetypes, world ref will be dropped after this block
                    let world = unsafe { world.world_mut() };
                    (
                        &mut world.storages.sparse_sets,
                        &mut world.storages.tables[new_archetype.table_id()],
                        &mut world.entities,
                    )
                };

                let result = archetype.swap_remove(location.archetype_row);
                if let Some(swapped_entity) = result.swapped_entity {
                    let swapped_location =
                        // SAFETY: If the swap was successful, swapped_entity must be valid.
                        unsafe { entities.get_spawned(swapped_entity).debug_checked_unwrap() };
                    // SAFETY: entity already existed, its archetype_row just changed
                    unsafe {
                        entities.update_existing_location(
                            swapped_entity.index(),
                            Some(EntityLocation {
                                archetype_id: swapped_location.archetype_id,
                                archetype_row: location.archetype_row,
                                table_id: swapped_location.table_id,
                                table_row: swapped_location.table_row,
                            }),
                        )
                    };
                }
                // SAFETY: Component data already existed there
                let new_location = unsafe { new_archetype.allocate(entity, result.table_row) };
                // SAFETY: Entity and therefore index already exists, location was just allocated
                unsafe { entities.update_existing_location(entity.index(), Some(new_location)) };

                (&*new_archetype, new_location, sparse_sets, table)
            }
            ArchetypeMoveType::NewArchetypeNewTable { new_archetype } => {
                // SAFETY: Points to valid archetype, doesn't conflict with other references, will not outlive `BundleInserter::insert`
                let new_archetype = unsafe { new_archetype.as_mut() };

                // SAFETY: Mutable references do not alias and will be dropped after this block
                let (archetypes_ptr, tables, sparse_sets, entities) = {
                    // SAFETY: has read+write perms, we do not use the `&mut World` to access archetypes, world ref will be dropped after this block
                    let world = unsafe { world.world_mut() };
                    let archetype_ptr: *mut Archetype = world.archetypes.archetypes.as_mut_ptr();
                    (
                        archetype_ptr,
                        &mut world.storages.tables,
                        &mut world.storages.sparse_sets,
                        &mut world.entities,
                    )
                };
                let result = archetype.swap_remove(location.archetype_row);
                if let Some(swapped_entity) = result.swapped_entity {
                    let swapped_location =
                        // SAFETY: If the swap was successful, swapped_entity must be valid.
                        unsafe { entities.get_spawned(swapped_entity).debug_checked_unwrap() };
                    // SAFETY: Existing entity has changed archetype row
                    unsafe {
                        entities.update_existing_location(
                            swapped_entity.index(),
                            Some(EntityLocation {
                                archetype_id: swapped_location.archetype_id,
                                archetype_row: location.archetype_row,
                                table_id: swapped_location.table_id,
                                table_row: swapped_location.table_row,
                            }),
                        )
                    };
                }

                // SAFETY: Since `ArchetypeMoveType` is `NewArchetypeNewTable`, the entity's old table was determined to be different from its new table in `Self::new_with_id`.
                let move_result = unsafe {
                    tables.move_row::<true>(
                        location.table_id,
                        new_archetype.table_id(),
                        result.table_row,
                        change_tick,
                    )
                };

                // SAFETY: Table data has been moved to this table/row, sparse set data was already valid
                let new_location = unsafe { new_archetype.allocate(entity, move_result.new_row) };
                // SAFETY: Entity exists & location was just allocated
                unsafe { entities.update_existing_location(entity.index(), Some(new_location)) };

                if let Some(swapped_entity) = move_result.swapped_entity {
                    let swapped_location =
                        // SAFETY: If the swap was successful, swapped_entity must be valid.
                        unsafe { entities.get_spawned(swapped_entity).debug_checked_unwrap() };

                    // SAFETY: Existing entity has changed archetype row
                    unsafe {
                        entities.update_existing_location(
                            swapped_entity.index(),
                            Some(EntityLocation {
                                archetype_id: swapped_location.archetype_id,
                                archetype_row: swapped_location.archetype_row,
                                table_id: swapped_location.table_id,
                                table_row: result.table_row,
                            }),
                        )
                    };

                    if archetype.id() == swapped_location.archetype_id {
                        archetype
                            .set_entity_table_row(swapped_location.archetype_row, result.table_row);
                    } else if new_archetype.id() == swapped_location.archetype_id {
                        new_archetype
                            .set_entity_table_row(swapped_location.archetype_row, result.table_row);
                    } else {
                        // SAFETY: the only two borrowed archetypes are above and we just did collision checks
                        unsafe {
                            (*archetypes_ptr.add(swapped_location.archetype_id.index()))
                                .set_entity_table_row(
                                    swapped_location.archetype_row,
                                    result.table_row,
                                );
                        }
                    }
                }

                (
                    &*new_archetype,
                    new_location,
                    sparse_sets,
                    move_result.new_table,
                )
            }
        }
    }

    /// # Safety
    /// - `entity` must currently exist in the source archetype for this inserter.
    /// - `location` must be `entity`'s location in the archetype.
    /// - `T` must match this [`BundleInserter`] type used to create
    /// - If `T::Effect: !NoBundleEffect.`, then [`apply_effect`] must be called exactly once on
    ///   `bundle` after this function before returning to user-space safe code.
    /// - The value pointed to by `bundle` must not be accessed for anything other than [`apply_effect`]
    ///   or dropped.
    #[inline]
    pub(crate) unsafe fn insert<T: DynamicBundle>(
        &mut self,
        entity: Entity,
        location: EntityLocation,
        bundle: MovingPtr<'_, T>,
        insert_mode: InsertMode,
    ) -> EntityLocation {
        // SAFETY: Points to valid data; the reference doesn't escape this function; This points to data in the world, but.
        let archetype_after_insert = unsafe { self.archetype_after_insert.as_ref() };

        let (new_archetype, new_location) = {
            // Non-generic prelude extracted to improve compile time by minimizing monomorphized code.
            // SAFETY: before_insert is functionally part of this function
            let (new_archetype, new_location, sparse_sets, table) = unsafe {
                Self::before_insert(
                    entity,
                    location,
                    insert_mode,
                    self.archetype,
                    archetype_after_insert,
                    &self.world,
                    &mut self.archetype_move_type,
                    self.change_tick,
                )
            };

            // SAFETY: bundle component status determined in `insert_bundle_into_archetype`.
            unsafe {
                self.bundle_info.as_ref().write_components(
                    table,
                    sparse_sets,
                    archetype_after_insert,
                    archetype_after_insert.required_components.iter(),
                    entity,
                    new_location.table_row,
                    self.change_tick,
                    bundle,
                    insert_mode,
                );
            }

            (new_archetype, new_location)
        };

        // SAFETY: We have no outstanding mutable references to world as they were dropped
        let deferred_world = unsafe { self.world.into_deferred() };

        Self::after_insert(
            entity,
            insert_mode,
            archetype_after_insert,
            new_archetype,
            deferred_world,
        );

        new_location
    }

    // A non-generic postlude to insert used to minimize duplicated monomorphized code.
    // In combination with before_insert, this can reduce compile time of engine by 10%.
    // We inline in release to avoid a minor perf loss.
    // ANVIL-PATCH: one shared copy instead of one per bundle type (binary size).
    #[inline(never)]
    fn after_insert(
        entity: Entity,
        insert_mode: InsertMode,
        archetype_after_insert: &ArchetypeAfterBundleInsert,
        new_archetype: &Archetype,
        mut deferred_world: crate::world::DeferredWorld<'_>,
    ) {
        // SAFETY: All components in the bundle are guaranteed to exist in the World
        // as they must be initialized before creating the BundleInfo.
        unsafe {
            match insert_mode {
                InsertMode::Replace => {
                    deferred_world.trigger_on_insert(
                        new_archetype,
                        entity,
                        archetype_after_insert.inserted().iter().copied(),
                    );
                    if new_archetype.has_insert_observer() {
                        deferred_world.trigger_observers(
                            INSERT,
                            entity,
                            archetype_after_insert.inserted().iter().copied(),
                        );
                    }
                }
                InsertMode::Keep => {
                    deferred_world.trigger_on_insert(
                        new_archetype,
                        entity,
                        archetype_after_insert.added().iter().copied(),
                    );
                    if new_archetype.has_insert_observer() {
                        deferred_world.trigger_observers(
                            INSERT,
                            entity,
                            archetype_after_insert.added().iter().copied(),
                        );
                    }
                }
            }
        }
    }
}

impl BundleInfo {
    /// Inserts a bundle into the given archetype and returns the resulting archetype.
    /// # Safety
    /// `components` must be the same components as passed in [`Self::new`]
    pub(crate) unsafe fn insert_bundle_into_archetype(
        &self,
        archetypes: &mut Archetypes,
        storages: &mut Storages,
        components: &Components,
        observers: &Observers,
        archetype_id: ArchetypeId,
    ) -> ArchetypeId {
        if let Some(archetype_after_insert_id) = archetypes[archetype_id]
            .edges()
            .get_archetype_after_bundle_insert(self.id)
        {
            return archetype_after_insert_id;
        }
        let mut new_table_components = Vec::new();
        let mut new_sparse_set_components = Vec::new();
        let mut bundle_status = Vec::with_capacity(self.explicit_components_len());
        let mut added_required_components = Vec::new();
        let mut added = Vec::new();
        let mut existing = Vec::new();

        let current_archetype = &mut archetypes[archetype_id];
        for component_id in self.iter_explicit_components() {
            if current_archetype.contains(component_id) {
                bundle_status.push(ComponentStatus::Existing);
                existing.push(component_id);
            } else {
                bundle_status.push(ComponentStatus::Added);
                added.push(component_id);
                // SAFETY: component_id exists
                let component_info = unsafe { components.get_info_unchecked(component_id) };
                match component_info.storage_type() {
                    StorageType::Table => new_table_components.push(component_id),
                    StorageType::SparseSet => new_sparse_set_components.push(component_id),
                }
            }
        }

        for (index, component_id) in self.iter_required_components().enumerate() {
            if !current_archetype.contains(component_id) {
                added_required_components.push(self.required_component_constructors[index]);
                added.push(component_id);
                // SAFETY: component_id exists
                let component_info = unsafe { components.get_info_unchecked(component_id) };
                match component_info.storage_type() {
                    StorageType::Table => {
                        new_table_components.push(component_id);
                    }
                    StorageType::SparseSet => {
                        new_sparse_set_components.push(component_id);
                    }
                }
            }
        }

        if new_table_components.is_empty() && new_sparse_set_components.is_empty() {
            let edges = current_archetype.edges_mut();
            edges.cache_archetype_after_bundle_insert(
                self.id,
                archetype_id,
                bundle_status,
                added_required_components,
                added,
                existing,
            );
            archetype_id
        } else {
            let table_id;
            let table_components;
            let sparse_set_components;
            {
                let current_archetype = &archetypes[archetype_id];
                table_components = if new_table_components.is_empty() {
                    table_id = current_archetype.table_id();
                    current_archetype.table_components().collect()
                } else {
                    new_table_components.extend(current_archetype.table_components());
                    new_table_components.sort_unstable();
                    // SAFETY: all component ids in `new_table_components` exist
                    table_id = unsafe {
                        storages
                            .tables
                            .get_id_or_insert(&new_table_components, components)
                    };

                    new_table_components
                };

                sparse_set_components = if new_sparse_set_components.is_empty() {
                    current_archetype.sparse_set_components().collect()
                } else {
                    new_sparse_set_components.extend(current_archetype.sparse_set_components());
                    new_sparse_set_components.sort_unstable();
                    new_sparse_set_components
                };
            };
            // SAFETY: ids in self must be valid
            let new_archetype_id = unsafe {
                archetypes.get_id_or_insert(
                    components,
                    observers,
                    table_id,
                    table_components,
                    sparse_set_components,
                )
            };

            archetypes[archetype_id]
                .edges_mut()
                .cache_archetype_after_bundle_insert(
                    self.id,
                    new_archetype_id,
                    bundle_status,
                    added_required_components,
                    added,
                    existing,
                );
            new_archetype_id
        }
    }
}
