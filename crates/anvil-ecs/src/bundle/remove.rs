use anvil_platform::slice::SliceSort as _;
use anvil_platform::vec::Vec;
use anvil_ptr::ConstNonNull;
use core::ptr::NonNull;

use crate::{
    archetype::{Archetype, ArchetypeId, Archetypes},
    bundle::{Bundle, BundleId, BundleInfo},
    component::{ComponentId, Components, StorageType},
    entity::{Entity, EntityLocation},
    observer::{Observers, REMOVE},
    query::DebugCheckedUnwrap as _,
    storage::{SparseSets, Storages, Table, TableId},
    world::{World, unsafe_world_cell::UnsafeWorldCell},
};

// SAFETY: Pointers are valid for 'w and belong to `world` (as we have exclusive world access, our pointers can't be invalidated externally).
pub(crate) struct BundleRemover<'w> {
    world: UnsafeWorldCell<'w>,
    bundle_info: ConstNonNull<BundleInfo>,
    old_and_new_table: Option<(TableId, TableId)>,
    old_archetype: NonNull<Archetype>,
    new_archetype: NonNull<Archetype>,
}

impl<'w> BundleRemover<'w> {
    /// Creates a new [`BundleRemover`], if such a remover would do anything.
    /// # Safety
    /// Caller must ensure that `archetype_id` is valid
    #[inline]
    pub(crate) unsafe fn new<T: Bundle>(
        world: &'w mut World,
        archetype_id: ArchetypeId,
        require_all: bool,
    ) -> Option<Self> {
        let bundle_id = world.register_bundle_info::<T>();

        // SAFETY: we initialized this bundle_id in `init_info`, and caller ensures archetype is valid.
        unsafe { Self::new_with_id(world, archetype_id, bundle_id, require_all) }
    }

    /// Creates a new [`BundleRemover`], if such a remover would do anything.
    /// # Safety
    /// - `bundle_id` must correspond to an existing bundle in `world`.
    /// - `archetype_id` must correspond to a valid archetype in `world`.
    // ANVIL-PATCH: shared by every bundle type's `new` (binary size).
    #[inline(never)]
    pub(crate) unsafe fn new_with_id(
        world: &'w mut World,
        archetype_id: ArchetypeId,
        bundle_id: BundleId,
        require_all: bool,
    ) -> Option<Self> {
        // SAFETY: Bundle exists per precondition
        let bundle_info = unsafe { world.bundles.get_unchecked(bundle_id) };
        // SAFETY: Caller ensures archetype and bundle ids are correct.
        let new_archetype_id = unsafe {
            bundle_info.remove_bundle_from_archetype(
                &mut world.archetypes,
                &mut world.storages,
                &world.components,
                &world.observers,
                archetype_id,
                !require_all,
            )
        };
        let new_archetype_id = new_archetype_id?;

        // SAFETY: The caller ensures `archetype_id` is valid; `new_archetype_id` was just created or fetched from the archetype graph.
        let (old_archetype, new_archetype) = unsafe {
            world
                .archetypes
                .get_maybe_disjoint_mut(archetype_id, new_archetype_id)
        };
        let new_archetype = new_archetype?;

        let tables = (old_archetype.table_id() != new_archetype.table_id())
            .then_some((old_archetype.table_id(), new_archetype.table_id()));

        let remover = Self {
            bundle_info: bundle_info.into(),
            new_archetype: new_archetype.into(),
            old_archetype: old_archetype.into(),
            old_and_new_table: tables,
            world: world.as_unsafe_world_cell(),
        };
        Some(remover)
    }

    pub fn empty_pre_remove(
        _: &mut SparseSets,
        _: Option<&mut Table>,
        _: &Components,
        _: &[ComponentId],
    ) -> (bool, ()) {
        (true, ())
    }

    /// Performs the removal.
    /// # Safety
    /// - `location` must have the same archetype as the remover.
    /// - `location` must be valid for the given `Entity`.
    #[inline]
    pub(crate) unsafe fn remove<T: 'static>(
        &mut self,
        entity: Entity,
        location: EntityLocation,
        pre_remove: impl FnOnce(
            &mut SparseSets,
            Option<&mut Table>,
            &Components,
            &[ComponentId],
        ) -> (bool, T),
    ) -> (EntityLocation, T) {
        // Hooks
        // SAFETY: all bundle components exist in World
        unsafe {
            // SAFETY: We only keep access to archetype/bundle data.
            let mut deferred_world = self.world.into_deferred();
            let bundle_components_in_archetype = || {
                self.bundle_info
                    .as_ref()
                    .iter_explicit_components()
                    .filter(|component_id| self.old_archetype.as_ref().contains(*component_id))
            };
            deferred_world.trigger_on_discard(
                self.old_archetype.as_ref(),
                entity,
                bundle_components_in_archetype(),
            );
            if self.old_archetype.as_ref().has_remove_observer() {
                deferred_world.trigger_observers(REMOVE, entity, bundle_components_in_archetype());
            }
            deferred_world.trigger_on_remove(
                self.old_archetype.as_ref(),
                entity,
                bundle_components_in_archetype(),
            );
        }

        // Read after the observers above, which may have advanced it.
        let present = self.world.change_tick();
        // SAFETY: We still have the cell, so this is unique, it doesn't conflict with other references, and we drop it shortly.
        // We will not use it to invalidate the bundle_info or archetype pointers.
        let world = unsafe { self.world.world_mut() };

        let (needs_drop, pre_remove_result) = pre_remove(
            &mut world.storages.sparse_sets,
            // SAFETY: The `TableId`s in `old_and_new_table` were retrieved from valid `Archetype`s.
            self.old_and_new_table.map(|old_and_new_table| unsafe {
                world.storages.tables.get_unchecked_mut(old_and_new_table.0)
            }),
            &world.components,
            // SAFETY: bundle_info valid for 'w, returned reference is only live for the pre_remove call
            unsafe { self.bundle_info.as_ref() }.explicit_components(),
        );

        // Handle sparse set removes
        // SAFETY: bundle_info valid for 'w, returned reference is only live for the loop
        for component_id in unsafe { self.bundle_info.as_ref() }.iter_explicit_components() {
            // SAFETY: old_archetype valid for 'w, returned reference is only live for the loop
            let old_archetype = unsafe { self.old_archetype.as_ref() };
            if let Some(storage_type) = old_archetype.get_storage_type(component_id) {
                world.removed_components.write(component_id, entity);

                if storage_type == StorageType::SparseSet {
                    // SAFETY: the archetype holds this sparse-set component, so its set exists.
                    let sparse_set = unsafe {
                        world
                            .storages
                            .sparse_sets
                            .get_mut(component_id)
                            .debug_checked_unwrap()
                    };
                    sparse_set.remove(entity);
                }
            }
        }

        let remove_result =
            // SAFETY: Pointer valid for 'w; we have no life references into world.archetypes
            unsafe { self.old_archetype.as_mut() }.swap_remove(location.archetype_row);
        if let Some(swapped_entity) = remove_result.swapped_entity {
            // SAFETY: the swapped entity was in this archetype, so it is spawned.
            let swapped_location = unsafe {
                world
                    .entities
                    .get_spawned(swapped_entity)
                    .debug_checked_unwrap()
            };

            // SAFETY: entity already existed, it's archetype_row just changed
            unsafe {
                world.entities.update_existing_location(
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

        let new_location = if let Some((old_table_id, new_table_id)) = self.old_and_new_table {
            let move_result = if needs_drop {
                // SAFETY: In this branch, `old_table_id` and `new_table_id` were determined to be different in `Self::new_with_id`.
                unsafe {
                    world.storages.tables.move_row::<true>(
                        old_table_id,
                        new_table_id,
                        location.table_row,
                        present,
                    )
                }
            } else {
                // SAFETY: In this branch, `old_table_id` and `new_table_id` were determined to be different in `Self::new_with_id`.
                unsafe {
                    world.storages.tables.move_row::<false>(
                        old_table_id,
                        new_table_id,
                        location.table_row,
                        present,
                    )
                }
            };

            // SAFETY: move_result.new_row is a valid position in new_archetype's table
            let new_location = unsafe {
                self.new_archetype
                    .as_mut()
                    .allocate(entity, move_result.new_row)
            };

            if let Some(swapped_entity) = move_result.swapped_entity {
                // SAFETY: the swapped entity was in the old table, so it is spawned.
                let swapped_location = unsafe {
                    world
                        .entities
                        .get_spawned(swapped_entity)
                        .debug_checked_unwrap()
                };

                // SAFETY: Entity existed but is now at new table row
                unsafe {
                    world.entities.update_existing_location(
                        swapped_entity.index(),
                        Some(EntityLocation {
                            archetype_id: swapped_location.archetype_id,
                            archetype_row: swapped_location.archetype_row,
                            table_id: swapped_location.table_id,
                            table_row: location.table_row,
                        }),
                    )
                };
                world.archetypes[swapped_location.archetype_id]
                    .set_entity_table_row(swapped_location.archetype_row, location.table_row);
            }

            new_location
        } else {
            // The tables are the same
            // SAFETY: pointer valid for 'w, reference life only for this line, no other references into world.archetypes currently exist.
            unsafe {
                self.new_archetype
                    .as_mut()
                    .allocate(entity, location.table_row)
            }
        };

        // SAFETY: The entity is valid and has been moved to the new location already.
        unsafe {
            world
                .entities
                .update_existing_location(entity.index(), Some(new_location));
        }

        (new_location, pre_remove_result)
    }
}

impl BundleInfo {
    /// Removes a bundle from the given archetype and returns the resulting archetype and whether a new archetype was created.
    /// # Safety
    /// `archetype_id` must exist and components in `bundle_info` must exist
    pub(crate) unsafe fn remove_bundle_from_archetype(
        &self,
        archetypes: &mut Archetypes,
        storages: &mut Storages,
        components: &Components,
        observers: &Observers,
        archetype_id: ArchetypeId,
        intersection: bool,
    ) -> Option<ArchetypeId> {
        let archetype_after_remove_result = {
            let edges = archetypes[archetype_id].edges();
            if intersection {
                edges.get_archetype_after_bundle_remove(self.id())
            } else {
                edges.get_archetype_after_bundle_take(self.id())
            }
        };
        let result = if let Some(result) = archetype_after_remove_result {
            result
        } else {
            let mut next_table_components;
            let mut next_sparse_set_components;
            let next_table_id;
            {
                let current_archetype = &mut archetypes[archetype_id];
                let mut removed_table_components = Vec::new();
                let mut removed_sparse_set_components = Vec::new();
                for component_id in self.iter_explicit_components() {
                    if current_archetype.contains(component_id) {
                        // SAFETY: bundle components were already initialized by bundles.get_info
                        let component_info = unsafe { components.get_info_unchecked(component_id) };
                        match component_info.storage_type() {
                            StorageType::Table => removed_table_components.push(component_id),
                            StorageType::SparseSet => {
                                removed_sparse_set_components.push(component_id);
                            }
                        }
                    } else if !intersection {
                        current_archetype
                            .edges_mut()
                            .cache_archetype_after_bundle_take(self.id(), None);
                        return None;
                    }
                }

                removed_table_components.unstable_sort();
                removed_sparse_set_components.unstable_sort();
                next_table_components = current_archetype.table_components().collect();
                next_sparse_set_components = current_archetype.sparse_set_components().collect();
                sorted_remove(&mut next_table_components, &removed_table_components);
                sorted_remove(
                    &mut next_sparse_set_components,
                    &removed_sparse_set_components,
                );

                next_table_id = if removed_table_components.is_empty() {
                    current_archetype.table_id()
                } else {
                    // SAFETY: all components in next_table_components exist
                    unsafe {
                        storages
                            .tables
                            .get_id_or_insert(&next_table_components, components)
                    }
                };
            }

            // SAFETY: table id was created if it doesn't exist; components exists as they are already part of the old archetype.
            let new_archetype_id = unsafe {
                archetypes.get_id_or_insert(
                    components,
                    observers,
                    next_table_id,
                    next_table_components,
                    next_sparse_set_components,
                )
            };
            Some(new_archetype_id)
        };
        let current_archetype = &mut archetypes[archetype_id];
        if intersection {
            current_archetype
                .edges_mut()
                .cache_archetype_after_bundle_remove(self.id(), result);
        } else {
            current_archetype
                .edges_mut()
                .cache_archetype_after_bundle_take(self.id(), result);
        }
        result
    }
}

fn sorted_remove<T: Eq + Ord + Copy>(source: &mut Vec<T>, remove: &[T]) {
    let mut remove_index = 0;
    source.retain(|value| {
        while remove_index < remove.len() && *value > remove[remove_index] {
            remove_index += 1;
        }

        if remove_index < remove.len() {
            *value != remove[remove_index]
        } else {
            true
        }
    });
}
