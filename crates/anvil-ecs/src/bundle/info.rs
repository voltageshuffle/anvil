use anvil_platform::{vec, vec::Vec};
use anvil_ptr::{MovingPtr, OwningPtr};
use anvil_utils::TypeIdHashMap;
use core::{any::TypeId, ptr::NonNull};

use crate::{
    archetype::{Archetype, BundleComponentStatus, ComponentStatus},
    bundle::{Bundle, DynamicBundle},
    change_detection::Tick,
    component::{
        ComponentId, Components, ComponentsRegistrator, RequiredComponentConstructor, StorageType,
    },
    dense::Bits,
    entity::Entity,
    query::DebugCheckedUnwrap as _,
    storage::{SparseSetIndex, SparseSets, Storages, Table, TableRow},
};

/// For a specific [`World`](crate::world::World), this stores a unique value identifying a type of a registered [`Bundle`].
#[derive(Clone, Copy, Eq, PartialEq, Hash)]
pub struct BundleId(usize);

impl BundleId {
    #[inline]
    pub fn index(self) -> usize {
        self.0
    }
}

impl SparseSetIndex for BundleId {
    #[inline]
    fn sparse_set_index(&self) -> usize {
        self.index()
    }
}

/// What to do on insertion if a component already exists.
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum InsertMode {
    Replace,
    Keep,
}

/// Stores metadata associated with a specific type of [`Bundle`] for a given [`World`](crate::world::World).
pub struct BundleInfo {
    pub(super) id: BundleId,

    /// The list of all components contributed by the bundle (including Required Components). This is in
    /// # Safety
    /// Every ID in this list must be valid within the World that owns the [`BundleInfo`],
    /// must have its storage initialized (i.e. columns created in tables, sparse set created),
    /// and the range (0..`explicit_components_len`) must be in the same order as the source bundle
    /// type writes its components in.
    pub(super) contributed_component_ids: Vec<ComponentId>,

    pub(super) required_component_constructors: Vec<RequiredComponentConstructor>,
}

impl BundleInfo {
    /// Create a new [`BundleInfo`].
    /// # Safety
    ///
    /// Every ID in `component_ids` must be valid within the World that owns the `BundleInfo`
    /// and must be in the same order as the source bundle type writes its components in.
    unsafe fn new(
        storages: &mut Storages,
        components: &Components,
        mut component_ids: Vec<ComponentId>,
        id: BundleId,
    ) -> BundleInfo {
        // Membership of the explicit ids, by dense component index; doubles as duplicate detection.
        let mut explicit_component_ids = Bits::default();
        for &id in &component_ids {
            if explicit_component_ids.put(id.index()) {
                panic!();
            }
        }

        // Required components in depth-first order, first occurrence wins.
        let mut depth_first_components = Vec::new();
        let mut depth_first_seen = Bits::default();
        for &component_id in &component_ids {
            // SAFETY: caller has verified that all ids are valid
            let info = unsafe { components.get_info_unchecked(component_id) };

            for (required_id, required_component) in info.required_components().all.iter() {
                if !depth_first_seen.put(required_id.index()) {
                    depth_first_components.push((required_id, *required_component));
                }
            }

            storages.prepare_component(component_id, info);
        }

        let required_components = depth_first_components
            .into_iter()
            .filter(|&(required_id, _)| !explicit_component_ids.contains(required_id.index()))
            .inspect(|&(required_id, _)| {
                // SAFETY: These ids came out of the passed `components`, so they must be valid.
                storages.prepare_component(required_id, unsafe {
                    components.get_info_unchecked(required_id)
                });
                component_ids.push(required_id);
            })
            .map(|(_, required_component)| required_component.constructor)
            .collect::<Vec<_>>();

        // SAFETY: The caller ensures that component_ids:; is valid for the associated world; has had its storage initialized.
        BundleInfo {
            id,
            contributed_component_ids: component_ids,
            required_component_constructors: required_components,
        }
    }

    #[inline]
    pub const fn id(&self) -> BundleId {
        self.id
    }

    #[inline]
    pub(super) fn explicit_components_len(&self) -> usize {
        self.contributed_component_ids.len() - self.required_component_constructors.len()
    }

    #[inline]
    pub fn explicit_components(&self) -> &[ComponentId] {
        &self.contributed_component_ids[0..self.explicit_components_len()]
    }

    #[inline]
    pub fn required_components(&self) -> &[ComponentId] {
        &self.contributed_component_ids[self.explicit_components_len()..]
    }

    #[inline]
    pub fn contributed_components(&self) -> &[ComponentId] {
        &self.contributed_component_ids
    }

    #[inline]
    pub fn iter_explicit_components(&self) -> impl Iterator<Item = ComponentId> + Clone + '_ {
        self.explicit_components().iter().copied()
    }

    #[inline]
    pub fn iter_contributed_components(&self) -> impl Iterator<Item = ComponentId> + Clone + '_ {
        self.contributed_components().iter().copied()
    }

    pub fn iter_required_components(&self) -> impl Iterator<Item = ComponentId> + '_ {
        self.required_components().iter().copied()
    }

    /// This writes components from a given [`Bundle`] to the given entity.
    /// # Safety
    ///
    /// `bundle_component_status` must return the "correct" [`ComponentStatus`] for each component
    /// in the [`Bundle`], with respect to the entity's original archetype (prior to the bundle being added).
    ///
    /// For example, if the original archetype already has `ComponentA` and `T` also has `ComponentA`, the status
    /// should be `Existing`. If the original archetype does not have `ComponentA`, the status should be `Added`.
    ///
    /// When "inserting" a bundle into an existing entity, [`ArchetypeAfterBundleInsert`](crate::archetype::SpawnBundleStatus)
    /// should be used, which will report `Added` vs `Existing` status based on the current archetype's structure.
    ///
    /// When spawning a bundle, [`SpawnBundleStatus`](crate::archetype::SpawnBundleStatus) can be used instead,
    /// which removes the need to look up the [`ArchetypeAfterBundleInsert`](crate::archetype::ArchetypeAfterBundleInsert)
    /// in the archetype graph, which requires ownership of the entity's current archetype.
    ///
    /// Regardless of how this is used, if `T::Effect: !NoBundleEffect` then [`apply_effect`](crate::bundle::DynamicBundle::apply_effect) must be called
    /// exactly once on `bundle` after this function is called  before returning to user-space safe code.
    /// This is currently only doable via use of [`MovingPtr::partial_move`].
    ///
    /// `table` must be the "new" table for `entity`. `table_row` must have space allocated for the
    /// `entity`, `bundle` must match this [`BundleInfo`]'s type
    #[inline]
    pub(super) unsafe fn write_components<'a, T: DynamicBundle, S: BundleComponentStatus>(
        &self,
        table: &mut Table,
        sparse_sets: &mut SparseSets,
        bundle_component_status: &S,
        required_components: impl Iterator<Item = &'a RequiredComponentConstructor>,
        entity: Entity,
        table_row: TableRow,
        change_tick: Tick,
        bundle: MovingPtr<'_, T>,
        insert_mode: InsertMode,
    ) {
        // ANVIL-PATCH: the per-component write (`write_one`) is shared by all bundle types; it depends only on the
        // component id and the status type.
        let mut writer = ComponentWriter {
            info: self,
            table,
            sparse_sets,
            status: bundle_component_status,
            entity,
            table_row,
            change_tick,
            insert_mode,
            bundle_component: 0,
        };
        let mut write_component = bind_lifetime(|storage_type, component_ptr| {
            // SAFETY: as `write_components`; called once per bundle component, in order.
            unsafe { writer.write_one(storage_type, component_ptr) }
        });
        fn bind_lifetime<F: FnMut(StorageType, OwningPtr<'_>)>(func: F) -> F {
            func
        }
        // SAFETY: storage type correct per precondition; `apply_effect` called if required per precondition.
        unsafe { T::get_components(bundle, &mut write_component) };
        let ComponentWriter {
            table, sparse_sets, ..
        } = writer;

        for required_component in required_components {
            // SAFETY: we're in write_components
            unsafe {
                required_component.initialize(table, sparse_sets, change_tick, table_row, entity);
            }
        }
    }
}

/// The state of one [`BundleInfo::write_components`]: `bundle_component` is the index of the next component.
struct ComponentWriter<'a, S> {
    info: &'a BundleInfo,
    table: &'a mut Table,
    sparse_sets: &'a mut SparseSets,
    status: &'a S,
    entity: Entity,
    table_row: TableRow,
    change_tick: Tick,
    insert_mode: InsertMode,
    bundle_component: usize,
}

impl<S: BundleComponentStatus> ComponentWriter<'_, S> {
    /// Writes the next bundle component from `component_ptr`.
    ///
    /// # Safety
    /// As [`BundleInfo::write_components`]; `component_ptr` is the next component of the bundle and is stored as
    /// `storage_type`.
    #[inline]
    unsafe fn write_one(&mut self, storage_type: StorageType, component_ptr: OwningPtr<'_>) {
        let Self {
            info,
            ref mut table,
            ref mut sparse_sets,
            status: bundle_component_status,
            entity,
            table_row,
            change_tick,
            insert_mode,
            bundle_component,
        } = *self;
        // SAFETY: bundle_component is a valid index per unsafe bundle impl
        let component_id = *unsafe {
            info.contributed_component_ids
                .get_unchecked(bundle_component)
        };
        // SAFETY: bundle_component is a valid index per unsafe bundle impl
        let status = unsafe { bundle_component_status.get_status(bundle_component) };
        match storage_type {
            StorageType::Table => {
                let column =
                    // SAFETY: If component_id is in self.component_ids, BundleInfo::new ensures that
                    // the target table contains the component.
                    unsafe { table.get_column_mut(component_id).debug_checked_unwrap() };
                match (status, insert_mode) {
                    // SAFETY: table_row valid per preconditions; component_ptr valid per unsafe bundle impl.
                    (ComponentStatus::Added, _) => unsafe {
                        column.initialize(table_row, component_ptr, change_tick);
                    },
                    // SAFETY: table_row valid per preconditions; component_ptr valid per unsafe bundle impl.
                    (ComponentStatus::Existing, InsertMode::Replace) => unsafe {
                        column.replace(table_row, component_ptr, change_tick);
                    },
                    (ComponentStatus::Existing, InsertMode::Keep) => {
                        if let Some(drop_fn) = column.get_drop() {
                            // SAFETY: component_ptr valid per unsafe bundle impl
                            unsafe { drop_fn(component_ptr) };
                        }
                    }
                }
            }
            StorageType::SparseSet => {
                let sparse_set =
                    // SAFETY: If component_id is in self.component_ids, BundleInfo::new ensures that
                    // a sparse set exists for the component.
                    unsafe { sparse_sets.get_mut(component_id).debug_checked_unwrap() };
                match (status, insert_mode) {
                    // SAFETY: component_ptr valid per unsafe bundle impl
                    (ComponentStatus::Added, _) | (_, InsertMode::Replace) => unsafe {
                        sparse_set.insert(entity, component_ptr, change_tick);
                    },
                    (ComponentStatus::Existing, InsertMode::Keep) => {
                        if let Some(drop_fn) = sparse_set.get_drop() {
                            // SAFETY: component_ptr valid per unsafe bundle impl
                            unsafe { drop_fn(component_ptr) };
                        }
                    }
                }
            }
        }
        self.bundle_component += 1;
    }
}

impl BundleInfo {
    /// Internal method to initialize a required component from an [`OwningPtr`]. This should ultimately be called
    /// # Safety
    ///
    /// `component_ptr` must point to a required component value that matches the given `component_id`. The `storage_type` must match
    /// the type associated with `component_id`. The `entity` and `table_row` must correspond to an entity with an uninitialized
    /// component matching `component_id`.
    ///
    /// This method _should not_ be called outside of [`BundleInfo::write_components`].
    /// For more information, read the [`BundleInfo::write_components`] safety docs.
    /// This function inherits the safety requirements defined there.
    pub(crate) unsafe fn initialize_required_component(
        table: &mut Table,
        sparse_sets: &mut SparseSets,
        change_tick: Tick,
        table_row: TableRow,
        entity: Entity,
        component_id: ComponentId,
        storage_type: StorageType,
        component_ptr: OwningPtr,
    ) {
        // SAFETY: if component_id is in required_components, `BundleInfo::new` ensured that the storage exists.
        unsafe {
            match storage_type {
                StorageType::Table => {
                    let column = table.get_column_mut(component_id).debug_checked_unwrap();
                    column.initialize(table_row, component_ptr, change_tick);
                }
                StorageType::SparseSet => {
                    let sparse_set = sparse_sets.get_mut(component_id).debug_checked_unwrap();
                    sparse_set.insert(entity, component_ptr, change_tick);
                }
            }
        }
    }
}

pub(crate) enum ArchetypeMoveType {
    SameArchetype,
    NewArchetypeSameTable { new_archetype: NonNull<Archetype> },
    NewArchetypeNewTable { new_archetype: NonNull<Archetype> },
}

/// `T`'s component ids, registering them; the fn pointer `register_info_cold` takes.
fn collect_component_ids<T: Bundle>(components: &mut ComponentsRegistrator) -> Vec<ComponentId> {
    T::component_ids(components).collect()
}

/// Metadata for bundles. Stores a [`BundleInfo`] for each type of [`Bundle`] in a given world.
#[derive(Default)]
pub struct Bundles {
    bundle_infos: Vec<BundleInfo>,
    bundle_ids: TypeIdHashMap<BundleId>,
    /// Single-component bundle per [`ComponentId::index`]; `None` until first used.
    dynamic: Vec<Option<(BundleId, StorageType)>>,
}

impl Bundles {
    #[inline]
    pub fn get_id(&self, type_id: TypeId) -> Option<BundleId> {
        self.bundle_ids.get(&type_id).copied()
    }

    /// Registers a new [`BundleInfo`] for a statically known type.
    /// # Safety
    ///
    /// `components` and `storages` must be from the same [`World`](crate::world::World) as `self`.
    pub(crate) unsafe fn register_info<T: Bundle>(
        &mut self,
        components: &mut ComponentsRegistrator,
        storages: &mut Storages,
    ) -> BundleId {
        // ANVIL-PATCH: only the lookup is generic; first-use registration is one shared cold copy.
        if let Some(&id) = self.bundle_ids.get(&TypeId::of::<T>()) {
            return id;
        }
        // SAFETY: ensured by caller.
        unsafe {
            self.register_info_cold(
                TypeId::of::<T>(),
                collect_component_ids::<T>,
                components,
                storages,
            )
        }
    }

    /// # Safety
    /// As [`Self::register_info`]; `type_id` is not registered yet.
    #[cold]
    #[inline(never)]
    unsafe fn register_info_cold(
        &mut self,
        type_id: TypeId,
        component_ids: fn(&mut ComponentsRegistrator) -> Vec<ComponentId>,
        components: &mut ComponentsRegistrator,
        storages: &mut Storages,
    ) -> BundleId {
        let component_ids = component_ids(components);
        let id = BundleId(self.bundle_infos.len());
        let bundle_info =
            // SAFETY: T::component_id ensures:; its info was created; appropriate storage for it has been initialized.
            unsafe { BundleInfo::new(storages, components, component_ids, id) };
        self.bundle_infos.push(bundle_info);
        self.bundle_ids.insert(type_id, id);
        id
    }

    /// # Safety
    /// A [`BundleInfo`] with the given [`BundleId`] must have been initialized for this instance of `Bundles`.
    #[inline]
    pub(crate) unsafe fn get_unchecked(&self, id: BundleId) -> &BundleInfo {
        // SAFETY: Bundle exists per precondition
        unsafe { self.bundle_infos.get_unchecked(id.0) }
    }

    /// The single-component bundle of `component_id` and its storage type, created on first use.
    #[inline]
    pub(crate) fn init_component_info(
        &mut self,
        storages: &mut Storages,
        components: &Components,
        component_id: ComponentId,
    ) -> (BundleId, StorageType) {
        let index = component_id.index();
        if let Some(Some(entry)) = self.dynamic.get(index) {
            return *entry;
        }
        let storage_type = components
            .get_info(component_id)
            .unwrap_or_else(|| panic!())
            .storage_type();
        let id = BundleId(self.bundle_infos.len());
        let bundle_info =
            // SAFETY: `component_id` is valid as it was just checked
            unsafe { BundleInfo::new(storages, components, vec![component_id], id) };
        self.bundle_infos.push(bundle_info);
        if self.dynamic.len() <= index {
            self.dynamic.resize(index + 1, None);
        }
        let entry = (id, storage_type);
        self.dynamic[index] = Some(entry);
        entry
    }
}
