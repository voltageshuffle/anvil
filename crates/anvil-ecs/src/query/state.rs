use crate::{
    archetype::{Archetype, ArchetypeGeneration, ArchetypeId},
    change_detection::Tick,
    component::ComponentId,
    entity::Entity,
    prelude::FromWorld,
    query::{FilteredAccess, FilteredAccessSet, QueryIter},
    storage::TableId,
    system::Query,
    world::{DeferredWorld, World, WorldId, unsafe_world_cell::UnsafeWorldCell},
};

use alloc::{format, vec::Vec};
use anvil_utils::prelude::DebugName;
use core::ptr;
use fixedbitset::FixedBitSet;

use super::{QueryData, QueryEntityError, QueryFilter, ROQueryItem};

/// An ID for either a table or an archetype, used for query iteration.
///
/// All ids of one [`QueryState`] are table ids if the query is dense ([`QueryState::is_dense`]) and archetype ids
/// otherwise (`D::IS_DENSE` / `F::IS_DENSE` are unrelated to that). A union instead of an enum: the variant is
/// known per query, so no discriminator is stored or branched on.
///
/// # Safety
/// Must be initialized and accessed as a [`TableId`] if the query is dense, as an [`ArchetypeId`] otherwise.
#[derive(Clone, Copy)]
pub(super) union StorageId {
    pub(super) table_id: TableId,
    pub(super) archetype_id: ArchetypeId,
}

/// Cached state of a query over a [`World`]: which tables / archetypes match, the access, and the fetch / filter state.
///
/// # Safety
///
/// If the query is not read-only, [`Self::init_access`] must be called before any method other than
/// [`QueryState::update_archetypes`] / [`QueryState::update_archetypes_unsafe_world_cell`] on a new state.
#[repr(C)]
// SAFETY NOTE:
// Do not add any new fields that use the `D` or `F` generic parameters as this may
// make `QueryState::as_readonly` unsound if not done with care.
pub struct QueryState<D: QueryData, F: QueryFilter = ()> {
    // Hot fields (read per iteration) first.
    // We keep both a bitset and a vec because iterating the vec is faster.
    pub(super) matched_storage_ids: Vec<StorageId>,
    pub(crate) fetch_state: D::State,
    pub(crate) filter_state: F::State,
    // When true `matched_storage_ids` stores `TableId`s, otherwise `ArchetypeId`s.
    pub(super) is_dense: bool,
    world_id: WorldId,
    pub(crate) archetype_generation: ArchetypeGeneration,
    /// The [`Table`](crate::storage::Table)s matched by this query.
    pub(crate) matched_tables: FixedBitSet,
    /// The [`Archetype`]s matched by this query.
    pub(crate) matched_archetypes: FixedBitSet,
    /// `D` and `F` access combined, used to check which queries can run in parallel.
    /// `Query::as_readonly` is a zero-cost conversion, so a read-only query's access may include the mutable
    /// original's accesses without having exclusive access to them.
    pub(crate) component_access: FilteredAccess,
}

impl<D: QueryData, F: QueryFilter> FromWorld for QueryState<D, F> {
    fn from_world(world: &mut World) -> Self {
        world.query_filtered()
    }
}

impl<D: QueryData, F: QueryFilter> QueryState<D, F> {
    /// Converts this `QueryState` reference to one that does not access anything mutably.
    pub fn as_readonly(&self) -> &QueryState<D::ReadOnly, F> {
        // SAFETY: invariant on `WorldQuery` trait upholds that `D::ReadOnly` has a subset of the access of `D`
        // and matches the exact same archetypes/tables; the state types are the same.
        unsafe { &*ptr::from_ref(self).cast::<QueryState<D::ReadOnly, F>>() }
    }

    /// Creates a new [`QueryState`] from a given [`World`] and inherits the result of `world.id()`.
    ///
    /// # Safety
    ///
    /// If the query is not read-only, [`Self::init_access`] must be called before any method other than the
    /// `update_archetypes` ones.
    pub unsafe fn new_unchecked(world: &mut World) -> Self {
        let fetch_state = D::init_state(world);
        let filter_state = F::init_state(world);

        let mut component_access = FilteredAccess::default();
        D::update_component_access(&fetch_state, &mut component_access);

        // Filters get their own `FilteredAccess`, so they cannot conflict with the main fetch access: they are
        // evaluated *before* a specific reference is constructed.
        let mut filter_component_access = FilteredAccess::default();
        F::update_component_access(&filter_state, &mut filter_component_access);

        // ANVIL-PATCH: the type-independent rest of the access setup is shared (`merge_filter_access`).
        merge_filter_access(&mut component_access, &filter_component_access);

        let mut state = Self {
            world_id: world.id(),
            archetype_generation: ArchetypeGeneration::initial(),
            matched_storage_ids: Vec::new(),
            is_dense: D::IS_DENSE && F::IS_DENSE,
            fetch_state,
            filter_state,
            component_access,
            matched_tables: Default::default(),
            matched_archetypes: Default::default(),
        };
        state.update_archetypes(world);
        state
    }

    /// Adds the access of this query to `component_access_set`; panics if it conflicts with a previous access.
    pub fn init_access(
        &self,
        system_name: Option<&str>,
        component_access_set: &mut FilteredAccessSet,
        world: UnsafeWorldCell,
    ) {
        let conflicts = component_access_set.get_conflicts_single(&self.component_access);
        if !conflicts.is_empty() {
            let mut accesses = conflicts.format_conflict_list(world);
            // Access list may be empty (if access to all components requested)
            if !accesses.is_empty() {
                accesses.push(' ');
            }
            let type_name = DebugName::type_name::<Query<D, F>>();
            let type_name = type_name.shortname();
            let system = system_name
                .map(|name| format!(" in system {name}"))
                .unwrap_or_default();
            panic!(
                "error[B0001]: {type_name}{system} accesses component(s) {accesses}in a way that conflicts with a previous system parameter. Consider using `Without<T>` to create disjoint Queries or merging conflicting Queries into a `ParamSet`.",
            );
        }

        component_access_set.add(self.component_access.clone());
    }

    /// Creates a new [`QueryState`] from a given [`World`] and inherits the result of `world.id()`.
    pub fn new(world: &mut World) -> Self {
        // SAFETY: We immediately call `init_access`
        let state = unsafe { Self::new_unchecked(world) };
        state.init_access(None, &mut FilteredAccessSet::new(), world.into());
        state
    }

    /// Creates a read-only [`Query`] from the given [`QueryState`] and [`World`].
    pub fn query<'w, 's>(&'s mut self, world: &'w World) -> Query<'w, 's, D::ReadOnly, F> {
        self.update_archetypes(world);
        self.validate_world(world.id());
        // SAFETY:
        // - We have read access to the entire world, and we call `as_readonly()` so the query only performs read access.
        // - We called `validate_world`.
        unsafe {
            let world = world.as_unsafe_world_cell_readonly();
            self.as_readonly().query_unchecked_manual_with_ticks(
                world,
                world.last_change_tick(),
                world.change_tick(),
            )
        }
    }

    /// Creates a [`Query`] from the given [`QueryState`] and [`World`].
    pub fn query_mut<'w, 's>(
        &'s mut self,
        world: impl Into<DeferredWorld<'w>>,
    ) -> Query<'w, 's, D, F> {
        let mut world = world.into();
        let last_run = world.last_change_tick();
        let this_run = world.change_tick();
        // SAFETY: We have exclusive access to the entire world.
        unsafe {
            self.query_unchecked_with_ticks(world.into_unsafe_world_cell(), last_run, this_run)
        }
    }

    /// Creates a [`Query`] from the given [`QueryState`] and [`World`].
    ///
    /// # Safety
    ///
    /// This does not check for mutable query correctness: mutable queries must have unique access to the
    /// components they query.
    pub unsafe fn query_unchecked_with_ticks<'w, 's>(
        &'s mut self,
        world: UnsafeWorldCell<'w>,
        last_run: Tick,
        this_run: Tick,
    ) -> Query<'w, 's, D, F> {
        self.update_archetypes_unsafe_world_cell(world);
        // SAFETY:
        // - The caller ensured we have the correct access to the world.
        // - We called `update_archetypes_unsafe_world_cell`, which calls `validate_world`.
        unsafe { self.query_unchecked_manual_with_ticks(world, last_run, this_run) }
    }

    /// [`query_unchecked_with_ticks`](Self::query_unchecked_with_ticks) without updating the archetype cache: the
    /// query may skip entities in archetypes that were not cached yet.
    ///
    /// # Safety
    ///
    /// As [`query_unchecked_with_ticks`](Self::query_unchecked_with_ticks), and `world.id()` must match this state's
    /// world (not validated).
    pub unsafe fn query_unchecked_manual_with_ticks<'w, 's>(
        &'s self,
        world: UnsafeWorldCell<'w>,
        last_run: Tick,
        this_run: Tick,
    ) -> Query<'w, 's, D, F> {
        // SAFETY:
        // - The caller ensured we have the correct access to the world.
        // - The caller ensured that the world matches.
        unsafe { Query::new(world, self, last_run, this_run) }
    }

    /// Updates the cached view of the world's archetypes; required before using a non-`update` query method
    /// after the world was structurally mutated. Panics if `world` is not the one this state was created for.
    #[inline]
    pub fn update_archetypes(&mut self, world: &World) {
        self.update_archetypes_unsafe_world_cell(world.as_unsafe_world_cell_readonly());
    }

    /// [`update_archetypes`](Self::update_archetypes) for an [`UnsafeWorldCell`]; only accesses world metadata.
    pub fn update_archetypes_unsafe_world_cell(&mut self, world: UnsafeWorldCell) {
        self.validate_world(world.id());
        let generation = world.archetypes().generation();
        if self.archetype_generation == generation {
            return;
        }
        if self.component_access.required.is_clear() {
            let archetypes = world.archetypes();
            let old_generation = core::mem::replace(&mut self.archetype_generation, generation);

            for archetype in &archetypes[old_generation..] {
                // SAFETY: The validate_world call ensures that the world is the same the QueryState
                // was initialized from.
                unsafe {
                    self.new_archetype(archetype);
                }
            }
        } else {
            // if there are required components, we can optimize by only iterating through archetypes
            // that contain at least one of the required components
            let potential_archetypes = self
                .component_access
                .required
                .iter()
                .map(|component_id| world.archetypes().component_index().get(component_id))
                // select the component with the fewest archetypes
                .min_by_key(|archetypes| archetypes.len());
            if let Some(archetypes) = potential_archetypes {
                // The list is ascending: skip the archetypes that have already been processed.
                let first = archetypes.partition_point(|id| *id < self.archetype_generation.0);
                for archetype_id in &archetypes[first..] {
                    // SAFETY: get_potential_archetypes only returns archetype ids that are valid for the world
                    let archetype = &world.archetypes()[*archetype_id];
                    // SAFETY: The validate_world call ensures that the world is the same the QueryState
                    // was initialized from.
                    unsafe {
                        self.new_archetype(archetype);
                    }
                }
            }
            self.archetype_generation = generation;
        }
    }

    /// # Panics
    ///
    /// If `world_id` does not match the [`World`] this state was created for; unsafe query methods need that for soundness.
    #[inline]
    #[track_caller]
    pub fn validate_world(&self, world_id: WorldId) {
        #[inline(never)]
        #[track_caller]
        #[cold]
        fn panic_mismatched(this: WorldId, other: WorldId) -> ! {
            panic!(
                "Encountered a mismatched World. This QueryState was created from {this:?}, but a method was called using {other:?}."
            );
        }

        if self.world_id != world_id {
            panic_mismatched(self.world_id, world_id);
        }
    }

    /// Update the current [`QueryState`] with information from the provided [`Archetype`]
    /// (if applicable, i.e. if the archetype has any intersecting [`ComponentId`] with the current [`QueryState`]).
    ///
    /// # Safety
    /// `archetype` must be from the `World` this state was initialized from.
    pub unsafe fn new_archetype(&mut self, archetype: &Archetype) {
        if D::matches_component_set(&self.fetch_state, &|id| archetype.contains(id))
            && F::matches_component_set(&self.filter_state, &|id| archetype.contains(id))
            && self.matches_component_set(&|id| archetype.contains(id))
        {
            let archetype_index = archetype.id().index();
            if !self.matched_archetypes.contains(archetype_index) {
                self.matched_archetypes.grow_and_insert(archetype_index);
                if !self.is_dense {
                    self.matched_storage_ids.push(StorageId {
                        archetype_id: archetype.id(),
                    });
                }
            }
            let table_index = archetype.table_id().as_usize();
            if !self.matched_tables.contains(table_index) {
                self.matched_tables.grow_and_insert(table_index);
                if self.is_dense {
                    self.matched_storage_ids.push(StorageId {
                        table_id: archetype.table_id(),
                    });
                }
            }
        }
    }

    /// Returns `true` if this query matches a set of components. Otherwise, returns `false`.
    pub fn matches_component_set(&self, set_contains_id: &impl Fn(ComponentId) -> bool) -> bool {
        self.component_access.filter_sets.iter().any(|set| {
            set.with.iter().all(set_contains_id)
                && set.without.iter().all(|index| !set_contains_id(index))
        })
    }

    /// Gets the read-only query result for the given [`Entity`] in `O(1)`.
    #[inline]
    pub fn get<'w>(
        &mut self,
        world: &'w World,
        entity: Entity,
    ) -> Result<ROQueryItem<'w, D>, QueryEntityError> {
        self.query(world).get_inner(entity)
    }

    /// Gets the query result for the given [`Entity`] in `O(1)`.
    #[inline]
    pub fn get_mut<'w>(
        &mut self,
        world: &'w mut World,
        entity: Entity,
    ) -> Result<D::Item<'w>, QueryEntityError> {
        self.query_mut(world).get_inner(entity)
    }

    /// Iterates the read-only query results; each matching entity once, in no guaranteed order.
    #[inline]
    pub fn iter<'w, 's>(&'s mut self, world: &'w World) -> QueryIter<'w, 's, D::ReadOnly, F> {
        self.query(world).iter_inner()
    }

    /// Iterates the query results; each matching entity once, in no guaranteed order.
    #[inline]
    pub fn iter_mut<'w, 's>(&'s mut self, world: &'w mut World) -> QueryIter<'w, 's, D, F> {
        self.query_mut(world).iter_inner()
    }

    /// Runs `func` on each query result in parallel (`dispatch` gives the batch size and job limit).
    ///
    /// # Safety
    ///
    /// The caller must have unique access to the components a mutable query accesses, and `world` must be the
    /// world this state was created for (not validated). The [`ComputeTaskPool`](anvil_tasks::ComputeTaskPool)
    /// must be initialized.
    pub(crate) unsafe fn par_fold_init_unchecked_manual<'w, 's, T, FN, INIT>(
        &'s self,
        init_accum: INIT,
        world: UnsafeWorldCell<'w>,
        dispatch: (u32, usize),
        func: FN,
        last_run: Tick,
        this_run: Tick,
    ) where
        FN: Fn(T, D::Item<'w>) -> T + Send + Sync,
        INIT: Fn() -> T + Sync + Send,
    {
        use anvil_base::sync::Mutex;
        use anvil_platform::thread::MAX_THREADS;
        use anvil_tasks::{UnitScope, UnitSlot};
        use arrayvec::ArrayVec;
        use core::mem::MaybeUninit;
        use core::ops::Range;

        let (batch_size, worker_jobs) = dispatch;
        let worker_jobs = worker_jobs.min(MAX_THREADS);

        /// The next unclaimed batch: `row` is only nonzero inside a storage of at least `batch_size` entities.
        struct Cursor {
            storage: usize,
            row: u32,
        }

        #[expect(
            clippy::large_enum_variant,
            reason = "a short-lived stack value; boxing it would allocate per claim"
        )]
        enum Claim {
            /// A slice of one large storage.
            Range(StorageId, Range<u32>),
            /// Consecutive small storages, folded into one accumulator.
            Small(ArrayVec<StorageId, 128>),
        }

        /// Table metadata shared by the jobs; only entity counts are read, and nothing mutates the tables while
        /// the query runs (the caller holds the world access for the whole call).
        struct Counts<'a>(&'a crate::storage::Tables);
        // SAFETY: shared reads of counts that no one writes during the call, as above.
        unsafe impl Sync for Counts<'_> {}
        impl Counts<'_> {
            // A method, so closures capture the whole wrapper rather than its field.
            fn get(&self) -> &crate::storage::Tables {
                self.0
            }
        }

        // SAFETY: We only access table data that has been registered in `self.component_access`.
        let tables = Counts(unsafe { &world.storages().tables });
        let archetypes = world.archetypes();
        let storage_entity_count = |storage_id: StorageId| -> u32 {
            if self.is_dense {
                // SAFETY: a dense query's ids are table ids.
                tables.get()[unsafe { storage_id.table_id }].entity_count()
            } else {
                // SAFETY: a sparse query's ids are archetype ids.
                archetypes[unsafe { storage_id.archetype_id }].len()
            }
        };

        let cursor = Mutex::new(Cursor { storage: 0, row: 0 });
        // Claims the next batch under the cursor lock; setup and the fold run after it is released.
        let claim = || -> Option<Claim> {
            let mut cursor = cursor.lock();
            loop {
                let id = *self.matched_storage_ids.get(cursor.storage)?;
                let count = storage_entity_count(id);
                if count == 0 {
                    cursor.storage += 1;
                    continue;
                }
                if count >= batch_size {
                    let len = batch_size.min(count - cursor.row);
                    let batch = cursor.row..cursor.row + len;
                    cursor.row += len;
                    if cursor.row == count {
                        cursor.storage += 1;
                        cursor.row = 0;
                    }
                    return Some(Claim::Range(id, batch));
                }
                let mut queue = ArrayVec::new();
                let mut queued = 0;
                while let Some(&id) = self.matched_storage_ids.get(cursor.storage) {
                    let count = storage_entity_count(id);
                    if count >= batch_size {
                        break;
                    }
                    cursor.storage += 1;
                    if count == 0 {
                        continue;
                    }
                    queue.push(id);
                    queued += count;
                    if queued >= batch_size || queue.is_full() {
                        break;
                    }
                }
                return Some(Claim::Small(queue));
            }
        };

        // Every job claims batches until none are left, so jobs that start late just find less to do.
        let job = |_: &UnitScope<'_>, _: u32| {
            let mut iter = self
                .query_unchecked_manual_with_ticks(world, last_run, this_run)
                .into_iter();
            let mut fold = |accum, item| func(accum, item);
            while let Some(claimed) = claim() {
                match claimed {
                    Claim::Range(storage_id, batch) => {
                        // SAFETY: `batch` lies inside the storage, whose count the claim read.
                        unsafe {
                            iter.fold_over_storage_range(
                                init_accum(),
                                &mut fold,
                                storage_id,
                                Some(batch),
                            );
                        }
                    }
                    Claim::Small(storages) => {
                        let mut accum = init_accum();
                        for storage_id in storages {
                            // SAFETY: `None` folds the whole storage.
                            accum = unsafe {
                                iter.fold_over_storage_range(accum, &mut fold, storage_id, None)
                            };
                        }
                    }
                }
            }
        };

        let mut slots = [const { MaybeUninit::<UnitSlot>::uninit() }; MAX_THREADS];
        for slot in &mut slots[..worker_jobs] {
            slot.write(UnitSlot::new());
        }
        // SAFETY: only the initialized prefix is borrowed; UnitSlot has no drop work.
        let slots = unsafe {
            core::slice::from_raw_parts_mut(slots.as_mut_ptr().cast::<UnitSlot>(), worker_jobs)
        };
        anvil_tasks::ComputeTaskPool::get().run_unit(
            slots,
            true,
            |scope| {
                for slot in 0..worker_jobs as u32 {
                    // SAFETY: each slot is in range and submitted once; slot zero runs on this thread.
                    unsafe { scope.submit(slot, slot, slot == 0) };
                }
            },
            job,
        );
    }
}

// ANVIL-PATCH: the non-generic tail of `QueryState::new_unchecked`, one copy instead of one per query type.
// Merges the filter access into the query's (filters count in the cross-query conflict check).
#[inline(never)]
fn merge_filter_access(
    component_access: &mut FilteredAccess,
    filter_component_access: &FilteredAccess,
) {
    component_access.extend(filter_component_access);
}
