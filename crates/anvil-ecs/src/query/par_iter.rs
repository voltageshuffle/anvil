use crate::{
    batching::BatchingStrategy, change_detection::Tick, world::unsafe_world_cell::UnsafeWorldCell,
};

use super::{QueryData, QueryFilter, QueryItem, QueryState};

pub struct QueryParIter<'w, 's, D: QueryData, F: QueryFilter> {
    pub(crate) world: UnsafeWorldCell<'w>,
    pub(crate) state: &'s QueryState<D, F>,
    pub(crate) last_run: Tick,
    pub(crate) this_run: Tick,
    pub(crate) batching: BatchingStrategy,
}

impl<'w, 's, D: QueryData, F: QueryFilter> QueryParIter<'w, 's, D, F> {
    #[inline]
    pub fn batching_strategy(mut self, strategy: BatchingStrategy) -> Self {
        self.batching = strategy;
        self
    }

    #[inline]
    pub fn for_each<FN: Fn(QueryItem<'w, D>) + Send + Sync + Clone>(self, func: FN) {
        self.for_each_init(|| {}, |_, item| func(item));
    }

    #[inline]
    pub fn for_each_init<FN, INIT, T>(self, init: INIT, func: FN)
    where
        FN: Fn(&mut T, QueryItem<'w, D>) + Send + Sync + Clone,
        INIT: Fn() -> T + Sync + Send + Clone,
    {
        let func = |mut init, item| {
            func(&mut init, item);
            init
        };
        let thread_count = anvil_tasks::ComputeTaskPool::get().thread_num();
        let (batch_size, total, nonempty_storages) = if thread_count <= 1 {
            (0, 0, 0)
        } else {
            self.get_batch_size(thread_count)
        };
        if thread_count <= 1 || total <= batch_size as usize {
            let init = init();
            // SAFETY: `QueryParIter` is only created from a world access the caller holds for `'w`
            // (see `Query::par_iter` / `par_iter_mut`), and its state was updated for the world.
            unsafe {
                self.state
                    .query_unchecked_manual_with_ticks(self.world, self.last_run, self.this_run)
                    .into_iter()
                    .fold(init, func);
            }
        } else {
            let worker_jobs = thread_count.min(total / batch_size as usize + nonempty_storages);
            // SAFETY: as above.
            unsafe {
                self.state.par_fold_init_unchecked_manual(
                    init,
                    self.world,
                    (batch_size, worker_jobs),
                    func,
                    self.last_run,
                    self.this_run,
                );
            }
        }
    }

    /// Counts only storages the filter may match ([`QueryFilter::may_match`]), so a change-filtered query
    /// over unchanged tables sizes to zero and runs inline, where iteration skips them again per table.
    fn get_batch_size(&self, thread_count: usize) -> (u32, usize, usize) {
        let id_iter = self.state.cache.matched_storage_ids.iter();
        // SAFETY: `QueryParIter` holds the world access its state registered, which covers the filter's reads.
        let mut filter = unsafe {
            F::init_fetch(
                self.world,
                &self.state.filter_state,
                self.last_run,
                self.this_run,
            )
        };
        // SAFETY: We only read table lengths and, through the filter, data the query may read.
        let tables = unsafe { &self.world.storages().tables };
        let (max_items, total, nonempty) = if self.state.cache.is_dense {
            id_iter.fold((0usize, 0usize, 0usize), |(max, sum, nonempty), id| {
                // SAFETY: The if check ensures that matched_storage_ids stores TableIds
                let table = unsafe { &tables[id.table_id] };
                let mut n = table.entity_count() as usize;
                if !F::IS_ARCHETYPAL && n != 0 {
                    // SAFETY: `table` is from the world `filter` was created for, with its state.
                    unsafe { F::set_table(&mut filter, &self.state.filter_state, table) };
                    if !F::may_match(&filter) {
                        n = 0;
                    }
                }
                (max.max(n), sum + n, nonempty + usize::from(n != 0))
            })
        } else {
            let archetypes = &self.world.archetypes();
            id_iter.fold((0usize, 0usize, 0usize), |(max, sum, nonempty), id| {
                // SAFETY: The if check ensures that matched_storage_ids stores ArchetypeIds
                let archetype = unsafe { &archetypes[id.archetype_id] };
                let mut n = archetype.len() as usize;
                if !F::IS_ARCHETYPAL && n != 0 {
                    let table = &tables[archetype.table_id()];
                    // SAFETY: `archetype` and `table` are from the world `filter` was created for, with its state.
                    unsafe {
                        F::set_archetype(&mut filter, &self.state.filter_state, archetype, table);
                    }
                    if !F::may_match(&filter) {
                        n = 0;
                    }
                }
                (max.max(n), sum + n, nonempty + usize::from(n != 0))
            })
        };
        let batches = thread_count * self.batching.batches_per_thread.get() as usize;
        let batch_size = max_items
            .div_ceil(batches)
            .max(self.batching.min_batch_size as usize)
            .max(1) as u32;
        (batch_size, total, nonempty)
    }
}
