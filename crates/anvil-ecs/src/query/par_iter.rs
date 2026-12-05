use crate::{
    batching::BatchingStrategy, change_detection::Tick, world::unsafe_world_cell::UnsafeWorldCell,
};

use super::{QueryData, QueryFilter, QueryItem, QueryState};

/// A parallel iterator over query results of a [`Query`](crate::system::Query), created by
/// [`Query::par_iter`](crate::system::Query::par_iter) and [`Query::par_iter_mut`](crate::system::Query::par_iter_mut).
pub struct QueryParIter<'w, 's, D: QueryData, F: QueryFilter> {
    pub(crate) world: UnsafeWorldCell<'w>,
    pub(crate) state: &'s QueryState<D, F>,
    pub(crate) last_run: Tick,
    pub(crate) this_run: Tick,
    pub(crate) batching: BatchingStrategy,
}

impl<'w, 's, D: QueryData, F: QueryFilter> QueryParIter<'w, 's, D, F> {
    /// Sets how the largest matched table or archetype is split into batches.
    #[inline]
    pub fn batching_strategy(mut self, strategy: BatchingStrategy) -> Self {
        self.batching = strategy;
        self
    }

    /// Runs `func` on each query result in parallel.
    ///
    /// The [`ComputeTaskPool`](anvil_tasks::ComputeTaskPool) must be initialized.
    #[inline]
    pub fn for_each<FN: Fn(QueryItem<'w, D>) + Send + Sync + Clone>(self, func: FN) {
        self.for_each_init(|| {}, |_, item| func(item));
    }

    /// Runs `func` on each query result in parallel on a value returned by `init`.
    ///
    /// `init` may be called multiple times per thread, and the values it returns may be discarded between tasks.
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
        if thread_count <= 1 {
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
            let batch_size = self.get_batch_size(thread_count);
            // SAFETY: as above.
            unsafe {
                self.state.par_fold_init_unchecked_manual(
                    init,
                    self.world,
                    batch_size,
                    func,
                    self.last_run,
                    self.this_run,
                );
            }
        }
    }

    /// `max_items / (threads * batches_per_thread)` rounded up, at least `min_batch_size`.
    fn get_batch_size(&self, thread_count: usize) -> u32 {
        let id_iter = self.state.matched_storage_ids.iter();
        let max_items = if self.state.is_dense {
            // SAFETY: We only access table metadata.
            let tables = unsafe { &self.world.world_metadata().storages().tables };
            id_iter
                // SAFETY: The if check ensures that matched_storage_ids stores TableIds
                .map(|id| unsafe { tables[id.table_id].entity_count() })
                .max()
        } else {
            let archetypes = &self.world.archetypes();
            id_iter
                // SAFETY: The if check ensures that matched_storage_ids stores ArchetypeIds
                .map(|id| unsafe { archetypes[id.archetype_id].len() })
                .max()
        }
        .unwrap_or(0) as usize;
        let batches = thread_count * self.batching.batches_per_thread as usize;
        max_items
            .div_ceil(batches)
            .max(self.batching.min_batch_size as usize)
            .max(1) as u32
    }
}
