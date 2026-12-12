//! Batch sizing for [`QueryParIter`](crate::query::QueryParIter).

use core::num::NonZeroU32;

#[derive(Clone, Copy, Debug)]
pub struct BatchingStrategy {
    pub(crate) min_batch_size: u32,
    pub(crate) batches_per_thread: NonZeroU32,
}

impl Default for BatchingStrategy {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchingStrategy {
    pub const fn new() -> Self {
        Self {
            min_batch_size: 1,
            batches_per_thread: NonZeroU32::MIN,
        }
    }

    pub const fn min_batch_size(mut self, batch_size: u32) -> Self {
        self.min_batch_size = batch_size;
        self
    }

    pub const fn batches_per_thread(mut self, batches_per_thread: NonZeroU32) -> Self {
        self.batches_per_thread = batches_per_thread;
        self
    }
}
