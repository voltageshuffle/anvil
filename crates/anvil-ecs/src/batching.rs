//! Batch sizing for [`QueryParIter`](crate::query::QueryParIter).

/// How a parallel query iteration splits the largest matched table or archetype into batches: its length divided
/// by `threads * batches_per_thread` (rounded up), at least `min_batch_size`.
#[derive(Clone, Copy, Debug)]
pub struct BatchingStrategy {
    pub(crate) min_batch_size: u32,
    pub(crate) batches_per_thread: u32,
}

impl Default for BatchingStrategy {
    fn default() -> Self {
        Self::new()
    }
}

impl BatchingStrategy {
    /// One batch per thread, no minimum size.
    pub const fn new() -> Self {
        Self {
            min_batch_size: 1,
            batches_per_thread: 1,
        }
    }

    /// The smallest batch to hand out.
    pub const fn min_batch_size(mut self, batch_size: usize) -> Self {
        self.min_batch_size = batch_size as u32;
        self
    }

    /// More batches per thread balance uneven work at a higher scheduling cost.
    pub const fn batches_per_thread(mut self, batches_per_thread: usize) -> Self {
        debug_assert!(batches_per_thread > 0);
        self.batches_per_thread = batches_per_thread as u32;
        self
    }
}
