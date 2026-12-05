use super::TaskPool;
use anvil_base::sync::Once;
use core::ops::Deref;

static COMPUTE_TASK_POOL: Once<ComputeTaskPool> = Once::new();

/// The global task pool for CPU work that must be done to deliver the next frame (parallel systems and queries).
#[derive(Debug)]
pub struct ComputeTaskPool(TaskPool);

impl ComputeTaskPool {
    /// The global instance, initialized with `f` if it is not yet.
    pub fn get_or_init(f: impl FnOnce() -> TaskPool) -> &'static Self {
        COMPUTE_TASK_POOL.call_once(|| Self(f()))
    }

    /// The global instance; panics if it was never initialized (it is by the first multi-threaded schedule run).
    pub fn get() -> &'static Self {
        COMPUTE_TASK_POOL
            .get()
            .expect("The ComputeTaskPool has not been initialized yet. Please call ComputeTaskPool::get_or_init beforehand.")
    }
}

impl Deref for ComputeTaskPool {
    type Target = TaskPool;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
