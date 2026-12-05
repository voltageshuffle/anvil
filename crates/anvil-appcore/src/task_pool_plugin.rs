use crate::{App, Plugin};
use anvil_tasks::{ComputeTaskPool, TaskPool, start_jobs};

/// Starts the [`anvil_tasks::Job`] workers (a quarter of the cores, 1 to 4 threads) and the
/// [`ComputeTaskPool`] (the remaining cores, at least 1).
#[derive(Default)]
pub struct TaskPoolPlugin;

impl Plugin for TaskPoolPlugin {
    fn build(&self, _app: &mut App) {
        let total = anvil_platform::thread::available_parallelism();
        let job_threads = total.div_ceil(4).clamp(1, 4).min(total);
        start_jobs(job_threads);
        ComputeTaskPool::get_or_init(|| TaskPool::new((total - job_threads).max(1)));
    }
}
