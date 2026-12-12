use crate::{App, Plugin};
use anvil_tasks::{ComputeTaskPool, TaskPool, start_jobs};

/// Starts the [`anvil_tasks::Job`] workers (every core but one, at a lower priority: they take only the cores the
/// frame leaves idle, so a load burst uses the whole machine without stealing from the frame) and the
/// [`ComputeTaskPool`] (the cores less a quarter of them, 1 to 4, kept for the main thread; at least 1).
#[derive(Default)]
pub struct TaskPoolPlugin;

impl Plugin for TaskPoolPlugin {
    fn build(&self, _app: &mut App) {
        let total = anvil_platform::thread::available_parallelism();
        start_jobs((total - 1).max(1));
        let reserved = total.div_ceil(4).clamp(1, 4).min(total);
        ComputeTaskPool::get_or_init(|| TaskPool::new((total - reserved).max(1)));
    }
}
