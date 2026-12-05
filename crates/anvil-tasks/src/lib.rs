//! Task pools: a scoped fork-join thread pool over a no-std port of `async-executor`.
//!
//! ANVIL-PATCH (forked from the upstream 0.20.1 task crate): the pool runs on `anvil_platform` threads and `anvil_executor`
//! (async-executor ported without std), never touching `std`; there are no `catch_unwind` paths
//! (every profile aborts on panic); `available_parallelism` asks the OS directly. Only the multi-threaded
//! pool is kept.
#![no_std]

extern crate alloc;

mod anvil_executor;
mod task_pool;
mod thread_executor;
mod usages;

pub use anvil_base::future::block_on;
pub use async_task::Task;
pub use futures_lite;
pub use futures_lite::future::poll_once;
pub use task_pool::{Scope, TaskPool, TaskPoolBuilder};
pub use thread_executor::ThreadExecutor;
pub use usages::{AsyncComputeTaskPool, ComputeTaskPool, IoTaskPool};

/// The tasks prelude.
pub mod prelude {
    pub use crate::{AsyncComputeTaskPool, ComputeTaskPool, IoTaskPool, block_on};
}

/// Gets the logical CPU core count available to the current process; at least 1.
pub fn available_parallelism() -> usize {
    // ANVIL-PATCH: the OS answer (upstream is 1 without `std`).
    anvil_platform::thread::available_parallelism()
}
