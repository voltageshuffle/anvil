//! A scoped fork-join thread pool over a no-std port of `async-executor` (`ComputeTaskPool`, what the ECS schedules
//! run on), and plain background jobs (`Job`: a closure on a worker thread, its result polled later).
//!
//! ANVIL-PATCH (forked from the upstream 0.20.1 task crate): the pool runs on `anvil_platform` threads and `anvil_executor`
//! (async-executor ported without std), never touching `std`; there are no `catch_unwind` paths
//! (every profile aborts on panic). Only the multi-threaded compute pool is kept.
#![no_std]

extern crate alloc;

mod anvil_executor;
mod job;
mod task_pool;
mod thread_executor;
mod unit_scope;
mod usages;

pub use job::{Job, start_jobs};
pub use task_pool::{Scope, TaskPool};
pub use thread_executor::ThreadExecutor;
pub use unit_scope::{UnitScope, UnitSlot};
pub use usages::ComputeTaskPool;
