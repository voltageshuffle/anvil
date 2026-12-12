//! The engine's threads: a fork-join pool of unit jobs (`ComputeTaskPool`, what ECS schedules and parallel queries
//! run on) and background jobs (`Job`: a closure on a low-priority worker, its result polled later).
//!
//! ANVIL-PATCH (forked from the upstream 0.20.1 task crate): no futures, wakers or async executor. The pool runs on
//! `anvil_platform` threads and futex parkers, never touching `std`; there are no `catch_unwind` paths (every
//! profile aborts on panic).
#![no_std]

extern crate alloc;

mod job;
mod task_pool;
mod unit_scope;

pub use job::{Job, start_jobs};
pub use task_pool::{ComputeTaskPool, TaskPool};
pub use unit_scope::{UnitScope, UnitSlot};
