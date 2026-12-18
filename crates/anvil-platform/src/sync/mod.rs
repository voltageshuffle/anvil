//! Locks and per-thread slots without std. No poisoning: every profile aborts on panic.

mod futex;
mod mutex;
mod once;
mod parker;
mod per_thread;

pub use core::sync::atomic;
pub use mutex::{Mutex, MutexGuard};
pub use once::{LazyLock, Once};
pub use parker::Parker;
pub use per_thread::PerThread;
