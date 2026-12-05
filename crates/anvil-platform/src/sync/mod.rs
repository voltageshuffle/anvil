//! Locks and per-thread slots without std. No poisoning: every profile aborts on panic.

mod futex;
mod mutex;
mod parker;
mod per_thread;

pub use mutex::{Mutex, MutexGuard};
pub use parker::Parker;
pub use per_thread::PerThread;
