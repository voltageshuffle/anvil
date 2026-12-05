//! Locks and lazy cells with the `std::sync` API, over `anvil_platform` and `spin`.
//!
//! `Mutex` is a futex mutex without poisoning; the other locks spin. There is no `Condvar`, `mpsc` or `Barrier`.

pub use alloc::sync::{Arc, Weak};
pub use core::sync::atomic;
pub use lazy_lock::LazyLock;
pub use mutex::{Mutex, MutexGuard};
pub use once::OnceLock;
pub use poison::{LockResult, PoisonError, TryLockError, TryLockResult};
pub use rwlock::{RwLock, RwLockReadGuard, RwLockWriteGuard};

mod lazy_lock;
mod mutex;
mod once;
mod poison;
mod rwlock;
