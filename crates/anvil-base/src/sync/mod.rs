//! Atomics and `anvil_platform`'s futex locks. None of them poison.

pub use anvil_platform::sync::{LazyLock, Mutex, MutexGuard, Once};
pub use core::sync::atomic;
