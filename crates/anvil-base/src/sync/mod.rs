//! `Arc`, atomics and locks: the futex `Mutex` from `anvil_platform` and a spinning `RwLock` / `Once` / `LazyLock`. None of them poison.

pub use alloc::sync::{Arc, Weak};
pub use anvil_platform::sync::{Mutex, MutexGuard};
pub use core::sync::atomic;
pub use spin::{LazyLock, Once, RwLock};
