//! Platform shims: locks, atomics, time, hashing and hash collections with the `std` API on `no_std` + `alloc`.
//!
//! ANVIL-PATCH (forked from the upstream 0.20.1 platform crate): `sync::Mutex` is a `anvil_platform` futex mutex, `time::Instant` the OS
//! monotonic clock, `thread::sleep` a real sleep and `future::block_on` parks the thread instead of spinning.
//! Only Linux and Windows x86-64 are targeted, so there are no portable-atomic, web or `std` fallbacks.
#![no_std]

extern crate alloc;

pub mod cell;
pub mod collections;
pub mod future;
pub mod hash;
pub mod sync;
pub mod thread;
pub mod time;

/// Items of the `std` prelude that `alloc` lacks, for `no_std` crates.
pub mod prelude {
    pub use alloc::{
        borrow::ToOwned, boxed::Box, format, string::String, string::ToString, vec, vec::Vec,
    };
}
