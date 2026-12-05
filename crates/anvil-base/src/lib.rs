//! Shims the ECS stack builds on: locks, cells, hashing and hash collections on `no_std` + `alloc`.
//!
//! ANVIL-PATCH (forked from the upstream 0.20.1 platform crate): `sync::Mutex` is the `anvil_platform` futex mutex and
//! `future::block_on` parks the thread instead of spinning. Only Linux and Windows x86-64 are targeted, so there are no
//! portable-atomic, web or `std` fallbacks.
#![no_std]

extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod cell;
pub mod collections;
pub mod future;
pub mod hash;
pub mod sync;

/// Items of the `std` prelude that `alloc` lacks, for `no_std` crates.
pub mod prelude {
    pub use alloc::{
        borrow::ToOwned, boxed::Box, format, string::String, string::ToString, vec, vec::Vec,
    };
}

#[cfg(test)]
mod tests;
