//! Shims the ECS stack builds on: locks, cells, hashing and hash collections on `no_std`.
//!
//! ANVIL-PATCH (forked from the upstream 0.20.1 platform crate): `sync::Mutex` is the `anvil_platform` futex mutex. Only Linux and Windows x86-64 are targeted, so there are no
//! portable-atomic, web or `std` fallbacks.
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

pub mod cell;
pub mod collections;
pub mod hash;
pub mod pod;
pub mod sync;
mod tuples;

/// The engine's containers and their traits ([`anvil_platform::prelude`]), for `no_std` crates.
pub mod prelude {
    pub use anvil_platform::prelude::*;
}

#[cfg(test)]
mod tests;

#[cfg(test)]
anvil_platform::test_entry!();
