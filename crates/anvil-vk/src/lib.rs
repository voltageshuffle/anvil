//! Vulkan 1.3 bindings for the renderer, `no_std` and dependency-free.
//!
//! [`generated`] is produced by `anvil-vkgen` (the `anvil-vkgen` tool) from Khronos' `vk.xml`: only
//! the commands listed in `subset.txt` and the types they reach. Handles, enums and bitmasks are transparent
//! integer newtypes, structs are `#[repr(C)]` with a `Default` that zeroes them and sets `s_type`, and the
//! commands are plain function pointers in three tables loaded by name: [`EntryFns`] (global), [`InstanceFns`]
//! and [`DeviceFns`]. There are no wrapper methods: callers write `(fns.cmd_draw)(cb, 3, 1, 0, 0)`.
//!
//! The crate never loads a library. The caller opens the Vulkan loader, resolves `vkGetInstanceProcAddr` and
//! hands each table a `get` closure over `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr`.
//!
//! To use another command, add `command <vkName>` (and its `extension`) to `subset.txt` and regenerate; the
//! command line is in that file's header.
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

#[allow(
    non_camel_case_types,
    non_snake_case,
    non_upper_case_globals,
    unused,
    clippy::all
)]
pub mod generated;

pub use generated::*;

#[cfg(test)]
anvil_platform::test_entry!();
