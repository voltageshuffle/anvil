//! The OS primitives the engine needs, written against the OS directly so the crates above stay `no_std`.
//!
//! - [`time`]: monotonic [`time::Instant`], precise [`time::sleep`], wall clock and local time of day.
//! - [`thread`]: named spawn with a stack size, [`thread::scope`], [`thread::available_parallelism`], a dense
//!   per-thread [`thread::index`].
//! - [`sync`]: futex [`sync::Mutex`], [`sync::Once`], [`sync::LazyLock`], [`sync::Parker`],
//!   [`sync::PerThread`] (one cache-line slot per thread).
//! - [`log`]: dev-build logging macros, compiled out of release; [`error`](mod@error): the load-path error type and
//!   macros (text only with `error-text`).
//! - [`hash`]: the engine's fixed-seed hasher under [`collections`].
//! - [`dylib`]: `dlopen` / `LoadLibrary`, so `anvil-window` and the renderer reach system libraries without linking.
//! - [`signal`]: Ctrl-C as a flag.
//! - [`fs`], [`path`]: files and directories on UTF-8 `&str` paths (positioned reads, no cursor).
//! - [`os`]: OS-specific services for the window layer (Linux descriptors, maps, waits; hosted C library errno / free).
//! - [`mod@fmt`]: text formatting without `core::fmt` ([`fmt::Fmt`] into a [`fmt::Sink`], exact number text, the
//!   `format!` / `fmt!` / `fmtln!` piece macros).
//! - [`mod@env`], [`process`] (exit, spawn and wait for children), [`io`] (`print!` family, [`io::Stdout`] /
//!   [`io::Stderr`] sinks).
//! - [`entry`](mod@entry): the `entry!` macro for `#![no_std] #![no_main]` binaries (panic handler, `main`);
//!   [`mod@test`]: the test runner for `custom_test_frameworks`.
//! - [`heap`]: the allocator (size-class slabs with thread caches, large blocks mapped alone), [`heap::trim`],
//!   [`heap::stats`].
//! - The containers, in place of the `alloc` crate (which nothing links): [`vec::Vec`] and [`string::String`]
//!   (`u32` lengths, 16 bytes; also the owned slice and owned `str`), [`boxed::Box`] (sized values), [`borrow::Cow`]
//!   / [`borrow::ToOwned`], [`slice::SliceExt`] (stable sorts, joins), [`collections`] (hash maps, `ArrayVec`,
//!   `Deque`, `BinaryHeap`, `SortedMap`/`SortedSet`), and the `vec!` / `format!` macros; [`prelude`] gathers the
//!   everyday ones.
//! - The compiler's library calls (`memcpy`, `memset`, `fmod`, ...) are `anvil-builtins`, the `compiler_builtins`
//!   every crate depends on.
//! - [`math`]: [`math::Float`], the scalar float methods over hardware instructions and fast approximations.
//! - [`arch`], [`parse`], [`utf8`]: our `core`'s intrinsics, number parsing and UTF-8, re-exported.
//!
//! No lock poisoning and no unwinding (every profile aborts on panic); threads get a fixed 2 MiB stack
//! ([`thread::STACK_SIZE`]). Targets: x86-64 Linux (system calls and the vDSO in `sys::linux`; glibc only hosts the
//! system libraries opened at run time, `sys::linux::host`) and x86-64 Windows (`extern "system"` declarations in
//! `sys::windows`).
#![no_std]
// A test build is a `no_main` binary on the crate's own runner (`test` module): see `entry` and `test`.
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    test_runner(crate::test::runner),
    reexport_test_harness_main = "test_main"
)]
#![feature(thread_local, repr_simd, min_specialization, dropck_eyepatch)]
#![cfg_attr(target_os = "linux", feature(native_link_modifiers_as_needed))]
#![allow(internal_features)]

#[cfg(not(all(target_arch = "x86_64", any(target_os = "linux", windows))))]
compile_error!("anvil-platform supports x86-64 Linux and Windows");

pub mod cell;
pub mod heap;
pub mod pod;
mod tuples;
// glibc, as host of the libraries opened at run time (`sys::linux::host`; pthread and dl live in libc since 2.34).
// `-as-needed`: linked even into a binary that calls none of it (a tool without threads or `dlopen`). Dropped, a
// static non-PIE link (`-Crelocation-model=static -no-pie`) keeps `PT_INTERP` without a `DYNAMIC` segment and
// ld.so faults before `_start`.
#[cfg(target_os = "linux")]
#[link(name = "c", kind = "dylib", modifiers = "-as-needed")]
unsafe extern "C" {}

pub mod borrow;
pub mod boxed;
pub mod slice;
pub mod string;
pub mod vec;

pub mod collections;
pub mod dylib;
pub mod entry;
pub mod env;
pub mod error;
pub mod fmt;
pub mod fs;
pub mod hash;
pub mod io;
pub mod log;
pub mod math;
pub mod os;
pub mod path;
pub mod process;
pub mod signal;
pub mod simd;
pub mod sync;
pub mod test;
pub mod thread;
pub mod time;

/// The containers and traits every crate uses: `use anvil_platform::prelude::*` (the engine's preludes re-export
/// it).
pub mod prelude {
    pub use crate::borrow::{Cow, ToOwned};
    pub use crate::boxed::Box;
    pub use crate::fmt::{Fixed, Fmt, Hex, HexW, Join, Left, Right, Sink, StrBuf, Zeros};
    pub use crate::parse::Parse;
    pub use crate::slice::{SliceExt, SliceSort};
    pub use crate::string::{CStrExt, StrExt, String, ToString};
    pub use crate::vec::Vec;
    pub use crate::{fmt, fmtln, format, text, vec};
}

pub use core::{arch, parse, utf8};

mod sys {
    #[cfg(target_os = "linux")]
    pub mod linux;
    #[cfg(windows)]
    pub mod windows;
}

#[cfg(test)]
mod tests;

#[cfg(test)]
crate::test_entry!();
