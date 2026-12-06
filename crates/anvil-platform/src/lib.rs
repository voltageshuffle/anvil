//! The OS primitives the engine needs, written against the OS directly so the crates above stay `no_std`.
//!
//! - [`time`]: monotonic [`time::Instant`], precise [`time::sleep`].
//! - [`thread`]: named spawn with a stack size, [`thread::scope`], [`thread::available_parallelism`], a dense
//!   per-thread [`thread::index`], [`thread::LocalKey`].
//! - [`sync`]: futex [`sync::Mutex`], [`sync::Parker`], [`sync::PerThread`] (one cache-line slot per thread).
//! - [`dylib`]: `dlopen` / `LoadLibrary`, so `anvil-window` and the renderer reach system libraries without linking.
//! - [`signal`]: Ctrl-C as a flag.
//! - [`fs`], [`path`]: files and directories on UTF-8 `&str` paths (positioned reads, no cursor).
//! - [`mod@env`], [`process`], [`io`] ([`io::Stderr`] for `writeln!`).
//! - [`heap`]: [`heap::Malloc`], the global allocator over the C runtime.
//! - [`math`]: [`math::Float`], the scalar float methods over hardware instructions and fast approximations (all in-house).
//!
//! No lock poisoning and no unwinding (every profile aborts on panic); threads get a fixed 2 MiB stack
//! ([`thread::STACK_SIZE`]). Targets: Linux (libc) and Windows (`extern "system"` declarations in `sys::windows`).
#![no_std]
#![feature(core_float_math, thread_local, core_intrinsics, repr_simd)]
#![allow(internal_features)]
extern crate alloc;
#[cfg(test)]
extern crate std;

#[cfg(not(any(target_os = "linux", windows)))]
compile_error!("anvil-platform supports Linux and Windows");

pub mod heap;
// The libc crate links nothing on its own (std does that for ordinary binaries), so a `no_std` binary names the
// C library here. glibc 2.34+ has pthread and dl inside libc; the older names are kept for older systems
// (`--as-needed` drops them when empty).
#[cfg(target_os = "linux")]
#[link(name = "c")]
#[link(name = "m")]
#[link(name = "pthread")]
#[link(name = "dl")]
unsafe extern "C" {}

pub mod collections;
pub mod dylib;
pub mod env;
pub mod fs;
pub mod io;
pub mod math;
pub mod path;
pub mod process;
pub mod signal;
pub mod simd;
pub mod sync;
pub mod thread;
pub mod time;

#[cfg(windows)]
mod sys {
    pub mod windows;
}

#[cfg(test)]
mod tests;
