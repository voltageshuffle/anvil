//! Our `compiler_builtins`: the crate every `#![no_std]` crate's injected `extern crate compiler_builtins` names
//! (each crate depends on it under that name; anvil-core's module doc). It holds the functions LLVM calls by name
//! instead of inlining, nothing else: the C memory functions ([`mem`]: `memcpy`, `memmove`, `memset`, `memcmp`,
//! `bcmp`, `strlen`; Windows also `wcslen` and `__chkstk`) and the float functions ([`float`]: `fmod`, `fmodf`,
//! `__powisf2`, `__powidf2`).
//! A link fails on any library call missing here: add it, specialised for x86-64-v3.
//!
//! On Linux they are hidden symbols, so code in the libraries opened at run time keeps glibc's (see [`mem`]).
//!
//! `#![no_builtins]`, as the real `compiler_builtins`: LLVM never turns these functions' own loops back into calls
//! to themselves, and the crate stays out of LTO. rustc links only `no_builtins` crates' objects after a fat LTO
//! (it takes every other crate's code to be inside the LTO module), and LLVM emits these calls after LTO, so without
//! it a fat-LTO build drops this object: `fmod` fails to link and the memory functions silently come from glibc.
#![no_std]
#![feature(compiler_builtins)]
#![allow(internal_features)]
#![compiler_builtins]
#![no_builtins]
// No tests (`test = false`), but `clippy --all-targets` still checks the lib test; a custom runner keeps the harness
// from loading the sysroot's `std` / `test`, whose `core` would clash with ours.
#![cfg_attr(
    test,
    feature(custom_test_frameworks),
    test_runner(crate::test_runner),
    reexport_test_harness_main = "test_main",
    no_main
)]

mod float;
mod mem;

#[cfg(test)]
fn test_runner(_: &[&dyn Fn()]) {}
