//! The engine's own `core`, the lowest crate of the engine (library name `core`): the language items,
//! `Option` / `Result`, the operator, comparison, iterator, `Fn` and `Try` traits and the built-in macros, under
//! the paths the compiler and the built-in derives name (`::core::clone::Clone`, `::core::option::Option`, ...).
//! Only what the engine and its games use exists, specialised for x86-64-v3 on Linux and Windows and implemented
//! for speed first (AGENTS.md), never for parity with Rust's `core`; the API breaks freely:
//! - every panic is one trap (`ud2`): no message, no location, no formatting machinery; with
//!   `--cfg anvil_unchecked` (shipped builds) a failed check is undefined behaviour instead and the check is deleted
//!   ([`panicking`]); `or_abort` ends the process in every build;
//! - arithmetic that Rust's `core` checks at run time (`checked_*`, slice indexing) keeps its contract, but
//!   nothing is added beyond it; `get_unchecked` and friends compile to a plain access;
//! - `Debug` / `Display` / `fmt` do not exist (`anvil_platform::fmt` is the text path).
//!
//! Beyond the language surface:
//! - [`parse`]: number and `bool` text → value, fast floats by default and correctly rounded ones by request.
//! - [`utf8`]: UTF-8 validation and the byte ↔ `str` casts.
//! - [`slice::sort`]: the slice algorithms that do not allocate, one sort per kind of input.
//! - [`arch`]: the x86-64-v3 vector types and the intrinsics in use (`anvil_platform::arch`), safe where they take
//!   no pointer; [`intrinsics`]: the compiler's intrinsics, [`intrinsics::simd`] the lane-wise ones.
//! - [`time::Duration`]: one `u64` of nanoseconds.
//! - [`sync::atomic`]: the atomic types, with the memory ordering chosen at compile time.
//! - [`num::fmod`]: the float remainder kernels.
//!
//! # How crates get it
//! Every crate keeps its plain `#![no_std]` and depends on this crate under the name `core` and on
//! `anvil-builtins` under the name `compiler_builtins` (the library calls LLVM emits: `memcpy`, `fmod`, ...). The
//! `--extern` Cargo passes for both wins over the sysroot, so the `extern crate core` / `extern crate
//! compiler_builtins` that `#![no_std]` injects, the prelude import, `core::` paths and the built-in derives all
//! resolve to ours, and the sysroot's prebuilt crates are never loaded (their language items would clash). A
//! crate missing either dependency loads the sysroot's and fails with duplicate language items. No `build-std`, no
//! `rust-src`; panics are `panic = "abort"` (our `panic` language items, [`panicking`]). A link fails on any library
//! call not in `anvil-builtins`.
#![no_core]
#![feature(
    no_core,
    repr_simd,
    link_llvm_intrinsics,
    simd_ffi,
    lang_items,
    rustc_attrs,
    intrinsics,
    decl_macro,
    auto_traits,
    fundamental,
    negative_impls,
    unboxed_closures,
    prelude_import,
    coverage_attribute,
    adt_const_params,
    allow_internal_unstable,
    forced_keywords,
    arbitrary_self_types,
    transparent_unions,
    const_trait_impl,
    marker_trait_attr,
    min_specialization,
    freeze_impls
)]
// `unnecessary_transmutes`: the byte conversions are the primitives the suggested methods are built from.
#![allow(internal_features, incomplete_features, unnecessary_transmutes)]
// Clippy's advice assumes Rust's `core` underneath: its suggestions name the very methods and constants defined
// here (`unwrap_or_default`, `is_some`, `copied`, `PI`, `NAN`, ...), so following them would recurse or define a
// constant by itself. The `unsafe` traits are the language's, documented where the compiler uses them.
#![allow(
    clippy::approx_constant,
    clippy::excessive_precision,
    clippy::zero_divided_by_zero,
    clippy::missing_safety_doc,
    clippy::needless_maybe_sized,
    clippy::redundant_pattern_matching,
    clippy::manual_unwrap_or_default,
    clippy::map_clone,
    clippy::manual_ignore_case_cmp,
    clippy::match_like_matches_macro,
    clippy::explicit_auto_deref,
    clippy::partialeq_ne_impl,
    clippy::needless_as_bytes,
    clippy::while_let_on_iterator
)]
#![rustc_coherence_is_core]
// No tests (`test = false`), but `clippy --all-targets` still checks the lib test; a custom runner keeps the harness
// from loading the sysroot's `std` / `test`, whose `core` would clash with this one.
#![cfg_attr(
    test,
    feature(custom_test_frameworks),
    test_runner(crate::test_runner),
    reexport_test_harness_main = "test_main",
    no_main
)]

// `::core::..` (what the built-in derives and macros expand to) resolves to this crate from inside it too.
extern crate self as core;

// The compiler takes the prelude only if its module is declared before the import.
#[macro_use]
pub mod macros;
pub mod prelude;
#[prelude_import]
#[allow(unused_imports)]
use prelude::rust_2024::*;

pub mod alloc;
pub mod any;
pub mod arch;
pub mod array;
pub mod borrow;
pub mod cell;
pub mod char;
pub mod clone;
pub mod cmp;
pub mod convert;
pub mod default;
pub mod ffi;
pub mod future;
pub mod hash;
pub mod hint;
pub mod intrinsics;
pub mod iter;
pub mod marker;
pub mod mem;
pub mod num;
pub mod ops;
pub mod option;
pub mod panic;
pub mod panicking;
pub mod parse;
pub mod pat;
pub mod ptr;
pub mod result;
pub mod slice;
pub mod str;
pub mod sync;
pub mod time;
pub mod utf8;

/// The one-instruction float operations as free functions (`core::f32::math::mul_add`), for code that names
/// them by path.
macro_rules! float_math {
    ($t:ident) => {
        pub mod math {
            /// `a * b + c`, one rounding (FMA).
            #[inline(always)]
            pub fn mul_add(a: $t, b: $t, c: $t) -> $t {
                crate::intrinsics::fma(a, b, c)
            }
            #[inline(always)]
            pub fn trunc(x: $t) -> $t {
                crate::intrinsics::trunc(x)
            }
            #[inline(always)]
            pub fn floor(x: $t) -> $t {
                crate::intrinsics::floor(x)
            }
            #[inline(always)]
            pub fn ceil(x: $t) -> $t {
                crate::intrinsics::ceil(x)
            }
            /// Half away from zero.
            #[inline(always)]
            pub fn round(x: $t) -> $t {
                crate::intrinsics::round(x)
            }
            /// Half to even.
            #[inline(always)]
            pub fn round_ties_even(x: $t) -> $t {
                crate::intrinsics::round_ties_even(x)
            }
            #[inline(always)]
            pub fn sqrt(x: $t) -> $t {
                crate::intrinsics::sqrt(x)
            }
        }
    };
}
/// `f32` constants (`core::f32::NAN`, `core::f32::consts::PI`) and `math`; the methods are inherent
/// (`num::float`).
pub mod f32 {
    pub use crate::num::float::f32_consts::*;
    float_math!(f32);
}
/// `f64` constants (`core::f64::NAN`, `core::f64::consts::PI`) and `math`; the methods are inherent
/// (`num::float`).
pub mod f64 {
    pub use crate::num::float::f64_consts::*;
    float_math!(f64);
}

#[cfg(test)]
fn test_runner(_: &[&dyn Fn()]) {}
