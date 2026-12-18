//! The `simd_*` intrinsics [`crate::arch`] is built on.
//!
//! The `simd_*` operations act lane-wise on `#[repr(simd)]` types (see [`crate::arch`]). Integer lanes wrap,
//! shifts by a lane's width or more are undefined (callers clamp first), float lanes follow IEEE without fast-math.
//! Comparisons return an integer mask vector (all ones / all zeros per lane) of the caller's choosing.
//!
//! LLVM codegen always lowers these; the `abort_immediate()` bodies are the placeholders [`super`] describes.
#![allow(clippy::missing_safety_doc)]

#[rustc_intrinsic]
pub unsafe fn simd_add<T>(x: T, y: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_sub<T>(x: T, y: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_mul<T>(x: T, y: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_div<T>(x: T, y: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_neg<T>(x: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_and<T>(x: T, y: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_or<T>(x: T, y: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_xor<T>(x: T, y: T) -> T {
    super::abort_immediate()
}
/// Lane-wise shift; a count of the lane width or more is undefined.
#[rustc_intrinsic]
pub unsafe fn simd_shl<T>(x: T, count: T) -> T {
    super::abort_immediate()
}
/// Arithmetic for signed lanes, logical for unsigned.
#[rustc_intrinsic]
pub unsafe fn simd_shr<T>(x: T, count: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_saturating_add<T>(x: T, y: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_saturating_sub<T>(x: T, y: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_eq<T, M>(x: T, y: T) -> M {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_lt<T, M>(x: T, y: T) -> M {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_le<T, M>(x: T, y: T) -> M {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_gt<T, M>(x: T, y: T) -> M {
    super::abort_immediate()
}
/// Per lane: `if_true` where `mask` is all ones, `if_false` where all zeros.
#[rustc_intrinsic]
pub unsafe fn simd_select<M, T>(mask: M, if_true: T, if_false: T) -> T {
    super::abort_immediate()
}
/// Lane `i` of the result is lane `idx[i]` of `x ++ y`; `idx` is a constant `#[repr(simd)]` array of `u32`.
#[rustc_intrinsic]
pub unsafe fn simd_shuffle<T, I, U>(x: T, y: T, idx: I) -> U {
    super::abort_immediate()
}
/// Lane-wise numeric conversion (int ↔ float, widen, narrow; floats round to nearest).
#[rustc_intrinsic]
pub unsafe fn simd_cast<T, U>(x: T) -> U {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_fma<T>(x: T, y: T, z: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_fsqrt<T>(x: T) -> T {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_floor<T>(x: T) -> T {
    super::abort_immediate()
}
/// Lane `idx` (a constant).
#[rustc_intrinsic]
pub unsafe fn simd_extract<T, U>(x: T, idx: u32) -> U {
    super::abort_immediate()
}
/// `x` with lane `idx` (a constant) replaced.
#[rustc_intrinsic]
pub unsafe fn simd_insert<T, U>(x: T, idx: u32, val: U) -> T {
    super::abort_immediate()
}
/// One bit per lane of an all-ones / all-zeros mask, lane 0 in bit 0.
#[rustc_intrinsic]
pub unsafe fn simd_bitmask<T, U>(x: T) -> U {
    super::abort_immediate()
}
#[rustc_intrinsic]
pub unsafe fn simd_reduce_or<T, U>(x: T) -> U {
    super::abort_immediate()
}
