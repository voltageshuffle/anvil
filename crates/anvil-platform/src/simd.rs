//! Transparent (LLVM-foldable) `minps` / `maxps`: `core::arch`'s `_mm*_min_ps` call an opaque `llvm.x86.*`
//! builtin, so constants and clamp chains never fold through it. These select forms have the exact same
//! semantics (the second operand wins on NaN or equal) and still compile to `vminps` / `vmaxps`.
use core::arch::x86_64::{__m128, __m256};
use core::intrinsics::simd::{simd_gt, simd_lt, simd_select};

#[repr(simd)]
#[derive(Clone, Copy)]
struct M4([i32; 4]);
#[repr(simd)]
#[derive(Clone, Copy)]
struct M8([i32; 8]);

/// `_mm_min_ps(a, b)`.
#[inline(always)]
pub fn min_ps(a: __m128, b: __m128) -> __m128 {
    // SAFETY: x86-64-v3 baseline; mask lanes are 0/!0 by construction.
    unsafe { simd_select::<M4, __m128>(simd_lt::<__m128, M4>(a, b), a, b) }
}
/// `_mm_max_ps(a, b)`.
#[inline(always)]
pub fn max_ps(a: __m128, b: __m128) -> __m128 {
    // SAFETY: x86-64-v3 baseline; mask lanes are 0/!0 by construction.
    unsafe { simd_select::<M4, __m128>(simd_gt::<__m128, M4>(a, b), a, b) }
}
/// `_mm256_min_ps(a, b)`.
#[inline(always)]
pub fn min_ps256(a: __m256, b: __m256) -> __m256 {
    // SAFETY: x86-64-v3 baseline; mask lanes are 0/!0 by construction.
    unsafe { simd_select::<M8, __m256>(simd_lt::<__m256, M8>(a, b), a, b) }
}
/// `_mm256_max_ps(a, b)`.
#[inline(always)]
pub fn max_ps256(a: __m256, b: __m256) -> __m256 {
    // SAFETY: x86-64-v3 baseline; mask lanes are 0/!0 by construction.
    unsafe { simd_select::<M8, __m256>(simd_gt::<__m256, M8>(a, b), a, b) }
}
