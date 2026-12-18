//! `f32` to GPU vertex formats, four lanes at a time, with the x86-64-v3 baseline's SSE4.1 / F16C
//! (`cvtps_ph`, `cvtps_epi32`, saturating packs).
//!
//! Invariant: the build targets x86-64-v3 (see `.cargo/config.toml`), so every instruction used here exists.
//! Results are not bit-identical to a scalar `round()` where ties are concerned: the hardware rounds to nearest
//! even (the Vulkan conversion rule for the formats below, so the GPU agrees with a CPU-side decode).

use anvil_platform::arch::*;
use anvil_platform::simd::{max_ps, min_ps};

// rustdoc (docs, doctests) takes no target flags and generates no code.
#[cfg(not(any(doc, doctest, all(target_feature = "f16c", target_feature = "sse4.1"))))]
compile_error!("anvil-gfx needs the x86-64-v3 baseline (F16C, SSE4.1); see .cargo/config.toml");

/// `[f32; 4]` as four IEEE half bit patterns (`R16G16B16A16_SFLOAT`), round to nearest even. Overflows to
/// infinity above 65504; relative error at most 2^-11 for normal halves.
#[inline(always)]
pub fn f16x4(v: [f32; 4]) -> [u16; 4] {
    // SAFETY: F16C is part of the baseline; the unaligned loads/stores touch exactly 16 and 8 bytes of arrays.
    unsafe {
        let h = _mm_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm_loadu_ps(v.as_ptr()));
        let mut o = [0u16; 4];
        _mm_storel_epi64(o.as_mut_ptr().cast(), h);
        o
    }
}

/// `[f32; 4]` clamped to `[-1, 1]` as `R16G16B16A16_SNORM` (`round(x * 32767)`); NaN packs as 1.0. Absolute error at
/// most 1/65534.
#[inline(always)]
#[cfg(not(feature = "packed-vertex"))]
pub fn snorm16x4(v: [f32; 4]) -> [i16; 4] {
    // SAFETY: baseline SSE4.1; array-sized unaligned load/store.
    unsafe {
        let x = _mm_loadu_ps(v.as_ptr());
        let x = max_ps(min_ps(x, _mm_set1_ps(1.0)), _mm_set1_ps(-1.0));
        let i = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(32767.0)));
        let mut o = [0i16; 4];
        _mm_storel_epi64(o.as_mut_ptr().cast(), _mm_packs_epi32(i, i));
        o
    }
}

/// `[f32; 4]` skin weights clamped to `[0, 1]` as `R16G16B16A16_UNORM` (`round(x * 65535)`, abs error at most
/// 1/131070 per lane), with the packed sum of a normalized tuple held at exactly 65535.
/// Rounding each lane alone can leave the sum a count or two off (`[0.5, 0.5, 0, 0]` packs to `[32768, 32768, 0, 0]`,
/// 65536), and `skin_model` blends world-space joint matrices with these weights, so a one-count error moves a vertex
/// by `count / 65535 * |joint translation|` (0.3 m at 20 km from the origin). The signed residual `65535 - sum` goes
/// to the largest lane (the first on ties) when it is within +-2, which is what rounding four lanes can produce from
/// a sum of 1; absent, all-zero and otherwise non-normalized weights are left as plain rounding packs them. Branch-free
/// (a branch on the residual mispredicts about half the time), all in vector registers.
#[inline(always)]
#[cfg(not(feature = "packed-vertex"))]
pub fn weights16x4(v: [f32; 4]) -> [u16; 4] {
    // SAFETY: baseline SSE4.1 / AVX2; array-sized unaligned load/store.
    unsafe {
        let x = _mm_loadu_ps(v.as_ptr());
        let x = max_ps(min_ps(x, _mm_set1_ps(1.0)), _mm_setzero_ps());
        let i = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(65535.0)));
        // the sum in every lane, then the signed residual, kept only within +-2
        let s = _mm_add_epi32(i, _mm_shuffle_epi32::<0b01_00_11_10>(i));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
        let r = _mm_sub_epi32(_mm_set1_epi32(65535), s);
        let r = _mm_and_si128(r, _mm_cmpgt_epi32(_mm_set1_epi32(3), _mm_abs_epi32(r)));
        // key = lane value << 2 | (3 - lane): unique, and the largest is the largest lane, the first on ties
        let key = _mm_or_si128(_mm_slli_epi32::<2>(i), _mm_set_epi32(0, 1, 2, 3));
        let m = _mm_max_epi32(key, _mm_shuffle_epi32::<0b01_00_11_10>(key));
        let m = _mm_max_epi32(m, _mm_shuffle_epi32::<0b10_11_00_01>(m));
        // the largest lane is at least 16381 when the residual is nonzero, so it stays within u16
        let i = _mm_add_epi32(i, _mm_and_si128(_mm_cmpeq_epi32(key, m), r));
        let mut o = [0u16; 4];
        _mm_storel_epi64(o.as_mut_ptr().cast(), _mm_packus_epi32(i, i));
        o
    }
}

/// `[f32; 4]` clamped to `[0, 1]` as `R8G8B8A8_UNORM` (`round(x * 255)`), little-endian in a `u32`, x in the low
/// byte; NaN packs as 1.0. Absolute error at most 1/510.
#[inline(always)]
#[cfg(feature = "ui")]
pub fn unorm8x4(v: [f32; 4]) -> u32 {
    // SAFETY: baseline SSE2; array-sized unaligned load.
    unsafe {
        let x = _mm_loadu_ps(v.as_ptr());
        let x = max_ps(min_ps(x, _mm_set1_ps(1.0)), _mm_setzero_ps());
        let i = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(255.0)));
        let w = _mm_packs_epi32(i, i);
        _mm_cvtsi128_si32(_mm_packus_epi16(w, w)) as u32
    }
}

/// `xyz` clamped to `[-1, 1]` as the low three fields of `A2B10G10R10_SNORM_PACK32` (`round(x * 511)` in 10-bit two's
/// complement, x in the low bits), `w2` the raw 2-bit alpha field (`0` = 0, `1` = +1, `3` = -1). Absolute error at most
/// 1/1022 per component; NaN packs as 1.0.
#[cfg(feature = "packed-vertex")]
#[inline(always)]
pub fn snorm10x3_2(xyz: [f32; 3], w2: u32) -> u32 {
    // SAFETY: baseline SSE4.1 / AVX2; array-sized unaligned load.
    unsafe {
        let v = [xyz[0], xyz[1], xyz[2], 0.0];
        let x = _mm_loadu_ps(v.as_ptr());
        let x = max_ps(min_ps(x, _mm_set1_ps(1.0)), _mm_set1_ps(-1.0));
        let i = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(511.0)));
        let i = _mm_and_si128(i, _mm_setr_epi32(0x3FF, 0x3FF, 0x3FF, 0));
        let a = _mm_sllv_epi32(i, _mm_setr_epi32(0, 10, 20, 0));
        let t = _mm_or_si128(a, _mm_srli_si128::<8>(a));
        let t = _mm_or_si128(t, _mm_srli_si128::<4>(t));
        (_mm_cvtsi128_si32(t) as u32) | (w2 << 30)
    }
}

/// `weights16x4` at 8 bits: skin weights clamped to `[0, 1]` as `R8G8B8A8_UNORM` (`round(x * 255)`, abs error at most
/// 1/510 per lane, x in the low byte), the packed sum of a normalized tuple held at exactly 255 by the same
/// residual rule (within +-2, to the largest lane, the first on ties).
#[cfg(feature = "packed-vertex")]
#[inline(always)]
pub fn weights8x4(v: [f32; 4]) -> u32 {
    // SAFETY: baseline SSE4.1 / AVX2; array-sized unaligned load.
    unsafe {
        let x = _mm_loadu_ps(v.as_ptr());
        let x = max_ps(min_ps(x, _mm_set1_ps(1.0)), _mm_setzero_ps());
        let i = _mm_cvtps_epi32(_mm_mul_ps(x, _mm_set1_ps(255.0)));
        let s = _mm_add_epi32(i, _mm_shuffle_epi32::<0b01_00_11_10>(i));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b10_11_00_01>(s));
        let r = _mm_sub_epi32(_mm_set1_epi32(255), s);
        let r = _mm_and_si128(r, _mm_cmpgt_epi32(_mm_set1_epi32(3), _mm_abs_epi32(r)));
        // key = lane value << 2 | (3 - lane): unique, and the largest is the largest lane, the first on ties
        let key = _mm_or_si128(_mm_slli_epi32::<2>(i), _mm_set_epi32(0, 1, 2, 3));
        let m = _mm_max_epi32(key, _mm_shuffle_epi32::<0b01_00_11_10>(key));
        let m = _mm_max_epi32(m, _mm_shuffle_epi32::<0b10_11_00_01>(m));
        // a nonzero residual needs a largest lane of at least 63, so the sum stays within a byte
        let i = _mm_add_epi32(i, _mm_and_si128(_mm_cmpeq_epi32(key, m), r));
        let w = _mm_packus_epi32(i, i);
        _mm_cvtsi128_si32(_mm_packus_epi16(w, w)) as u32
    }
}
