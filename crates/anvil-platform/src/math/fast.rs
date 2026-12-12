//! The hardware primitives (`roundss`, `sqrtss`, FMA, `fmod`) behind [`super::Float`] and the correctly rounded `f32`
//! kernels behind [`super::Precise`], written for the x86-64-v3 baseline (the default `f32` transcendentals are in
//! `approx.rs`). Rounding, `sqrt`, `mul_add` and the selects go through `core`'s float maths so LLVM can vectorise
//! a loop over a slice (`vroundps`, `vsqrtps`); `core::arch` intrinsics are used only where a branch or a lane
//! trick has to be forced. The `f32` transcendentals here evaluate in `f64` and round once. Each function
//! documents its maximum error against the correctly rounded result (`ulp` = one unit in the last place of the
//! `f32` result), measured over dense samples. The only branches are cold fallbacks to the `f64` path for
//! arguments outside the fast range (non-finite, subnormal, out of domain), so a hot loop pays nothing for them,
//! plus the trig functions' shortcut for `|x| < pi/4` and their out-of-line Payne-Hanek reduction for
//! `|x| >= 2^25`.

// `!(x < limit)` is deliberate: it is also true for NaN, which must take the `f64` fallback. The table constants are
// printed with the digits that identify the stored `f32` / `f64`.
#![allow(
    clippy::neg_cmp_op_on_partial_ord,
    clippy::excessive_precision,
    reason = "NaN must take the f64 fallback; constants keep identifying digits"
)]

use super::double;
use core::arch::x86_64::*;

#[cold]
#[inline(never)]
fn fmod_slow_f32(x: f32, y: f32) -> f32 {
    double::fmod_slow_f64(f64::from(x), f64::from(y)) as f32
}

pub(super) const MAGIC_F64: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52

// ---------------------------------------------------------------------------------------------------------
// hardware primitives

// Rounding goes through `core`'s float maths (LLVM's `llvm.floor` etc.): one `roundss` for a lone call, and
// `vroundps` over eight lanes when the caller loops over a slice, which the opaque `_mm_round_ss` form blocks.
macro_rules! core_fns {
    ($($name32:ident $name64:ident $core:ident;)*) => {$(
        #[inline(always)]
        pub(super) fn $name32(x: f32) -> f32 {
            core::f32::math::$core(x)
        }
        #[inline(always)]
        pub(super) fn $name64(x: f64) -> f64 {
            core::f64::math::$core(x)
        }
    )*};
}
core_fns! {
    floor_f32 floor_f64 floor;
    ceil_f32 ceil_f64 ceil;
    trunc_f32 trunc_f64 trunc;
    rint_f32 rint_f64 round_ties_even;
    round_f32 round_f64 round;
    sqrt_f32 sqrt_f64 sqrt;
}
#[inline(always)]
pub(super) fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    core::f32::math::mul_add(a, b, c)
}
#[inline(always)]
pub(super) fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    core::f64::math::mul_add(a, b, c)
}

// `a < b` / `a > b` selects compile to `minps` / `maxps` (their operand order is the intrinsics' too: the second
// operand wins when either is NaN), and unlike the `_mm_*` forms they vectorise.
#[inline(always)]
pub(super) fn min_f64(a: f64, b: f64) -> f64 {
    if a < b { a } else { b }
}
#[inline(always)]
pub(super) fn max_f64(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

// ---------------------------------------------------------------------------------------------------------
// sin / cos / tan

const FRAC_2_PI: f64 = core::f64::consts::FRAC_2_PI;
const FRAC_1_PI: f64 = core::f64::consts::FRAC_1_PI;
// pi/2 and pi as two f64s each (the sums are exact to ~107 bits); `k * PIO2_n` is exact under FMA.
const PIO2_1: f64 = core::f64::consts::FRAC_PI_2; // 0x3ff921fb54442d18
const PIO2_2: f64 = 6.123_233_995_736_766e-17; // 0x3c91a62633145c07
const PI_1: f64 = core::f64::consts::PI; // 0x400921fb54442d18
const PI_2: f64 = 1.224_646_799_147_353_2e-16; // 0x3ca1a62633145c07
// Minimax fits (relative error) of `sin r = r + r³ P(r²)`: `SIN_N` for `|r| <= pi/4` (6e-12), `SIN_W` for `|r| <= pi/2`
// (2.4e-11); `COS_Q` fits `cos r = 1 - r²/2 + r⁴ Q(r²)` for `|r| <= pi/4` (2e-10).
const SIN_N: [f64; 4] = [
    -0.166_666_666_407_970_45,
    0.008_333_329_304_841_817,
    -0.000_198_393_122_691_957_53,
    2.718_121_625_080_046_6e-06,
];
const SIN_W: [f64; 5] = [
    -0.166_666_666_261_494_96,
    0.008_333_331_108_596_544,
    -0.000_198_408_682_090_290_22,
    2.752_538_437_997_443e-06,
    -2.388_890_849_477_297_2e-08,
];
const COS_Q: [f64; 3] = [
    0.041_666_645_682_964,
    -0.001_388_731_625_389_463_1,
    2.443_315_701_228_885e-05,
];
/// Below this `|x|` the quotient `x * 2/pi` is under 2^24 and the two-part reduction is exact enough (the reduced
/// argument of every `f32` is then right to >= 50 bits); above it the Payne-Hanek reduction takes over.
const LIMIT_BITS: u32 = 0x4c00_0000 << 1; // 2^25
/// Below this `|x|` (2^-12) `sin x` and `tan x` round to `x` and `cos x` to 1.
const TINY_BITS: u32 = 0x3980_0000 << 1;
/// `pi/4`: below it the reduction is skipped.
const NARROW_BITS: u32 = core::f32::consts::FRAC_PI_4.to_bits() << 1;
/// The bits of `|x|` shifted left by one (the sign gone, in one `add` or folded into a `lea`; the integer compares
/// fuse with their branch, unlike `ucomiss`).
#[inline(always)]
fn abs_bits(x: f32) -> u32 {
    x.to_bits() << 1
}
/// The first 256 bits of 2/pi, most significant first.
const TWO_OVER_PI: [u64; 4] = [
    0xa2f9_836e_4e44_1529,
    0xfc27_57d1_f534_ddc0,
    0xdb62_9599_3c43_9041,
    0xfe51_63ab_debb_c561,
];

/// `(r, k)` with `x = r + k * pi/2`, `|r| <= pi/4`, for `|x| < TRIG_LIMIT` (only `k mod 4` is meaningful).
#[inline(always)]
fn reduce_small(x: f64) -> (f64, u64) {
    let t = fma_f64(x, FRAC_2_PI, MAGIC_F64);
    let kf = t - MAGIC_F64;
    let r = fma_f64(-kf, PIO2_1, x);
    (fma_f64(-kf, PIO2_2, r), t.to_bits())
}

/// `|x| * 2/pi mod 4`, scaled by 2^126 (so the top two bits are the quadrant), for `|x| >= 2^25`: the low 128 bits of
/// `mantissa * W`, `W` being 128 bits of 2/pi chosen by the exponent (the bits above are multiples of 4, the bits
/// below change the fraction by < 2^-100). `x / pi mod 2` is the same number scaled by 2^127.
#[inline(always)]
fn payne_hanek(bits: u32) -> u128 {
    let m = u64::from((bits & 0x7f_ffff) | 0x80_0000);
    // x = m * 2^(ex - 150); the window starts at bit p = ex - 152 of 2/pi (0..=102)
    let p = ((bits >> 23) & 0xff) - 152;
    let (wi, sh) = ((p >> 6) as usize & 1, p & 63);
    let [a, b, c] = [TWO_OVER_PI[wi], TWO_OVER_PI[wi + 1], TWO_OVER_PI[wi + 2]];
    let hi = (a << sh) | ((b >> 1) >> (63 - sh));
    let lo = (b << sh) | ((c >> 1) >> (63 - sh));
    ((u128::from(hi) << 64) | u128::from(lo)).wrapping_mul(u128::from(m))
}

/// `(r, k)` with `x = r + k * pi/2`, `|r| <= pi/4`, for `|x| >= 2^25` (NaN / infinity give a NaN `r`); `k mod 4` only.
/// Not `#[cold]`: it is the normal path for huge arguments.
#[inline(never)]
fn reduce_large(x: f32) -> (f64, u64) {
    let bits = x.to_bits();
    if (bits >> 23) & 0xff == 0xff {
        return (f64::from(x) * 0.0, 0);
    }
    let l = payne_hanek(bits);
    // nearest integer multiple of pi/2: k = round(l / 2^126); the signed fraction d (|d| <= 2^125) is the low 126
    // bits sign-extended from bit 125
    let k = (l.wrapping_add(1 << 125) >> 126) as u64;
    let d = ((l << 2) as i128) >> 2;
    let (dh, dl) = ((d >> 64) as i64, ((d as u64) >> 1) as i64);
    // |d| >= 2^95 for every f32, so the 63-bit low half only matters far below the 53 bits kept
    let f = fma_f64(
        dh as f64,
        2.168_404_344_971_008_9e-19,
        dl as f64 * 2.350_988_701_644_575e-38,
    );
    let r = f * PIO2_1;
    // reduced for |x|: negate both for negative x
    let neg = u64::from(bits >> 31);
    (
        f64::from_bits(r.to_bits() ^ (neg << 63)),
        (k ^ neg.wrapping_neg()).wrapping_add(neg),
    )
}

/// `(r, n)` for `|x| >= 2^25` with `|r| <= pi/2` and `sin x = (-1)^n sin r` (`COS`: `cos x = (-1)^n sin r`), `n` in
/// the lowest bit of the float; NaN / infinity give a NaN `r`. `x / pi mod 2` rounded to the nearest integer `n`,
/// the signed remainder times pi is `r`. Not `#[cold]` either.
#[inline(never)]
fn reduce_large_pi<const COS: bool>(x: f32) -> (f64, f64) {
    let bits = x.to_bits();
    if (bits >> 23) & 0xff == 0xff {
        return (f64::from(x) * 0.0, 0.0);
    }
    // cos x = sin(x + pi/2): add 1/2 (2^126 in the 1.127 fixed point)
    let l = payne_hanek(bits).wrapping_add(u128::from(COS) << 126);
    let n = (l.wrapping_add(1 << 126) >> 127) as u64;
    let d = ((l << 1) as i128) >> 1;
    let (dh, dl) = ((d >> 64) as i64, ((d as u64) >> 1) as i64);
    let f = fma_f64(
        dh as f64,
        1.084_202_172_485_504_4e-19,
        dl as f64 * 1.175_494_350_822_287_5e-38,
    );
    let r = f * PI_1;
    // sin(-x) = -sin(x), cos(-x) = cos(x)
    let neg = if COS { 0 } else { u64::from(bits >> 31) };
    (f64::from_bits(r.to_bits() ^ (neg << 63)), f64::from_bits(n))
}

/// `(r, t)` for `|x| < 2^25`: the reduced argument `r` (`|r| <= pi/2`) and a float whose lowest bit is the sign
/// parity `n`, with `sin x = (-1)^n sin r` (`COS`: `cos x = (-1)^n sin r`, as `cos x = sin(x + pi/2)`): one reduction by
/// `pi`, one polynomial. The cosine reduces by pi around half-integers, `x - (m - 1/2) pi`.
#[inline(always)]
fn reduce_pi<const COS: bool>(x: f32) -> (f64, f64) {
    let x = f64::from(x);
    let (t, half) = if COS {
        (fma_f64(x, FRAC_1_PI, 0.5) + MAGIC_F64, 0.5)
    } else {
        (fma_f64(x, FRAC_1_PI, MAGIC_F64), 0.0)
    };
    let q = (t - MAGIC_F64) - half;
    let r = fma_f64(-q, PI_1, x);
    (fma_f64(-q, PI_2, r), t)
}

/// `sin r` for `|r| <= pi/2`, relative error <= 3e-11; `-0` stays `-0`.
#[inline(always)]
fn sin_wide(r: f64) -> f64 {
    let z = r * r;
    let mut w = SIN_W[4];
    for c in [SIN_W[3], SIN_W[2], SIN_W[1], SIN_W[0]] {
        w = fma_f64(w, z, c);
    }
    r * fma_f64(w, z, 1.0)
}

/// `v` negated when the lowest bit of `parity` is set.
#[inline(always)]
fn flip_by(v: f64, parity: f64) -> f64 {
    unsafe {
        let sign = _mm_slli_epi64::<63>(_mm_castpd_si128(_mm_set_sd(parity)));
        _mm_cvtsd_f64(_mm_xor_pd(_mm_set_sd(v), _mm_castsi128_pd(sign)))
    }
}

/// `sin r` for `2^-12 <= |r| <= pi/4`, relative error <= 6e-12 (`r = ±0` would lose its sign).
#[inline(always)]
fn sin_narrow(r: f64) -> f64 {
    let z = r * r;
    let p = fma_f64(
        fma_f64(fma_f64(SIN_N[3], z, SIN_N[2]), z, SIN_N[1]),
        z,
        SIN_N[0],
    );
    fma_f64(r * z, p, r)
}

/// `cos r` for `|r| <= pi/4`, relative error <= 2e-10.
#[inline(always)]
fn cos_narrow(r: f64) -> f64 {
    let z = r * r;
    let q = fma_f64(fma_f64(COS_Q[2], z, COS_Q[1]), z, COS_Q[0]);
    fma_f64(z * z, q, fma_f64(z, -0.5, 1.0))
}

/// `sin x`: one reduction by pi (two-part Cody-Waite below 2^25, a 128-bit Payne-Hanek window above), one degree-11
/// polynomial in `f64`, one rounding: error <= 0.501 ulp for every finite `x` (correctly rounded in all but ~0.02%
/// of inputs). `|x| < pi/4` skips the reduction (a short polynomial; `x` itself below 2^-12). Keeps the sign of zero;
/// infinity and NaN give NaN.
#[inline]
pub(super) fn sin_f32(x: f32) -> f32 {
    let ab = abs_bits(x);
    if ab.wrapping_sub(TINY_BITS) < NARROW_BITS - TINY_BITS {
        return sin_narrow(f64::from(x)) as f32;
    }
    let (r, parity) = if ab.wrapping_sub(NARROW_BITS) < LIMIT_BITS - NARROW_BITS {
        reduce_pi::<false>(x)
    } else if ab < TINY_BITS {
        // below 2^-12 `sin x` rounds to `x` (x³/6 is under a third of an ulp)
        return x;
    } else {
        reduce_large_pi::<false>(x)
    };
    flip_by(sin_wide(r), parity) as f32
}

/// `cos x` as `sin(x + pi/2)` with the reduction of [`sin_f32`] (`|x| < pi/4` skips it): error <= 0.501 ulp for every
/// finite `x`.
#[inline]
pub(super) fn cos_f32(x: f32) -> f32 {
    let ab = abs_bits(x);
    if ab < NARROW_BITS {
        return cos_narrow(f64::from(x)) as f32;
    }
    let (r, parity) = if ab < LIMIT_BITS {
        reduce_pi::<true>(x)
    } else {
        reduce_large_pi::<true>(x)
    };
    flip_by(sin_wide(r), parity) as f32
}

/// `[sin r, cos r]` for `|r| <= pi/4` (relative error <= 6e-12 / 2e-10; `sin (-0)` is `-0`): both polynomials in one
/// two-lane evaluation, `w(z) = 1 + c1 z + c2 z² + c3 z³ + c4 z⁴` times `[r, 1]`.
#[inline(always)]
fn sincos_lanes(r: f64) -> __m128d {
    unsafe {
        let z = r * r;
        let zv = _mm_set1_pd(z);
        let zzv = _mm_mul_pd(zv, zv);
        let c = |a: f64, b: f64| _mm_set_pd(b, a);
        let a1 = _mm_fmadd_pd(c(SIN_N[0], -0.5), zv, _mm_set1_pd(1.0));
        let b1 = _mm_fmadd_pd(c(SIN_N[2], COS_Q[1]), zv, c(SIN_N[1], COS_Q[0]));
        let w = _mm_fmadd_pd(zzv, _mm_fmadd_pd(zzv, c(SIN_N[3], COS_Q[2]), b1), a1);
        _mm_mul_pd(w, _mm_unpacklo_pd(_mm_set_sd(r), _mm_set1_pd(1.0)))
    }
}

/// `(r, k)` for any `f32` with `x = r + k * pi/2`, `|r| <= pi/4`; `k mod 4` is in the low bits of the float.
#[inline(always)]
fn reduce_quad(x: f32) -> (f64, f64) {
    if abs_bits(x) < LIMIT_BITS {
        let (r, k) = reduce_small(f64::from(x));
        (r, f64::from_bits(k))
    } else {
        let (r, k) = reduce_large(x);
        (r, f64::from_bits(k))
    }
}

/// `[k, k + 1]` (the quadrants of `sin` and `cos`) from the float carrying `k`.
#[inline(always)]
fn quadrants(k: f64) -> __m128i {
    unsafe {
        _mm_add_epi64(
            _mm_castpd_si128(_mm_movedup_pd(_mm_set_sd(k))),
            _mm_set_epi64x(1, 0),
        )
    }
}

/// `(sin x, cos x)` from one range reduction by pi/2 and one two-lane polynomial evaluation in `f64`, rounded once
/// each: error <= 0.501 ulp for every finite `x`.
#[inline]
pub(super) fn sin_cos_f32(x: f32) -> (f32, f32) {
    unsafe {
        if abs_bits(x) < NARROW_BITS {
            // below 2^-12 `sin x` rounds to `x` and `cos x` to 1
            if abs_bits(x) < TINY_BITS {
                return (x, 1.0);
            }
            let f = _mm_cvtpd_ps(sincos_lanes(f64::from(x)));
            return (_mm_cvtss_f32(f), _mm_cvtss_f32(_mm_movehdup_ps(f)));
        }
        let (r, k) = reduce_quad(x);
        let y = sincos_lanes(r);
        // lane i holds quadrant `k + i`: odd quadrants swap sin and cos, bit 1 negates
        let kv = quadrants(k);
        let swapped = _mm_permutevar_pd(y, _mm_slli_epi64::<1>(kv));
        let sign = _mm_and_si128(_mm_slli_epi64::<62>(kv), _mm_set1_epi64x(i64::MIN));
        let f = _mm_cvtpd_ps(_mm_xor_pd(swapped, _mm_castsi128_pd(sign)));
        (_mm_cvtss_f32(f), _mm_cvtss_f32(_mm_movehdup_ps(f)))
    }
}

/// `tan x` in `f64` (`sin / cos` of the reduced argument, `-cos / sin` in odd quadrants) and one rounding: error
/// <= 0.501 ulp for every finite `x`, also next to the poles.
#[inline]
pub(super) fn tan_f32(x: f32) -> f32 {
    unsafe {
        if abs_bits(x) < NARROW_BITS {
            // below 2^-12 `tan x` rounds to `x` (x³/3 is under a third of an ulp)
            if abs_bits(x) < TINY_BITS {
                return x;
            }
            let y = sincos_lanes(f64::from(x));
            return (_mm_cvtsd_f64(y) / _mm_cvtsd_f64(_mm_unpackhi_pd(y, y))) as f32;
        }
        let (r, k) = reduce_quad(x);
        let y = sincos_lanes(r);
        // [num, den]: [s, c] for even k, [c, s] for odd k with num negated
        let p = _mm_permutevar_pd(y, _mm_slli_epi64::<1>(quadrants(k)));
        let num = flip_by(_mm_cvtsd_f64(p), k);
        let den = _mm_cvtsd_f64(_mm_unpackhi_pd(p, p));
        (num / den) as f32
    }
}

// ---------------------------------------------------------------------------------------------------------
// atan / atan2 / asin / acos

const TAN_PI_8: f64 = 0.414_213_562_373_095_03;
// `atan u = u + u³ ATAN_P(u²)` for `|u| <= tan(pi/8)`, `asin s = s + s³ ASIN_P(s²)` for `0 <= s <= 0.5` (minimax fits,
// relative error).
const ATAN_P: [f64; 6] = [
    -0.333_333_324_991_171_5,
    0.199_999_039_072_686,
    -0.142_820_077_429_776_13,
    0.110_446_915_259_016_3,
    -0.084_762_692_720_836_65,
    0.047_440_496_981_220_5,
];
const ASIN_P: [f64; 7] = [
    0.166_666_671_802_582_8,
    0.074_999_488_977_249_98,
    0.044_659_972_124_300_73,
    0.030_112_525_868_499_25,
    0.024_604_709_026_970_71,
    0.007_509_482_435_719_398,
    0.034_646_317_821_250_39,
];

/// `atan(t)` for `0 <= t <= 1` (NaN stays NaN): above `tan(pi/8)` it is `pi/4 + atan((t - 1) / (t + 1))`.
#[inline(always)]
fn atan_unit(t: f64) -> f64 {
    let big = t > TAN_PI_8;
    let c = if big { 1.0 } else { 0.0 };
    let u = (t - c) / fma_f64(t, c, 1.0);
    let z = u * u;
    let p = fma_f64(
        fma_f64(
            fma_f64(
                fma_f64(fma_f64(ATAN_P[5], z, ATAN_P[4]), z, ATAN_P[3]),
                z,
                ATAN_P[2],
            ),
            z,
            ATAN_P[1],
        ),
        z,
        ATAN_P[0],
    );
    let base = if big {
        core::f64::consts::FRAC_PI_4
    } else {
        0.0
    };
    base + fma_f64(u * z, p, u)
}

/// `atan x`, computed in `f64` and rounded once: error <= 0.501 ulp; `atan(±inf) = ±pi/2`, NaN stays NaN.
#[inline]
pub(super) fn atan_f32(x: f32) -> f32 {
    let a = f64::from(x).abs();
    let r = atan_unit(min_f64(a, 1.0 / a));
    let r = if a > 1.0 {
        core::f64::consts::FRAC_PI_2 - r
    } else {
        r
    };
    r.copysign(f64::from(x)) as f32
}

/// `atan2(y, x)`, computed in `f64` and rounded once, branch-free (so a loop over a slice vectorises): error <= 0.501
/// ulp for every input. The ratio
/// `min / max` of the magnitudes is NaN only for `0 / 0` (both zero: ratio 0, the answer is `0` or `pi` by the sign of
/// `x`) and `inf / inf` (ratio 1: `pi/4` or `3pi/4`); a NaN argument gives NaN.
#[inline]
pub(super) fn atan2_f32(y: f32, x: f32) -> f32 {
    let (ax, ay) = (f64::from(x).abs(), f64::from(y).abs());
    let (mn, mx) = (min_f64(ax, ay), max_f64(ax, ay));
    let ratio = mn / mx;
    let t = if !ratio.is_nan() {
        ratio
    } else if mx == 0.0 {
        0.0
    } else {
        1.0
    };
    let r = atan_unit(t);
    let r = if ay > ax {
        core::f64::consts::FRAC_PI_2 - r
    } else {
        r
    };
    let r = if x.is_sign_negative() {
        core::f64::consts::PI - r
    } else {
        r
    };
    let sum = ax + ay;
    (if !sum.is_nan() {
        r.copysign(f64::from(y))
    } else {
        sum
    }) as f32
}

/// `asin(s)` for `s = sqrt(z)`, `z = a * a` (`a <= 0.5`) or `(1 - a) / 2` (`a > 0.5`, then `asin a = pi/2 - 2 asin s`);
/// `sqrt(a * a)` is exactly `a` for an `f32` `a`, so one `sqrt` serves both.
#[inline(always)]
fn asin_half(a: f64) -> (f64, bool) {
    let hi = a > 0.5;
    let z = if hi { (1.0 - a) * 0.5 } else { a * a };
    let s = sqrt_f64(z);
    let mut p = ASIN_P[6];
    for c in [
        ASIN_P[5], ASIN_P[4], ASIN_P[3], ASIN_P[2], ASIN_P[1], ASIN_P[0],
    ] {
        p = fma_f64(p, z, c);
    }
    (fma_f64(s * z, p, s), hi)
}

/// `asin x`, computed in `f64` and rounded once: error <= 0.501 ulp; NaN outside `[-1, 1]`.
#[inline]
pub(super) fn asin_f32(x: f32) -> f32 {
    let x = f64::from(x);
    let (r, hi) = asin_half(x.abs());
    let r = if hi {
        core::f64::consts::FRAC_PI_2 - 2.0 * r
    } else {
        r
    };
    r.copysign(x) as f32
}

/// `acos x`, computed in `f64` and rounded once: error <= 0.501 ulp; NaN outside `[-1, 1]`.
#[inline]
pub(super) fn acos_f32(x: f32) -> f32 {
    let x = f64::from(x);
    let (r, hi) = asin_half(x.abs());
    // |x| <= 0.5: pi/2 - asin(x);  x > 0.5: 2r;  x < -0.5: pi - 2r
    let mid = core::f64::consts::FRAC_PI_2 - r.copysign(x);
    let edge = (if x < 0.0 { core::f64::consts::PI } else { 0.0 }) + (2.0 * r).copysign(x);
    (if hi { edge } else { mid }) as f32
}

// ---------------------------------------------------------------------------------------------------------
// exp / exp2 / ln / log2 / powf

/// Bits of `2^(i/128)` minus `i << 45`, so that adding `k << 45` for `k = 128 * e + i` scales by `2^e`.
const EXP2_T128: [u64; 128] = [
    0x3ff0000000000000,
    0x3feff63da9fb3335,
    0x3fefec9a3e778061,
    0x3fefe315e86e7f85,
    0x3fefd9b0d3158574,
    0x3fefd06b29ddf6de,
    0x3fefc74518759bc8,
    0x3fefbe3ecac6f383,
    0x3fefb5586cf9890f,
    0x3fefac922b7247f7,
    0x3fefa3ec32d3d1a2,
    0x3fef9b66affed31b,
    0x3fef9301d0125b51,
    0x3fef8abdc06c31cc,
    0x3fef829aaea92de0,
    0x3fef7a98c8a58e51,
    0x3fef72b83c7d517b,
    0x3fef6af9388c8dea,
    0x3fef635beb6fcb75,
    0x3fef5be084045cd4,
    0x3fef54873168b9aa,
    0x3fef4d5022fcd91d,
    0x3fef463b88628cd6,
    0x3fef3f49917ddc96,
    0x3fef387a6e756238,
    0x3fef31ce4fb2a63f,
    0x3fef2b4565e27cdd,
    0x3fef24dfe1f56381,
    0x3fef1e9df51fdee1,
    0x3fef187fd0dad990,
    0x3fef1285a6e4030b,
    0x3fef0cafa93e2f56,
    0x3fef06fe0a31b715,
    0x3fef0170fc4cd831,
    0x3feefc08b26416ff,
    0x3feef6c55f929ff1,
    0x3feef1a7373aa9cb,
    0x3feeecae6d05d866,
    0x3feee7db34e59ff7,
    0x3feee32dc313a8e5,
    0x3feedea64c123422,
    0x3feeda4504ac801c,
    0x3feed60a21f72e2a,
    0x3feed1f5d950a897,
    0x3feece086061892d,
    0x3feeca41ed1d0057,
    0x3feec6a2b5c13cd0,
    0x3feec32af0d7d3de,
    0x3feebfdad5362a27,
    0x3feebcb299fddd0d,
    0x3feeb9b2769d2ca7,
    0x3feeb6daa2cf6642,
    0x3feeb42b569d4f82,
    0x3feeb1a4ca5d920f,
    0x3feeaf4736b527da,
    0x3feead12d497c7fd,
    0x3feeab07dd485429,
    0x3feea9268a5946b7,
    0x3feea76f15ad2148,
    0x3feea5e1b976dc09,
    0x3feea47eb03a5585,
    0x3feea34634ccc320,
    0x3feea23882552225,
    0x3feea155d44ca973,
    0x3feea09e667f3bcd,
    0x3feea012750bdabf,
    0x3fee9fb23c651a2f,
    0x3fee9f7df9519484,
    0x3fee9f75e8ec5f74,
    0x3fee9f9a48a58174,
    0x3fee9feb564267c9,
    0x3feea0694fde5d3f,
    0x3feea11473eb0187,
    0x3feea1ed0130c132,
    0x3feea2f336cf4e62,
    0x3feea427543e1a12,
    0x3feea589994cce13,
    0x3feea71a4623c7ad,
    0x3feea8d99b4492ed,
    0x3feeaac7d98a6699,
    0x3feeace5422aa0db,
    0x3feeaf3216b5448c,
    0x3feeb1ae99157736,
    0x3feeb45b0b91ffc6,
    0x3feeb737b0cdc5e5,
    0x3feeba44cbc8520f,
    0x3feebd829fde4e50,
    0x3feec0f170ca07ba,
    0x3feec49182a3f090,
    0x3feec86319e32323,
    0x3feecc667b5de565,
    0x3feed09bec4a2d33,
    0x3feed503b23e255d,
    0x3feed99e1330b358,
    0x3feede6b5579fdbf,
    0x3feee36bbfd3f37a,
    0x3feee89f995ad3ad,
    0x3feeee07298db666,
    0x3feef3a2b84f15fb,
    0x3feef9728de5593a,
    0x3feeff76f2fb5e47,
    0x3fef05b030a1064a,
    0x3fef0c1e904bc1d2,
    0x3fef12c25bd71e09,
    0x3fef199bdd85529c,
    0x3fef20ab5fffd07a,
    0x3fef27f12e57d14b,
    0x3fef2f6d9406e7b5,
    0x3fef3720dcef9069,
    0x3fef3f0b555dc3fa,
    0x3fef472d4a07897c,
    0x3fef4f87080d89f2,
    0x3fef5818dcfba487,
    0x3fef60e316c98398,
    0x3fef69e603db3285,
    0x3fef7321f301b460,
    0x3fef7c97337b9b5f,
    0x3fef864614f5a129,
    0x3fef902ee78b3ff6,
    0x3fef9a51fbc74c83,
    0x3fefa4afa2a490da,
    0x3fefaf482d8e67f1,
    0x3fefba1bee615a27,
    0x3fefc52b376bba97,
    0x3fefd0765b6e4540,
    0x3fefdbfdad9cbe14,
    0x3fefe7c1819e90d8,
    0x3feff3c22b8f71f1,
];
const LN2_128_INV: f64 = 184.6649652337873;
const LN2_128: f64 = 0.0054152123481245725;
const EXP_A1: f64 = 1.000000763111067;
const EXP_A2: f64 = 0.49999993640624524;
const EXP2_B1: f64 = 0.005415216480533041;
const EXP2_B2: f64 = 1.4662260522784e-05;
const LOG2_E_F64: f64 = core::f64::consts::LOG2_E;
const LNC: [f64; 128] = [
    -0.37371640979358406,
    -0.3683255611587076,
    -0.3629054936893685,
    -0.3574558889218038,
    -0.3519764231571782,
    -0.34646676734620857,
    -0.3409265869705932,
    -0.3353555419211378,
    -0.329753286372468,
    -0.324119468654212,
    -0.3184537311185346,
    -0.3127557100038969,
    -0.3098944777228647,
    -0.3041473354672967,
    -0.2983669725517973,
    -0.29255300268637746,
    -0.2867050328039543,
    -0.2837681731306446,
    -0.2778684510034563,
    -0.27193371548364176,
    -0.26596354849713794,
    -0.26296504550088134,
    -0.2569409308975004,
    -0.25088030628580943,
    -0.24783616390458127,
    -0.24171993688714516,
    -0.2355660713127669,
    -0.23247487874309405,
    -0.22626367865045338,
    -0.22314355131420976,
    -0.21687393830061436,
    -0.21372432939771813,
    -0.2073951943460706,
    -0.2042155414286909,
    -0.19782574332991987,
    -0.19461546769967167,
    -0.188163832418183,
    -0.184922338494012,
    -0.1784076574728183,
    -0.17513433212784915,
    -0.16855536102980667,
    -0.16524957289530717,
    -0.16193282026931324,
    -0.15526612891112396,
    -0.15191604202584197,
    -0.14855469432313714,
    -0.14179791186025734,
    -0.13840232285911913,
    -0.13499516453750482,
    -0.12814582269193003,
    -0.12470347850095724,
    -0.12124924363286968,
    -0.11430477128005863,
    -0.11081436634029011,
    -0.10731173578908805,
    -0.10379679368164356,
    -0.09672962645855111,
    -0.0931772248541833,
    -0.08961215868968714,
    -0.08603433734180316,
    -0.08244366921107459,
    -0.07884006170777602,
    -0.07159365318700882,
    -0.06795066190850775,
    -0.06429435070539725,
    -0.06062462181643484,
    -0.056941376400138424,
    -0.053244514518812285,
    -0.04953393512227663,
    -0.04207121392068706,
    -0.0383188643021366,
    -0.034552381506659735,
    -0.030771658666753687,
    -0.026976587698202076,
    -0.02316705928153438,
    -0.019342962843130935,
    -0.015504186535965254,
    -0.011650617219975274,
    -0.007782140442054949,
    -0.003898640415657323,
    0.0,
    0.007843177461025893,
    0.015748356968139168,
    0.023716526617316044,
    0.0317486983145803,
    0.039845908547199674,
    0.04391923393483549,
    0.05211600113901402,
    0.06038051098890748,
    0.06871389254805181,
    0.07711730334443129,
    0.0813456394539524,
    0.08985632912186105,
    0.09844007281325252,
    0.10275973395776894,
    0.11145544092532282,
    0.1158318155251217,
    0.1246424452072766,
    0.13353139262452263,
    0.13800567301944372,
    0.14701474296180966,
    0.15154989812720093,
    0.16068238169047347,
    0.16528009093910292,
    0.16989903679539747,
    0.179201429457711,
    0.18388527877013736,
    0.19331931100349597,
    0.1980699137620938,
    0.20284319251475147,
    0.2124586512141934,
    0.2173012756899814,
    0.2221674653411543,
    0.22705745063534608,
    0.2369097470783577,
    0.24187253642048673,
    0.24686007793152578,
    0.2518726197550701,
    0.26197371574157396,
    0.26706278524904525,
    0.27217788591581565,
    0.27731928541623435,
    0.2824872555746769,
    0.2876820724517809,
    0.2929040164329326,
    0.3034304294199201,
    0.3087354816496133,
    0.31406882762497584,
];
const LGC: [f64; 128] = [
    -0.5391588111080314,
    -0.5313814605163121,
    -0.5235619560570128,
    -0.5156998382840424,
    -0.5077946401986962,
    -0.4998458870832054,
    -0.4918530963296747,
    -0.4838157772642564,
    -0.47573343096639775,
    -0.4676055500829974,
    -0.45943161863729726,
    -0.4512111118323288,
    -0.44708322620965224,
    -0.4387918525782609,
    -0.4304525516655314,
    -0.4220647661728123,
    -0.41362792902417245,
    -0.4093909361377018,
    -0.4008794362821843,
    -0.3923174227787603,
    -0.38370429247405224,
    -0.37937836707126216,
    -0.3706874068072177,
    -0.3619437737352415,
    -0.3575520046180837,
    -0.34872815423107756,
    -0.33985000288462475,
    -0.3353903546939249,
    -0.32642948712230313,
    -0.32192809488736235,
    -0.31288295528435534,
    -0.3083390301394073,
    -0.29920801838727884,
    -0.294620748891627,
    -0.28540221886224837,
    -0.28077077013060253,
    -0.27146302790437454,
    -0.2667865406949014,
    -0.25738784269265175,
    -0.25266543245024864,
    -0.2431739834729509,
    -0.2384047393250789,
    -0.23361967675970205,
    -0.22400167419810504,
    -0.21916852046216156,
    -0.2143191208007658,
    -0.2045711442492036,
    -0.1996723448363644,
    -0.19475685442224788,
    -0.18487534290828386,
    -0.17990909001493446,
    -0.1749256825006788,
    -0.1649069266756878,
    -0.1598713367783894,
    -0.15481810905210402,
    -0.14974711950468206,
    -0.13955135239879354,
    -0.1344263202209261,
    -0.12928301694496647,
    -0.12412131182918758,
    -0.11894107272350743,
    -0.11374216604918833,
    -0.10328780841202195,
    -0.09803208296052672,
    -0.09275714091985245,
    -0.0874628412503394,
    -0.08214904135387156,
    -0.0768155970508309,
    -0.07146236255662415,
    -0.06069593168755394,
    -0.0552824355011896,
    -0.049848549450561525,
    -0.044394119358453436,
    -0.03891898929230235,
    -0.03342300153745028,
    -0.027905996569884482,
    -0.02236781302845451,
    -0.01680828768655389,
    -0.01122725542325412,
    -0.005624549193878107,
    0.0,
    0.011315313227834146,
    0.02272007650008353,
    0.034215715337912955,
    0.04580368961312479,
    0.057485494660760125,
    0.06336206099742944,
    0.0751874963942191,
    0.08711066377003839,
    0.09913319201925144,
    0.1112567511017409,
    0.11735695063815874,
    0.12963528041659547,
    0.14201900487242788,
    0.14825095858394247,
    0.16079621190305607,
    0.16710998583525832,
    0.1798210375848123,
    0.19264507794239588,
    0.19910010007969528,
    0.21209744060856844,
    0.2186402864753404,
    0.23181567522307364,
    0.2384487675555207,
    0.24511249783653147,
    0.25853301359885306,
    0.26529037977416176,
    0.27890081129281485,
    0.28575448233387735,
    0.29264086791911725,
    0.30651304250067474,
    0.31349947281678164,
    0.320519900494554,
    0.3275746580285044,
    0.34178851724820525,
    0.34894830882107136,
    0.3561438102252753,
    0.3633753794563512,
    0.3779481805436237,
    0.38529015588479176,
    0.3926696862503893,
    0.4000871578128723,
    0.4075429627319196,
    0.4150374992788438,
    0.4225711719642513,
    0.4377575757789273,
    0.4454111483223626,
    0.4531055401123633,
];

/// `x` clamped to `[lo, hi]`, NaN passing through (the selects compile to `maxpd` / `minpd`, whose second operand
/// wins on NaN).
#[inline(always)]
fn clamp_nan(x: f64, lo: f64, hi: f64) -> f64 {
    let x = if x < lo { lo } else { x };
    if x > hi { hi } else { x }
}

/// `s * p` with `s = 2^(ki / 128)` from the table and the integer part of `ki` added to the exponent bits.
#[inline(always)]
fn exp2_scale(ki: u64, p: f64) -> f64 {
    p * f64::from_bits(EXP2_T128[(ki & 127) as usize].wrapping_add(ki << 45))
}

/// `e^x`, computed in `f64` (128-entry table, quadratic fitted over one table interval) and rounded once: error
/// <= 0.52 ulp for every `x`. The argument is clamped to `[-110, 100]` (the `f64` result then overflows to infinity or
/// underflows to zero in the final rounding, subnormal results included), so there is no branch and a loop over a
/// slice vectorises.
#[inline]
pub(super) fn exp_f32(x: f32) -> f32 {
    let x = clamp_nan(f64::from(x), -110.0, 100.0);
    let t = fma_f64(x, LN2_128_INV, MAGIC_F64);
    let kf = t - MAGIC_F64;
    let r = fma_f64(kf, -LN2_128, x);
    exp2_scale(t.to_bits(), fma_f64(fma_f64(EXP_A2, r, EXP_A1), r, 1.0)) as f32
}

/// `2^x`, computed in `f64` and rounded once: error <= 0.52 ulp for every `x`, branch-free like [`exp_f32`].
#[inline]
pub(super) fn exp2_f32(x: f32) -> f32 {
    exp2_z(clamp_nan(f64::from(x), -155.0, 130.0)) as f32
}

/// `2^x` for `|x| < 155` as an `f64`: `x = (k + u) / 128` with `k` the nearest integer to `128 x`, the `2^(k / 128)`
/// table entry (exponent bits added) times a quadratic in `u / 128`.
#[inline(always)]
fn exp2_z(x: f64) -> f64 {
    let t = fma_f64(x, 128.0, MAGIC_F64);
    let u = fma_f64(x, 128.0, -(t - MAGIC_F64));
    exp2_scale(t.to_bits(), fma_f64(fma_f64(EXP2_B2, u, EXP2_B1), u, 1.0))
}

/// `log1p(r)` for `|r| < 0.0063` to degree 4: truncation error < 3e-12.
#[inline(always)]
fn log1p4(r: f64) -> f64 {
    fma_f64(r * r, fma_f64(fma_f64(-0.25, r, 1.0 / 3.0), r, -0.5), r)
}

/// The result of `ln` / `log2` for the inputs the table path cannot take: zero (`-inf`), `+inf`, and negatives and NaN
/// (NaN). Straight-line, so a loop over a slice still vectorises (the branch around it becomes a blend).
#[inline(always)]
fn log_special(x: f32) -> f64 {
    if x == 0.0 {
        f64::NEG_INFINITY
    } else if x == f32::INFINITY {
        f64::INFINITY
    } else {
        f64::NAN
    }
}

/// `(k, idx, r)` for positive finite `x` (subnormal too, which is a normal `f64`): `x = 2^k * z`, `ln z = ln(1 /
/// invc[idx]) + log1p(r)`, `r = z * invc[idx] - 1`, `|r| < 0.0063`; 128 intervals of the mantissa.
#[inline(always)]
fn ln_reduce_any(x: f32) -> (f64, usize, f64) {
    let b = f64::from(x).to_bits();
    let tmp = b.wrapping_sub(0x3fe5_f000_0000_0000);
    let idx = ((tmp >> 45) & 127) as usize;
    let k = (((tmp >> 32) as i32) >> 20) as f64;
    let z = f64::from_bits(b.wrapping_sub(tmp & 0xfff0_0000_0000_0000));
    (k, idx, fma_f64(z, double::LN_INVC[idx], -1.0))
}

/// `bits` is zero, negative, infinite or NaN (not a positive finite number).
#[inline(always)]
fn log_bad(bits: u32) -> bool {
    bits.wrapping_sub(1) >= 0x7f7f_ffff
}

/// `ln x` of an `f32` as an `f64` (relative error < 1e-11 for positive finite `x`).
#[inline(always)]
fn ln_of(x: f32) -> f64 {
    let (k, idx, r) = ln_reduce_any(x);
    let v = fma_f64(k, core::f64::consts::LN_2, LNC[idx] + log1p4(r));
    if log_bad(x.to_bits()) {
        log_special(x)
    } else {
        v
    }
}

/// `ln x`, computed in `f64` (128-entry table, degree 4) and rounded once: error <= 0.501 ulp for every `x`; zero,
/// negatives, infinity and NaN give std's results.
#[inline]
pub(super) fn ln_f32(x: f32) -> f32 {
    ln_of(x) as f32
}

/// `log_base(x) = ln x / ln base`, both logarithms in `f64` and one rounding (std divides two rounded `f32`
/// logarithms, 2 ulp): error <= 0.501 ulp for positive normal `x` and `base`, std's results at the edges.
#[inline]
pub(super) fn log_f32(x: f32, base: f32) -> f32 {
    (ln_of(x) / ln_of(base)) as f32
}

/// `log2 x`, computed in `f64` and rounded once: error <= 0.501 ulp for every `x`; zero, negatives, infinity and NaN
/// give std's results.
#[inline]
pub(super) fn log2_f32(x: f32) -> f32 {
    let (k, idx, r) = ln_reduce_any(x);
    let v = fma_f64(log1p4(r), LOG2_E_F64, k + LGC[idx]);
    (if log_bad(x.to_bits()) {
        log_special(x)
    } else {
        v
    }) as f32
}

/// `x^y` for the inputs C99 gives a special result (`x <= 0`, infinite or NaN, or `y` infinite or NaN), straight-line,
/// from `mag = |x|^y` (right for finite non-zero `x` and finite `y`).
#[inline(always)]
fn powf_special(x: f32, y: f32, mag: f32) -> f32 {
    let (ax, ay) = (x.abs(), y.abs());
    let xneg = x.is_sign_negative();
    let y_int = trunc_f32(y) == y;
    let half = y * 0.5;
    let y_odd = y_int & (ay < 16_777_216.0) & (trunc_f32(half) != half);
    // sign bit of a zero or infinite result: negative base, odd integer exponent
    let sign = u32::from(xneg & y_odd) << 31;
    // finite non-zero base: negative bases give a NaN for a non-integer exponent and flip the sign for an odd one
    let neg_base = if xneg & !y_int {
        f32::NAN
    } else {
        f32::from_bits(mag.to_bits() ^ sign)
    };
    // zero or infinite base: 0 when (base is zero) != (y < 0)... i.e. infinity when base is zero and y < 0, or base
    // is infinite and y > 0
    let x0 = ax == 0.0;
    let ylt = y < 0.0;
    let zi = f32::from_bits(
        if x0 == ylt {
            f32::INFINITY.to_bits()
        } else {
            0
        } | sign,
    );
    // infinite exponent: 1 for |x| == 1, infinity when (|x| < 1) == (y < 0), else 0
    let yinf = ay == f32::INFINITY;
    let inf_y = if ax == 1.0 {
        1.0
    } else if (ax < 1.0) == ylt {
        f32::INFINITY
    } else {
        0.0
    };
    let r = if x0 | (ax == f32::INFINITY) {
        zi
    } else {
        neg_base
    };
    let r = if yinf { inf_y } else { r };
    let r = if x.is_nan() | y.is_nan() { x + y } else { r };
    if (x == 1.0) | (y == 0.0) { 1.0 } else { r }
}

/// `x^y` evaluated in `f64` (`2^(y * log2 |x|)`, a table log and a table exp) and rounded once: error <= 0.52 ulp,
/// with overflow to infinity and underflow to zero / subnormal as usual; zero, negative, infinite and NaN bases and
/// infinite or NaN exponents give C99's results.
#[inline]
pub(super) fn powf_f32(x: f32, y: f32) -> f32 {
    let (k, idx, r) = ln_reduce_any(x.abs());
    let log2x = fma_f64(log1p4(r), LOG2_E_F64, k + LGC[idx]);
    let t = clamp_nan(f64::from(y) * log2x, -155.0, 130.0);
    let mag = exp2_z(t) as f32;
    // positive finite base and finite exponent: the table path is the answer
    if (x.to_bits().wrapping_sub(1) < 0x7f7f_ffff) & (y.abs() < f32::INFINITY) {
        mag
    } else {
        powf_special(x, y, mag)
    }
}

/// `sqrt(x² + y²)` in `f64`: no intermediate overflow or underflow, relative error <= 6e-8 (correctly rounded in all but rare ties).
#[inline]
pub(super) fn hypot_f32(x: f32, y: f32) -> f32 {
    let (a, b) = (f64::from(x), f64::from(y));
    let h = sqrt_f64(fma_f64(a, a, b * b)) as f32;
    // hypot(±inf, NaN) is inf: the sum is NaN only when neither side is infinite.
    if x.is_infinite() | y.is_infinite() {
        f32::INFINITY
    } else {
        h
    }
}

// ---------------------------------------------------------------------------------------------------------
// fmod

macro_rules! fmod_fn {
    ($name:ident, $t:ty, $u:ty, $trunc:ident, $fma:ident, $limit:expr, $slow:path) => {
        /// `x % y` (the C `fmod`, exact: exact) through one division and one FMA when
        /// `|x / y| < 2^22` (`f64`: `2^51`); larger quotients, infinities, zero and NaN take the integer long division.
        #[inline]
        pub(super) fn $name(x: $t, y: $t) -> $t {
            let (ax, ya) = (x.abs(), y.abs());
            let q = ax / ya;
            if !(q < $limit && ya < <$t>::INFINITY) {
                return $slow(x, y);
            }
            // `|x| - trunc(q) * |y|` is exact under FMA when the truncated quotient is right; when `q` rounded up
            // across an integer the result is `|y|` too small (negative, still exact) and adding `|y|` back is exact.
            let r = $fma(-$trunc(q), ya, ax);
            let r = r + <$t>::from_bits(ya.to_bits() & ((r < 0.0) as $u).wrapping_neg());
            r.copysign(x)
        }
    };
}
fmod_fn!(
    fmod_f32,
    f32,
    u32,
    trunc_f32,
    fma_f32,
    4_194_304.0,
    fmod_slow_f32
);
fmod_fn!(
    fmod_f64,
    f64,
    u64,
    trunc_f64,
    fma_f64,
    2_251_799_813_685_248.0,
    double::fmod_slow_f64
);
