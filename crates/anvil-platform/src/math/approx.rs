//! The default `f32` transcendentals behind [`super::Float`]: native-`f32`, branch-free kernels with a documented
//! input domain and maximum error. A loop over a slice vectorises to eight AVX2 lanes (no `f64` widening, no
//! special-value branches). Outside its domain a kernel returns an unspecified finite value or NaN (never traps,
//! never undefined behaviour); [`super::Precise`] has the correctly rounded kernels that handle every argument.
//!
//! Float-to-integer conversions are avoided: the rounding is the add-a-magic-number trick (`x + 1.5 * 2^23` holds
//! `rint(x)` in its low mantissa bits), which gives the integer part, the parity / exponent bits and NaN safety
//! in one add. Errors are absolute unless stated, measured against `f64` over dense and random samples.

#![allow(
    clippy::excessive_precision,
    reason = "constants keep the digits that identify the stored float"
)]

use super::fast::{fma_f32 as fma, sqrt_f32};
use core::f32::consts::{FRAC_1_PI, FRAC_2_PI, FRAC_PI_2, LN_2, LOG2_E, PI};

/// `1.5 * 2^23`: `x + MAGIC` is `rint(x) + MAGIC` for `|x| < 2^22`, the integer in the low bits.
const MAGIC: f32 = 12_582_912.0;

// pi in three f32 parts (each product with an integer `k` is exact under FMA)
const PI_1: f32 = 3.141_592_741_012_573_2;
const PI_2: f32 = -8.742_277_657_347_586e-8;
const PI_3: f32 = -3.430_249_020_011_72e-15;

/// `sin r / r` in `z = r^2`, `|r| <= pi/2`: minimax error 1.7e-11.
const SIN_WIDE: [f32; 6] = [
    1.0,
    -0.16666666616815567,
    0.008333330974207583,
    -0.00019840861179319552,
    2.752526981229885e-06,
    -2.3889217773452806e-08,
];
/// `sin r / r` in `z = r^2`, `|r| <= pi/4`: minimax error 4e-12.
const SIN_NARROW: [f32; 5] = [
    1.0,
    -0.16666666631591165,
    0.00833332878245888,
    -0.000198392022122311,
    2.7173456841089953e-06,
];
/// `cos r` in `z = r^2`, `|r| <= pi/4`: minimax error 5e-11.
const COS_NARROW: [f32; 5] = [
    1.0,
    -0.4999999961485761,
    0.041666616692532826,
    -0.0013886617999647076,
    2.4379831251175367e-05,
];
/// `atan t / t` in `z = t^2`, `t` in `[0, 1]`: minimax error 1.1e-7.
const ATAN: [f32; 8] = [
    0.9999998819964931,
    -0.3333181265562783,
    0.19966961829591537,
    -0.1400329018465227,
    0.09868865458132467,
    -0.05882975314306535,
    0.02378051859716587,
    -0.004559791986130455,
];
/// `e^r`, `|r| <= ln2/2`: minimax error 2e-9.
const EXP: [f32; 7] = [
    1.0,
    1.000000037716214,
    0.5000000047117757,
    0.16666415514653277,
    0.04166635289677516,
    0.008375126398153335,
    0.0013941108433972674,
];
/// `2/ln 2 * atanh(s)/s` in `s^2`, `|s| <= 0.172`: error 4e-8 (truncation).
const LOG2: [f32; 4] = [2.0 * LOG2_E, 0.961_796_7, 0.577_078_04, 0.412_198_57];
/// Abramowitz & Stegun 4.4.46: `acos(a) / sqrt(1 - a)`, `a` in `[0, 1]`, error 2e-8.
const ACOS: [f32; 8] = [
    1.570_796_305_0,
    -0.214_598_801_6,
    0.088_978_987_4,
    -0.050_174_304_6,
    0.030_891_881_0,
    -0.017_088_125_6,
    0.006_670_090_1,
    -0.001_262_491_1,
];
/// `2^f`, `|f| <= 1/2`: error 2e-7 relative.
const EXP2: [f32; 7] = [
    1.0,
    LN_2,
    0.240_226_5,
    0.055_503_57,
    0.009_618_03,
    0.001_339_086_6,
    0.000_154_697_32,
];

/// `c[0] + c[1] x + ...` by Horner with FMAs (unrolled: the array is a constant).
#[inline(always)]
fn horner<const N: usize>(c: &[f32; N], x: f32) -> f32 {
    let mut p = c[N - 1];
    let mut i = N - 1;
    while i > 0 {
        i -= 1;
        p = fma(p, x, c[i]);
    }
    p
}

/// `x - k * pi` (`scale` 1) or `x - k * pi/2` (`scale` 0.5), the parts scaled exactly.
#[inline(always)]
fn reduce(x: f32, k: f32, scale: f32) -> f32 {
    let r = fma(-k, PI_1 * scale, x);
    let r = fma(-k, PI_2 * scale, r);
    fma(-k, PI_3 * scale, r)
}

/// `sin r` for `|r| <= pi/2`.
#[inline(always)]
fn sin_wide(r: f32) -> f32 {
    r * horner(&SIN_WIDE, r * r)
}

/// `sin r` for `|r| <= pi/4`.
#[inline(always)]
fn sin_narrow(r: f32) -> f32 {
    r * horner(&SIN_NARROW, r * r)
}

/// `cos r` for `|r| <= pi/4`.
#[inline(always)]
fn cos_narrow(r: f32) -> f32 {
    horner(&COS_NARROW, r * r)
}

/// `sin x` for `|x| <= 8192`: absolute error 1.5e-7 measured (the `f32` rounding of the reduced argument and the result).
#[inline]
pub(super) fn sin_f32(x: f32) -> f32 {
    let kb = fma(x, FRAC_1_PI, MAGIC);
    let r = reduce(x, kb - MAGIC, 1.0);
    f32::from_bits(sin_wide(r).to_bits() ^ (kb.to_bits() << 31))
}

/// `cos x` for `|x| <= 8192`: absolute error 1.5e-7. `cos x = (-1)^kk sin(x - (kk - 1/2) pi)`, `kk = rint(x/pi + 1/2)`.
#[inline]
pub(super) fn cos_f32(x: f32) -> f32 {
    let kb = fma(x, FRAC_1_PI, 0.5) + MAGIC;
    let r = reduce(x, (kb - MAGIC) - 0.5, 1.0);
    f32::from_bits(sin_wide(r).to_bits() ^ (kb.to_bits() << 31))
}

/// `(sin x, cos x)` for `|x| <= 8192`, relative to the quadrant's reduced `r` (`|r| <= pi/4`).
#[inline(always)]
fn sin_cos_core(x: f32) -> (f32, f32) {
    let kb = fma(x, FRAC_2_PI, MAGIC);
    let r = reduce(x, kb - MAGIC, 0.5);
    let (s, c) = (sin_narrow(r), cos_narrow(r));
    let n = kb.to_bits();
    let (a, b) = if n & 1 != 0 { (c, s) } else { (s, c) };
    (
        f32::from_bits(a.to_bits() ^ ((n & 2) << 30)),
        f32::from_bits(b.to_bits() ^ ((n.wrapping_add(1) & 2) << 30)),
    )
}

/// `(sin x, cos x)` for `|x| <= 8192`: absolute error 1.5e-7 each (measured 8e-8).
#[inline]
pub(super) fn sin_cos_f32(x: f32) -> (f32, f32) {
    sin_cos_core(x)
}

/// `tan x` for `|x| <= 8192`: relative error 3e-7 measured (documented 1e-6), including next to the poles (the quotient of the two
/// quadrant-reduced values, each accurate relative to its own reduced argument).
#[inline]
pub(super) fn tan_f32(x: f32) -> f32 {
    let (s, c) = sin_cos_core(x);
    s / c
}

/// `2^x`, relative error 1e-7 measured (documented 2e-7), for `x` in `[-125, 126]` (clamped; NaN gives 2^126).
#[inline]
pub(super) fn exp2_f32(x: f32) -> f32 {
    let x = if x < 126.0 { x } else { 126.0 };
    let x = if x > -125.0 { x } else { -125.0 };
    let kb = x + MAGIC;
    let f = x - (kb - MAGIC);
    let p = horner(&EXP2, f);
    f32::from_bits(p.to_bits().wrapping_add(kb.to_bits() << 23))
}

/// `e^x`, relative error 1e-7 measured (documented 3e-7), for `x` in `[-86, 88]` (clamped; NaN gives e^88). Cody-Waite reduction by `ln 2`.
#[inline]
pub(super) fn exp_f32(x: f32) -> f32 {
    let x = if x < 88.0 { x } else { 88.0 };
    let x = if x > -86.0 { x } else { -86.0 };
    let kb = fma(x, LOG2_E, MAGIC);
    let n = kb - MAGIC;
    let r = fma(-n, 0.693_147_182_464_599_6, x);
    let r = fma(-n, -1.904_654_212_125_9e-9, r);
    let p = horner(&EXP, r);
    f32::from_bits(p.to_bits().wrapping_add(kb.to_bits() << 23))
}

/// `log2 x` for positive normal `x`: `x = m 2^e`, `m` in `[sqrt(1/2), sqrt 2)`, then the `atanh` series of
/// `s = (m - 1) / (m + 1)`. Absolute error 3e-7 plus one ulp of the result (the `f32` rounding of `e + ...`
/// dominates for large `|e|`; 1.4e-7 within `[0.5, 2]`); `log2(1) == 0`.
#[inline]
pub(super) fn log2_f32(x: f32) -> f32 {
    const OFFSET: u32 = 0x3f35_04f3; // bits of sqrt(1/2)
    let i = x.to_bits().wrapping_sub(OFFSET) as i32;
    let e = (i >> 23) as f32;
    let m = f32::from_bits(((i as u32) & 0x007f_ffff).wrapping_add(OFFSET));
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    // 2/ln 2 * (1 + s^2/3 + s^4/5 + s^6/7)
    let p = horner(&LOG2, s2);
    fma(p, s, e)
}

/// `ln x` for positive normal `x`: absolute error 3e-7 plus one ulp of the result.
#[inline]
pub(super) fn ln_f32(x: f32) -> f32 {
    log2_f32(x) * LN_2
}

/// `log_base x` for positive normal `x` and `base` (not 1): `log2 x / log2 base`, error as `log2` on each.
#[inline]
pub(super) fn log_f32(x: f32, base: f32) -> f32 {
    log2_f32(x) / log2_f32(base)
}

/// `x^y` for positive normal `x` with `y log2 x` in `[-125, 126]`: relative error 1.5e-6 measured for `|y log2 x| <= 20`, up to about 1e-5 at 125 (the
/// exponent's absolute error is multiplied by `y` and ln 2).
#[inline]
pub(super) fn powf_f32(x: f32, y: f32) -> f32 {
    exp2_f32(y * log2_f32(x))
}

/// `sqrt(x^2 + y^2)` for `|x|`, `|y|` in `[1e-18, 1e18]`: error 1 ulp measured (no scaling, so it over/underflows outside).
#[inline]
pub(super) fn hypot_f32(x: f32, y: f32) -> f32 {
    sqrt_f32(fma(x, x, y * y))
}

/// `atan(t)` for `t` in `[0, 1]`, error 1.2e-7 before rounding (degree 15 minimax).
#[inline(always)]
fn atan_unit(t: f32) -> f32 {
    t * horner(&ATAN, t * t)
}

/// `atan2(y, x)` for finite arguments: absolute error 3.3e-7 rad measured; selects only.
#[inline]
pub(super) fn atan2_f32(y: f32, x: f32) -> f32 {
    let (a, b) = (y.abs(), x.abs());
    let mn = if a < b { a } else { b };
    let mx = if a < b { b } else { a };
    let mx = if mx > f32::MIN_POSITIVE {
        mx
    } else {
        f32::MIN_POSITIVE
    };
    let u = atan_unit(mn / mx);
    let u = if a > b { FRAC_PI_2 - u } else { u };
    let u = if x.to_bits() >> 31 != 0 { PI - u } else { u };
    f32::from_bits(u.to_bits() | (y.to_bits() & 0x8000_0000))
}

/// `atan x`: absolute error 2e-7 rad measured.
#[inline]
pub(super) fn atan_f32(x: f32) -> f32 {
    atan2_f32(x, 1.0)
}

/// `acos a` for `a` in `[0, 1]` (Abramowitz & Stegun 4.4.46, error 2e-8 before rounding).
#[inline(always)]
fn acos_unit(a: f32) -> f32 {
    sqrt_f32(1.0 - a) * horner(&ACOS, a)
}

/// `acos x` for `x` in `[-1, 1]` (NaN outside): absolute error 4.3e-7 measured; `acos(1) == 0`.
#[inline]
pub(super) fn acos_f32(x: f32) -> f32 {
    let r = acos_unit(x.abs());
    if x < 0.0 { PI - r } else { r }
}

/// `asin x` for `x` in `[-1, 1]` (NaN outside): absolute error 4.3e-7 measured (not relative: near 0 use `asin_precise`).
#[inline]
pub(super) fn asin_f32(x: f32) -> f32 {
    FRAC_PI_2 - acos_f32(x)
}
