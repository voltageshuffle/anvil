//! The `f32` / `f64` fast paths behind [`super::Float`]: hardware instructions (SSE4.1 `roundss`, `sqrtss`, FMA) and
//! polynomial approximations, written for the x86-64-v3 baseline (`core::arch` intrinsics, no runtime detection).
//! Each function documents its error against the correctly rounded result (`ulp` = one unit in the last place of the
//! `f32` result). The only branches are cold fallbacks to `libm` for arguments outside the fast range (huge,
//! non-finite, subnormal, out of domain), so a hot loop pays nothing for them.

// `!(x < limit)` is deliberate: it is also true for NaN, which must take the `libm` fallback.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use core::arch::x86_64::*;

const MAGIC_F32: f32 = 12_582_912.0; // 1.5 * 2^23: adding it rounds to an integer held in the low mantissa bits
const MAGIC_F64: f64 = 6_755_399_441_055_744.0; // 1.5 * 2^52

// ---------------------------------------------------------------------------------------------------------
// hardware primitives

#[inline(always)]
pub(super) fn sqrt_f32(x: f32) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_sqrt_ss(_mm_set_ss(x))) }
}
#[inline(always)]
pub(super) fn sqrt_f64(x: f64) -> f64 {
    unsafe { _mm_cvtsd_f64(_mm_sqrt_sd(_mm_set_sd(x), _mm_set_sd(x))) }
}
#[inline(always)]
pub(super) fn fma_f32(a: f32, b: f32, c: f32) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(a), _mm_set_ss(b), _mm_set_ss(c))) }
}
#[inline(always)]
pub(super) fn fma_f64(a: f64, b: f64, c: f64) -> f64 {
    unsafe { _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c))) }
}

macro_rules! round_fns {
    ($($name32:ident $name64:ident $mode:expr;)*) => {$(
        #[inline(always)]
        pub(super) fn $name32(x: f32) -> f32 {
            unsafe { let v = _mm_set_ss(x); _mm_cvtss_f32(_mm_round_ss::<{ $mode | _MM_FROUND_NO_EXC }>(v, v)) }
        }
        #[inline(always)]
        pub(super) fn $name64(x: f64) -> f64 {
            unsafe { let v = _mm_set_sd(x); _mm_cvtsd_f64(_mm_round_sd::<{ $mode | _MM_FROUND_NO_EXC }>(v, v)) }
        }
    )*};
}
round_fns! {
    floor_f32 floor_f64 _MM_FROUND_TO_NEG_INF;
    ceil_f32 ceil_f64 _MM_FROUND_TO_POS_INF;
    trunc_f32 trunc_f64 _MM_FROUND_TO_ZERO;
    rint_f32 rint_f64 _MM_FROUND_TO_NEAREST_INT;
}

/// Round half away from zero: `trunc(x + copysign(nextbelow(0.5), x))`, exact for every `f32`.
#[inline(always)]
pub(super) fn round_f32(x: f32) -> f32 {
    trunc_f32(x + 0.499_999_97f32.copysign(x))
}
#[inline(always)]
pub(super) fn round_f64(x: f64) -> f64 {
    trunc_f64(x + 0.499_999_999_999_999_94f64.copysign(x))
}

#[inline(always)]
fn min_f32(a: f32, b: f32) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_min_ss(_mm_set_ss(a), _mm_set_ss(b))) }
}
#[inline(always)]
fn max_f32(a: f32, b: f32) -> f32 {
    unsafe { _mm_cvtss_f32(_mm_max_ss(_mm_set_ss(a), _mm_set_ss(b))) }
}
#[inline(always)]
fn min_f64(a: f64, b: f64) -> f64 {
    unsafe { _mm_cvtsd_f64(_mm_min_sd(_mm_set_sd(a), _mm_set_sd(b))) }
}
#[inline(always)]
fn max_f64(a: f64, b: f64) -> f64 {
    unsafe { _mm_cvtsd_f64(_mm_max_sd(_mm_set_sd(a), _mm_set_sd(b))) }
}

/// Branch-free select on the sign bit of `mask` (LLVM would turn a plain `if` here into a mispredicting branch).
#[inline(always)]
fn blend_bits(mask: u32, if_set: f32, if_clear: f32) -> f32 {
    unsafe {
        _mm_cvtss_f32(_mm_blendv_ps(
            _mm_set_ss(if_clear),
            _mm_set_ss(if_set),
            _mm_castsi128_ps(_mm_cvtsi32_si128(mask as i32)),
        ))
    }
}

/// `if a > b { t } else { f }`, branch-free.
#[inline(always)]
fn select_gt(a: f32, b: f32, t: f32, f: f32) -> f32 {
    unsafe {
        let m = _mm_cmpgt_ss(_mm_set_ss(a), _mm_set_ss(b));
        _mm_cvtss_f32(_mm_blendv_ps(_mm_set_ss(f), _mm_set_ss(t), m))
    }
}

/// `if a == b { t } else { f }`, branch-free.
#[inline(always)]
fn select_eq(a: f32, b: f32, t: f32, f: f32) -> f32 {
    unsafe {
        let m = _mm_cmpeq_ss(_mm_set_ss(a), _mm_set_ss(b));
        _mm_cvtss_f32(_mm_blendv_ps(_mm_set_ss(f), _mm_set_ss(t), m))
    }
}

// ---------------------------------------------------------------------------------------------------------
// sin / cos / tan

const FRAC_2_PI: f32 = core::f32::consts::FRAC_2_PI;
// pi/2 as three f32s (the sum is pi/2 to ~72 bits); `k * PIO2_n` is exact under FMA.
const PIO2_1: f32 = 1.570_796_4;
const PIO2_2: f32 = -4.371_139e-8;
const PIO2_3: f32 = -1.715_124_5e-15;
const SIN_S: [f32; 3] = [-1.666_666_4e-01, 8.332_749e-03, -1.958_800_4e-04];
const SIN_C: [f32; 3] = [4.166_666_4e-02, -1.388_830_4e-03, 2.454_804_2e-05];
/// Beyond this `|x|` the three-part reduction loses digits and `libm` takes over.
const TRIG_LIMIT: f32 = 100_000.0;

/// `(sin r, cos r, k)` with `x = r + k * pi/2`, `|r| <= pi/4`, for `|x| < TRIG_LIMIT`.
#[inline(always)]
fn sincos_reduced(x: f32) -> (f32, f32, u32) {
    let t = fma_f32(x, FRAC_2_PI, MAGIC_F32);
    let kf = t - MAGIC_F32;
    let k = t.to_bits();
    let r = fma_f32(kf, -PIO2_1, x);
    let r = fma_f32(kf, -PIO2_2, r);
    let r = fma_f32(kf, -PIO2_3, r);
    let z = r * r;
    let ps = fma_f32(fma_f32(SIN_S[2], z, SIN_S[1]), z, SIN_S[0]);
    let s = fma_f32(r * z, ps, r);
    let pc = fma_f32(fma_f32(SIN_C[2], z, SIN_C[1]), z, SIN_C[0]);
    let c = fma_f32(z * z, pc, fma_f32(z, -0.5, 1.0));
    (s, c, k)
}

/// The value for quadrant `k`: the reduced `sin` when `k` is even, the reduced `cos` when odd, negated on bit 1.
#[inline(always)]
fn quadrant(s: f32, c: f32, k: u32) -> f32 {
    let v = blend_bits(k << 31, c, s);
    f32::from_bits(v.to_bits() ^ ((k & 2) << 30))
}

/// `sin x`: absolute error <= 1.5e-7 (2 ulp) for `|x| < 1e5`; beyond that (and for NaN / infinity) `libm`. Keeps the sign of zero.
#[inline]
pub(super) fn sin_f32(x: f32) -> f32 {
    if !(x.abs() < TRIG_LIMIT) {
        return libm::sinf(x);
    }
    let (s, c, k) = sincos_reduced(x);
    // `x == 0` keeps the sign of zero (the polynomial would turn -0 into +0).
    select_eq(x, 0.0, x, quadrant(s, c, k))
}

/// `cos x`: absolute error <= 1.5e-7 (2 ulp) for `|x| < 1e5`; beyond that (and for NaN / infinity) `libm`.
#[inline]
pub(super) fn cos_f32(x: f32) -> f32 {
    if !(x.abs() < TRIG_LIMIT) {
        return libm::cosf(x);
    }
    let (s, c, k) = sincos_reduced(x);
    quadrant(s, c, k.wrapping_add(1))
}

/// `(sin x, cos x)` from one range reduction, each with the error of [`sin_f32`] / [`cos_f32`].
#[inline]
pub(super) fn sin_cos_f32(x: f32) -> (f32, f32) {
    if !(x.abs() < TRIG_LIMIT) {
        return libm::sincosf(x);
    }
    let (s, c, k) = sincos_reduced(x);
    (
        select_eq(x, 0.0, x, quadrant(s, c, k)),
        quadrant(s, c, k.wrapping_add(1)),
    )
}

/// `tan x`: relative error <= 3.5e-7 (4 ulp) for `|x| < 1e5` (also next to the poles), beyond that `libm`.
#[inline]
pub(super) fn tan_f32(x: f32) -> f32 {
    if !(x.abs() < TRIG_LIMIT) {
        return libm::tanf(x);
    }
    let (s, c, k) = sincos_reduced(x);
    // even k: s / c; odd k: -c / s
    let num = f32::from_bits(blend_bits(k << 31, c, s).to_bits() ^ ((k << 31) & 0x8000_0000));
    let den = blend_bits(k << 31, s, c);
    select_eq(x, 0.0, x, num / den)
}

// ---------------------------------------------------------------------------------------------------------
// atan / atan2 / asin / acos

const ATAN: [f32; 9] = [
    -3.333333e-01,
    1.999979e-01,
    -1.4279616e-01,
    1.1042037e-01,
    -8.68905e-02,
    6.3182324e-02,
    -3.667044e-02,
    1.3996583e-02,
    -2.508602e-03,
];

/// `atan(t)` for `0 <= t <= 1` (NaN stays NaN).
#[inline(always)]
fn atan_unit(t: f32) -> f32 {
    let z = t * t;
    let mut p = ATAN[8];
    p = fma_f32(p, z, ATAN[7]);
    p = fma_f32(p, z, ATAN[6]);
    p = fma_f32(p, z, ATAN[5]);
    p = fma_f32(p, z, ATAN[4]);
    p = fma_f32(p, z, ATAN[3]);
    p = fma_f32(p, z, ATAN[2]);
    p = fma_f32(p, z, ATAN[1]);
    p = fma_f32(p, z, ATAN[0]);
    fma_f32(t * z, p, t)
}

/// `atan x`: absolute error <= 2e-7 (about 2 ulp) for every input; `atan(±inf) = ±pi/2`.
#[inline]
pub(super) fn atan_f32(x: f32) -> f32 {
    let a = x.abs();
    let t = min_f32(a, 1.0 / a);
    let r = atan_unit(t);
    let r = select_gt(a, 1.0, core::f32::consts::FRAC_PI_2 - r, r);
    r.copysign(x)
}

/// `atan2(y, x)`: absolute error <= 4e-7 (2 ulp near ±pi); zeros, infinities and NaNs go to `libm`.
#[inline]
pub(super) fn atan2_f32(y: f32, x: f32) -> f32 {
    let (ax, ay) = (x.abs(), y.abs());
    let (mx, mn) = (max_f32(ax, ay), min_f32(ax, ay));
    // `ax + ay` is NaN for a NaN, infinite for an infinity and zero only when both are zero (`min` / `max` above
    // would drop a NaN).
    let sum = ax + ay;
    if !(sum > 0.0 && sum < f32::INFINITY) {
        return libm::atan2f(y, x);
    }
    let r = atan_unit(mn / mx);
    let r = select_gt(ay, ax, core::f32::consts::FRAC_PI_2 - r, r);
    let r = blend_bits(x.to_bits(), core::f32::consts::PI - r, r);
    r.copysign(y)
}

const ASIN: [f32; 5] = [
    1.6666673e-01,
    7.498761e-02,
    4.5020223e-02,
    2.6433317e-02,
    3.8328387e-02,
];

/// `asin(s)` for `0 <= s <= 0.5`, given `z = s * s`.
#[inline(always)]
fn asin_small(s: f32, z: f32) -> f32 {
    let mut p = ASIN[4];
    p = fma_f32(p, z, ASIN[3]);
    p = fma_f32(p, z, ASIN[2]);
    p = fma_f32(p, z, ASIN[1]);
    p = fma_f32(p, z, ASIN[0]);
    fma_f32(s * z, p, s)
}

/// `asin x`: relative error <= 3.5e-7 (3 ulp); NaN outside `[-1, 1]`.
#[inline]
pub(super) fn asin_f32(x: f32) -> f32 {
    let a = x.abs();
    let z = select_gt(a, 0.5, fma_f32(-0.5, a, 0.5), a * a);
    let s = select_gt(a, 0.5, sqrt_f32(z), a);
    let r = asin_small(s, z);
    let r = select_gt(a, 0.5, fma_f32(-2.0, r, core::f32::consts::FRAC_PI_2), r);
    r.copysign(x)
}

/// `acos x`: absolute error <= 4e-7 (about 2.5 ulp, relative <= 2e-7 near 1); NaN outside `[-1, 1]`.
#[inline]
pub(super) fn acos_f32(x: f32) -> f32 {
    let a = x.abs();
    let z = select_gt(a, 0.5, fma_f32(-0.5, a, 0.5), a * a);
    let s = select_gt(a, 0.5, sqrt_f32(z), a);
    let r = asin_small(s, z);
    // |x| <= 0.5: pi/2 - asin(x);  x > 0.5: 2r;  x < -0.5: pi - 2r
    let mid = core::f32::consts::FRAC_PI_2 - r.copysign(x);
    let edge = blend_bits(x.to_bits(), core::f32::consts::PI, 0.0) + (2.0 * r).copysign(x);
    select_gt(a, 0.5, edge, mid)
}

// ---------------------------------------------------------------------------------------------------------
// exp / exp2 / ln / log2 / powf

const LN2_HI: f32 = core::f32::consts::LN_2;
const LN2_LO: f32 = -1.904_654_3e-9;
const LOG2_E: f32 = core::f32::consts::LOG2_E;
const EXP: [f32; 6] = [
    1.0,
    5e-01,
    1.6666505e-01,
    4.166624e-02,
    8.369156e-03,
    1.3948593e-03,
];
const EXP2: [f32; 6] = [
    6.931472e-01,
    2.402265e-01,
    5.550357e-02,
    9.618031e-03,
    1.3390867e-03,
    1.5469735e-04,
];
const LN: [f32; 3] = [3.3333343e-01, 1.9994335e-01, 1.479215e-01];

#[inline(always)]
fn poly6(c: &[f32; 6], x: f32) -> f32 {
    let mut p = c[5];
    p = fma_f32(p, x, c[4]);
    p = fma_f32(p, x, c[3]);
    p = fma_f32(p, x, c[2]);
    p = fma_f32(p, x, c[1]);
    fma_f32(p, x, c[0])
}

/// `e^x`: relative error <= 1e-7 (1 ulp) for `|x| < 86`; beyond that (overflow, subnormal results, NaN) `libm`.
#[inline]
pub(super) fn exp_f32(x: f32) -> f32 {
    if !(x.abs() < 86.0) {
        return libm::expf(x);
    }
    let t = fma_f32(x, LOG2_E, MAGIC_F32);
    let kf = t - MAGIC_F32;
    let r = fma_f32(kf, -LN2_HI, x);
    let r = fma_f32(kf, -LN2_LO, r);
    let p = fma_f32(r, poly6(&EXP, r), 1.0);
    f32::from_bits(p.to_bits().wrapping_add(t.to_bits() << 23))
}

/// `2^x`: relative error <= 1e-7 (1 ulp) for `|x| < 125`; beyond that (overflow, subnormal results, NaN) `libm`.
#[inline]
pub(super) fn exp2_f32(x: f32) -> f32 {
    if !(x.abs() < 125.0) {
        return libm::exp2f(x);
    }
    let t = x + MAGIC_F32;
    let f = x - (t - MAGIC_F32);
    let p = fma_f32(f, poly6(&EXP2, f), 1.0);
    f32::from_bits(p.to_bits().wrapping_add(t.to_bits() << 23))
}

/// `(ln m, e)` with `x = m * 2^e`, `m` in `[sqrt(1/2), sqrt(2))`, for positive normal `x`.
#[inline(always)]
fn ln_reduced(bits: u32) -> (f32, f32) {
    let i = bits.wrapping_sub(0x3f35_04f3);
    let e = (i as i32) >> 23;
    let m = f32::from_bits(bits.wrapping_sub(i & 0xff80_0000));
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let p = fma_f32(fma_f32(LN[2], z, LN[1]), z, LN[0]);
    let s2 = s + s;
    (fma_f32(s2 * z, p, s2), e as f32)
}

/// `ln x`: relative error <= 2e-7 (about 2 ulp) for positive normal `x`; zero, negatives, subnormals, infinity and NaN go to `libm`.
#[inline]
pub(super) fn ln_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    if bits.wrapping_sub(0x0080_0000) >= 0x7f00_0000 {
        return libm::logf(x);
    }
    let (l, e) = ln_reduced(bits);
    fma_f32(e, core::f32::consts::LN_2, l)
}

/// `log2 x`: relative error <= 3e-7 (3 ulp) for positive normal `x`; zero, negatives, subnormals, infinity and NaN go to `libm`.
#[inline]
pub(super) fn log2_f32(x: f32) -> f32 {
    let bits = x.to_bits();
    if bits.wrapping_sub(0x0080_0000) >= 0x7f00_0000 {
        return libm::log2f(x);
    }
    let (l, e) = ln_reduced(bits);
    fma_f32(l, core::f32::consts::LOG2_E, e)
}

const LN64: [f64; 4] = [
    0.33333333275985644,
    0.20000061773456593,
    0.14275324441641404,
    0.11667379812395738,
];
const EXP2_64: [f64; 6] = [
    0.693147188028953,
    0.24022651084211574,
    0.05550357105499786,
    0.0096180307711949,
    0.0013390866852725967,
    0.00015469734992991854,
];

/// `x^y` evaluated in `f64` (`2^(y * log2 x)` with ~1e-8 relative kernel error): relative error <= 1e-7 (under 1 ulp) for
/// finite positive `x` and finite `y`, with overflow to infinity and underflow to zero / subnormal as usual; negative
/// bases, zero, infinities and NaNs go to `libm`.
#[inline]
pub(super) fn powf_f32(x: f32, y: f32) -> f32 {
    let bx = x.to_bits();
    if !(bx.wrapping_sub(1) < 0x7f7f_ffff && y.abs() < f32::INFINITY) {
        return libm::powf(x, y);
    }
    let b = (x as f64).to_bits();
    let i = b.wrapping_sub(0x3fe6_a09e_667f_3bcd);
    let e = (i as i64) >> 52;
    let m = f64::from_bits(b.wrapping_sub(i & 0xfff0_0000_0000_0000));
    let s = (m - 1.0) / (m + 1.0);
    let z = s * s;
    let mut p = LN64[3];
    p = fma_f64(p, z, LN64[2]);
    p = fma_f64(p, z, LN64[1]);
    p = fma_f64(p, z, LN64[0]);
    let s2 = s + s;
    let ln_m = fma_f64(s2 * z, p, s2);
    let log2x = fma_f64(ln_m, core::f64::consts::LOG2_E, e as f64);
    let t = max_f64(min_f64(f64::from(y) * log2x, 200.0), -200.0);
    let tm = t + MAGIC_F64;
    let f = t - (tm - MAGIC_F64);
    let mut q = EXP2_64[5];
    q = fma_f64(q, f, EXP2_64[4]);
    q = fma_f64(q, f, EXP2_64[3]);
    q = fma_f64(q, f, EXP2_64[2]);
    q = fma_f64(q, f, EXP2_64[1]);
    q = fma_f64(q, f, EXP2_64[0]);
    let p = fma_f64(f, q, 1.0);
    f64::from_bits(p.to_bits().wrapping_add(tm.to_bits() << 52)) as f32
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
    ($name:ident, $t:ty, $u:ty, $trunc:ident, $fma:ident, $limit:expr) => {
        /// `x % y` (the C `fmod`, exact: result bits equal `libm`'s) through one division and one FMA when
        /// `|x / y| < 2^22` (`f64`: `2^51`); larger quotients, infinities, zero and NaN take the `%` operator.
        #[inline]
        pub(super) fn $name(x: $t, y: $t) -> $t {
            let (ax, ya) = (x.abs(), y.abs());
            let q = ax / ya;
            if !(q < $limit && ya < <$t>::INFINITY) {
                return x % y;
            }
            // `|x| - trunc(q) * |y|` is exact under FMA when the truncated quotient is right; when `q` rounded up
            // across an integer the result is `|y|` too small (negative, still exact) and adding `|y|` back is exact.
            let r = $fma(-$trunc(q), ya, ax);
            let r = r + <$t>::from_bits(ya.to_bits() & ((r < 0.0) as $u).wrapping_neg());
            r.copysign(x)
        }
    };
}
fmod_fn!(fmod_f32, f32, u32, trunc_f32, fma_f32, 4_194_304.0);
fmod_fn!(
    fmod_f64,
    f64,
    u64,
    trunc_f64,
    fma_f64,
    2_251_799_813_685_248.0
);
