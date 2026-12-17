//! Scalar float maths without std: the methods std adds to `f32` / `f64` (`sin`, `sqrt`, `floor`, `powf`, ...),
//! as a trait, tuned for speed on the x86-64-v3 baseline. **Results are not bit-identical across platforms or to std
//! (determinism is not a goal)**: where a hardware instruction or a short polynomial is faster, it is used.
//! The `f32` transcendentals are fast kernels with a documented domain and error; [`Precise`] has the correctly
//! rounded ones.
//!
//! Bring [`Float`] into scope (`use anvil_platform::math::Float as _;`) and call sites stay `x.sin()`. Where std is
//! linked (unit tests), std's inherent method wins, which is harmless. Methods `core` already has (`abs`, `min`,
//! `max`, `clamp`, `signum`, `copysign`, `to_radians`, ...) are not repeated.
//!
//! # What is used
//! The default `f32` methods are the *fastest* kernels, with a documented input domain and maximum error; accuracy
//! is chosen by the name of the function ([`Precise`]'s `*_precise`), never by a run-time switch.
//! - **Hardware, exact** (`f32` and `f64`): `sqrt`, `floor`, `ceil`, `trunc`, `round_ties_even`, `round`, `fract`
//!   (`core`'s float maths, which LLVM turns into `roundps` / `roundpd` over a whole vector in a loop and into
//!   `roundss` / `roundsd` for a lone call), `mul_add` (one FMA). `rem_euclid` / `div_euclid` use one division and
//!   one FMA, with std's result, for quotients below 2^22 / 2^51; larger ones use an exact integer long division.
//! - **`f32`, default** (`math/approx.rs`): native-`f32` FMA polynomial kernels with no data-dependent branches, so
//!   a loop over a slice runs eight AVX2 lanes.
//!   Outside its domain a kernel gives an unspecified finite value or NaN (never a trap); NaN, infinities, zeros
//!   as arguments and the like are the domain of [`Precise`]. Maximum error measured against `f64`:
//!
//!   | method | domain | error |
//!   |---|---|---|
//!   | `sin`, `cos`, `sin_cos` | `\|x\| <= 8192` | 1.5e-7 absolute |
//!   | `tan` | `\|x\| <= 8192` | 3e-7 relative (poles included) |
//!   | `asin`, `acos` | `[-1, 1]` | 4.3e-7 absolute |
//!   | `atan`, `atan2` | finite | 3.3e-7 absolute |
//!   | `exp2` | `[-125, 126]`, clamped | 1e-7 relative |
//!   | `exp` | `[-86, 88]`, clamped | 1e-7 relative |
//!   | `ln`, `log2`, `log` | positive normal | 3e-7 absolute + 1 ulp of the result |
//!   | `powf` | `x` positive normal, `y log2 x` in `[-125, 126]` | 1.5e-6 relative (`\|y log2 x\| <= 20`), 1e-5 at 125 |
//!   | `hypot` | `\|x\|, \|y\|` in `[1e-18, 1e18]` | 1 ulp |
//! - **`f32`, [`Precise`]**: `exp`, `exp2`, `ln`, `log2`, `log`, `powf` evaluate 128-entry table kernels in `f64` and
//!   round once; `sin`, `cos`, `sin_cos`, `tan`, `asin`, `acos`, `atan`, `atan2` evaluate `f64` polynomials after an
//!   `f64` reduction (Payne-Hanek in `f64` arithmetic beyond `|x| >= 1e5`) and round once; `hypot` is a plain `f64`
//!   square root. Maximum error measured against 200-bit mpmath references:
//!
//!   | method | error (ulp) |
//!   |---|---|
//!   | `sin`, `cos` | 0.500 |
//!   | `tan` | 0.501 |
//!   | `asin`, `acos`, `atan`, `atan2`, `hypot` | 0.500 |
//!   | `exp`, `exp2` | 0.52 |
//!   | `ln`, `log2`, `log` | 0.500 |
//!   | `powf` | 0.515 |
//!
//!   Special values (NaN, infinities, zeros, negative bases, overflow and subnormal results) go to the `f64`
//!   functions below and agree with std.
//! - **`f64`** (`math/double.rs`): FMA kernels with tables (fdlibm-derived coefficients for the trig and inverse
//!   functions, glibc-style table logarithm and exponential with correction terms, Payne-Hanek reduction for
//!   `|x| >= 1e6`); special values match std. Maximum error:
//!
//!   | method | error (ulp) |
//!   |---|---|
//!   | `sin`, `cos` | 0.54 |
//!   | `tan` | 0.52 |
//!   | `asin`, `acos` | 0.53 |
//!   | `atan`, `atan2` | 0.50 |
//!   | `exp`, `exp2` | 0.51 |
//!   | `ln`, `log2` | 0.50 |
//!   | `log` | 2.1: `ln x / ln base` |
//!   | `powf` | 0.51 |
//!   | `hypot` | 0.50, no intermediate overflow or underflow |
//!
//!   Not provided (the engine does not use them): `cbrt`, the hyperbolic functions and their inverses, `exp_m1`,
//!   `ln_1p`, `log10`.
//!
//! Invariant: the build targets x86-64-v3 (AVX2, FMA, SSE4.1), which `.cargo/config.toml` sets. The intrinsics are
//! called without runtime detection (a build without the flag still runs here, but calls them out of line and is
//! slower; another architecture does not compile).

mod approx;
mod double;
mod fast;

/// `fmod` / `fmodf`, which the compiler calls for a float `%`. Windows links no C runtime and its
/// `compiler_builtins` lacks them (Linux takes `compiler_builtins`' own): the exact kernels below.
#[cfg(windows)]
#[unsafe(no_mangle)]
pub extern "C" fn fmod(x: f64, y: f64) -> f64 {
    fast::fmod_f64(x, y)
}

#[cfg(windows)]
#[unsafe(no_mangle)]
pub extern "C" fn fmodf(x: f32, y: f32) -> f32 {
    fast::fmod_f32(x, y)
}

/// The std-only methods of `f32` and `f64`, with std's names and signatures.
pub trait Float: Copy {
    fn sqrt(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    fn atan(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn exp(self) -> Self;
    fn exp2(self) -> Self;
    fn ln(self) -> Self;
    fn log2(self) -> Self;
    fn log(self, base: Self) -> Self;
    fn powf(self, n: Self) -> Self;
    fn powi(self, n: i32) -> Self;
    fn hypot(self, other: Self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
    fn round_ties_even(self) -> Self;
    fn trunc(self) -> Self;
    fn fract(self) -> Self;
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn rem_euclid(self, rhs: Self) -> Self;
    fn div_euclid(self, rhs: Self) -> Self;
}

/// Trait methods that are the same code for both float types, given the type's `trunc`.
macro_rules! shared_fns {
    ($t:ty, $trunc:path, $fmod:path, $fma:path, $limit:expr) => {
        #[inline]
        fn powi(self, n: i32) -> Self {
            let mut base = if n < 0 { 1.0 / self } else { self };
            let mut e = n.unsigned_abs();
            let mut acc: $t = 1.0;
            while e != 0 {
                if e & 1 != 0 {
                    acc *= base;
                }
                base *= base;
                e >>= 1;
            }
            acc
        }
        #[inline]
        fn fract(self) -> Self {
            self - $trunc(self)
        }
        #[inline]
        fn rem_euclid(self, rhs: Self) -> Self {
            let r = $fmod(self, rhs);
            if r < 0.0 { r + rhs.abs() } else { r }
        }
        #[inline]
        fn div_euclid(self, rhs: Self) -> Self {
            // std's rule (`trunc(self / rhs)`, one less when `self % rhs < 0`) with one division and one FMA: that
            // remainder is negative exactly when `self < 0` and `self - q * rhs` (exact under FMA) is not zero.
            let q = self / rhs;
            if !(q.abs() < $limit && rhs.abs() < <$t>::INFINITY) {
                let q = $trunc(q);
                if $fmod(self, rhs) < 0.0 {
                    return if rhs > 0.0 { q - 1.0 } else { q + 1.0 };
                }
                return q;
            }
            let q = $trunc(q);
            // branch-free: data-dependent branches here mispredict about half the time on mixed-sign inputs
            let adjust = (self < 0.0) & ($fma(-q, rhs, self) != 0.0);
            // a select, not `q - adjust * 1`: that would turn a quotient of -0 into +0
            if adjust {
                q - (1.0 as $t).copysign(rhs)
            } else {
                q
            }
        }
    };
}

impl Float for f32 {
    shared_fns!(
        f32,
        fast::trunc_f32,
        fast::fmod_f32,
        fast::fma_f32,
        4_194_304.0
    );
    #[inline]
    fn sqrt(self) -> Self {
        fast::sqrt_f32(self)
    }
    #[inline]
    fn sin(self) -> Self {
        approx::sin_f32(self)
    }
    #[inline]
    fn cos(self) -> Self {
        approx::cos_f32(self)
    }
    #[inline]
    fn tan(self) -> Self {
        approx::tan_f32(self)
    }
    #[inline]
    fn asin(self) -> Self {
        approx::asin_f32(self)
    }
    #[inline]
    fn acos(self) -> Self {
        approx::acos_f32(self)
    }
    #[inline]
    fn atan(self) -> Self {
        approx::atan_f32(self)
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        approx::atan2_f32(self, x)
    }
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        approx::sin_cos_f32(self)
    }
    #[inline]
    fn exp(self) -> Self {
        approx::exp_f32(self)
    }
    #[inline]
    fn exp2(self) -> Self {
        approx::exp2_f32(self)
    }
    #[inline]
    fn ln(self) -> Self {
        approx::ln_f32(self)
    }
    #[inline]
    fn log2(self) -> Self {
        approx::log2_f32(self)
    }
    #[inline]
    fn log(self, base: Self) -> Self {
        approx::log_f32(self, base)
    }
    #[inline]
    fn powf(self, n: Self) -> Self {
        approx::powf_f32(self, n)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        approx::hypot_f32(self, other)
    }
    #[inline]
    fn floor(self) -> Self {
        fast::floor_f32(self)
    }
    #[inline]
    fn ceil(self) -> Self {
        fast::ceil_f32(self)
    }
    #[inline]
    fn round(self) -> Self {
        fast::round_f32(self)
    }
    #[inline]
    fn round_ties_even(self) -> Self {
        fast::rint_f32(self)
    }
    #[inline]
    fn trunc(self) -> Self {
        fast::trunc_f32(self)
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        fast::fma_f32(self, a, b)
    }
}

/// The correctly rounded `f32` transcendentals: 0.50-0.52 ulp kernels, which handle NaN, infinities, zeros,
/// negative bases, subnormals and huge arguments like std. Slower than the [`Float`] methods (they evaluate in
/// `f64`, so about half the lanes in a loop); use them where the domain or the error bound of the default kernels
/// (see the module docs) does not hold. Implemented for `f32` only.
pub trait Precise: Copy {
    fn sin_precise(self) -> Self;
    fn cos_precise(self) -> Self;
    fn tan_precise(self) -> Self;
    fn asin_precise(self) -> Self;
    fn acos_precise(self) -> Self;
    fn atan_precise(self) -> Self;
    fn atan2_precise(self, x: Self) -> Self;
    fn sin_cos_precise(self) -> (Self, Self);
    fn exp_precise(self) -> Self;
    fn exp2_precise(self) -> Self;
    fn ln_precise(self) -> Self;
    fn log2_precise(self) -> Self;
    fn log_precise(self, base: Self) -> Self;
    fn powf_precise(self, n: Self) -> Self;
    fn hypot_precise(self, other: Self) -> Self;
}

impl Precise for f32 {
    #[inline]
    fn sin_precise(self) -> Self {
        fast::sin_f32(self)
    }
    #[inline]
    fn cos_precise(self) -> Self {
        fast::cos_f32(self)
    }
    #[inline]
    fn tan_precise(self) -> Self {
        fast::tan_f32(self)
    }
    #[inline]
    fn asin_precise(self) -> Self {
        fast::asin_f32(self)
    }
    #[inline]
    fn acos_precise(self) -> Self {
        fast::acos_f32(self)
    }
    #[inline]
    fn atan_precise(self) -> Self {
        fast::atan_f32(self)
    }
    #[inline]
    fn atan2_precise(self, x: Self) -> Self {
        fast::atan2_f32(self, x)
    }
    #[inline]
    fn sin_cos_precise(self) -> (Self, Self) {
        fast::sin_cos_f32(self)
    }
    #[inline]
    fn exp_precise(self) -> Self {
        fast::exp_f32(self)
    }
    #[inline]
    fn exp2_precise(self) -> Self {
        fast::exp2_f32(self)
    }
    #[inline]
    fn ln_precise(self) -> Self {
        fast::ln_f32(self)
    }
    #[inline]
    fn log2_precise(self) -> Self {
        fast::log2_f32(self)
    }
    #[inline]
    fn log_precise(self, base: Self) -> Self {
        fast::log_f32(self, base)
    }
    #[inline]
    fn powf_precise(self, n: Self) -> Self {
        fast::powf_f32(self, n)
    }
    #[inline]
    fn hypot_precise(self, other: Self) -> Self {
        fast::hypot_f32(self, other)
    }
}

impl Float for f64 {
    shared_fns!(
        f64,
        fast::trunc_f64,
        fast::fmod_f64,
        fast::fma_f64,
        2_251_799_813_685_248.0
    );
    #[inline]
    fn sin(self) -> Self {
        double::sin_f64(self)
    }
    #[inline]
    fn cos(self) -> Self {
        double::cos_f64(self)
    }
    #[inline]
    fn tan(self) -> Self {
        double::tan_f64(self)
    }
    #[inline]
    fn asin(self) -> Self {
        double::asin_f64(self)
    }
    #[inline]
    fn acos(self) -> Self {
        double::acos_f64(self)
    }
    #[inline]
    fn atan(self) -> Self {
        double::atan_f64(self)
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        double::atan2_f64(self, x)
    }
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        double::sin_cos_f64(self)
    }
    #[inline]
    fn exp(self) -> Self {
        double::exp_f64(self)
    }
    #[inline]
    fn exp2(self) -> Self {
        double::exp2_f64(self)
    }
    #[inline]
    fn ln(self) -> Self {
        double::ln_f64(self)
    }
    #[inline]
    fn log2(self) -> Self {
        double::log2_f64(self)
    }
    #[inline]
    fn log(self, base: Self) -> Self {
        double::ln_f64(self) / double::ln_f64(base)
    }
    #[inline]
    fn powf(self, n: Self) -> Self {
        double::pow_f64(self, n)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        double::hypot_f64(self, other)
    }
    #[inline]
    fn sqrt(self) -> Self {
        fast::sqrt_f64(self)
    }
    #[inline]
    fn floor(self) -> Self {
        fast::floor_f64(self)
    }
    #[inline]
    fn ceil(self) -> Self {
        fast::ceil_f64(self)
    }
    #[inline]
    fn round(self) -> Self {
        fast::round_f64(self)
    }
    #[inline]
    fn round_ties_even(self) -> Self {
        fast::rint_f64(self)
    }
    #[inline]
    fn trunc(self) -> Self {
        fast::trunc_f64(self)
    }
    #[inline]
    fn mul_add(self, a: Self, b: Self) -> Self {
        fast::fma_f64(self, a, b)
    }
}
