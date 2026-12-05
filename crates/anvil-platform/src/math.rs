//! Scalar float maths without std: the methods std adds to `f32` / `f64` (`sin`, `sqrt`, `floor`, `powf`, ...),
//! as a trait, tuned for speed on the x86-64-v3 baseline. **Results are not bit-identical across platforms or to std
//! (determinism is not a goal)**: where a hardware instruction or a short polynomial beats `libm`, it is used.
//!
//! Bring [`Float`] into scope (`use anvil_platform::math::Float as _;`) and call sites stay `x.sin()`. Where std is
//! linked (unit tests), std's inherent method wins, which is harmless. Methods `core` already has (`abs`, `min`,
//! `max`, `clamp`, `signum`, `copysign`, `to_radians`, ...) are not repeated.
//!
//! # What is used
//! - **Hardware, exact** (`f32` and `f64`): `sqrt` (`sqrtss` / `sqrtsd`), `floor`, `ceil`, `trunc`,
//!   `round_ties_even` (SSE4.1 `roundss` / `roundsd`), `round` (`trunc(x + copysign(nextbelow(0.5), x))`), `fract`,
//!   `mul_add` (one FMA instruction; `libm::fmaf` probes the CPU on every call), and the `%` inside `rem_euclid` /
//!   `div_euclid` (one division and one FMA, bit-identical to `fmod`, for quotients below 2^22 / 2^51).
//! - **`f32` approximations**, FMA-evaluated minimax polynomials with Cody-Waite range reduction, each about 1.5-4 times
//!   faster than `libm` (`powf` 5x). Error bounds, measured against `f64` over dense samples:
//!
//!   | method | error | range / fallback |
//!   |---|---|---|
//!   | `sin`, `cos`, `sin_cos` | abs <= 1.5e-7 (2 ulp) | `\|x\| < 1e5`, else `libm` |
//!   | `tan` | rel <= 3.5e-7 (4 ulp) | `\|x\| < 1e5`, else `libm` |
//!   | `atan` | abs <= 2e-7 | all |
//!   | `atan2` | abs <= 4e-7 | finite, not both zero; else `libm` |
//!   | `asin` | rel <= 3.5e-7 | all (NaN outside `[-1, 1]`) |
//!   | `acos` | abs <= 4e-7 | all (NaN outside `[-1, 1]`) |
//!   | `exp`, `exp2` | rel <= 1e-7 | `\|x\| < 86` / `125`, else `libm` |
//!   | `ln`, `log2` | rel <= 2e-7 / 3e-7 | positive normal, else `libm` |
//!   | `log` | rel <= 5e-7 | as `ln` |
//!   | `powf` | rel <= 1e-7 | finite positive base, finite exponent, else `libm` |
//!   | `hypot` | rel <= 6e-8 | all |
//!
//!   `libm` itself is accurate to 1 ulp or better, so every approximation above is a precision trade for speed.
//!   Everything outside the stated range, and every special value (NaN, infinities, zeros, negative bases), is
//!   computed by `libm`, so edge cases agree with std.
//! - **`libm`, unchanged**: all `f64` transcendentals (`sin`, `exp`, `powf`, ...), and the rarely used `f32` `cbrt`,
//!   `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh`, `exp_m1`, `ln_1p`, `log10` (exact for powers of ten, which
//!   an approximation would not be).
//!
//! Invariant: the build targets x86-64-v3 (AVX2, FMA, SSE4.1), which `.cargo/config.toml` sets. The intrinsics are
//! called without runtime detection (a build without the flag still runs here, but calls them out of line and is
//! slower; another architecture does not compile).

mod fast;

/// The std-only methods of `f32` and `f64`, with std's names and signatures.
pub trait Float: Copy {
    fn sqrt(self) -> Self;
    fn cbrt(self) -> Self;
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    fn atan(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn sin_cos(self) -> (Self, Self);
    fn sinh(self) -> Self;
    fn cosh(self) -> Self;
    fn tanh(self) -> Self;
    fn asinh(self) -> Self;
    fn acosh(self) -> Self;
    fn atanh(self) -> Self;
    fn exp(self) -> Self;
    fn exp2(self) -> Self;
    fn exp_m1(self) -> Self;
    fn ln(self) -> Self;
    fn ln_1p(self) -> Self;
    fn log2(self) -> Self;
    fn log10(self) -> Self;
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

/// Trait methods that forward to one `libm` function: `name(args) = libm_name`.
macro_rules! libm_fns {
    ($($name:ident($($arg:ident),*) = $libm:ident;)*) => {$(
        #[inline]
        fn $name(self $(, $arg: Self)*) -> Self {
            libm::$libm(self $(, $arg)*)
        }
    )*};
}

/// Trait methods that are the same code for both float types, given the type's `trunc`.
macro_rules! shared_fns {
    ($t:ty, $trunc:path, $fmod:path) => {
        #[inline]
        fn powi(self, n: i32) -> Self {
            let mut base = self;
            let mut e = n.unsigned_abs();
            let mut acc: $t = 1.0;
            while e != 0 {
                if e & 1 != 0 {
                    acc *= base;
                }
                base *= base;
                e >>= 1;
            }
            if n < 0 { 1.0 / acc } else { acc }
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
            let q = $trunc(self / rhs);
            if $fmod(self, rhs) < 0.0 {
                return if rhs > 0.0 { q - 1.0 } else { q + 1.0 };
            }
            q
        }
    };
}

impl Float for f32 {
    libm_fns! {
        cbrt() = cbrtf;
        sinh() = sinhf;
        cosh() = coshf;
        tanh() = tanhf;
        asinh() = asinhf;
        atanh() = atanhf;
        exp_m1() = expm1f;
        ln_1p() = log1pf;
        log10() = log10f;
    }
    shared_fns!(f32, fast::trunc_f32, fast::fmod_f32);
    #[inline]
    fn acosh(self) -> Self {
        // libm's f32 port returns finite garbage for some x < 1; the domain is x >= 1.
        if self < 1.0 {
            return Self::NAN;
        }
        libm::acoshf(self)
    }
    #[inline]
    fn sqrt(self) -> Self {
        fast::sqrt_f32(self)
    }
    #[inline]
    fn sin(self) -> Self {
        fast::sin_f32(self)
    }
    #[inline]
    fn cos(self) -> Self {
        fast::cos_f32(self)
    }
    #[inline]
    fn tan(self) -> Self {
        fast::tan_f32(self)
    }
    #[inline]
    fn asin(self) -> Self {
        fast::asin_f32(self)
    }
    #[inline]
    fn acos(self) -> Self {
        fast::acos_f32(self)
    }
    #[inline]
    fn atan(self) -> Self {
        fast::atan_f32(self)
    }
    #[inline]
    fn atan2(self, x: Self) -> Self {
        fast::atan2_f32(self, x)
    }
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        fast::sin_cos_f32(self)
    }
    #[inline]
    fn exp(self) -> Self {
        fast::exp_f32(self)
    }
    #[inline]
    fn exp2(self) -> Self {
        fast::exp2_f32(self)
    }
    #[inline]
    fn ln(self) -> Self {
        fast::ln_f32(self)
    }
    #[inline]
    fn log2(self) -> Self {
        fast::log2_f32(self)
    }
    #[inline]
    fn log(self, base: Self) -> Self {
        fast::ln_f32(self) / fast::ln_f32(base)
    }
    #[inline]
    fn powf(self, n: Self) -> Self {
        fast::powf_f32(self, n)
    }
    #[inline]
    fn hypot(self, other: Self) -> Self {
        fast::hypot_f32(self, other)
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

impl Float for f64 {
    libm_fns! {
        cbrt() = cbrt;
        sin() = sin;
        cos() = cos;
        tan() = tan;
        asin() = asin;
        acos() = acos;
        atan() = atan;
        atan2(x) = atan2;
        sinh() = sinh;
        cosh() = cosh;
        tanh() = tanh;
        asinh() = asinh;
        atanh() = atanh;
        exp() = exp;
        exp2() = exp2;
        exp_m1() = expm1;
        ln() = log;
        ln_1p() = log1p;
        log2() = log2;
        log10() = log10;
        powf(n) = pow;
        hypot(other) = hypot;
    }
    shared_fns!(f64, fast::trunc_f64, fast::fmod_f64);
    #[inline]
    fn sin_cos(self) -> (Self, Self) {
        libm::sincos(self)
    }
    #[inline]
    fn acosh(self) -> Self {
        if self < 1.0 {
            return Self::NAN;
        }
        libm::acosh(self)
    }
    #[inline]
    fn log(self, base: Self) -> Self {
        libm::log(self) / libm::log(base)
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
