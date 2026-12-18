//! The float remainder kernels [`fmod_f32`] / [`fmod_f64`]: behind the C `fmod` / `fmodf` that LLVM calls for a
//! float `%` (`compiler_builtins`, the `anvil-builtins` crate), and called directly by
//! `anvil_platform::math::Float::rem_euclid` / `div_euclid`.
//!
//! Exact (the C result) by one division and one FMA when `|x / y| < 2^22` (`f64`: `2^51`); larger quotients,
//! infinities, zero and NaN take an exact integer long division whose steps divide 128 by 64 bits with one `div`
//! (never `compiler_builtins`' `__umodti3`).

use core::arch::asm;
use core::f32::math as m32;
use core::f64::math as m64;

macro_rules! fmod_fn {
    ($name:ident, $t:ty, $u:ty, $m:ident, $limit:expr, $slow:path) => {
        /// `x % y`, the C `fmod`: exact.
        #[inline]
        pub fn $name(x: $t, y: $t) -> $t {
            let (ax, ya) = (x.abs(), y.abs());
            let q = ax / ya;
            #[allow(
                clippy::neg_cmp_op_on_partial_ord,
                reason = "NaN must take the slow path"
            )]
            if !(q < $limit && ya < <$t>::INFINITY) {
                return $slow(x, y);
            }
            // `|x| - trunc(q) * |y|` is exact under FMA when the truncated quotient is right; when `q` rounded up
            // across an integer the result is `|y|` too small (negative, still exact) and adding `|y|` back is exact.
            let r = $m::mul_add(-$m::trunc(q), ya, ax);
            let r = r + <$t>::from_bits(ya.to_bits() & ((r < 0.0) as $u).wrapping_neg());
            r.copysign(x)
        }
    };
}
fmod_fn!(fmod_f32, f32, u32, m32, 4_194_304.0, fmod_slow_f32);
fmod_fn!(
    fmod_f64,
    f64,
    u64,
    m64,
    2_251_799_813_685_248.0,
    fmod_slow_f64
);

// `#[inline]` only makes it codegen in the calling crate (compiler_builtins may call nothing upstream);
// `#[cold]` keeps it out of line.
#[inline]
#[cold]
fn fmod_slow_f32(x: f32, y: f32) -> f32 {
    fmod_slow_f64(f64::from(x), f64::from(y)) as f32
}

/// `(m, e)` with `a = m * 2^e` for finite non-negative `a`.
#[inline(always)]
fn parts(a: f64) -> (u64, i32) {
    let bits = a.to_bits();
    let biased = (bits >> 52) as i32;
    let mant = bits & ((1 << 52) - 1);
    if biased == 0 {
        (mant, -1074)
    } else {
        (mant | (1 << 52), biased - 1075)
    }
}

/// `(r << sh) % d` for `r < d`, `1 <= sh <= 64`: the high word `r >> (64 - sh)` is below `d`, so one `div` cannot
/// overflow.
#[inline(always)]
fn shl_rem(r: u64, sh: i32, d: u64) -> u64 {
    debug_assert!(r < d && (1..=64).contains(&sh));
    let w = u128::from(r) << sh;
    let rem;
    // SAFETY: `div` faults only on a zero divisor or a quotient above 64 bits; `d > r >= 0` and `w >> 64 < d`.
    unsafe {
        asm!(
            "div {d}",
            d = in(reg) d,
            inout("rax") w as u64 => _,
            inout("rdx") (w >> 64) as u64 => rem,
            options(pure, nomem, nostack),
        );
    }
    rem
}

/// The C `fmod`, exact, by integer long division.
// `#[inline]` `#[cold]` as `fmod_slow_f32`.
#[inline]
#[cold]
fn fmod_slow_f64(x: f64, y: f64) -> f64 {
    if y == 0.0 || !x.is_finite() || y.is_nan() {
        return f64::NAN;
    }
    let (ax, ay) = (x.abs(), y.abs());
    if ax < ay {
        return x;
    }
    let ((mx, ex), (my, ey)) = (parts(ax), parts(ay));
    let mut r = mx % my;
    let mut d = ex - ey;
    while d > 0 && r != 0 {
        let sh = d.min(64);
        r = shl_rem(r, sh, my);
        d -= sh;
    }
    if r == 0 {
        return 0.0_f64.copysign(x);
    }
    let scale = if ey >= -1022 {
        f64::from_bits(((ey + 1023) as u64) << 52)
    } else {
        f64::from_bits(1u64 << (ey + 1074))
    };
    (r as f64 * scale).copysign(x)
}
