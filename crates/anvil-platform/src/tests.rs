//! Probes for the OS layer: the float shim against the C library, the allocator's alignment and `realloc`, the
//! futex lock and parker under real contention, per-thread slots, the file / time wrappers at their edges, and child
//! processes.

use crate::format;
use crate::math::{Float, Precise};
#[cfg(target_os = "linux")]
use crate::process::{Command, ExitStatus, Stdio};
use crate::slice::SliceExt as _;
#[cfg(target_os = "linux")]
use crate::string::StrExt as _;
use crate::string::String;
use crate::sync::atomic::{
    AtomicBool, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use crate::sync::{Mutex, Parker, PerThread};
use crate::thread;
use crate::time::Duration;
use crate::time::Instant;
use crate::vec::Vec;
#[cfg(target_os = "linux")]
use crate::{env, fs, path, process};
use core::alloc::Layout;
use core::hint::black_box;

// ---------------------------------------------------------------------------------------------------------
// math

/// The C library's float functions under std's method names: the reference the shim is compared with (the std
/// inherent methods are the same calls).
mod c {
    #[cfg_attr(target_os = "linux", link(name = "m"))]
    #[cfg_attr(windows, link(name = "api-ms-win-crt-math-l1-1-0", kind = "raw-dylib"))]
    unsafe extern "C" {
        pub fn sin(x: f64) -> f64;
        pub fn cos(x: f64) -> f64;
        pub fn tan(x: f64) -> f64;
        pub fn asin(x: f64) -> f64;
        pub fn acos(x: f64) -> f64;
        pub fn atan(x: f64) -> f64;
        pub fn exp(x: f64) -> f64;
        pub fn exp2(x: f64) -> f64;
        pub fn log(x: f64) -> f64;
        pub fn log2(x: f64) -> f64;
        pub fn sqrt(x: f64) -> f64;
        pub fn floor(x: f64) -> f64;
        pub fn ceil(x: f64) -> f64;
        pub fn round(x: f64) -> f64;
        pub fn rint(x: f64) -> f64;
        pub fn trunc(x: f64) -> f64;
        pub fn fma(x: f64, a: f64, b: f64) -> f64;
        pub fn atan2(y: f64, x: f64) -> f64;
        pub fn hypot(x: f64, y: f64) -> f64;
        pub fn pow(x: f64, y: f64) -> f64;
        pub fn sinf(x: f32) -> f32;
        pub fn cosf(x: f32) -> f32;
        pub fn tanf(x: f32) -> f32;
        pub fn asinf(x: f32) -> f32;
        pub fn acosf(x: f32) -> f32;
        pub fn atanf(x: f32) -> f32;
        pub fn expf(x: f32) -> f32;
        pub fn exp2f(x: f32) -> f32;
        pub fn logf(x: f32) -> f32;
        pub fn log2f(x: f32) -> f32;
        pub fn sqrtf(x: f32) -> f32;
        pub fn floorf(x: f32) -> f32;
        pub fn ceilf(x: f32) -> f32;
        pub fn roundf(x: f32) -> f32;
        pub fn rintf(x: f32) -> f32;
        pub fn truncf(x: f32) -> f32;
        pub fn fmaf(x: f32, a: f32, b: f32) -> f32;
        pub fn atan2f(y: f32, x: f32) -> f32;
        // The UCRT exports it as `_hypotf` (`math.h` wraps it inline).
        #[cfg_attr(windows, link_name = "_hypotf")]
        pub fn hypotf(x: f32, y: f32) -> f32;
        pub fn powf(x: f32, y: f32) -> f32;
    }
}

/// std's float methods (their definitions, over the C library), called as `Libc::method(x)` so they never meet
/// [`Float`]'s methods of the same names.
trait Libc: Copy {
    fn sin(self) -> Self;
    fn cos(self) -> Self;
    fn tan(self) -> Self;
    fn asin(self) -> Self;
    fn acos(self) -> Self;
    fn atan(self) -> Self;
    fn exp(self) -> Self;
    fn exp2(self) -> Self;
    fn ln(self) -> Self;
    fn log2(self) -> Self;
    fn sqrt(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    fn round(self) -> Self;
    fn round_ties_even(self) -> Self;
    fn trunc(self) -> Self;
    fn fract(self) -> Self;
    fn atan2(self, x: Self) -> Self;
    fn hypot(self, y: Self) -> Self;
    fn powf(self, y: Self) -> Self;
    fn log(self, base: Self) -> Self;
    fn rem_euclid(self, rhs: Self) -> Self;
    fn div_euclid(self, rhs: Self) -> Self;
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn powi(self, n: i32) -> Self;
}

macro_rules! libc_impl {
    ($t:ty, $powi:path; $($m:ident $c:ident)*; $atan2:ident $hypot:ident $powf:ident $fma:ident) => {
        impl Libc for $t {
            // SAFETY (all): pure C library functions.
            $(fn $m(self) -> $t { unsafe { c::$c(self) } })*
            fn atan2(self, x: $t) -> $t { unsafe { c::$atan2(self, x) } }
            fn hypot(self, y: $t) -> $t { unsafe { c::$hypot(self, y) } }
            fn powf(self, y: $t) -> $t { unsafe { c::$powf(self, y) } }
            fn mul_add(self, a: $t, b: $t) -> $t { unsafe { c::$fma(self, a, b) } }
            fn log(self, base: $t) -> $t { Libc::ln(self) / Libc::ln(base) }
            fn fract(self) -> $t { self - Libc::trunc(self) }
            fn rem_euclid(self, rhs: $t) -> $t {
                let r = self % rhs;
                if r < 0.0 { r + rhs.abs() } else { r }
            }
            fn div_euclid(self, rhs: $t) -> $t {
                let q = Libc::trunc(self / rhs);
                if self % rhs < 0.0 {
                    return if rhs > 0.0 { q - 1.0 } else { q + 1.0 };
                }
                q
            }
            fn powi(self, n: i32) -> $t { $powi(self, n) }
        }
    };
}

/// The `powi` reference: `__powidf2` / `__powisf2` (anvil-builtins), which `powi` lowers to on Linux. Called
/// directly because on MSVC LLVM lowers `powi` to `pow(x, n as float)` instead (an `i32` exponent rounded to
/// `f32` loses its low bits, and `pow` is not the repeated product).
mod builtins {
    unsafe extern "C" {
        pub fn __powidf2(x: f64, n: i32) -> f64;
        pub fn __powisf2(x: f32, n: i32) -> f32;
    }
    // SAFETY (both): pure anvil-builtins functions.
    pub fn powi64(x: f64, n: i32) -> f64 {
        unsafe { __powidf2(x, n) }
    }
    pub fn powi32(x: f32, n: i32) -> f32 {
        unsafe { __powisf2(x, n) }
    }
}

libc_impl!(f64, builtins::powi64; sin sin cos cos tan tan asin asin acos acos atan atan exp exp exp2 exp2 ln log log2 log2 sqrt sqrt floor floor ceil ceil round round round_ties_even rint trunc trunc; atan2 hypot pow fma);
libc_impl!(f32, builtins::powi32; sin sinf cos cosf tan tanf asin asinf acos acosf atan atanf exp expf exp2 exp2f ln logf log2 log2f sqrt sqrtf floor floorf ceil ceilf round roundf round_ties_even rintf trunc truncf; atan2f hypotf powf fmaf);

/// `a` and `b` agree: both NaN, equal (zeros with the same sign), or within `tol` relative.
fn close(a: f64, b: f64, tol: f64) -> bool {
    if a.is_nan() || b.is_nan() {
        return a.is_nan() && b.is_nan();
    }
    if a == b {
        return a != 0.0 || a.is_sign_negative() == b.is_sign_negative();
    }
    (a - b).abs() <= tol * (1.0 + b.abs())
}

/// `Float::m(x)` (hardware instructions, polynomial approximations) against [`Libc`]'s `m(x)` (std's definition over
/// the C library) for every method named, to the tolerance given: exact for the hardware-exact methods, `1e-5` relative for
/// the `f32` approximations (their bounds are the `math` module table's).
macro_rules! unary {
    ($fails:ident, $t:ty, $tol:expr, $xs:expr; $($m:ident)*) => {
        for &x in $xs.iter() {
            let x: $t = black_box(x);
            $({
                let (ours, theirs) = (Float::$m(x), Libc::$m(x));
                if !close(f64::from(ours), f64::from(theirs), $tol) {
                    $fails.push(format!(stringify!($t), "::", stringify!($m), "(", x, ") = ", ours, " but std says ", theirs));
                }
            })*
        }
    };
}

macro_rules! binary {
    ($fails:ident, $t:ty, $tol:expr, $xs:expr; $($m:ident)*) => {
        for &x in $xs.iter() {
            for &y in $xs.iter() {
                let (x, y): ($t, $t) = (black_box(x), black_box(y));
                $({
                    let (ours, theirs) = (Float::$m(x, y), Libc::$m(x, y));
                    if !close(f64::from(ours), f64::from(theirs), $tol) {
                        $fails.push(format!(stringify!($t), "::", stringify!($m), "(", x, ", ", y, ") = ", ours, " but std says ", theirs));
                    }
                })*
            }
        }
    };
}

/// As [`unary!`] / [`binary!`] for the `f32` `Precise` kernels: `name precise_name` pairs.
macro_rules! unary_precise {
    ($fails:ident, $tol:expr, $xs:expr; $($m:ident $p:ident)*) => {
        for &x in $xs.iter() {
            let x: f32 = black_box(x);
            $({
                let (ours, theirs) = (Precise::$p(x), Libc::$m(x));
                if !close(f64::from(ours), f64::from(theirs), $tol) {
                    $fails.push(format!("f32::", stringify!($p), "(", x, ") = ", ours, " but std says ", theirs));
                }
            })*
        }
    };
}

macro_rules! binary_precise {
    ($fails:ident, $tol:expr, $xs:expr; $($m:ident $p:ident)*) => {
        for &x in $xs.iter() {
            for &y in $xs.iter() {
                let (x, y): (f32, f32) = (black_box(x), black_box(y));
                $({
                    let (ours, theirs) = (Precise::$p(x, y), Libc::$m(x, y));
                    if !close(f64::from(ours), f64::from(theirs), $tol) {
                        $fails.push(format!("f32::", stringify!($p), "(", x, ", ", y, ") = ", ours, " but std says ", theirs));
                    }
                })*
            }
        }
    };
}

macro_rules! float_suite {
    ($fails:ident, $t:ty, $tol:expr, $xs:expr) => {{
        // Correctly rounded (or exact) operations must match to the bit, including the sign of zero.
        unary!($fails, $t, 0.0, $xs; sqrt floor ceil round round_ties_even trunc fract);
        // The transcendentals are compared by the caller (the `f32` ones are the `Precise` and the fast kernels).
        binary!($fails, $t, 0.0, $xs; rem_euclid div_euclid);
        for &x in $xs.iter() {
            let x: $t = black_box(x);
            for &a in &[2.0, -0.5, 0.0] {
                for &b in &[-1.5, 0.0, 3.0] {
                    let (a, b): ($t, $t) = (black_box(a), black_box(b));
                    let (ours, theirs) = (Float::mul_add(x, a, b), Libc::mul_add(x, a, b));
                    if !close(f64::from(ours), f64::from(theirs), 0.0) {
                        $fails.push(format!(stringify!($t), "::mul_add(", x, ", ", a, ", ", b, ") = ", ours, " but std says ", theirs));
                    }
                }
            }
            for &n in &[0, 1, -1, 2, 3, -3, 10, -10, 31, 63, -64, 127, 1023, -1074, 100_000, i32::MAX, i32::MIN] {
                let (ours, theirs) = (Float::powi(x, n), Libc::powi(x, black_box(n)));
                // Rounding the reciprocal before squaring can amplify its error by |n|.
                let tol = if n < 0 {
                    ($tol as f64).max((f64::from(<$t>::EPSILON) * f64::from(n.unsigned_abs())).min(1e-6))
                } else {
                    $tol
                };
                if !close(f64::from(ours), f64::from(theirs), tol) {
                    $fails.push(format!(stringify!($t), "::powi(", x, ", ", n, ") = ", ours, " but std says ", theirs));
                }
            }
        }
    }};
}

/// The `Float` fast paths: a swapped name, a polynomial that is off in a
/// quadrant or range, or a hand-written method
/// (`powi`, `rem_euclid`, `div_euclid`, `fract`, `log`) that differs from std at NaN / infinity / negative zero /
/// ties / huge arguments, would show here.
#[test_case]
fn float_shim_matches_the_c_library_at_the_edges() {
    use core::f64::consts::{FRAC_PI_2, PI};
    let xs64: [f64; 40] = [
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.5,
        -1.5,
        2.0,
        2.5,
        -2.5,
        3.0,
        0.1,
        10.0,
        100.5,
        12345.678,
        700.0,
        710.0,
        -745.0,
        -1075.0,
        0.499_999_999_999_999_94,
        4_503_599_627_370_495.5,
        4_503_599_627_370_497.0,
        1e-310,
        1e15,
        1e22,
        1e300,
        -1e300,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
        PI,
        FRAC_PI_2,
        -PI,
        1.000_000_1,
        0.999_999_9,
        -8.0,
    ];
    let mut fails: Vec<String> = Vec::new();
    float_suite!(fails, f64, 1e-12, xs64);
    unary!(fails, f64, 1e-12, xs64; sin cos tan asin acos atan exp exp2 ln log2);
    binary!(fails, f64, 1e-12, xs64; atan2 hypot powf log);
    for &x in xs64.iter() {
        let (s, c) = Float::sin_cos(black_box(x));
        if !(close(s, Float::sin(x), 0.0) && close(c, Float::cos(x), 0.0)) {
            fails.push(format!("f64::sin_cos(", x, ") disagrees with sin and cos"));
        }
    }
    let xs32: [f32; 44] = [
        // mid-range values that take the fast paths (the rest mostly hit the cold fallbacks)
        0.3,
        0.77,
        7.7,
        -45.5,
        1234.5,
        -0.9,
        0.05,
        -3.3,
        0.0,
        -0.0,
        0.5,
        -0.5,
        1.0,
        -1.0,
        1.5,
        2.5,
        -2.5,
        3.0,
        0.1,
        100.5,
        88.0,
        89.0,
        -104.0,
        0.499_999_97,
        8_388_607.5,
        8_388_609.0,
        1e-40,
        1e10,
        3.4e38,
        -3.4e38,
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        core::f32::consts::PI,
        core::f32::consts::FRAC_PI_2,
        1.000_01,
        0.999_99,
        -8.0,
        2.0,
        1e-3,
        12345.678,
        -1e20,
    ];
    float_suite!(fails, f32, 1e-5, xs32);
    // The `Precise` kernels keep the full edge-case contract (NaN, infinities, huge arguments, negative bases).
    unary_precise!(fails, 1e-5, xs32; sin sin_precise cos cos_precise tan tan_precise asin asin_precise acos acos_precise atan atan_precise exp exp_precise exp2 exp2_precise ln ln_precise log2 log2_precise);
    binary_precise!(fails, 1e-5, xs32; atan2 atan2_precise hypot hypot_precise powf powf_precise log log_precise);
    for &x in xs32.iter() {
        let (s, c) = Precise::sin_cos_precise(black_box(x));
        if !(close(f64::from(s), f64::from(x.sin_precise()), 0.0)
            && close(f64::from(c), f64::from(x.cos_precise()), 0.0))
        {
            fails.push(format!(
                "f32::sin_cos_precise(",
                x, ") disagrees with sin_precise and cos_precise"
            ));
        }
    }
    // The default kernels over their documented domains only (see `math/approx.rs`): in-domain error <= 2e-6.
    let xs_fast: [f32; 20] = [
        0.3,
        0.77,
        7.7,
        -45.5,
        1234.5,
        -0.9,
        0.05,
        -3.3,
        0.5,
        1.0,
        1.5,
        2.5,
        3.0,
        0.1,
        100.5,
        88.0,
        core::f32::consts::PI,
        core::f32::consts::FRAC_PI_2,
        1e-3,
        5000.0,
    ];
    let tol = 2e-6;
    for &x in xs_fast.iter() {
        let x = black_box(x);
        let mut check = |name: &str, ours: f32, theirs: f32| {
            if !close(f64::from(ours), f64::from(theirs), tol) {
                fails.push(format!(
                    "f32::",
                    name, "(", x, ") = ", ours, " but std says ", theirs
                ));
            }
        };
        check("sin", Float::sin(x), Libc::sin(x));
        check("cos", Float::cos(x), Libc::cos(x));
        check("sin_cos.0", Float::sin_cos(x).0, Libc::sin(x));
        check("sin_cos.1", Float::sin_cos(x).1, Libc::cos(x));
        check("atan", Float::atan(x), Libc::atan(x));
        if x.abs() <= 1.0 {
            check("asin", Float::asin(x), Libc::asin(x));
            check("acos", Float::acos(x), Libc::acos(x));
        }
        if x.abs() < 89.0 {
            check("exp", Float::exp(x), Libc::exp(x));
        }
        if (-125.0..=126.0).contains(&x) {
            check("exp2", Float::exp2(x), Libc::exp2(x));
        }
        if x > 0.0 {
            check("ln", Float::ln(x), Libc::ln(x));
            check("log2", Float::log2(x), Libc::log2(x));
        }
        for &y in xs_fast.iter() {
            check("atan2", Float::atan2(x, y), Libc::atan2(x, y));
            if x.abs() > 1e-3 && y.abs() > 1e-3 {
                check("hypot", Float::hypot(x, y), Libc::hypot(x, y));
            }
            if x > 0.0 && (x == 1.0 || y.abs() * Libc::log2(x).abs() < 20.0) {
                check("powf", Float::powf(x, y), Libc::powf(x, y));
            }
            if x > 0.0 && y > 0.0 && y != 1.0 {
                check("log", Float::log(x, y), Libc::log(x, y));
            }
        }
        let r = Float::tan(x) as f64;
        let t = Libc::tan(f64::from(x));
        if (r - t).abs() > 1e-6 * t.abs().max(1.0) {
            fails.push(format!("f32::tan(", x, ") = ", r, " but f64 says ", t));
        }
    }
    assert!(fails.is_empty());
}

// ---------------------------------------------------------------------------------------------------------
// heap

fn pattern(i: usize) -> u8 {
    (i * 31 + 7) as u8
}

/// # Safety
/// `p` is writable for `n` bytes.
unsafe fn fill(p: *mut u8, n: usize) {
    for i in 0..n {
        // SAFETY: by the contract above.
        unsafe { p.add(i).write(pattern(i)) };
    }
}

/// # Safety
/// `p` is readable for `n` bytes.
unsafe fn holds_pattern(p: *const u8, n: usize) -> bool {
    // SAFETY: by the contract above.
    (0..n).all(|i| unsafe { p.add(i).read() } == pattern(i))
}

/// Every (size, align) pair, `size < align` and `align > 16` included, and every `realloc` between small classes,
/// power-of-two (`align > 16`) classes and large mappings: aligned, contents carried over, `alloc_zeroed` really zero
/// even on a recycled dirty block.
#[test_case]
fn malloc_aligns_every_layout_and_realloc_keeps_bytes() {
    let sizes = [1usize, 3, 8, 15, 16, 17, 24, 33, 64, 100, 4096, 5000];
    let aligns = [1usize, 2, 4, 8, 16, 32, 64, 256, 4096];
    for &align in &aligns {
        for &size in &sizes {
            let mut layout = Layout::from_size_align(size, align).unwrap();
            // SAFETY: layouts are non-zero sized; every pointer is used with the layout it was made with.
            unsafe {
                let mut p = crate::heap::alloc(layout);
                assert!(!p.is_null() && (p as usize).is_multiple_of(align));
                fill(p, size);
                for new_size in [size + 1, size * 2 + 7, 1, size, 4097, 2, 40] {
                    let q = crate::heap::realloc(p, layout, new_size);
                    assert!(!q.is_null());
                    assert!((q as usize).is_multiple_of(align));
                    assert!(holds_pattern(q, layout.size().min(new_size)));
                    layout = Layout::from_size_align(new_size, align).unwrap();
                    p = q;
                    fill(p, new_size);
                }
                crate::heap::dealloc(p, layout);

                let layout = Layout::from_size_align(size, align).unwrap();
                let dirty = crate::heap::alloc(layout);
                dirty.write_bytes(0xFF, size);
                crate::heap::dealloc(dirty, layout);
                let z = crate::heap::alloc_zeroed(layout);
                assert!(!z.is_null() && (z as usize).is_multiple_of(align));
                assert!((0..size).all(|i| z.add(i).read() == 0));
                crate::heap::dealloc(z, layout);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// sync

/// Eight threads share one `(a, b)` pair the lock keeps equal; the critical section yields now and then so
/// waiters reach the futex. A lost wake-up hangs this test; a broken exclusion shows as `a != b`.
#[test_case]
fn mutex_excludes_under_contention() {
    let lock = Mutex::new((0u64, 0u64));

    const THREADS: u64 = 8;
    const ROUNDS: u64 = 4000;
    let torn = AtomicUsize::new(0);
    thread::scope(|s| {
        for _ in 0..THREADS {
            s.spawn("mutex-probe", || {
                for i in 0..ROUNDS {
                    let mut g = lock.lock();
                    if g.0 != g.1 {
                        torn.fetch_add(1, Relaxed);
                    }
                    g.0 += 1;
                    if i % 16 == 0 {
                        thread::yield_now();
                    }
                    g.1 += 1;
                }
            });
        }
    });
    assert!(torn.load(Relaxed) == 0);
    assert!(*lock.lock() == (THREADS * ROUNDS, THREADS * ROUNDS));
}

/// Waits (parked) until `cond`; a park that times out with `cond` still false means a wake-up was lost.
fn wait_until(parker: &Parker, lost: &AtomicBool, cond: impl Fn() -> bool) {
    while !cond() {
        let t = Instant::now();
        parker.park_timeout(Duration::from_secs(5));
        if t.elapsed() >= Duration::from_secs(5) && !cond() {
            lost.store(true, SeqCst);
            return;
        }
    }
}

/// An `unpark` before the `park` is remembered and consumed exactly once; two threads handing a turn back and
/// forth never lose a wake-up (each lost one would cost the full 5 s timeout here instead of hanging).
#[test_case]
fn parker_remembers_unparks_and_never_loses_a_handoff() {
    let p = Parker::new();
    p.unpark();
    let t = Instant::now();
    p.park_timeout(Duration::from_secs(10));
    assert!(t.elapsed() < Duration::from_secs(5));
    // The token is consumed, and a park that times out leaves the parker reusable: each timed park really waits.
    for _ in 0..2 {
        let t = Instant::now();
        p.park_timeout(Duration::from_millis(40));
        assert!(t.elapsed() >= Duration::from_millis(35));
    }

    const ROUNDS: usize = 3000;
    let (ping, pong) = (Parker::new(), Parker::new());
    let turn = AtomicUsize::new(0);
    let lost = AtomicBool::new(false);
    thread::scope(|s| {
        s.spawn("pong", || {
            for i in 0..ROUNDS {
                wait_until(&pong, &lost, || turn.load(Acquire) == 2 * i + 1);
                turn.store(2 * i + 2, Release);
                ping.unpark();
            }
        });
        for i in 0..ROUNDS {
            turn.store(2 * i + 1, Release);
            pong.unpark();
            wait_until(&ping, &lost, || turn.load(Acquire) == 2 * i + 2);
        }
    });
    assert!(!lost.load(SeqCst));
}

/// `PerThread`: a thread only touches the slot at its own index, so unsynchronised `+= 1` from several threads
/// loses nothing and `iter_mut` drains exactly the slots that were used.
#[test_case]
fn per_thread_slots_are_private() {
    const N: usize = 8;
    const ROUNDS: u64 = 5000;
    let mut slots: PerThread<u64> = PerThread::new();
    thread::scope(|s| {
        for _ in 0..N {
            s.spawn("slot", || {
                for _ in 0..ROUNDS {
                    slots.scope(|v| *v += 1);
                }
            });
        }
    });
    let counts: Vec<u64> = slots.iter_mut().map(|v| *v).collect();
    assert!(counts.len() == N);
    assert!(counts.iter().all(|&c| c == ROUNDS));
}

// ---------------------------------------------------------------------------------------------------------
// files

/// A scratch directory under `$TMPDIR` (default `/tmp`), removed afterwards.
#[cfg(target_os = "linux")]
struct Tmp(String);

#[cfg(target_os = "linux")]
impl Tmp {
    fn new(tag: &str) -> Tmp {
        static N: AtomicUsize = AtomicUsize::new(0);
        let base = env::var(c"TMPDIR").unwrap_or_else(|| String::from("/tmp"));
        let dir = format!(
            base,
            "/anvil-platform-",
            process::id(),
            "-",
            tag,
            "-",
            N.fetch_add(1, Relaxed)
        );
        fs::create_dir_all(&dir).ok().unwrap();
        Tmp(dir)
    }

    fn at(&self, rel: &str) -> String {
        path::join(&self.0, rel)
    }
}

#[cfg(target_os = "linux")]
impl Drop for Tmp {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap_or_default();
    }
}

#[cfg(target_os = "linux")]
fn symlink(target: &str, link: &str) {
    let (t, l) = (format!(target, "\0"), format!(link, "\0"));
    use crate::sys::linux::{SYS_SYMLINK, syscall2};
    // SAFETY: NUL-terminated paths.
    assert!((unsafe { syscall2(SYS_SYMLINK, t.as_ptr() as usize, l.as_ptr() as usize) }) == 0);
}

/// Sizes around the read buffer's growth points, pseudo files that report length 0, positioned reads at and past
/// the end, and path lengths around the stack-buffer / heap switch of the NUL-terminating copy.
#[cfg(target_os = "linux")]
#[test_case]
fn file_reads_cover_size_and_path_length_boundaries() {
    let t = Tmp::new("io");
    let file = t.at("f.bin");
    for len in [0usize, 1, 4095, 4096, 4097, 8192, 8193, 70_000] {
        let data: Vec<u8> = (0..len).map(pattern).collect();
        fs::write(&file, &data).ok().unwrap();
        assert!(fs::read(&file).ok().unwrap() == data);
        assert!(fs::metadata(&file).ok().unwrap().len == (len as u64));
        let f = fs::File::open(&file).ok().unwrap();
        let mut buf = [0u8; 8];
        assert!(f.read_at(&mut buf, len as u64).ok().unwrap() == 0);
        assert!(f.read_at(&mut buf, len as u64 + 100).ok().unwrap() == 0);
        if len >= 8 {
            f.read_exact_at(&mut buf, len as u64 - 8).ok().unwrap();
            assert!(buf[..] == data[len - 8..]);
            assert!(
                f.read_exact_at(&mut buf, len as u64 - 4).unwrap_err() == fs::Error::UNEXPECTED_EOF
            );
        }
        // Slash padding makes any path length without touching the directory depth.
        for total in [file.len() + 1, 510, 511, 512, 513, 514, 2000] {
            if total > file.len() {
                let padded = format!(t.0, "/".repeat(total - t.0.len() - "f.bin".len()), "f.bin");
                assert!(padded.len() == total);
                assert!(fs::metadata(&padded).ok().unwrap().len == (len as u64));
            }
        }
    }
    let status = fs::read_to_string("/proc/self/status").ok().unwrap();
    assert!(status.starts_with("Name:"));

    fs::write(&file, &[0xFF, 0xFE]).ok().unwrap();
    assert!(fs::read_to_string(&file).err().unwrap() == fs::Error::INVALID_UTF8);
    assert!(fs::read("").err().unwrap().kind() == fs::ErrorKind::NotFound);
    assert!(fs::metadata(&t.at("missing")).err().unwrap().kind() == fs::ErrorKind::NotFound);
    assert!(fs::read(&t.0).is_err());
    assert!(fs::read_dir(&file).is_err());
    assert!(fs::read("a\0b").is_err());
    assert!(
        !fs::exists(&t.at("missing"))
            && fs::is_file(&file)
            && fs::is_dir(&t.0)
            && !fs::is_dir(&file)
    );

    let nested = t.at("x/y/z");
    fs::create_dir_all(&nested).ok().unwrap();
    fs::create_dir_all(&nested).ok().unwrap();
    assert!(fs::create_dir_all(&file).is_err());
    symlink(&t.0, &t.at("link"));
    symlink(&t.at("nowhere"), &t.at("dangling"));
    let mut entries: Vec<(String, bool)> = fs::read_dir(&t.0)
        .ok()
        .unwrap()
        .into_iter()
        .map(|e| (e.name, e.is_dir))
        .collect();
    entries.sort();
    let expect = [
        ("dangling", false),
        ("f.bin", false),
        ("link", true),
        ("x", true),
    ];
    assert!(entries.iter().map(|(n, d)| (n.as_str(), *d)).eq(expect));
}

/// Deleting a tree must not walk through a symlink inside it into the directory it points at.
#[cfg(target_os = "linux")]
#[test_case]
fn remove_dir_all_stays_inside_the_tree() {
    let t = Tmp::new("rmall");
    fs::create_dir_all(&t.at("victim")).ok().unwrap();
    fs::write(&t.at("victim/keep.txt"), b"keep").ok().unwrap();
    fs::create_dir_all(&t.at("tree/sub")).ok().unwrap();
    fs::write(&t.at("tree/a.txt"), b"a").ok().unwrap();
    fs::write(&t.at("tree/sub/b.txt"), b"b").ok().unwrap();
    symlink(&t.at("victim"), &t.at("tree/link"));
    let result = fs::remove_dir_all(&t.at("tree"));
    assert!(fs::is_file(&t.at("victim/keep.txt")));
    assert!(result.is_ok() && !fs::exists(&t.at("tree")));
}

// ---------------------------------------------------------------------------------------------------------
// processes

/// Captured streams kept apart, exit codes and signals, argument quoting, children started together and reaped in
/// reverse order while each writes far more than a pipe holds (a drain that only ran inside `wait` would
/// deadlock), and a missing program.
#[cfg(target_os = "linux")]
#[test_case]
fn child_processes_capture_wait_and_run_concurrently() {
    let sh = |script: &str| Command::new("sh").arg("-c").arg(script);
    let out = sh("printf out; printf err >&2; exit 3")
        .output()
        .ok()
        .unwrap();
    assert!(
        (out.status, &out.stdout[..], &out.stderr[..])
            == (ExitStatus::Code(3), &b"out"[..], &b"err"[..])
    );
    assert!(sh("kill -9 $$").output().ok().unwrap().status == ExitStatus::Signal(9));
    assert!(sh("exit 0").output().ok().unwrap().status.success());

    let out = Command::new("printf")
        .args(["%s|", "a b", "", "\"q\""])
        .output()
        .ok()
        .unwrap();
    assert!(out.stdout[..] == b"a b||\"q\"|"[..]);

    let children: Vec<_> = (0..8)
        .map(|i| {
            sh(&format!(
                "head -c ",
                300_000 + i,
                " /dev/zero; head -c 100000 /dev/zero >&2; exit ",
                i
            ))
            .stdout(Stdio::Capture)
            .stderr(Stdio::Capture)
            .spawn()
            .ok()
            .unwrap()
        })
        .collect();
    for (i, c) in children.into_iter().enumerate().rev() {
        let out = c.wait().ok().unwrap();
        assert!(out.status == ExitStatus::Code(i as i32));
        assert!((out.stdout.len(), out.stderr.len()) == (300_000 + i, 100_000));
    }

    let e = Command::new("anvil-no-such-program")
        .output()
        .err()
        .unwrap();
    assert!(e.kind() == fs::ErrorKind::NotFound);
}

fn is_aligned(v: &crate::collections::AlignedVec, align: usize) -> bool {
    (v.as_ptr() as usize).is_multiple_of(align)
}

/// Odd-sized appends cross several reallocations at every alignment (the buffer must stay aligned and keep its
/// bytes), a clone and a cleared-and-reused vector keep the alignment, and a `Vec` adopted into an `AlignedVec` grows
/// with the layout it was allocated with.
#[test_case]
fn aligned_vec_keeps_alignment_and_bytes_across_growth_clone_and_adoption() {
    for align in [1usize, 2, 8, 64, 4096] {
        let mut v = crate::collections::AlignedVec::new(align);
        assert!(is_aligned(&v, align) && v.is_empty());
        let mut reference: crate::vec::Vec<u8> = crate::vec::Vec::new();
        let mut chunk = 1usize;
        for round in 0..40usize {
            let data: crate::vec::Vec<u8> = (0..chunk).map(|i| (round * 7 + i) as u8).collect();
            v.extend_from_slice(&data);
            reference.extend_from_slice(&data);
            assert!(is_aligned(&v, align));
            assert!(v[..] == reference[..]);
            chunk = chunk * 3 % 97 + 1;
        }
        let copy = v.clone();
        assert!(is_aligned(&copy, align) && copy[..] == reference[..]);
        v.clear();
        assert!(v.is_empty());
        v.extend_from_slice(b"abc");
        v.reserve(1 << 16);
        assert!(is_aligned(&v, align) && v[..] == *b"abc");
    }

    {
        let mut adopted = crate::collections::AlignedVec::from(crate::vec![1u64, 2, 3]);
        assert!(adopted.len() == 24);
        adopted.extend_from_slice(&9u64.to_ne_bytes());
        assert!(is_aligned(&adopted, 8));
        assert!((adopted.cast_slice::<u64>()) == [1, 2, 3, 9]);
        assert!(crate::collections::AlignedVec::from(crate::vec::Vec::<u32>::new()).is_empty());
        // A zero-sized element type reports capacity usize::MAX: no byte capacity, nothing to free.
        assert!(crate::collections::AlignedVec::from(crate::vec![(); 5]).is_empty());
    }
}
