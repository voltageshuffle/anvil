//! Probes for the OS layer: the float shim against the C library, the allocator's alignment and `realloc`, the
//! futex lock and parker under real contention, per-thread slots, and the file / time wrappers at their edges.

use crate::heap::Malloc;
use crate::math::{Float, Precise};
use crate::sync::{Mutex, Parker, PerThread};
use crate::thread::{self, LocalKey};
use crate::time::Instant;
use crate::{fs, path};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::alloc::{GlobalAlloc, Layout};
use core::hint::black_box;
use core::sync::atomic::{
    AtomicBool, AtomicUsize,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use core::time::Duration;

// ---------------------------------------------------------------------------------------------------------
// math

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

/// `Float::m(x)` (hardware instructions, polynomial approximations) against std's inherent `x.m()` (the C
/// library) for every method named, to the tolerance given: exact for the hardware-exact methods, `1e-5` relative for
/// the `f32` approximations (their documented bounds are 6e-8 to 4e-7).
macro_rules! unary {
    ($fails:ident, $t:ty, $tol:expr, $xs:expr; $($m:ident)*) => {
        for &x in $xs.iter() {
            let x: $t = black_box(x);
            $({
                let (ours, theirs) = (Float::$m(x), x.$m());
                if !close(f64::from(ours), f64::from(theirs), $tol) {
                    $fails.push(format!("{}::{}({}) = {} but std says {}", stringify!($t), stringify!($m), x, ours, theirs));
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
                    let (ours, theirs) = (Float::$m(x, y), x.$m(y));
                    if !close(f64::from(ours), f64::from(theirs), $tol) {
                        $fails.push(format!("{}::{}({}, {}) = {} but std says {}", stringify!($t), stringify!($m), x, y, ours, theirs));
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
                let (ours, theirs) = (Precise::$p(x), x.$m());
                if !close(f64::from(ours), f64::from(theirs), $tol) {
                    $fails.push(format!("f32::{}({}) = {} but std says {}", stringify!($p), x, ours, theirs));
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
                    let (ours, theirs) = (Precise::$p(x, y), x.$m(y));
                    if !close(f64::from(ours), f64::from(theirs), $tol) {
                        $fails.push(format!("f32::{}({}, {}) = {} but std says {}", stringify!($p), x, y, ours, theirs));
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
                    let (ours, theirs) = (Float::mul_add(x, a, b), x.mul_add(a, b));
                    if !close(f64::from(ours), f64::from(theirs), 0.0) {
                        $fails.push(format!("{}::mul_add({x}, {a}, {b}) = {ours} but std says {theirs}", stringify!($t)));
                    }
                }
            }
            for &n in &[0, 1, -1, 2, 3, -3, 10, -10, 31, 63, -64, 127, 1023, -1074, 100_000, i32::MAX, i32::MIN] {
                let (ours, theirs) = (Float::powi(x, n), x.powi(black_box(n)));
                // Rounding the reciprocal before squaring can amplify its error by |n|.
                let tol = if n < 0 {
                    ($tol as f64).max((f64::from(<$t>::EPSILON) * f64::from(n.unsigned_abs())).min(1e-6))
                } else {
                    $tol
                };
                if !close(f64::from(ours), f64::from(theirs), tol) {
                    $fails.push(format!("{}::powi({x}, {n}) = {ours} but std says {theirs}", stringify!($t)));
                }
            }
        }
    }};
}

/// The `Float` fast paths: a swapped name, a polynomial that is off in a
/// quadrant or range, or a hand-written method
/// (`powi`, `rem_euclid`, `div_euclid`, `fract`, `log`) that differs from std at NaN / infinity / negative zero /
/// ties / huge arguments, would show here. (Where std is linked its inherent methods win, so `Float::m(x)`
/// names the shim.)
#[test]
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
            fails.push(format!("f64::sin_cos({x}) disagrees with sin and cos"));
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
                "f32::sin_cos_precise({x}) disagrees with sin_precise and cos_precise"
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
                fails.push(format!("f32::{name}({x}) = {ours} but std says {theirs}"));
            }
        };
        check("sin", Float::sin(x), x.sin());
        check("cos", Float::cos(x), x.cos());
        check("sin_cos.0", Float::sin_cos(x).0, x.sin());
        check("sin_cos.1", Float::sin_cos(x).1, x.cos());
        check("atan", Float::atan(x), x.atan());
        if x.abs() <= 1.0 {
            check("asin", Float::asin(x), x.asin());
            check("acos", Float::acos(x), x.acos());
        }
        if x.abs() < 89.0 {
            check("exp", Float::exp(x), x.exp());
        }
        if (-125.0..=126.0).contains(&x) {
            check("exp2", Float::exp2(x), x.exp2());
        }
        if x > 0.0 {
            check("ln", Float::ln(x), x.ln());
            check("log2", Float::log2(x), x.log2());
        }
        for &y in xs_fast.iter() {
            check("atan2", Float::atan2(x, y), x.atan2(y));
            if x.abs() > 1e-3 && y.abs() > 1e-3 {
                check("hypot", Float::hypot(x, y), x.hypot(y));
            }
            if x > 0.0 && (x == 1.0 || y.abs() * x.log2().abs() < 20.0) {
                check("powf", Float::powf(x, y), x.powf(y));
            }
            if x > 0.0 && y > 0.0 && y != 1.0 {
                check("log", Float::log(x, y), x.log(y));
            }
        }
        let r = Float::tan(x) as f64;
        let t = f64::from(x).tan();
        if (r - t).abs() > 1e-6 * t.abs().max(1.0) {
            fails.push(format!("f32::tan({x}) = {r} but f64 says {t}"));
        }
    }
    assert!(
        fails.is_empty(),
        "{} mismatches:\n{}",
        fails.len(),
        fails.join("\n")
    );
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

/// Every (size, align) pair, `size < align` and `align > 16` included, and every `realloc` between the plain
/// `malloc` layouts and the `posix_memalign` ones: aligned, contents carried over, `alloc_zeroed` really zero even on
/// a recycled dirty block.
#[test]
fn malloc_aligns_every_layout_and_realloc_keeps_bytes() {
    let heap = Malloc;
    let sizes = [1usize, 3, 8, 15, 16, 17, 24, 33, 64, 100, 4096, 5000];
    let aligns = [1usize, 2, 4, 8, 16, 32, 64, 256, 4096];
    for &align in &aligns {
        for &size in &sizes {
            let mut layout = Layout::from_size_align(size, align).unwrap();
            // SAFETY: layouts are non-zero sized; every pointer is used with the layout it was made with.
            unsafe {
                let mut p = heap.alloc(layout);
                assert!(
                    !p.is_null() && (p as usize).is_multiple_of(align),
                    "alloc({size}, {align})"
                );
                fill(p, size);
                for new_size in [size + 1, size * 2 + 7, 1, size, 4097, 2, 40] {
                    let q = heap.realloc(p, layout, new_size);
                    assert!(!q.is_null(), "realloc({size} -> {new_size}, align {align})");
                    assert!(
                        (q as usize).is_multiple_of(align),
                        "realloc({size} -> {new_size}) lost align {align}"
                    );
                    assert!(
                        holds_pattern(q, layout.size().min(new_size)),
                        "realloc({size} -> {new_size}, align {align}) lost bytes"
                    );
                    layout = Layout::from_size_align(new_size, align).unwrap();
                    p = q;
                    fill(p, new_size);
                }
                heap.dealloc(p, layout);

                let layout = Layout::from_size_align(size, align).unwrap();
                let dirty = heap.alloc(layout);
                dirty.write_bytes(0xFF, size);
                heap.dealloc(dirty, layout);
                let z = heap.alloc_zeroed(layout);
                assert!(!z.is_null() && (z as usize).is_multiple_of(align));
                assert!(
                    (0..size).all(|i| z.add(i).read() == 0),
                    "alloc_zeroed({size}, {align}) not zero"
                );
                heap.dealloc(z, layout);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// sync

/// Eight threads share one `(a, b)` pair the lock keeps equal; the critical section yields now and then so
/// waiters reach the futex. A lost wake-up hangs this test; a broken exclusion shows as `a != b`. A failed
/// `try_lock` must leave the holder's lock held.
#[test]
fn mutex_excludes_under_contention_and_failed_try_lock_leaves_it_held() {
    let lock = Mutex::new((0u64, 0u64));
    let held = lock.lock();
    assert!(lock.try_lock().is_none());
    assert!(
        lock.try_lock().is_none(),
        "a failed try_lock released the holder's lock"
    );
    drop(held);
    assert!(lock.try_lock().is_some());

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
    assert_eq!(
        torn.load(Relaxed),
        0,
        "two threads were inside the critical section"
    );
    assert_eq!(*lock.lock(), (THREADS * ROUNDS, THREADS * ROUNDS));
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
#[test]
fn parker_remembers_unparks_and_never_loses_a_handoff() {
    let p = Parker::new();
    p.unpark();
    let t = Instant::now();
    p.park_timeout(Duration::from_secs(10));
    assert!(
        t.elapsed() < Duration::from_secs(5),
        "an unpark before the park was lost"
    );
    // The token is consumed, and a park that times out leaves the parker reusable: each timed park really waits.
    for _ in 0..2 {
        let t = Instant::now();
        p.park_timeout(Duration::from_millis(40));
        assert!(
            t.elapsed() >= Duration::from_millis(35),
            "a timed park returned early (stale token or state)"
        );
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
    assert!(
        !lost.load(SeqCst),
        "a park timed out although the other side had already unparked"
    );
}

struct Probe(usize);
static CREATED: AtomicUsize = AtomicUsize::new(0);
static DROPPED: AtomicUsize = AtomicUsize::new(0);
static PROBE: LocalKey<Probe> = LocalKey::new(|| Probe(CREATED.fetch_add(1, SeqCst)));
static READY: AtomicUsize = AtomicUsize::new(0);
static SEEN: Mutex<Vec<usize>> = Mutex::new(Vec::new());

impl Drop for Probe {
    fn drop(&mut self) {
        DROPPED.fetch_add(1, SeqCst);
    }
}

/// Threads race to create the OS key behind a fresh `LocalKey`; each must still end up with exactly one value of
/// its own (stable across calls), and every value is dropped by the time `join` returns. Then `PerThread`: a thread
/// only touches the slot at its own index, so unsynchronised `+= 1` from several threads loses nothing and
/// `iter_mut` drains exactly the slots that were used.
#[test]
fn thread_locals_are_private_per_thread_and_dropped_at_exit() {
    const N: usize = 8;
    let handles: Vec<_> = (0..N)
        .map(|_| {
            thread::spawn("local-key", || {
                READY.fetch_add(1, SeqCst);
                while READY.load(SeqCst) < N {
                    thread::yield_now();
                }
                let (a, b) = (PROBE.with(|p| p.0), PROBE.with(|p| p.0));
                SEEN.lock().push(if a == b { a } else { usize::MAX });
            })
            .expect("spawn")
        })
        .collect();
    for h in handles {
        h.join();
    }
    let mut seen = core::mem::take(&mut *SEEN.lock());
    seen.sort_unstable();
    assert!(
        seen.iter().copied().eq(0..N),
        "values were shared, repeated or recreated: {} seen",
        seen.len()
    );
    assert_eq!(CREATED.load(SeqCst), N);
    assert_eq!(
        DROPPED.load(SeqCst),
        N,
        "a thread-exit destructor did not run before join returned"
    );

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
    assert_eq!(counts.len(), N);
    assert!(
        counts.iter().all(|&c| c == ROUNDS),
        "a slot was shared between threads"
    );
}

// ---------------------------------------------------------------------------------------------------------
// files

/// A scratch directory removed with std (so a bug in our `remove_dir_all` cannot leak it).
struct Tmp(String);

impl Tmp {
    fn new(tag: &str) -> Tmp {
        static N: AtomicUsize = AtomicUsize::new(0);
        let base = std::env::temp_dir();
        let dir = format!(
            "{}/anvil-platform-{}-{tag}-{}",
            base.to_str().unwrap(),
            std::process::id(),
            N.fetch_add(1, Relaxed)
        );
        std::fs::create_dir_all(&dir).unwrap();
        Tmp(dir)
    }

    fn at(&self, rel: &str) -> String {
        path::join(&self.0, rel)
    }
}

impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Sizes around the read buffer's growth points, pseudo files that report length 0, positioned reads at and past
/// the end, and path lengths around the stack-buffer / heap switch of the NUL-terminating copy.
#[cfg(target_os = "linux")]
#[test]
fn file_reads_cover_size_and_path_length_boundaries() {
    let t = Tmp::new("io");
    let file = t.at("f.bin");
    for len in [0usize, 1, 4095, 4096, 4097, 8192, 8193, 70_000] {
        let data: Vec<u8> = (0..len).map(pattern).collect();
        fs::write(&file, &data).unwrap();
        assert_eq!(fs::read(&file).unwrap(), data, "read of {len} bytes");
        assert_eq!(fs::metadata(&file).unwrap().len, len as u64);
        let f = fs::File::open(&file).unwrap();
        let mut buf = [0u8; 8];
        assert_eq!(
            f.read_at(&mut buf, len as u64).unwrap(),
            0,
            "read at the end must be 0"
        );
        assert_eq!(
            f.read_at(&mut buf, len as u64 + 100).unwrap(),
            0,
            "read past the end must be 0"
        );
        if len >= 8 {
            f.read_exact_at(&mut buf, len as u64 - 8).unwrap();
            assert_eq!(buf[..], data[len - 8..]);
            assert_eq!(
                f.read_exact_at(&mut buf, len as u64 - 4).unwrap_err(),
                fs::Error::UNEXPECTED_EOF
            );
        }
        // Slash padding makes any path length without touching the directory depth.
        for total in [file.len() + 1, 510, 511, 512, 513, 514, 2000] {
            if total > file.len() {
                let padded = format!(
                    "{}{}f.bin",
                    t.0,
                    "/".repeat(total - t.0.len() - "f.bin".len())
                );
                assert_eq!(padded.len(), total);
                assert_eq!(
                    fs::metadata(&padded).unwrap().len,
                    len as u64,
                    "path of {total} bytes"
                );
            }
        }
    }
    let status = fs::read_to_string("/proc/self/status").unwrap();
    assert!(
        status.starts_with("Name:"),
        "a pseudo file (length 0) was cut short"
    );

    fs::write(&file, &[0xFF, 0xFE]).unwrap();
    assert_eq!(
        fs::read_to_string(&file).unwrap_err(),
        fs::Error::INVALID_UTF8
    );
    assert_eq!(fs::read("").unwrap_err().kind(), fs::ErrorKind::NotFound);
    assert_eq!(
        fs::metadata(&t.at("missing")).unwrap_err().kind(),
        fs::ErrorKind::NotFound
    );
    assert!(
        fs::read(&t.0).is_err(),
        "reading a directory must fail, not return no bytes"
    );
    assert!(fs::read_dir(&file).is_err());
    assert!(fs::read("a\0b").is_err());
    assert!(
        !fs::exists(&t.at("missing"))
            && fs::is_file(&file)
            && fs::is_dir(&t.0)
            && !fs::is_dir(&file)
    );

    let nested = t.at("x/y/z");
    fs::create_dir_all(&nested).unwrap();
    fs::create_dir_all(&nested).unwrap();
    assert!(
        fs::create_dir_all(&file).is_err(),
        "create_dir_all over a file must fail"
    );
    std::os::unix::fs::symlink(&t.0, t.at("link")).unwrap();
    std::os::unix::fs::symlink(t.at("nowhere"), t.at("dangling")).unwrap();
    let mut entries: Vec<(String, bool)> = fs::read_dir(&t.0)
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
    assert!(
        entries.iter().map(|(n, d)| (n.as_str(), *d)).eq(expect),
        "read_dir listed {} entries",
        entries.len()
    );
}

/// Deleting a tree must not walk through a symlink inside it into the directory it points at.
#[cfg(target_os = "linux")]
#[test]
fn remove_dir_all_stays_inside_the_tree() {
    let t = Tmp::new("rmall");
    std::fs::create_dir_all(t.at("victim")).unwrap();
    std::fs::write(t.at("victim/keep.txt"), b"keep").unwrap();
    std::fs::create_dir_all(t.at("tree/sub")).unwrap();
    std::fs::write(t.at("tree/a.txt"), b"a").unwrap();
    std::fs::write(t.at("tree/sub/b.txt"), b"b").unwrap();
    std::os::unix::fs::symlink(t.at("victim"), t.at("tree/link")).unwrap();
    let result = fs::remove_dir_all(&t.at("tree"));
    assert!(
        fs::is_file(&t.at("victim/keep.txt")),
        "remove_dir_all deleted a file outside the tree through a symlink"
    );
    assert!(
        result.is_ok() && !fs::exists(&t.at("tree")),
        "the tree itself was not removed"
    );
}
