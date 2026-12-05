//! A monotonic clock and a precise sleep.

use core::ops::{Add, AddAssign, Sub};
use core::time::Duration;

/// A point on the OS monotonic clock, in nanoseconds since an arbitrary origin.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct Instant(u64);

impl Instant {
    pub fn now() -> Self {
        Self(now_ns())
    }

    /// Time since this instant (zero if the clock reads earlier, which a monotonic clock never does).
    pub fn elapsed(&self) -> Duration {
        Self::now().duration_since(*self)
    }

    /// `self - earlier`, saturating at zero.
    pub fn duration_since(&self, earlier: Instant) -> Duration {
        Duration::from_nanos(self.0.saturating_sub(earlier.0))
    }

    pub fn as_nanos(&self) -> u64 {
        self.0
    }

    pub fn checked_add(&self, d: Duration) -> Option<Instant> {
        let ns = u64::try_from(d.as_nanos()).ok()?;
        self.0.checked_add(ns).map(Instant)
    }

    pub fn checked_sub(&self, d: Duration) -> Option<Instant> {
        let ns = u64::try_from(d.as_nanos()).ok()?;
        self.0.checked_sub(ns).map(Instant)
    }
}

impl Add<Duration> for Instant {
    type Output = Instant;
    fn add(self, d: Duration) -> Instant {
        self.checked_add(d).expect("Instant overflow")
    }
}

impl AddAssign<Duration> for Instant {
    fn add_assign(&mut self, d: Duration) {
        *self = *self + d;
    }
}

impl Sub<Duration> for Instant {
    type Output = Instant;
    fn sub(self, d: Duration) -> Instant {
        self.checked_sub(d).expect("Instant underflow")
    }
}

impl Sub<Instant> for Instant {
    type Output = Duration;
    fn sub(self, earlier: Instant) -> Duration {
        self.duration_since(earlier)
    }
}

#[cfg(target_os = "linux")]
fn now_ns() -> u64 {
    let mut ts = core::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: `ts` is a valid out pointer; CLOCK_MONOTONIC always exists.
    let ts = unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, ts.as_mut_ptr());
        ts.assume_init()
    };
    ts.tv_sec as u64 * 1_000_000_000 + ts.tv_nsec as u64
}

/// Sleeps at least `d`, resuming after signals.
#[cfg(target_os = "linux")]
pub fn sleep(d: Duration) {
    let mut req = libc::timespec {
        tv_sec: d.as_secs().min(i64::MAX as u64) as libc::time_t,
        tv_nsec: d.subsec_nanos() as _,
    };
    loop {
        let mut rem = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: both pointers are valid timespecs.
        let r = unsafe { libc::clock_nanosleep(libc::CLOCK_MONOTONIC, 0, &req, &mut rem) };
        if r != libc::EINTR {
            return;
        }
        req = rem;
    }
}

#[cfg(windows)]
fn now_ns() -> u64 {
    use crate::sys::windows::*;
    use core::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static FREQ: AtomicU64 = AtomicU64::new(0);
    let mut f = FREQ.load(Relaxed);
    if f == 0 {
        let mut v = 0i64;
        // SAFETY: valid out pointer.
        unsafe { QueryPerformanceFrequency(&mut v) };
        f = v as u64;
        FREQ.store(f, Relaxed);
    }
    let mut c = 0i64;
    // SAFETY: valid out pointer.
    unsafe { QueryPerformanceCounter(&mut c) };
    let c = c as u64;
    (c / f) * 1_000_000_000 + (c % f) * 1_000_000_000 / f
}

/// Sleeps at least `d` on a high-resolution waitable timer (about 0.5 ms granularity).
#[cfg(windows)]
pub fn sleep(d: Duration) {
    use crate::sys::windows::*;
    // SAFETY: plain Win32 calls; the timer handle is closed before returning.
    unsafe {
        let timer = CreateWaitableTimerExW(
            core::ptr::null(),
            core::ptr::null(),
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
            TIMER_ALL_ACCESS,
        );
        if timer.is_null() {
            return;
        }
        let due = -((d.as_nanos() / 100).min(i64::MAX as u128) as i64).max(1);
        SetWaitableTimer(timer, &due, 0, core::ptr::null(), core::ptr::null(), 0);
        WaitForSingleObject(timer, INFINITE);
        CloseHandle(timer);
    }
}

/// The wall clock: time since the Unix epoch (not monotonic; for seeds and timestamps only).
#[cfg(target_os = "linux")]
pub fn unix_now() -> Duration {
    let mut ts = core::mem::MaybeUninit::<libc::timespec>::uninit();
    // SAFETY: `ts` is a valid out pointer; CLOCK_REALTIME always exists.
    let ts = unsafe {
        libc::clock_gettime(libc::CLOCK_REALTIME, ts.as_mut_ptr());
        ts.assume_init()
    };
    Duration::new(ts.tv_sec.max(0) as u64, ts.tv_nsec as u32)
}

/// The wall clock: time since the Unix epoch (not monotonic; for seeds and timestamps only).
#[cfg(windows)]
pub fn unix_now() -> Duration {
    use crate::sys::windows::*;
    let mut ft = FILETIME::default();
    // SAFETY: valid out pointer.
    unsafe { GetSystemTimePreciseAsFileTime(&mut ft) };
    let ticks = ft.ticks().saturating_sub(FILETIME_UNIX_EPOCH);
    Duration::new(ticks / 10_000_000, (ticks % 10_000_000) as u32 * 100)
}
