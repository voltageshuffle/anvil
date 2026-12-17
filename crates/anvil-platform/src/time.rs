//! A monotonic clock, a precise sleep, the wall clock, and the local time of day ([`local_now`]: on Linux our
//! own reading of the TZif zone, `zone`).

use core::ops::{Add, AddAssign, Sub};
use core::time::Duration;

/// A point on the OS monotonic clock, in nanoseconds since an arbitrary origin.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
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

/// The monotonic clock through the vDSO (`sys::linux::clock_gettime`).
#[cfg(target_os = "linux")]
#[inline]
fn now_ns() -> u64 {
    use crate::sys::linux::*;
    let ts = clock_gettime(CLOCK_MONOTONIC);
    ts.sec as u64 * 1_000_000_000 + ts.nsec as u64
}

/// Sleeps at least `d`, resuming after signals.
#[cfg(target_os = "linux")]
pub fn sleep(d: Duration) {
    use crate::sys::linux::*;
    let mut req = Timespec {
        sec: d.as_secs().min(i64::MAX as u64) as i64,
        nsec: i64::from(d.subsec_nanos()),
    };
    loop {
        let mut rem = Timespec::default();
        // SAFETY: both pointers are valid timespecs; a relative sleep on the monotonic clock.
        let r = unsafe {
            syscall4(
                SYS_CLOCK_NANOSLEEP,
                CLOCK_MONOTONIC as usize,
                0,
                &req as *const Timespec as usize,
                &mut rem as *mut Timespec as usize,
            )
        };
        if r != -EINTR {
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

/// Sleeps at least `d`, preferring a high-resolution waitable timer.
#[cfg(windows)]
pub fn sleep(d: Duration) {
    use crate::sys::windows::*;
    if d.is_zero() {
        return;
    }
    let start = Instant::now();
    let ticks = d.as_nanos().div_ceil(100);
    if ticks <= i64::MAX as u128 {
        // SAFETY: plain Win32 calls; the timer is closed on every path after creation.
        unsafe {
            let timer = CreateWaitableTimerExW(
                core::ptr::null(),
                core::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            );
            if !timer.is_null() {
                let due = -(ticks as i64);
                let signaled =
                    SetWaitableTimer(timer, &due, 0, core::ptr::null(), core::ptr::null(), 0) != 0
                        && WaitForSingleObject(timer, INFINITE) == WAIT_OBJECT_0;
                CloseHandle(timer);
                if signaled && start.elapsed() >= d {
                    return;
                }
            }
        }
    }
    sleep_remaining(start, d);
}

#[cfg(windows)]
fn sleep_remaining(start: Instant, d: Duration) {
    use crate::sys::windows::{INFINITE, Sleep};
    loop {
        let remaining = d.saturating_sub(start.elapsed());
        if remaining.is_zero() {
            return;
        }
        let ms = remaining
            .as_nanos()
            .div_ceil(1_000_000)
            .min(u128::from(INFINITE - 1));
        // SAFETY: always valid; ms is a finite wait.
        unsafe { Sleep(ms as u32) };
    }
}

#[cfg(target_os = "linux")]
mod zone;

/// A wall-clock reading in the local time zone.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct LocalTime {
    pub year: i32,
    /// 1-12.
    pub month: u8,
    /// 1-31.
    pub day: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

/// The local date and time of day now (the zone is read once, at the first call).
#[cfg(target_os = "linux")]
pub fn local_now() -> LocalTime {
    static ZONE: crate::sync::LazyLock<zone::Zone> = crate::sync::LazyLock::new(zone::Zone::load);
    let t = unix_now().as_secs() as i64;
    let local = t + ZONE.offset(t);
    let (year, month, day) = zone::civil(zone::days(local));
    let s = local.rem_euclid(86400);
    LocalTime {
        year: year as i32,
        month,
        day,
        hour: (s / 3600) as u8,
        minute: (s / 60 % 60) as u8,
        second: (s % 60) as u8,
    }
}

/// The local date and time of day now.
#[cfg(windows)]
pub fn local_now() -> LocalTime {
    use crate::sys::windows::*;
    let mut st = SYSTEMTIME::default();
    // SAFETY: valid out pointer.
    unsafe { GetLocalTime(&mut st) };
    LocalTime {
        year: i32::from(st.year),
        month: st.month as u8,
        day: st.day as u8,
        hour: st.hour as u8,
        minute: st.minute as u8,
        second: st.second as u8,
    }
}

/// The wall clock: time since the Unix epoch (not monotonic; for seeds and timestamps only).
#[cfg(target_os = "linux")]
pub fn unix_now() -> Duration {
    use crate::sys::linux::*;
    let ts = clock_gettime(CLOCK_REALTIME);
    Duration::new(ts.sec.max(0) as u64, ts.nsec as u32)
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
