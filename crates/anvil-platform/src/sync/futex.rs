//! The OS wait-on-address primitive under [`super::Mutex`] and [`super::Parker`].

use core::sync::atomic::AtomicU32;
use core::time::Duration;

/// Blocks while `*word == expected`, until woken or `timeout` passes. Spurious returns are allowed.
#[cfg(target_os = "linux")]
pub fn wait(word: &AtomicU32, expected: u32, timeout: Option<Duration>) {
    let ts = timeout.map(|d| libc::timespec {
        tv_sec: d.as_secs().min(i64::MAX as u64) as libc::time_t,
        tv_nsec: d.subsec_nanos() as _,
    });
    let ts_ptr = ts
        .as_ref()
        .map_or(core::ptr::null(), |t| t as *const libc::timespec);
    // SAFETY: `word` is a live futex word; the timespec outlives the call. Errors (EAGAIN, EINTR, ETIMEDOUT)
    // all mean "re-check the word".
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word as *const AtomicU32,
            libc::FUTEX_WAIT | libc::FUTEX_PRIVATE_FLAG,
            expected,
            ts_ptr,
        );
    }
}

#[cfg(target_os = "linux")]
pub fn wake_one(word: &AtomicU32) {
    // SAFETY: `word` is a live futex word.
    unsafe {
        libc::syscall(
            libc::SYS_futex,
            word as *const AtomicU32,
            libc::FUTEX_WAKE | libc::FUTEX_PRIVATE_FLAG,
            1i32,
        );
    }
}

#[cfg(windows)]
pub fn wait(word: &AtomicU32, expected: u32, timeout: Option<Duration>) {
    use crate::sys::windows::*;
    let ms = match timeout {
        None => INFINITE,
        // Round up so a short wait never degenerates into a spin.
        Some(d) => d
            .as_nanos()
            .div_ceil(1_000_000)
            .min(u128::from(INFINITE - 1)) as DWORD,
    };
    // SAFETY: `word` and `expected` are live 4-byte values.
    unsafe {
        WaitOnAddress(
            word as *const AtomicU32 as *const _,
            &expected as *const u32 as *const _,
            4,
            ms,
        )
    };
}

#[cfg(windows)]
pub fn wake_one(word: &AtomicU32) {
    // SAFETY: `word` is a live futex word.
    unsafe { crate::sys::windows::WakeByAddressSingle(word as *const AtomicU32 as *const _) };
}
