//! The OS wait-on-address primitive under the locks of [`super`].

use core::sync::atomic::AtomicU32;
use core::time::Duration;

/// Blocks while `*word == expected`, until woken or `timeout` passes. Spurious returns are allowed.
#[cfg(target_os = "linux")]
pub fn wait(word: &AtomicU32, expected: u32, timeout: Option<Duration>) {
    use crate::sys::linux::*;
    let ts = timeout.map(|d| Timespec {
        sec: d.as_secs().min(i64::MAX as u64) as i64,
        nsec: i64::from(d.subsec_nanos()),
    });
    let ts_ptr = ts.as_ref().map_or(0, |t| t as *const Timespec as usize);
    // SAFETY: `word` is a live futex word; the timespec outlives the call. Errors (EAGAIN, EINTR, ETIMEDOUT)
    // all mean "re-check the word".
    unsafe {
        syscall4(
            SYS_FUTEX,
            word.as_ptr() as usize,
            FUTEX_WAIT_PRIVATE,
            expected as usize,
            ts_ptr,
        )
    };
}

#[cfg(target_os = "linux")]
pub fn wake_one(word: &AtomicU32) {
    use crate::sys::linux::*;
    // SAFETY: `word` is a live futex word.
    unsafe { syscall3(SYS_FUTEX, word.as_ptr() as usize, FUTEX_WAKE_PRIVATE, 1) };
}

#[cfg(target_os = "linux")]
pub fn wake_all(word: &AtomicU32) {
    use crate::sys::linux::*;
    // SAFETY: `word` is a live futex word.
    unsafe {
        syscall3(
            SYS_FUTEX,
            word.as_ptr() as usize,
            FUTEX_WAKE_PRIVATE,
            i32::MAX as usize,
        )
    };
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

#[cfg(windows)]
pub fn wake_all(word: &AtomicU32) {
    // SAFETY: `word` is a live futex word.
    unsafe { crate::sys::windows::WakeByAddressAll(word as *const AtomicU32 as *const _) };
}
