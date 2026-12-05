//! Ctrl-C as a flag the main loop polls.

use core::sync::atomic::{AtomicBool, Ordering};

static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Installs the SIGINT / Ctrl-C handler. Blocking waits (`poll`) return early with `EINTR` on Linux.
pub fn install_interrupt() {
    sys::install();
}

/// True once Ctrl-C was pressed after [`install_interrupt`].
pub fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

#[cfg(target_os = "linux")]
mod sys {
    use super::*;

    extern "C" fn handler(_: libc::c_int) {
        INTERRUPTED.store(true, Ordering::Relaxed);
    }

    pub fn install() {
        // SAFETY: a zeroed sigaction with no flags (so syscalls are not restarted) and a handler that only
        // stores to an atomic.
        unsafe {
            let mut act: libc::sigaction = core::mem::zeroed();
            act.sa_sigaction = handler as extern "C" fn(libc::c_int) as usize;
            libc::sigemptyset(&mut act.sa_mask);
            libc::sigaction(libc::SIGINT, &act, core::ptr::null_mut());
        }
    }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use crate::sys::windows::*;

    unsafe extern "system" fn handler(kind: DWORD) -> BOOL {
        // CTRL_C_EVENT = 0, CTRL_BREAK_EVENT = 1.
        if kind <= 1 {
            INTERRUPTED.store(true, Ordering::Relaxed);
            1
        } else {
            0
        }
    }

    pub fn install() {
        // SAFETY: plain Win32 call with a handler that only stores to an atomic.
        unsafe { SetConsoleCtrlHandler(Some(handler), 1) };
    }
}
