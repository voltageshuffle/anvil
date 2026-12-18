//! Ctrl-C as a flag the main loop polls.

use crate::sync::atomic::{AtomicBool, Ordering};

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
    use crate::sys::linux::*;

    extern "C" fn handler(_: i32) {
        INTERRUPTED.store(true, Ordering::Relaxed);
    }

    /// The signal return trampoline the kernel jumps to when a handler returns (`SA_RESTORER` is mandatory on
    /// x86-64; glibc's own is not used). `mov rax, 15; syscall` is the byte pattern debuggers and unwinders
    /// recognise as a signal frame.
    #[unsafe(naked)]
    unsafe extern "C" fn restore_rt() {
        core::arch::naked_asm!("mov rax, {n}", "syscall", "ud2", n = const SYS_RT_SIGRETURN);
    }

    pub fn install() {
        // No `SA_RESTART`, so blocking syscalls return `EINTR`; an empty mask; the handler only stores to an atomic.
        let act = Sigaction {
            handler: handler as extern "C" fn(i32) as usize,
            flags: SA_RESTORER,
            restorer: restore_rt as unsafe extern "C" fn() as usize,
            mask: 0,
        };
        // SAFETY: `act` is a valid kernel sigaction; the old action is not read; 8 is the kernel's mask size.
        unsafe {
            syscall4(
                SYS_RT_SIGACTION,
                SIGINT,
                &act as *const Sigaction as usize,
                0,
                8,
            )
        };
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
