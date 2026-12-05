//! Leaving the process.

/// Ends the process with `code`, running C `atexit` handlers.
pub fn exit(code: i32) -> ! {
    sys::exit(code)
}

/// Ends the process at once, abnormally.
pub fn abort() -> ! {
    sys::abort()
}

#[cfg(target_os = "linux")]
mod sys {
    pub fn exit(code: i32) -> ! {
        // SAFETY: plain libc call.
        unsafe { libc::exit(code) }
    }

    pub fn abort() -> ! {
        // SAFETY: plain libc call.
        unsafe { libc::abort() }
    }
}

#[cfg(windows)]
mod sys {
    use crate::sys::windows::*;

    pub fn exit(code: i32) -> ! {
        // SAFETY: plain Win32 call.
        unsafe { ExitProcess(code as DWORD) }
    }

    pub fn abort() -> ! {
        // SAFETY: plain Win32 calls.
        unsafe {
            TerminateProcess(GetCurrentProcess(), 3);
            ExitProcess(3)
        }
    }
}
