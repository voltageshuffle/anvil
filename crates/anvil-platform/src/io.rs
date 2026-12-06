//! Standard error.

use core::fmt;

/// The process's standard error: `writeln!(Stderr, ..)`. Write errors are dropped (nobody listens to a closed
/// stderr).
pub struct Stderr;

impl fmt::Write for Stderr {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        sys::write_all(s.as_bytes());
        Ok(())
    }
}

#[cfg(target_os = "linux")]
mod sys {
    pub fn write_all(mut b: &[u8]) {
        while !b.is_empty() {
            // SAFETY: a slice is a valid readable region.
            let n = unsafe { libc::write(2, b.as_ptr().cast(), b.len()) };
            if n < 0 {
                // SAFETY: errno is thread-local.
                if unsafe { *libc::__errno_location() } == libc::EINTR {
                    continue;
                }
                return;
            }
            if n == 0 {
                return;
            }
            b = &b[n as usize..];
        }
    }
}

#[cfg(windows)]
mod sys {
    use crate::sys::windows::*;

    pub fn write_all(mut b: &[u8]) {
        // SAFETY: plain Win32 calls on a slice.
        unsafe {
            let h = GetStdHandle(STD_ERROR_HANDLE);
            while !b.is_empty() {
                let mut n: DWORD = 0;
                if WriteFile(
                    h,
                    b.as_ptr().cast(),
                    b.len().min(1 << 30) as DWORD,
                    &mut n,
                    core::ptr::null_mut(),
                ) == 0
                    || n == 0
                {
                    return;
                }
                b = &b[n as usize..];
            }
        }
    }
}
