//! The process environment without std: variables, arguments, the executable and working directory.

use alloc::string::String;
use alloc::vec::Vec;
use core::ffi::CStr;

pub fn var(name: &CStr) -> Option<String> {
    sys::var(name)
}

pub fn args() -> Vec<String> {
    sys::args()
}

pub fn current_exe() -> Option<String> {
    sys::current_exe()
}

pub fn current_dir() -> Option<String> {
    sys::current_dir()
}

#[cfg(target_os = "linux")]
mod sys {
    use super::*;

    pub fn var(name: &CStr) -> Option<String> {
        // SAFETY: `name` is NUL-terminated; the returned pointer is read at once, before any other environment call.
        let p = unsafe { libc::getenv(name.as_ptr()) };
        if p.is_null() {
            return None;
        }
        // SAFETY: getenv returns a NUL-terminated string.
        Some(String::from_utf8_lossy(unsafe { CStr::from_ptr(p) }.to_bytes()).into_owned())
    }

    pub fn args() -> Vec<String> {
        let Ok(raw) = crate::fs::read("/proc/self/cmdline") else {
            return Vec::new();
        };
        let raw = raw.strip_suffix(&[0]).unwrap_or(&raw);
        raw.split(|&b| b == 0)
            .map(|a| String::from_utf8_lossy(a).into_owned())
            .collect()
    }

    fn path_buf(f: impl Fn(*mut libc::c_char, usize) -> isize) -> Option<String> {
        let mut buf = alloc::vec![0u8; 4096];
        loop {
            let n = f(buf.as_mut_ptr().cast(), buf.len());
            if n < 0 {
                return None;
            }
            if (n as usize) < buf.len() {
                buf.truncate(n as usize);
                return Some(String::from_utf8_lossy(&buf).into_owned());
            }
            let len = buf.len() * 2;
            buf.resize(len, 0);
        }
    }

    pub fn current_exe() -> Option<String> {
        // SAFETY: the buffer is writable for the given length.
        path_buf(|p, n| unsafe { libc::readlink(c"/proc/self/exe".as_ptr(), p, n) })
    }

    pub fn current_dir() -> Option<String> {
        let mut buf = alloc::vec![0u8; 4096];
        loop {
            // SAFETY: the buffer is writable for the given length.
            let p = unsafe { libc::getcwd(buf.as_mut_ptr().cast(), buf.len()) };
            if !p.is_null() {
                // SAFETY: getcwd NUL-terminates on success.
                return Some(
                    String::from_utf8_lossy(unsafe { CStr::from_ptr(p) }.to_bytes()).into_owned(),
                );
            }
            // SAFETY: errno is thread-local.
            if unsafe { *libc::__errno_location() } != libc::ERANGE {
                return None;
            }
            let len = buf.len() * 2;
            buf.resize(len, 0);
        }
    }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use crate::sys::windows::*;
    use core::ptr::null_mut;

    fn from_wide(w: &[u16]) -> String {
        String::from_utf16_lossy(w)
    }

    /// Calls `f(buf, len)` (returning the length it wrote, or the size it needs) until the buffer fits.
    fn wide_buf(mut f: impl FnMut(*mut u16, DWORD) -> DWORD) -> Option<String> {
        let mut buf = alloc::vec![0u16; 512];
        loop {
            let n = f(buf.as_mut_ptr(), buf.len() as DWORD) as usize;
            if n == 0 {
                return None;
            }
            if n < buf.len() {
                return Some(from_wide(&buf[..n]));
            }
            let len = buf.len().max(n + 1);
            buf.resize(len * 2, 0);
        }
    }

    pub fn var(name: &CStr) -> Option<String> {
        let w: Vec<u16> = name
            .to_bytes()
            .iter()
            .map(|&b| u16::from(b))
            .chain(core::iter::once(0))
            .collect();
        // SAFETY: NUL-terminated name; the buffer is writable for the given length.
        wide_buf(|p, n| unsafe { GetEnvironmentVariableW(w.as_ptr(), p, n) })
    }

    pub fn args() -> Vec<String> {
        let mut argc = 0i32;
        let mut out = Vec::new();
        // SAFETY: the command line is NUL-terminated; the returned array holds `argc` NUL-terminated strings and
        // is freed with LocalFree.
        unsafe {
            let argv = CommandLineToArgvW(GetCommandLineW(), &mut argc);
            if argv.is_null() {
                return out;
            }
            for i in 0..argc as usize {
                let a = *argv.add(i);
                let mut n = 0;
                while *a.add(n) != 0 {
                    n += 1;
                }
                out.push(from_wide(core::slice::from_raw_parts(a, n)));
            }
            LocalFree(argv.cast());
        }
        out
    }

    pub fn current_exe() -> Option<String> {
        // The call returns the buffer size (not the length) when truncated.
        // SAFETY: the buffer is writable for the given length.
        wide_buf(|p, n| unsafe { GetModuleFileNameW(null_mut(), p, n) })
    }

    pub fn current_dir() -> Option<String> {
        // SAFETY: the buffer is writable for the given length.
        wide_buf(|p, n| unsafe { GetCurrentDirectoryW(n, p) })
    }
}
