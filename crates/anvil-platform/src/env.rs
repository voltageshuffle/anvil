//! The process environment without std: variables, arguments, the executable and working directory.

use crate::string::String;
use crate::vec::Vec;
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

/// Linux reads the start state `entry!` captured (`sys::linux`): the environment and arguments the process
/// started with, without the C library or `/proc`.
#[cfg(target_os = "linux")]
mod sys {
    use super::*;
    use crate::sys::linux::*;

    pub fn var(name: &CStr) -> Option<String> {
        let name = name.to_bytes();
        let mut p = envp();
        // SAFETY: `envp` is a null-terminated list of NUL-terminated strings; each is read only up to its NUL
        // (a mismatch or the NUL ends the prefix compare first).
        unsafe {
            while !(*p).is_null() {
                let e = *p;
                if (0..name.len()).all(|i| *e.add(i) == name[i]) && *e.add(name.len()) == b'=' {
                    let value = CStr::from_ptr(e.add(name.len() + 1).cast());
                    return Some(String::from_utf8_lossy(value.to_bytes()).into_owned());
                }
                p = p.add(1);
            }
        }
        None
    }

    pub fn args() -> Vec<String> {
        argv()
            .iter()
            // SAFETY: the kernel's argument strings are NUL-terminated and live for the whole process.
            .map(|&a| {
                String::from_utf8_lossy(unsafe { CStr::from_ptr(a.cast()) }.to_bytes()).into_owned()
            })
            .collect()
    }

    /// Calls `f(buf, len)` (a system call returning a length or `-errno`) with a doubling buffer until the
    /// result fits; `f` returns `-ERANGE` or the full length when the buffer is too small.
    fn path_buf(f: impl Fn(*mut u8, usize) -> isize) -> Option<Vec<u8>> {
        let mut buf = crate::vec![0u8; 4096];
        loop {
            let n = f(buf.as_mut_ptr(), buf.len());
            if n >= 0 && (n as usize) < buf.len() {
                buf.truncate(n as usize);
                return Some(buf);
            }
            if n < 0 && n != -ERANGE {
                return None;
            }
            let len = buf.len() * 2;
            buf.resize(len, 0);
        }
    }

    pub fn current_exe() -> Option<String> {
        // SAFETY: the path is NUL-terminated; the buffer is writable for the given length.
        let b = path_buf(|p, n| unsafe {
            syscall3(
                SYS_READLINK,
                c"/proc/self/exe".as_ptr() as usize,
                p as usize,
                n,
            )
        })?;
        Some(String::from_utf8_lossy(&b).into_owned())
    }

    pub fn current_dir() -> Option<String> {
        // The system call returns the length including the NUL.
        // SAFETY: the buffer is writable for the given length.
        let b = path_buf(|p, n| unsafe { syscall2(SYS_GETCWD, p as usize, n) })?;
        Some(String::from_utf8_lossy(b.strip_suffix(&[0]).unwrap_or(&b)).into_owned())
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
        let mut buf = crate::vec![0u16; 512];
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
