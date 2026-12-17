//! Standard output and error: [`Stdout`] / [`Stderr`] as [`Sink`]s, whole-buffer writes, and the `print!` family
//! (`anvil_platform::println!("x = ", x)`, pieces as in [`fmt`](crate::fmt)), which formats a line into one
//! buffer and writes it with one call (lines of concurrent processes and threads do not interleave).

use crate::fmt::Sink;
use crate::vec::Vec;

/// The process's standard output as a sink: `fmtln!(Stdout, ..)`. Every piece is one write; use `println!` for a
/// line that must stay whole. Write errors are dropped (nobody listens to a closed pipe).
pub struct Stdout;

/// The process's standard error as a sink; see [`Stdout`].
pub struct Stderr;

impl Sink for Stdout {
    fn put(&mut self, s: &str) {
        write_stdout(s.as_bytes());
    }
}

impl Sink for Stderr {
    fn put(&mut self, s: &str) {
        write_stderr(s.as_bytes());
    }
}

/// Writes all of `bytes` to standard output (errors are dropped).
pub fn write_stdout(bytes: &[u8]) {
    sys::write_all(sys::STDOUT, bytes);
}

/// Writes all of `bytes` to standard error (errors are dropped).
pub fn write_stderr(bytes: &[u8]) {
    sys::write_all(sys::STDERR, bytes);
}

/// One line being formatted: a stack buffer, spilling to the heap past its end, so a line is one write.
#[doc(hidden)]
pub struct Line {
    stack: [u8; 1024],
    len: usize,
    heap: Vec<u8>,
}

impl Sink for Line {
    fn put(&mut self, s: &str) {
        let b = s.as_bytes();
        if self.heap.is_empty() && self.len + b.len() <= self.stack.len() {
            self.stack[self.len..self.len + b.len()].copy_from_slice(b);
            self.len += b.len();
        } else {
            if self.heap.is_empty() {
                self.heap.extend_from_slice(&self.stack[..self.len]);
            }
            self.heap.extend_from_slice(b);
        }
    }
}

/// Formats a line with `f` (plus a newline when `newline`) and writes it to standard error (`err`) or output once.
#[doc(hidden)]
#[cold]
pub fn __line(err: bool, newline: bool, f: impl FnOnce(&mut Line)) {
    let mut line = Line {
        stack: [0; 1024],
        len: 0,
        heap: Vec::new(),
    };
    f(&mut line);
    if newline {
        line.put("\n");
    }
    let bytes = if line.heap.is_empty() {
        &line.stack[..line.len]
    } else {
        &line.heap
    };
    sys::write_all(if err { sys::STDERR } else { sys::STDOUT }, bytes);
}

/// Writes pieces to standard output with one write.
#[macro_export]
macro_rules! print {
    ($($a:tt)*) => { $crate::io::__line(false, false, |__o: &mut $crate::io::Line| { $crate::__fmt!(__o; $($a)*); }) };
}

/// [`print!`](crate::print!) plus a newline, in the same write.
#[macro_export]
macro_rules! println {
    ($($a:tt)*) => { $crate::io::__line(false, true, |__o: &mut $crate::io::Line| { $crate::__fmt!(__o; $($a)*); }) };
}

/// Writes pieces to standard error with one write.
#[macro_export]
macro_rules! eprint {
    ($($a:tt)*) => { $crate::io::__line(true, false, |__o: &mut $crate::io::Line| { $crate::__fmt!(__o; $($a)*); }) };
}

/// [`eprint!`](crate::eprint!) plus a newline, in the same write.
#[macro_export]
macro_rules! eprintln {
    ($($a:tt)*) => { $crate::io::__line(true, true, |__o: &mut $crate::io::Line| { $crate::__fmt!(__o; $($a)*); }) };
}

#[cfg(target_os = "linux")]
mod sys {
    use crate::sys::linux::*;

    pub type Stream = usize;
    pub const STDOUT: Stream = 1;
    pub const STDERR: Stream = 2;

    pub fn write_all(fd: Stream, mut b: &[u8]) {
        while !b.is_empty() {
            // SAFETY: a slice is a valid readable region.
            let n = unsafe { syscall3(SYS_WRITE, fd, b.as_ptr() as usize, b.len()) };
            if n < 0 {
                if n == -EINTR {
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

    pub type Stream = DWORD;
    pub const STDOUT: Stream = STD_OUTPUT_HANDLE;
    pub const STDERR: Stream = STD_ERROR_HANDLE;

    pub fn write_all(which: Stream, mut b: &[u8]) {
        // SAFETY: plain Win32 calls on a slice.
        unsafe {
            let h = GetStdHandle(which);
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
