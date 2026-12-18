//! OS-specific services for the crates above, where a portable wrapper would only add a layer.
//!
//! `linux`: file descriptors, memory maps and a one-descriptor wait for the window layer (Wayland shared-memory
//! buffers and keymaps, the display socket), as system calls; and the two glibc calls a hosted C library's results
//! need (`linux::c_errno`, `linux::c_free`).

#[cfg(target_os = "linux")]
pub mod linux {
    use crate::sys::linux::*;
    use crate::time::Duration;
    use core::ffi::{CStr, c_void};

    /// A file descriptor.
    pub type Fd = i32;

    pub const POLLIN: i16 = 0x1;
    pub const POLLOUT: i16 = 0x4;
    pub const POLLERR: i16 = 0x8;
    pub const POLLHUP: i16 = 0x10;
    pub const EAGAIN: i32 = 11;

    const MFD_CLOEXEC: usize = 1;
    const PROT_READ: usize = 1;
    const PROT_WRITE: usize = 2;
    const MAP_SHARED: usize = 1;
    const MAP_PRIVATE: usize = 2;

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    /// An anonymous memory file of `len` bytes named `name` (close-on-exec), or `None`.
    pub fn memfd(name: &CStr, len: usize) -> Option<Fd> {
        // SAFETY: NUL-terminated name; plain system calls on the new descriptor.
        unsafe {
            let fd = syscall2(SYS_MEMFD_CREATE, name.as_ptr() as usize, MFD_CLOEXEC);
            if fd < 0 {
                return None;
            }
            if syscall2(SYS_FTRUNCATE, fd as usize, len) != 0 {
                syscall1(SYS_CLOSE, fd as usize);
                return None;
            }
            Some(fd as Fd)
        }
    }

    pub fn close(fd: Fd) {
        // SAFETY: the caller owns the descriptor.
        unsafe { syscall1(SYS_CLOSE, fd as usize) };
    }

    /// Maps `len` bytes of `fd` read-write and shared with other mappings of the file.
    ///
    /// # Safety
    /// `fd` is a file of at least `len` bytes; the mapping is released with [`unmap`].
    pub unsafe fn map_shared(fd: Fd, len: usize) -> Option<*mut u8> {
        // SAFETY: by the contract.
        let p = unsafe {
            syscall6(
                SYS_MMAP,
                0,
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd as usize,
                0,
            )
        };
        (p >= 0).then_some(p as *mut u8)
    }

    /// Maps `len` bytes of `fd` read-only and private.
    ///
    /// # Safety
    /// `fd` is a file of at least `len` bytes; the mapping is released with [`unmap`].
    pub unsafe fn map_read(fd: Fd, len: usize) -> Option<*const u8> {
        // SAFETY: by the contract.
        let p = unsafe { syscall6(SYS_MMAP, 0, len, PROT_READ, MAP_PRIVATE, fd as usize, 0) };
        (p >= 0).then_some(p as *const u8)
    }

    /// # Safety
    /// `p` and `len` are a mapping from [`map_shared`] / [`map_read`], unused afterwards.
    pub unsafe fn unmap(p: *const u8, len: usize) {
        // SAFETY: by the contract.
        unsafe { syscall2(SYS_MUNMAP, p as usize, len) };
    }

    /// Waits until `fd` has one of `events` or `timeout` passes (`None`: no limit); returns the events that are
    /// ready, 0 on timeout or when a signal ends the wait (`ppoll`, so the deadline is exact to the nanosecond).
    pub fn poll_one(fd: Fd, events: i16, timeout: Option<Duration>) -> i16 {
        let mut pfd = PollFd {
            fd,
            events,
            revents: 0,
        };
        let mut ts = timeout.map(|d| Timespec {
            sec: d.as_secs().min(i64::MAX as u64) as i64,
            nsec: i64::from(d.subsec_nanos()),
        });
        // The kernel writes the time left back into the timespec.
        let ts_ptr = ts.as_mut().map_or(0, |t| t as *mut Timespec as usize);
        // SAFETY: one valid pollfd; the timespec outlives the call; no signal mask change.
        let r = unsafe { syscall5(SYS_PPOLL, &mut pfd as *mut PollFd as usize, 1, ts_ptr, 0, 8) };
        if r > 0 { pfd.revents } else { 0 }
    }

    /// The `errno` a hosted C library's last call on this thread left (glibc's thread-local).
    pub fn c_errno() -> i32 {
        // SAFETY: glibc's errno slot of the calling thread, always readable.
        unsafe { *host::__errno_location() }
    }

    /// Frees memory a hosted C library allocated with `malloc` and handed over (xcb replies).
    ///
    /// # Safety
    /// `p` came from glibc's `malloc` family and is not used afterwards.
    pub unsafe fn c_free(p: *mut c_void) {
        // SAFETY: by the contract.
        unsafe { host::free(p) };
    }
}
