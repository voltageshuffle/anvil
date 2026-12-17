//! Linux without the C library: x86-64 system calls as inline `syscall`, the kernel types and numbers this crate
//! uses, and the process start state (arguments, environment, auxiliary vector) captured once at entry.
//!
//! A call returns the kernel's raw result: a value `>= 0`, or `-errno` (no thread-local `errno`). glibc stays in
//! the process only to host foreign code ([`host`]: the dynamic loader and pthreads for the system libraries
//! opened at run time); everything this crate executes itself goes to the kernel or the vDSO ([`vdso`]).
//!
//! The start state is read from the initial process stack, not from glibc's `environ`: `argv[argc + 1]` begins
//! the environment block the kernel wrote, and the auxiliary vector follows its terminating null. So the
//! environment seen here is the one the process started with.

use core::arch::asm;

pub mod host;
mod vdso;

pub const SYS_READ: usize = 0;
pub const SYS_WRITE: usize = 1;
pub const SYS_CLOSE: usize = 3;
pub const SYS_FSTAT: usize = 5;
pub const SYS_MMAP: usize = 9;
pub const SYS_MUNMAP: usize = 11;
pub const SYS_RT_SIGACTION: usize = 13;
pub const SYS_RT_SIGPROCMASK: usize = 14;
pub const SYS_RT_SIGRETURN: usize = 15;
pub const SYS_PREAD64: usize = 17;
pub const SYS_MREMAP: usize = 25;
pub const SYS_MADVISE: usize = 28;
pub const SYS_SCHED_YIELD: usize = 24;
pub const SYS_DUP2: usize = 33;
pub const SYS_FCNTL: usize = 72;
pub const F_DUPFD_CLOEXEC: usize = 1030;
pub const SYS_GETPID: usize = 39;
pub const SYS_VFORK: usize = 58;
pub const SYS_EXECVE: usize = 59;
pub const SYS_WAIT4: usize = 61;
pub const SYS_FTRUNCATE: usize = 77;
pub const SYS_GETCWD: usize = 79;
pub const SYS_RENAME: usize = 82;
pub const SYS_MKDIR: usize = 83;
pub const SYS_UNLINK: usize = 87;
pub const SYS_READLINK: usize = 89;
pub const SYS_SETPRIORITY: usize = 141;
pub const SYS_PRCTL: usize = 157;
pub const SYS_GETTID: usize = 186;
pub const SYS_FUTEX: usize = 202;
pub const SYS_SCHED_GETAFFINITY: usize = 204;
pub const SYS_GETDENTS64: usize = 217;
pub const SYS_CLOCK_GETTIME: usize = 228;
pub const SYS_CLOCK_NANOSLEEP: usize = 230;
pub const SYS_EXIT_GROUP: usize = 231;
pub const SYS_TGKILL: usize = 234;
pub const SYS_OPENAT: usize = 257;
pub const SYS_NEWFSTATAT: usize = 262;
pub const SYS_UNLINKAT: usize = 263;
pub const SYS_PPOLL: usize = 271;
pub const SYS_PIPE2: usize = 293;
pub const SYS_MEMFD_CREATE: usize = 319;
#[cfg(test)]
pub const SYS_SYMLINK: usize = 88;

pub const ENOENT: isize = 2;
pub const EINTR: isize = 4;
pub const EACCES: isize = 13;
pub const EEXIST: isize = 17;
pub const ENOTDIR: isize = 20;
pub const EINVAL: isize = 22;
pub const ERANGE: isize = 34;

pub const O_RDONLY: usize = 0;
pub const O_WRONLY: usize = 0o1;
pub const O_CREAT: usize = 0o100;
pub const O_TRUNC: usize = 0o1000;
pub const O_DIRECTORY: usize = 0o200000;
pub const O_NOFOLLOW: usize = 0o400000;
pub const O_CLOEXEC: usize = 0o2000000;
/// `AT_FDCWD` (-100) as a system call argument.
pub const AT_FDCWD: usize = -100isize as usize;
pub const AT_SYMLINK_NOFOLLOW: usize = 0x100;
pub const AT_REMOVEDIR: usize = 0x200;
pub const S_IFMT: u32 = 0o170000;
pub const S_IFDIR: u32 = 0o040000;
pub const S_IFLNK: u32 = 0o120000;
pub const DT_UNKNOWN: u8 = 0;
pub const DT_DIR: u8 = 4;
pub const DT_LNK: u8 = 10;

pub const CLOCK_REALTIME: i32 = 0;
pub const CLOCK_MONOTONIC: i32 = 1;
pub const FUTEX_WAIT_PRIVATE: usize = 128;
pub const FUTEX_WAKE_PRIVATE: usize = 129;
pub const PR_SET_NAME: usize = 15;
pub const PRIO_PROCESS: usize = 0;
pub const SIGINT: usize = 2;
pub const SIGABRT: usize = 6;
pub const SIG_UNBLOCK: usize = 1;
pub const SIG_SETMASK: usize = 2;
pub const SA_RESTORER: u64 = 0x0400_0000;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct Timespec {
    pub sec: i64,
    pub nsec: i64,
}

/// The kernel's `struct stat` on x86-64 (`fstat`, `newfstatat`).
#[repr(C)]
#[allow(dead_code, reason = "the kernel's layout; only some fields are read")]
pub struct Stat {
    pub dev: u64,
    pub ino: u64,
    pub nlink: u64,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pad0: u32,
    pub rdev: u64,
    pub size: i64,
    pub blksize: i64,
    pub blocks: i64,
    pub atime: i64,
    pub atime_nsec: i64,
    pub mtime: i64,
    pub mtime_nsec: i64,
    pub ctime: i64,
    pub ctime_nsec: i64,
    unused: [i64; 3],
}
const _: () = assert!(core::mem::size_of::<Stat>() == 144);

/// The kernel's `struct sigaction` on x86-64 (not glibc's): handler, flags, restorer, an 8-byte mask.
#[repr(C)]
pub struct Sigaction {
    pub handler: usize,
    pub flags: u64,
    pub restorer: usize,
    pub mask: u64,
}

#[inline(always)]
pub unsafe fn syscall0(n: usize) -> isize {
    let r: isize;
    // SAFETY: the caller upholds the call's contract; `syscall` clobbers rcx and r11 only.
    unsafe {
        asm!("syscall", inlateout("rax") n as isize => r, lateout("rcx") _, lateout("r11") _, options(nostack))
    };
    r
}

#[inline(always)]
pub unsafe fn syscall1(n: usize, a1: usize) -> isize {
    let r: isize;
    // SAFETY: as in `syscall0`.
    unsafe {
        asm!("syscall", inlateout("rax") n as isize => r, in("rdi") a1, lateout("rcx") _, lateout("r11") _,
            options(nostack))
    };
    r
}

#[inline(always)]
pub unsafe fn syscall2(n: usize, a1: usize, a2: usize) -> isize {
    let r: isize;
    // SAFETY: as in `syscall0`.
    unsafe {
        asm!("syscall", inlateout("rax") n as isize => r, in("rdi") a1, in("rsi") a2, lateout("rcx") _,
            lateout("r11") _, options(nostack))
    };
    r
}

#[inline(always)]
pub unsafe fn syscall3(n: usize, a1: usize, a2: usize, a3: usize) -> isize {
    let r: isize;
    // SAFETY: as in `syscall0`.
    unsafe {
        asm!("syscall", inlateout("rax") n as isize => r, in("rdi") a1, in("rsi") a2, in("rdx") a3,
            lateout("rcx") _, lateout("r11") _, options(nostack))
    };
    r
}

#[inline(always)]
pub unsafe fn syscall5(n: usize, a1: usize, a2: usize, a3: usize, a4: usize, a5: usize) -> isize {
    let r: isize;
    // SAFETY: as in `syscall0`.
    unsafe {
        asm!("syscall", inlateout("rax") n as isize => r, in("rdi") a1, in("rsi") a2, in("rdx") a3,
            in("r10") a4, in("r8") a5, lateout("rcx") _, lateout("r11") _, options(nostack))
    };
    r
}

#[inline(always)]
pub unsafe fn syscall6(
    n: usize,
    a1: usize,
    a2: usize,
    a3: usize,
    a4: usize,
    a5: usize,
    a6: usize,
) -> isize {
    let r: isize;
    // SAFETY: as in `syscall0`.
    unsafe {
        asm!("syscall", inlateout("rax") n as isize => r, in("rdi") a1, in("rsi") a2, in("rdx") a3,
            in("r10") a4, in("r8") a5, in("r9") a6, lateout("rcx") _, lateout("r11") _, options(nostack))
    };
    r
}

#[inline(always)]
pub unsafe fn syscall4(n: usize, a1: usize, a2: usize, a3: usize, a4: usize) -> isize {
    let r: isize;
    // SAFETY: as in `syscall0`.
    unsafe {
        asm!("syscall", inlateout("rax") n as isize => r, in("rdi") a1, in("rsi") a2, in("rdx") a3,
            in("r10") a4, lateout("rcx") _, lateout("r11") _, options(nostack))
    };
    r
}

/// An empty, null-terminated pointer list: what `argv` / `envp` read as before [`init`].
static EMPTY: [usize; 1] = [0];

// Written once by `init` on the main thread before anything else runs, read-only afterwards.
static mut ARGC: usize = 0;
static mut ARGV: *const *const u8 = EMPTY.as_ptr().cast();
static mut ENVP: *const *const u8 = EMPTY.as_ptr().cast();

/// Captures the start state and resolves the vDSO. Called once by `entry!`'s `main`, before any other code.
///
/// # Safety
/// `argv` is the kernel's argument vector of `argc` entries on the initial process stack; no other thread runs.
pub unsafe fn init(argc: i32, argv: *const *const u8) {
    // SAFETY: by the contract: the environment block starts after argv's null, the auxiliary vector after the
    // environment's null.
    unsafe {
        let envp = argv.add(argc as usize + 1);
        ARGC = argc as usize;
        ARGV = argv;
        ENVP = envp;
        let mut p = envp;
        while !(*p).is_null() {
            p = p.add(1);
        }
        vdso::init(p.add(1).cast());
    }
}

/// The process arguments, program name first.
#[inline]
pub fn argv() -> &'static [*const u8] {
    // SAFETY: `init` stored the kernel's vector of `ARGC` entries, which lives for the whole process.
    unsafe { core::slice::from_raw_parts(ARGV, ARGC) }
}

/// The start environment: null-terminated `NAME=value` strings, ending in a null pointer.
#[inline]
pub fn envp() -> *const *const u8 {
    // SAFETY: written once before any reader runs.
    unsafe { ENVP }
}

/// `clock_gettime` through the vDSO (a system call when the kernel maps none).
#[inline]
pub fn clock_gettime(clock: i32) -> Timespec {
    vdso::clock_gettime(clock)
}
