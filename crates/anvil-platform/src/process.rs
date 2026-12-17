//! Processes: leaving the current one, and starting and waiting for others (a `vfork` + `execve` of our own and
//! `wait4` on Linux, `CreateProcessW` on Windows).
//!
//! A [`Command`] names a program and its arguments; the child inherits the environment and working directory.
//! Standard input is always the null device; standard output and error are inherited or captured into `Vec<u8>`
//! ([`Stdio`]). Captured streams are drained by one thread each from the moment of [`Command::spawn`], so any
//! number of children run at once whatever they print, and [`Child::wait`] may be called in any order. Errors are
//! the OS error codes of [`crate::fs::Error`].

use crate::boxed::Box;
use crate::fmt::{Fmt, Sink};
use crate::fs;
use crate::string::String;
use crate::thread::{self, JoinHandle};
use crate::vec::Vec;

/// Ends the process with `code` at once (Linux: `exit_group`, so no C `atexit` handlers or library destructors run).
pub fn exit(code: i32) -> ! {
    sys::exit(code)
}

/// Ends the process at once, abnormally.
pub fn abort() -> ! {
    sys::abort()
}

/// This process's id.
pub fn id() -> u32 {
    sys::id()
}

/// The OS error type shared with [`crate::fs`] (`errno` / `GetLastError`).
pub type Error = fs::Error;
pub type Result<T> = core::result::Result<T, Error>;

/// Where a child's standard output or error goes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Stdio {
    /// The parent's own stream.
    Inherit,
    /// Collected into [`Output`].
    Capture,
}

/// How a process ended.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ExitStatus {
    /// Returned from `main` / called `exit` with this code (Windows: every end, the code is `GetExitCodeProcess`).
    Code(i32),
    /// Killed by this signal (Linux).
    Signal(i32),
}

impl ExitStatus {
    pub fn success(self) -> bool {
        self == ExitStatus::Code(0)
    }
}

impl Fmt for ExitStatus {
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        match *self {
            ExitStatus::Code(c) => crate::fmt!(out, "exit code ", c),
            ExitStatus::Signal(s) => crate::fmt!(out, "signal ", s),
        }
    }
}

/// What a finished child produced. A stream that was not captured is empty.
pub struct Output {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// A program to run: [`Command::spawn`] borrows it.
pub struct Command {
    program: String,
    args: Vec<String>,
    stdout: Stdio,
    stderr: Stdio,
}

impl Command {
    /// `program` is looked up on `PATH` unless it holds a directory separator (Windows: `.exe` is appended when it
    /// has no extension).
    pub fn new(program: &str) -> Command {
        Command {
            program: String::from(program),
            args: Vec::new(),
            stdout: Stdio::Inherit,
            stderr: Stdio::Inherit,
        }
    }

    pub fn arg(mut self, arg: &str) -> Command {
        self.args.push(String::from(arg));
        self
    }

    pub fn args<I>(mut self, args: I) -> Command
    where
        I: IntoIterator,
        I::Item: AsRef<str>,
    {
        self.args
            .extend(args.into_iter().map(|a| String::from(a.as_ref())));
        self
    }

    pub fn stdout(mut self, s: Stdio) -> Command {
        self.stdout = s;
        self
    }

    pub fn stderr(mut self, s: Stdio) -> Command {
        self.stderr = s;
        self
    }

    /// Starts the program and returns at once.
    pub fn spawn(&self) -> Result<Child> {
        let spawned = sys::spawn(self)?;
        Ok(Child {
            process: spawned.process,
            stdout: spawned.stdout.map(Drain::start),
            stderr: spawned.stderr.map(Drain::start),
        })
    }

    /// Runs the program and waits for it with standard output and error captured.
    pub fn output(mut self) -> Result<Output> {
        self.stdout = Stdio::Capture;
        self.stderr = Stdio::Capture;
        self.spawn()?.wait()
    }
}

/// A running child. Dropping it without [`Child::wait`] leaves the process running (Linux: unreaped).
pub struct Child {
    process: sys::Process,
    stdout: Option<Drain>,
    stderr: Option<Drain>,
}

impl Child {
    /// Blocks until the process ends and collects what it wrote to its captured streams.
    pub fn wait(self) -> Result<Output> {
        let status = self.process.wait()?;
        Ok(Output {
            status,
            stdout: self.stdout.map(Drain::finish).unwrap_or_default(),
            stderr: self.stderr.map(Drain::finish).unwrap_or_default(),
        })
    }
}

/// A thread reading one captured pipe to its end into `bytes`, a heap slot only that thread touches until
/// [`Drain::finish`] joins it. A drain dropped unfinished leaves its thread detached and the slot leaked (the
/// thread may still write it).
struct Drain {
    thread: JoinHandle,
    bytes: *mut Vec<u8>,
}

impl Drain {
    fn start(pipe: sys::Pipe) -> Drain {
        let bytes = Box::into_raw(Box::new(Vec::new()));
        let slot = bytes as usize;
        let thread = thread::spawn("process-drain", move || {
            // SAFETY: the slot outlives the thread (freed only after `finish` joins it) and only it writes there.
            unsafe { *(slot as *mut Vec<u8>) = pipe.read_to_end() };
        })
        .ok()
        .expect("thread spawn");
        Drain { thread, bytes }
    }

    fn finish(self) -> Vec<u8> {
        self.thread.join();
        // SAFETY: the reader is joined; the slot is ours alone and freed once.
        Box::into_inner(unsafe { Box::from_raw(self.bytes) })
    }
}

/// System calls (`sys::linux`). A child starts with `vfork` in inline assembly: the child runs `child` on the
/// parent's stack and memory (the parent sleeps until it execs or exits), so everything it needs is prepared
/// beforehand and it makes system calls only, reporting a failure through `Exec::err` (no error pipe). All
/// signals are blocked across the fork; the child resets caught handlers to the default (they would run on the
/// parent's memory) before it restores the mask. `PATH` search follows `posix_spawnp`.
#[cfg(target_os = "linux")]
mod sys {
    use super::*;
    use crate::sys::linux::*;
    use core::arch::asm;
    use core::ptr::null;

    pub struct Process(i32);

    pub struct Pipe(i32);

    pub struct Spawned {
        pub process: Process,
        pub stdout: Option<Pipe>,
        pub stderr: Option<Pipe>,
    }

    /// A system call result: the value, or the error its `-errno` names.
    #[inline]
    fn ret(r: isize) -> Result<usize> {
        if r < 0 {
            Err(Error::from_os(-r as i32))
        } else {
            Ok(r as usize)
        }
    }

    pub fn exit(code: i32) -> ! {
        // SAFETY: ends every thread of the process; the call does not return.
        unsafe {
            syscall1(SYS_EXIT_GROUP, code as usize);
            core::hint::unreachable_unchecked()
        }
    }

    pub fn abort() -> ! {
        // SIGABRT to the calling thread with the default action (core dump), whatever handler or mask it had.
        // SAFETY: plain system calls; `exit_group` ends the process should the signal somehow return.
        unsafe {
            let dfl = Sigaction {
                handler: 0,
                flags: 0,
                restorer: 0,
                mask: 0,
            };
            syscall4(
                SYS_RT_SIGACTION,
                SIGABRT,
                &dfl as *const Sigaction as usize,
                0,
                8,
            );
            let set: u64 = 1 << (SIGABRT - 1);
            syscall4(
                SYS_RT_SIGPROCMASK,
                SIG_UNBLOCK,
                &set as *const u64 as usize,
                0,
                8,
            );
            syscall3(
                SYS_TGKILL,
                syscall0(SYS_GETPID) as usize,
                syscall0(SYS_GETTID) as usize,
                SIGABRT,
            );
            syscall1(SYS_EXIT_GROUP, 127);
            core::hint::unreachable_unchecked()
        }
    }

    pub fn id() -> u32 {
        // SAFETY: always valid.
        unsafe { syscall0(SYS_GETPID) as u32 }
    }

    impl Pipe {
        pub fn read_to_end(self) -> Vec<u8> {
            let mut out = Vec::new();
            let mut chunk = [0u8; 8192];
            loop {
                // SAFETY: `chunk` is writable for its length.
                let n = unsafe {
                    syscall3(
                        SYS_READ,
                        self.0 as usize,
                        chunk.as_mut_ptr() as usize,
                        chunk.len(),
                    )
                };
                if n > 0 {
                    out.extend_from_slice(&chunk[..n as usize]);
                } else if n != -EINTR {
                    break;
                }
            }
            close(self.0);
            out
        }
    }

    impl Process {
        pub fn wait(&self) -> Result<ExitStatus> {
            let mut st: i32 = 0;
            loop {
                // SAFETY: valid out pointer.
                let r = unsafe {
                    syscall4(
                        SYS_WAIT4,
                        self.0 as usize,
                        &mut st as *mut i32 as usize,
                        0,
                        0,
                    )
                };
                if r != -EINTR {
                    ret(r)?;
                    break;
                }
            }
            // The wait status: low 7 bits the terminating signal (0: exited), bits 8-15 the exit code.
            Ok(if st & 0x7f == 0 {
                ExitStatus::Code((st >> 8) & 0xff)
            } else {
                ExitStatus::Signal(st & 0x7f)
            })
        }
    }

    /// A pipe whose both ends close on `exec`: a concurrently spawned child never holds another child's pipe, so
    /// reading to the end sees EOF when the right child exits. Both ends lie above the standard streams (a
    /// process started with them closed would get 0 to 2): the child's `dup2` onto a stream then always copies,
    /// clearing close-on-exec, and never overwrites the other pipe's end.
    fn pipe() -> Result<(i32, i32)> {
        let mut fds = [0i32; 2];
        // SAFETY: two writable descriptors.
        ret(unsafe { syscall2(SYS_PIPE2, fds.as_mut_ptr() as usize, O_CLOEXEC) })?;
        for fd in &mut fds {
            if *fd < 3 {
                // SAFETY: plain system calls on our own descriptor.
                let moved = unsafe { syscall3(SYS_FCNTL, *fd as usize, F_DUPFD_CLOEXEC, 3) };
                close(*fd);
                *fd = moved as i32;
            }
        }
        if fds[0] < 0 || fds[1] < 0 {
            let e = fds[0].min(fds[1]);
            for fd in fds {
                if fd >= 0 {
                    close(fd);
                }
            }
            return Err(Error::from_os(-e));
        }
        Ok((fds[0], fds[1]))
    }

    fn close(fd: i32) {
        // SAFETY: the descriptor is ours.
        unsafe { syscall1(SYS_CLOSE, fd as usize) };
    }

    /// NUL-terminated copies of strings, in one allocation.
    struct CStrings {
        blob: Vec<u8>,
        starts: Vec<usize>,
    }

    impl CStrings {
        /// The strings joined, then a NUL; fails on an interior NUL.
        fn push_joined(&mut self, parts: &[&[u8]]) -> Result<()> {
            if parts.iter().any(|p| p.contains(&0)) {
                return Err(Error::from_os(EINVAL as i32));
            }
            self.starts.push(self.blob.len());
            for p in parts {
                self.blob.extend_from_slice(p);
            }
            self.blob.push(0);
            Ok(())
        }

        fn push(&mut self, s: &str) -> Result<()> {
            self.push_joined(&[s.as_bytes()])
        }

        fn ptr(&self, i: usize) -> *const u8 {
            // SAFETY: `starts[i]` is inside `blob`.
            unsafe { self.blob.as_ptr().add(self.starts[i]) }
        }
    }

    pub fn spawn(cmd: &Command) -> Result<Spawned> {
        let mut strings = CStrings {
            blob: Vec::new(),
            starts: Vec::new(),
        };
        strings.push(&cmd.program)?;
        for a in &cmd.args {
            strings.push(a)?;
        }
        // The files to try, in order: the program itself when it names a directory, else each `PATH` entry
        // joined with it (the parent's `PATH`, as `posix_spawnp`; an empty entry is the working directory).
        let paths_first = strings.starts.len();
        let program = cmd.program.as_bytes();
        if program.contains(&b'/') {
            strings.push_joined(&[program])?;
        } else {
            let path = crate::env::var(c"PATH");
            for dir in path.as_deref().unwrap_or("/bin:/usr/bin").split(':') {
                if dir.is_empty() {
                    strings.push_joined(&[program])?;
                } else {
                    strings.push_joined(&[dir.as_bytes(), b"/", program])?;
                }
            }
        }
        let mut paths: Vec<*const u8> = (paths_first..strings.starts.len())
            .map(|i| strings.ptr(i))
            .collect();
        paths.push(null());
        let argc = 1 + cmd.args.len();
        let mut argv: Vec<*const u8> = (0..argc).map(|i| strings.ptr(i)).collect();
        argv.push(null());

        let out = if cmd.stdout == Stdio::Capture {
            Some(pipe()?)
        } else {
            None
        };
        let err = if cmd.stderr == Stdio::Capture {
            match pipe() {
                Ok(p) => Some(p),
                Err(e) => {
                    if let Some((r, w)) = out {
                        close(r);
                        close(w);
                    }
                    return Err(e);
                }
            }
        } else {
            None
        };

        let mut exec = Exec {
            paths: paths.as_ptr(),
            argv: argv.as_ptr(),
            envp: crate::sys::linux::envp(),
            stdout: out.map_or(INHERIT, |(_, w)| w),
            stderr: err.map_or(INHERIT, |(_, w)| w),
            mask: 0,
            err: 0,
        };
        let pid = start(&mut exec);
        // The child holds its own copies of the write ends now (or never started).
        for (_, w) in out.iter().chain(err.iter()) {
            close(*w);
        }
        match pid {
            Ok(pid) => Ok(Spawned {
                process: Process(pid),
                stdout: out.map(|p| Pipe(p.0)),
                stderr: err.map(|p| Pipe(p.0)),
            }),
            Err(e) => {
                for (r, _) in out.iter().chain(err.iter()) {
                    close(*r);
                }
                Err(e)
            }
        }
    }

    /// [`Exec::stdout`] / [`Exec::stderr`]: keep the parent's stream.
    const INHERIT: i32 = -1;

    /// Everything the vfork child needs, prepared by the parent (the child may not allocate).
    #[repr(C)]
    struct Exec {
        /// The files to `execve`, in order, NULL-terminated.
        paths: *const *const u8,
        argv: *const *const u8,
        envp: *const *const u8,
        /// A descriptor to duplicate onto the stream, or [`INHERIT`].
        stdout: i32,
        stderr: i32,
        /// The parent's signal mask, restored right before `execve`.
        mask: u64,
        /// Set by the child when it fails before or at `execve`: the error number.
        err: i32,
    }

    /// Starts the child described by `e`; returns its pid once it has exec'd (or the error it reported).
    fn start(e: &mut Exec) -> Result<i32> {
        let all: u64 = !0;
        let mut old: u64 = 0;
        // SAFETY: valid mask pointers; blocking is undone below on every path.
        unsafe {
            syscall4(
                SYS_RT_SIGPROCMASK,
                SIG_SETMASK,
                &all as *const u64 as usize,
                &mut old as *mut u64 as usize,
                8,
            )
        };
        e.mask = old;
        let pid: isize;
        // SAFETY: `vfork` suspends this thread until the child execs or exits. The child keeps `rdi` (`e`) across
        // the call (the kernel preserves every register but rax, rcx and r11) and calls `child`, which never
        // returns, on the stack below ours; without `nostack` the compiler keeps nothing live in the red zone,
        // and `rsp` is call-aligned.
        unsafe {
            asm!(
                "syscall",
                "test rax, rax",
                "jnz 2f",
                "call {child}",
                "2:",
                child = sym child,
                in("rdi") e as *mut Exec,
                inlateout("rax") SYS_VFORK as isize => pid,
                lateout("rcx") _,
                lateout("r11") _,
            );
        }
        // SAFETY: the child wrote `err` (if at all) before it exited; it is gone or exec'd now.
        let err = unsafe { core::ptr::read_volatile(&e.err) };
        // SAFETY: plain system calls; the mask pointer is valid.
        unsafe {
            if pid > 0 && err != 0 {
                // Reap the child that exited with the failure, while every signal is still blocked (no `EINTR`).
                syscall4(SYS_WAIT4, pid as usize, 0, 0, 0);
            }
            syscall4(
                SYS_RT_SIGPROCMASK,
                SIG_SETMASK,
                &old as *const u64 as usize,
                0,
                8,
            );
        }
        let pid = ret(pid)? as i32;
        if err != 0 {
            return Err(Error::from_os(err));
        }
        Ok(pid)
    }

    /// Opens the null device onto standard input.
    ///
    /// # Safety
    /// Called in the vfork child only.
    unsafe fn stdin_null() -> isize {
        // SAFETY: NUL-terminated path; plain system calls.
        unsafe {
            let n = syscall4(
                SYS_OPENAT,
                AT_FDCWD,
                c"/dev/null".as_ptr() as usize,
                O_RDONLY,
                0,
            );
            if n <= 0 {
                return n;
            }
            let r = syscall2(SYS_DUP2, n as usize, 0);
            syscall1(SYS_CLOSE, n as usize);
            r.min(0)
        }
    }

    /// Duplicates descriptor `how` onto `fd` ([`Exec::stdout`]); [`INHERIT`] keeps the parent's.
    ///
    /// # Safety
    /// Called in the vfork child only.
    unsafe fn redirect(fd: usize, how: i32) -> isize {
        if how == INHERIT {
            return 0;
        }
        // SAFETY: a plain system call.
        unsafe { syscall2(SYS_DUP2, how as usize, fd).min(0) }
    }

    /// The vfork child: system calls only, on the parent's stack and memory, writing nothing but `e.err`.
    ///
    /// # Safety
    /// Entered once from [`start`]'s `vfork` with the parent's `Exec`.
    unsafe extern "C" fn child(exec: *mut Exec) -> ! {
        // SAFETY: by the contract; every pointer in `exec` is live while the parent sleeps.
        unsafe {
            let e = &*exec;
            // Caught signals back to the default: a handler would run on the parent's memory. Ignored ones stay
            // ignored, as across exec. The child's handler table is its own (no CLONE_SIGHAND).
            let dfl = Sigaction {
                handler: 0,
                flags: 0,
                restorer: 0,
                mask: 0,
            };
            for sig in 1..=64usize {
                let mut old = core::mem::MaybeUninit::<Sigaction>::uninit();
                if syscall4(SYS_RT_SIGACTION, sig, 0, old.as_mut_ptr() as usize, 8) == 0
                    && (*old.as_ptr()).handler > 1
                {
                    syscall4(
                        SYS_RT_SIGACTION,
                        sig,
                        &dfl as *const Sigaction as usize,
                        0,
                        8,
                    );
                }
            }
            let mut r = stdin_null();
            if r == 0 {
                r = redirect(1, e.stdout);
            }
            if r == 0 {
                r = redirect(2, e.stderr);
            }
            if r == 0 {
                syscall4(
                    SYS_RT_SIGPROCMASK,
                    SIG_SETMASK,
                    &e.mask as *const u64 as usize,
                    0,
                    8,
                );
                // `posix_spawnp`'s search: a missing file or directory tries the next entry, a denied one too but
                // is reported if nothing runs, any other error stops.
                let mut denied = false;
                let mut p = e.paths;
                while !(*p).is_null() {
                    r = syscall3(SYS_EXECVE, *p as usize, e.argv as usize, e.envp as usize);
                    if r == -EACCES {
                        denied = true;
                    } else if r != -ENOENT && r != -ENOTDIR {
                        break;
                    }
                    p = p.add(1);
                }
                if (*p).is_null() && denied {
                    r = -EACCES;
                }
            }
            core::ptr::write_volatile(&raw mut (*exec).err, -r as i32);
            syscall1(SYS_EXIT_GROUP, 127);
            core::hint::unreachable_unchecked()
        }
    }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use crate::slice::SliceExt;
    use crate::sync::Mutex;
    use crate::sys::windows::*;
    use core::ptr::{null, null_mut};

    pub struct Process {
        handle: HANDLE,
    }

    pub struct Pipe(HANDLE);

    pub struct Spawned {
        pub process: Process,
        pub stdout: Option<Pipe>,
        pub stderr: Option<Pipe>,
    }

    // SAFETY: handles are process-wide kernel objects, usable from any thread.
    unsafe impl Send for Pipe {}
    // SAFETY: as above.
    unsafe impl Send for Process {}

    /// Every handle made inheritable (and the child command line, environment) is created, used and closed while
    /// this lock is held, so a concurrent spawn never inherits another child's pipe ends.
    static SPAWN: Mutex<()> = Mutex::new(());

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

    pub fn id() -> u32 {
        // SAFETY: plain Win32 call.
        unsafe { GetCurrentProcessId() }
    }

    fn invalid(h: HANDLE) -> bool {
        h.is_null() || h as isize == -1
    }

    impl Pipe {
        pub fn read_to_end(self) -> Vec<u8> {
            let mut out = Vec::new();
            let mut chunk = [0u8; 8192];
            loop {
                let mut n: DWORD = 0;
                // SAFETY: `chunk` is writable for its length.
                let ok = unsafe {
                    ReadFile(
                        self.0,
                        chunk.as_mut_ptr().cast(),
                        chunk.len() as DWORD,
                        &mut n,
                        null_mut(),
                    )
                };
                // A closed write end is `ERROR_BROKEN_PIPE`: the end of the stream.
                if ok == 0 || n == 0 {
                    break;
                }
                out.extend_from_slice(&chunk[..n as usize]);
            }
            // SAFETY: the handle is this pipe's own.
            unsafe { CloseHandle(self.0) };
            out
        }
    }

    impl Process {
        pub fn wait(&self) -> Result<ExitStatus> {
            let mut code: DWORD = 0;
            // SAFETY: plain Win32 calls on our process handle; valid out pointer.
            unsafe {
                if WaitForSingleObject(self.handle, INFINITE) != WAIT_OBJECT_0
                    || GetExitCodeProcess(self.handle, &mut code) == 0
                {
                    return Err(Error::last());
                }
            }
            Ok(ExitStatus::Code(code as i32))
        }
    }

    impl Drop for Process {
        fn drop(&mut self) {
            // SAFETY: the handle is ours, closed once.
            unsafe { CloseHandle(self.handle) };
        }
    }

    /// Closes the handles the spawn made for the child's side when it leaves scope.
    struct Handles(Vec<HANDLE>);

    impl Drop for Handles {
        fn drop(&mut self) {
            for &h in &self.0 {
                // SAFETY: each handle was made by this spawn and is closed once.
                unsafe { CloseHandle(h) };
            }
        }
    }

    fn inheritable(h: HANDLE) {
        // SAFETY: plain Win32 call on a handle we own.
        unsafe { SetHandleInformation(h, HANDLE_FLAG_INHERIT, HANDLE_FLAG_INHERIT) };
    }

    /// An inheritable handle to the null device.
    fn nul(write: bool) -> Result<HANDLE> {
        let name = [b'N' as u16, b'U' as u16, b'L' as u16, 0];
        // SAFETY: NUL-terminated name.
        let h = unsafe {
            CreateFileW(
                name.as_ptr(),
                if write { GENERIC_WRITE } else { GENERIC_READ },
                FILE_SHARE_ALL,
                null(),
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                null_mut(),
            )
        };
        if invalid(h) {
            return Err(Error::last());
        }
        inheritable(h);
        Ok(h)
    }

    /// An inheritable duplicate of this process's own standard handle (the null device when it has none).
    fn inherit_std(which: DWORD, write: bool) -> Result<HANDLE> {
        // SAFETY: plain Win32 calls; the duplicate is ours.
        unsafe {
            let h = GetStdHandle(which);
            if invalid(h) {
                return nul(write);
            }
            let mut dup: HANDLE = null_mut();
            let me = GetCurrentProcess();
            if DuplicateHandle(me, h, me, &mut dup, 0, 1, DUPLICATE_SAME_ACCESS) == 0 {
                return nul(write);
            }
            Ok(dup)
        }
    }

    /// An anonymous pipe: the parent's read end (not inheritable) and the child's write end (inheritable).
    fn pipe(owned: &mut Handles, parent: &mut Handles) -> Result<(HANDLE, HANDLE)> {
        let (mut r, mut w): (HANDLE, HANDLE) = (null_mut(), null_mut());
        // SAFETY: valid out pointers.
        if unsafe { CreatePipe(&mut r, &mut w, null(), 0) } == 0 {
            return Err(Error::last());
        }
        inheritable(w);
        owned.0.push(w);
        parent.0.push(r);
        Ok((r, w))
    }

    fn wide(s: &str, out: &mut Vec<u16>) -> Result<()> {
        if s.as_bytes().contains(&0) {
            return Err(Error::from_os(ERROR_INVALID_NAME as i32));
        }
        out.extend(s.encode_utf16());
        Ok(())
    }

    /// Appends `arg` quoted for `CommandLineToArgvW` / the MSVC runtime: backslashes double only before a quote.
    fn push_arg(out: &mut Vec<u16>, arg: &str) -> Result<()> {
        let quote = arg.is_empty() || arg.contains([' ', '\t', '\n', '\u{b}', '"']);
        if !quote {
            return wide(arg, out);
        }
        if arg.as_bytes().contains(&0) {
            return Err(Error::from_os(ERROR_INVALID_NAME as i32));
        }
        out.push(b'"' as u16);
        let mut backslashes = 0usize;
        for c in arg.encode_utf16() {
            if c == b'\\' as u16 {
                backslashes += 1;
                out.push(c);
            } else if c == b'"' as u16 {
                out.extend(core::iter::repeat_n(b'\\' as u16, backslashes + 1));
                out.push(c);
                backslashes = 0;
            } else {
                backslashes = 0;
                out.push(c);
            }
        }
        out.extend(core::iter::repeat_n(b'\\' as u16, backslashes));
        out.push(b'"' as u16);
        Ok(())
    }

    pub fn spawn(cmd: &Command) -> Result<Spawned> {
        let mut cmdline: Vec<u16> = Vec::new();
        push_arg(&mut cmdline, &cmd.program)?;
        for a in &cmd.args {
            cmdline.push(b' ' as u16);
            push_arg(&mut cmdline, a)?;
        }
        cmdline.push(0);

        let _lock = SPAWN.lock();
        // `owned`: the child's side, closed once the child has started (or failed to); `parent`: the read ends,
        // closed on failure and kept on success.
        let mut owned = Handles(Vec::new());
        let mut parent = Handles(Vec::new());
        let mut si = STARTUPINFOW {
            cb: core::mem::size_of::<STARTUPINFOW>() as DWORD,
            reserved: null_mut(),
            desktop: null_mut(),
            title: null_mut(),
            x: 0,
            y: 0,
            x_size: 0,
            y_size: 0,
            x_count_chars: 0,
            y_count_chars: 0,
            fill_attribute: 0,
            flags: STARTF_USESTDHANDLES,
            show_window: 0,
            reserved2: 0,
            reserved2_ptr: null_mut(),
            std_input: null_mut(),
            std_output: null_mut(),
            std_error: null_mut(),
        };
        si.std_input = nul(false)?;
        owned.0.push(si.std_input);
        let (mut out_r, mut err_r) = (None, None);
        si.std_output = match cmd.stdout {
            Stdio::Capture => {
                let (r, w) = pipe(&mut owned, &mut parent)?;
                out_r = Some(Pipe(r));
                w
            }
            Stdio::Inherit => {
                let h = inherit_std(STD_OUTPUT_HANDLE, true)?;
                owned.0.push(h);
                h
            }
        };
        si.std_error = match cmd.stderr {
            Stdio::Capture => {
                let (r, w) = pipe(&mut owned, &mut parent)?;
                err_r = Some(Pipe(r));
                w
            }
            Stdio::Inherit => {
                let h = inherit_std(STD_ERROR_HANDLE, true)?;
                owned.0.push(h);
                h
            }
        };

        let mut pi = PROCESS_INFORMATION {
            process: null_mut(),
            thread: null_mut(),
            process_id: 0,
            thread_id: 0,
        };
        // SAFETY: NUL-terminated command line (writable), valid startup and out structures; the inheritable
        // handles in `si` are alive until `owned` drops.
        let ok = unsafe {
            CreateProcessW(
                null(),
                cmdline.as_mut_ptr(),
                null(),
                null(),
                1,
                0,
                null(),
                null(),
                &si,
                &mut pi,
            )
        };
        if ok == 0 {
            return Err(Error::last());
        }
        // SAFETY: the primary thread's handle is not needed.
        unsafe { CloseHandle(pi.thread) };
        parent.0.clear();
        Ok(Spawned {
            process: Process { handle: pi.process },
            stdout: out_r,
            stderr: err_r,
        })
    }
}
