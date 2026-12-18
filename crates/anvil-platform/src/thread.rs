//! Threads and per-thread storage without std.

use crate::boxed::Box;
use crate::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use crate::vec::Vec;
use core::cell::Cell;
use core::ffi::c_void;
use core::marker::PhantomData;

pub const STACK_SIZE: usize = 2 * 1024 * 1024;

/// The most threads that may ever call [`index`] (and so use a [`crate::sync::PerThread`]).
pub const MAX_THREADS: usize = 256;

/// The OS refused to start a thread.
#[derive(Clone, Copy)]
pub struct SpawnError;

/// A started thread. Dropping it without [`JoinHandle::join`] detaches the thread.
pub struct JoinHandle {
    inner: sys::Handle,
    joined: bool,
}

// SAFETY: the handle is an OS thread id; joining from another thread is what it is for.
unsafe impl Send for JoinHandle {}
// SAFETY: every method that acts on the handle takes it by value; a shared reference reads nothing.
unsafe impl Sync for JoinHandle {}

impl JoinHandle {
    pub fn join(mut self) {
        self.joined = true;
        sys::join(&self.inner);
    }
}

impl Drop for JoinHandle {
    fn drop(&mut self) {
        if !self.joined {
            sys::detach(&self.inner);
        }
    }
}

/// Starts a thread named `name` (truncated to what the OS keeps) running `f`, with a [`STACK_SIZE`] stack.
pub fn spawn(name: &str, f: impl FnOnce() + Send + 'static) -> Result<JoinHandle, SpawnError> {
    // SAFETY: `f` is `'static`, so nothing it holds can be gone while the thread runs.
    unsafe { spawn_unbound(name, STACK_SIZE, f) }
}

/// A thread's start record: the monomorphized entry first, so the OS entry point can call it from the bare
/// `*mut c_void` argument without knowing `F`. One allocation holds both; the entry frees it. On Linux the thread
/// names itself from `name` (NUL-padded, at a fixed offset after `run`) before it runs.
#[repr(C)]
struct Start<F> {
    run: unsafe fn(*mut c_void),
    #[cfg(target_os = "linux")]
    name: [u8; 16],
    f: F,
}

/// The monomorphized entry of a [`Start<F>`]: takes the closure out, frees the record, runs it.
///
/// # Safety
/// `arg` is the `Box<Start<F>>` pointer [`spawn_unbound`] made, passed exactly once.
unsafe fn start<F: FnOnce()>(arg: *mut c_void) {
    // SAFETY: by the contract above.
    let Start { f, .. } = Box::into_inner(unsafe { Box::from_raw(arg.cast::<Start<F>>()) });
    f();
}

/// Runs the entry stored at the head of a thread's start argument.
///
/// # Safety
/// `arg` is a `Box<Start<F>>` pointer from [`spawn_unbound`], passed exactly once.
unsafe fn run_start(arg: *mut c_void) {
    // SAFETY: `Start` is `repr(C)` with `run` first, so the pointer is also a pointer to that field.
    let run = unsafe { *arg.cast::<unsafe fn(*mut c_void)>() };
    // SAFETY: by the contract above.
    unsafe { run(arg) };
}

/// [`spawn`] with an explicit stack size in bytes and without the `'static` bound.
///
/// # Safety
/// Everything `f` borrows outlives the thread: the caller joins the returned handle before any of it ends.
unsafe fn spawn_unbound<F: FnOnce() + Send>(
    name: &str,
    stack_size: usize,
    f: F,
) -> Result<JoinHandle, SpawnError> {
    let arg = Box::into_raw(Box::new(Start {
        run: start::<F>,
        #[cfg(target_os = "linux")]
        name: sys::name(name),
        f,
    }))
    .cast::<c_void>();
    match sys::spawn(name, stack_size, arg) {
        Some(inner) => Ok(JoinHandle {
            inner,
            joined: false,
        }),
        None => {
            // SAFETY: the thread never started, so `arg` is still the box made above.
            drop(unsafe { Box::from_raw(arg.cast::<Start<F>>()) });
            Err(SpawnError)
        }
    }
}

pub struct Scope<'env> {
    handles: crate::sync::Mutex<Vec<JoinHandle>>,
    _env: PhantomData<&'env mut &'env ()>,
}

impl<'env> Scope<'env> {
    pub fn spawn(&self, name: &str, f: impl FnOnce() + Send + 'env) {
        // SAFETY: `scope` joins every thread it started before it returns, so nothing the closure borrows for
        // `'env` is gone while the thread runs.
        let h = unsafe { spawn_unbound(name, STACK_SIZE, f) }.or_abort();
        self.handles.lock().push(h);
    }
}

/// Runs `f`, then joins every thread it started through the [`Scope`] (`std::thread::scope`).
pub fn scope<'env, R>(f: impl FnOnce(&Scope<'env>) -> R) -> R {
    struct Joiner<'a, 'env>(&'a Scope<'env>);
    impl Drop for Joiner<'_, '_> {
        fn drop(&mut self) {
            let handles = core::mem::take(&mut *self.0.handles.lock());
            for h in handles {
                h.join();
            }
        }
    }
    let s = Scope {
        handles: crate::sync::Mutex::new(Vec::new()),
        _env: PhantomData,
    };
    let _joiner = Joiner(&s);
    f(&s)
}

/// The logical CPUs this process may run on (at least 1).
pub fn available_parallelism() -> usize {
    sys::available_parallelism().max(1)
}

/// An id assigned on first use and never reused for the lifetime of the process.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ThreadId(u64);

#[thread_local]
static ID: Cell<u64> = Cell::new(0);
static NEXT_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub fn current_id() -> ThreadId {
    let id = ID.get();
    if id != 0 {
        return ThreadId(id);
    }
    // 2^64 ids never run out (that many thread starts would take centuries), so no wrap check.
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    ID.set(id);
    ThreadId(id)
}

pub fn yield_now() {
    sys::yield_now();
}

/// Lowers the calling thread's scheduling priority below the default (Linux nice 10, Windows below normal), so
/// it gets a core only when the normal-priority threads leave one idle. For background workers.
pub fn lower_priority() {
    sys::lower_priority();
}

static NEXT_INDEX: AtomicUsize = AtomicUsize::new(0);
#[thread_local]
static INDEX: Cell<usize> = Cell::new(usize::MAX);

fn next_index() -> usize {
    let i = NEXT_INDEX.fetch_add(1, Ordering::Relaxed);
    // More threads than slots is a machine with more than `MAX_THREADS` CPUs (task pools size to it): end, since
    // `PerThread` indexes unchecked.
    if i >= MAX_THREADS {
        crate::process::abort();
    }
    i
}

/// The calling thread's dense index, assigned on first call (0, 1, 2, ... in first-use order, never reused).
#[inline]
pub fn index() -> usize {
    let i = INDEX.get();
    if i != usize::MAX {
        return i;
    }
    let i = next_index();
    INDEX.set(i);
    i
}

pub fn registered() -> usize {
    NEXT_INDEX.load(Ordering::Relaxed).min(MAX_THREADS)
}

/// Threads are glibc pthreads (`sys::linux::host`: foreign libraries running on them need its thread control
/// block); everything else is a system call.
#[cfg(target_os = "linux")]
mod sys {
    use super::*;
    use crate::sys::linux::host::*;
    use crate::sys::linux::*;

    pub type Handle = Pthread;

    /// `Start::name`'s offset: right after the `run` pointer, whatever `F` is.
    const NAME_OFFSET: usize = core::mem::offset_of!(Start<()>, name);
    const _: () = assert!(NAME_OFFSET == core::mem::size_of::<usize>());

    /// `name` cut to the 15 bytes the kernel keeps, NUL-padded.
    pub fn name(name: &str) -> [u8; 16] {
        let mut buf = [0u8; 16];
        let n = name.len().min(15);
        buf[..n].copy_from_slice(&name.as_bytes()[..n]);
        buf
    }

    extern "C" fn entry(arg: *mut c_void) -> *mut c_void {
        // SAFETY: `spawn` passes the boxed start record exactly once; its name is NUL-terminated at a fixed offset.
        unsafe {
            syscall2(
                SYS_PRCTL,
                PR_SET_NAME,
                arg.cast::<u8>().add(NAME_OFFSET) as usize,
            );
            run_start(arg);
        }
        crate::heap::release_cache();
        core::ptr::null_mut()
    }

    pub fn spawn(_name: &str, stack_size: usize, arg: *mut c_void) -> Option<Handle> {
        // SAFETY: attr is initialised before use and destroyed after; `arg` is handed to the new thread.
        unsafe {
            let mut attr = core::mem::MaybeUninit::<PthreadAttr>::uninit();
            if pthread_attr_init(attr.as_mut_ptr()) != 0 {
                return None;
            }
            if pthread_attr_setstacksize(attr.as_mut_ptr(), stack_size) != 0 {
                pthread_attr_destroy(attr.as_mut_ptr());
                return None;
            }
            let mut tid: Pthread = 0;
            let r = pthread_create(&mut tid, attr.as_ptr(), entry, arg);
            pthread_attr_destroy(attr.as_mut_ptr());
            (r == 0).then_some(tid)
        }
    }

    pub fn join(h: &Handle) {
        // SAFETY: a joinable thread joined once.
        unsafe { pthread_join(*h, core::ptr::null_mut()) };
    }

    pub fn detach(h: &Handle) {
        // SAFETY: a joinable thread not joined.
        unsafe { pthread_detach(*h) };
    }

    pub fn available_parallelism() -> usize {
        // Room for 1024 CPUs; the kernel returns the bytes of mask it wrote.
        let mut set = [0u64; 16];
        // SAFETY: the mask buffer is writable for its size.
        let n = unsafe {
            syscall3(
                SYS_SCHED_GETAFFINITY,
                0,
                core::mem::size_of_val(&set),
                set.as_mut_ptr() as usize,
            )
        };
        if n <= 0 {
            return 1;
        }
        set[..n as usize / 8]
            .iter()
            .map(|w| w.count_ones() as usize)
            .sum()
    }

    pub fn yield_now() {
        // SAFETY: always valid.
        unsafe { syscall0(SYS_SCHED_YIELD) };
    }

    pub fn lower_priority() {
        // SAFETY: plain syscalls on the calling thread (nice is per thread on Linux).
        unsafe {
            let tid = syscall0(SYS_GETTID) as usize;
            syscall3(SYS_SETPRIORITY, PRIO_PROCESS, tid, 10);
        }
    }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use crate::sys::windows::*;

    pub struct Handle(HANDLE);

    unsafe extern "system" fn entry(arg: *mut c_void) -> DWORD {
        // SAFETY: `spawn` passes the boxed closure exactly once.
        unsafe { run_start(arg) };
        crate::heap::release_cache();
        0
    }

    pub fn spawn(name: &str, stack_size: usize, arg: *mut c_void) -> Option<Handle> {
        // SAFETY: plain Win32 calls; `arg` is handed to the new thread.
        unsafe {
            let h = CreateThread(
                core::ptr::null(),
                stack_size,
                entry,
                arg,
                STACK_SIZE_PARAM_IS_A_RESERVATION,
                core::ptr::null_mut(),
            );
            if h.is_null() {
                return None;
            }
            let wide: Vec<u16> = name.encode_utf16().chain(core::iter::once(0)).collect();
            SetThreadDescription(h, wide.as_ptr());
            Some(Handle(h))
        }
    }

    pub fn join(h: &Handle) {
        // SAFETY: a live thread handle.
        unsafe {
            WaitForSingleObject(h.0, INFINITE);
            CloseHandle(h.0);
        }
    }

    pub fn detach(h: &Handle) {
        // SAFETY: a live thread handle.
        unsafe { CloseHandle(h.0) };
    }

    pub fn available_parallelism() -> usize {
        // SAFETY: always valid.
        unsafe { GetActiveProcessorCount(ALL_PROCESSOR_GROUPS) as usize }
    }

    pub fn yield_now() {
        // SAFETY: always valid.
        unsafe { SwitchToThread() };
    }

    pub fn lower_priority() {
        // SAFETY: the pseudo handle of the calling thread.
        unsafe { SetThreadPriority(GetCurrentThread(), -1) };
    }
}
