//! Threads and per-thread storage without std.

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::Cell;
use core::ffi::c_void;
use core::marker::PhantomData;
use core::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

pub const STACK_SIZE: usize = 2 * 1024 * 1024;

/// The most threads that may ever call [`index`] (and so use a [`crate::sync::PerThread`]).
pub const MAX_THREADS: usize = 256;

/// The OS refused to start a thread.
#[derive(Debug, Clone, Copy)]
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
    spawn_sized(name, STACK_SIZE, f)
}

/// [`spawn`] with an explicit stack size in bytes.
pub fn spawn_sized<F: FnOnce() + Send + 'static>(
    name: &str,
    stack_size: usize,
    f: F,
) -> Result<JoinHandle, SpawnError> {
    // SAFETY: `F: 'static`, so nothing it holds can be gone while the thread runs.
    unsafe { spawn_unbound(name, stack_size, f) }
}

/// A thread's start record: the monomorphized entry first, so the OS entry point can call it from the bare
/// `*mut c_void` argument without knowing `F`. One allocation holds both; the entry frees it.
#[repr(C)]
struct Start<F> {
    run: unsafe fn(*mut c_void),
    f: F,
}

/// The monomorphized entry of a [`Start<F>`]: takes the closure out, frees the record, runs it.
///
/// # Safety
/// `arg` is the `Box<Start<F>>` pointer [`spawn_unbound`] made, passed exactly once.
unsafe fn start<F: FnOnce()>(arg: *mut c_void) {
    // SAFETY: by the contract above.
    let Start { f, .. } = *unsafe { Box::from_raw(arg.cast::<Start<F>>()) };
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

/// [`spawn_sized`] without the `'static` bound.
///
/// # Safety
/// Everything `f` borrows outlives the thread: the caller joins the returned handle before any of it ends.
unsafe fn spawn_unbound<F: FnOnce() + Send>(
    name: &str,
    stack_size: usize,
    f: F,
) -> Result<JoinHandle, SpawnError> {
    let arg = Box::into_raw(Box::new(Start { run: start::<F>, f })).cast::<c_void>();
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
        // SAFETY: `scope` joins every thread it started before it returns (also when its closure unwinds), so
        // nothing the closure borrows for `'env` is gone while the thread runs.
        let h = unsafe { spawn_unbound(name, STACK_SIZE, f) }.expect("thread spawn");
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
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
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
    let id = NEXT_ID
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .expect("thread id space exhausted");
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
    assert!(
        i < MAX_THREADS,
        "more than {MAX_THREADS} threads use per-thread slots"
    );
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

#[cfg(target_os = "linux")]
mod sys {
    use super::*;

    pub type Handle = libc::pthread_t;

    extern "C" fn entry(arg: *mut c_void) -> *mut c_void {
        // SAFETY: `spawn` passes the boxed closure exactly once.
        unsafe { run_start(arg) };
        core::ptr::null_mut()
    }

    pub fn spawn(name: &str, stack_size: usize, arg: *mut c_void) -> Option<Handle> {
        // SAFETY: attr is initialised before use and destroyed after; `arg` is handed to the new thread.
        unsafe {
            let mut attr = core::mem::MaybeUninit::<libc::pthread_attr_t>::uninit();
            if libc::pthread_attr_init(attr.as_mut_ptr()) != 0 {
                return None;
            }
            if libc::pthread_attr_setstacksize(attr.as_mut_ptr(), stack_size) != 0 {
                libc::pthread_attr_destroy(attr.as_mut_ptr());
                return None;
            }
            let mut tid = core::mem::MaybeUninit::<libc::pthread_t>::uninit();
            let r = libc::pthread_create(tid.as_mut_ptr(), attr.as_ptr(), entry, arg);
            libc::pthread_attr_destroy(attr.as_mut_ptr());
            if r != 0 {
                return None;
            }
            let tid = tid.assume_init();
            // The kernel keeps 15 bytes of name.
            let mut buf = [0u8; 16];
            let n = name.len().min(15);
            buf[..n].copy_from_slice(&name.as_bytes()[..n]);
            libc::pthread_setname_np(tid, buf.as_ptr().cast());
            Some(tid)
        }
    }

    pub fn join(h: &Handle) {
        // SAFETY: a joinable thread joined once.
        unsafe { libc::pthread_join(*h, core::ptr::null_mut()) };
    }

    pub fn detach(h: &Handle) {
        // SAFETY: a joinable thread not joined.
        unsafe { libc::pthread_detach(*h) };
    }

    pub fn available_parallelism() -> usize {
        // SAFETY: a zeroed cpu_set_t is the empty set; the call fills it for this process.
        unsafe {
            let mut set: libc::cpu_set_t = core::mem::zeroed();
            if libc::sched_getaffinity(0, core::mem::size_of::<libc::cpu_set_t>(), &mut set) == 0 {
                libc::CPU_COUNT(&set) as usize
            } else {
                1
            }
        }
    }

    pub fn yield_now() {
        // SAFETY: always valid.
        unsafe { libc::sched_yield() };
    }

    pub fn lower_priority() {
        // SAFETY: plain syscalls on the calling thread (nice is per thread on Linux).
        unsafe { libc::setpriority(libc::PRIO_PROCESS, libc::gettid() as libc::id_t, 10) };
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
            let wide: alloc::vec::Vec<u16> =
                name.encode_utf16().chain(core::iter::once(0)).collect();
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
