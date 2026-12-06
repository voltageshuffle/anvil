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
pub fn spawn_sized(
    name: &str,
    stack_size: usize,
    f: impl FnOnce() + Send + 'static,
) -> Result<JoinHandle, SpawnError> {
    let boxed: Box<Box<dyn FnOnce() + Send>> = Box::new(Box::new(f));
    let arg = Box::into_raw(boxed).cast::<c_void>();
    match sys::spawn(name, stack_size, arg) {
        Some(inner) => Ok(JoinHandle {
            inner,
            joined: false,
        }),
        None => {
            // SAFETY: the thread never started, so `arg` is still the box made above.
            drop(unsafe { Box::from_raw(arg.cast::<Box<dyn FnOnce() + Send>>()) });
            Err(SpawnError)
        }
    }
}

/// Runs the closure behind a thread's start argument.
///
/// # Safety
/// `arg` is the pointer [`spawn`] made from a `Box<Box<dyn FnOnce() + Send>>`, passed exactly once.
unsafe fn run_start(arg: *mut c_void) {
    // SAFETY: by the contract above.
    let f = unsafe { Box::from_raw(arg.cast::<Box<dyn FnOnce() + Send>>()) };
    f();
}

pub struct Scope<'env> {
    handles: crate::sync::Mutex<Vec<JoinHandle>>,
    _env: PhantomData<&'env mut &'env ()>,
}

impl<'env> Scope<'env> {
    pub fn spawn(&self, name: &str, f: impl FnOnce() + Send + 'env) {
        let boxed: Box<dyn FnOnce() + Send + 'env> = Box::new(f);
        // SAFETY: `scope` joins every thread it started before it returns (also when its closure unwinds), so
        // nothing the closure borrows for `'env` is gone while the thread runs.
        let boxed: Box<dyn FnOnce() + Send + 'static> = unsafe { core::mem::transmute(boxed) };
        let h = spawn(name, boxed).expect("thread spawn");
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

/// A lazily initialised per-thread value (`thread_local!` without std). Declare it as a `static`; each thread
/// gets its own value from `init`, dropped when the thread exits.
pub struct LocalKey<T: 'static> {
    /// The OS key plus one (0 = not created yet).
    key: AtomicUsize,
    init: fn() -> T,
}

impl<T: 'static> LocalKey<T> {
    pub const fn new(init: fn() -> T) -> Self {
        Self {
            key: AtomicUsize::new(0),
            init,
        }
    }

    /// Runs `f` on this thread's value, creating it first if needed. `init` must not use this key.
    pub fn with<R>(&'static self, f: impl FnOnce(&T) -> R) -> R {
        let key = self.key();
        let mut p = sys::key_get(key).cast::<T>();
        if p.is_null() {
            p = Box::into_raw(Box::new((self.init)()));
            sys::key_set(key, p.cast());
        }
        // SAFETY: `p` is this thread's own box; only its destructor (at thread exit) frees it.
        f(unsafe { &*p })
    }

    fn key(&self) -> sys::Key {
        let k = self.key.load(Ordering::Acquire);
        if k != 0 {
            return sys::key_from_usize(k - 1);
        }
        let fresh = sys::key_create(destroy::<T>);
        match self.key.compare_exchange(
            0,
            sys::key_to_usize(fresh) + 1,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => fresh,
            Err(won) => {
                sys::key_delete(fresh);
                sys::key_from_usize(won - 1)
            }
        }
    }
}

/// A thread-exit destructor, called with the stored non-null pointer.
type Dtor = unsafe extern "C" fn(*mut c_void);

/// The thread-exit destructor: frees the box `with` made.
///
/// # Safety
/// `p` is a `Box<T>` pointer made by `LocalKey::<T>::with`.
unsafe extern "C" fn destroy<T>(p: *mut c_void) {
    // SAFETY: by the contract above.
    drop(unsafe { Box::from_raw(p.cast::<T>()) });
}

#[cfg(target_os = "linux")]
mod sys {
    use super::*;

    pub type Handle = libc::pthread_t;
    pub type Key = libc::pthread_key_t;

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

    pub fn key_create(dtor: Dtor) -> Key {
        let mut k = 0;
        // SAFETY: valid out pointer; pthread calls the destructor only with non-null values.
        let r = unsafe { libc::pthread_key_create(&mut k, Some(dtor)) };
        assert!(r == 0, "pthread_key_create failed");
        k
    }

    pub fn key_delete(k: Key) {
        // SAFETY: a key this crate created and never stored into.
        unsafe { libc::pthread_key_delete(k) };
    }

    pub fn key_get(k: Key) -> *mut c_void {
        // SAFETY: a live key.
        unsafe { libc::pthread_getspecific(k) }
    }

    pub fn key_set(k: Key, v: *mut c_void) {
        // SAFETY: a live key.
        unsafe { libc::pthread_setspecific(k, v) };
    }

    pub fn key_to_usize(k: Key) -> usize {
        k as usize
    }

    pub fn key_from_usize(k: usize) -> Key {
        k as Key
    }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use crate::sys::windows::*;

    pub struct Handle(HANDLE);
    pub type Key = DWORD;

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

    unsafe extern "system" fn fls_callback(p: *const c_void) {
        // The stored destructor is not reachable from here, so values are tagged: see `key_set`.
        // SAFETY: values stored by `key_set` are `*mut Slot`.
        unsafe { run_dtor(p.cast_mut().cast()) };
    }

    /// A stored value with its destructor, so one FLS callback serves every key.
    struct Slot {
        value: *mut c_void,
        dtor: Dtor,
    }

    /// Per-key destructors: FLS callbacks do not receive the key, so each key records its own here.
    static DTORS: crate::sync::Mutex<alloc::vec::Vec<(DWORD, Dtor)>> =
        crate::sync::Mutex::new(alloc::vec::Vec::new());

    unsafe fn run_dtor(slot: *mut Slot) {
        // SAFETY: allocated by `key_set`, freed here once.
        let s = unsafe { Box::from_raw(slot) };
        // SAFETY: the destructor made for this key, called with the value it stored.
        unsafe { (s.dtor)(s.value) };
    }

    pub fn key_create(dtor: Dtor) -> Key {
        // SAFETY: plain Win32 call.
        let k = unsafe { FlsAlloc(Some(fls_callback)) };
        assert!(k != FLS_OUT_OF_INDEXES, "FlsAlloc failed");
        DTORS.lock().push((k, dtor));
        k
    }

    pub fn key_delete(_k: Key) {
        // The index stays allocated (FlsFree would need a matching callback pass); a lost race wastes one slot.
    }

    fn dtor_of(k: Key) -> Dtor {
        DTORS
            .lock()
            .iter()
            .find(|(key, _)| *key == k)
            .map(|(_, d)| *d)
            .expect("unknown FLS key")
    }

    pub fn key_get(k: Key) -> *mut c_void {
        // SAFETY: a live index.
        let s = unsafe { FlsGetValue(k) }.cast::<Slot>();
        if s.is_null() {
            core::ptr::null_mut()
        } else {
            // SAFETY: `key_set` stored a live `Slot` here.
            unsafe { (*s).value }
        }
    }

    pub fn key_set(k: Key, v: *mut c_void) {
        let slot = Box::into_raw(Box::new(Slot {
            value: v,
            dtor: dtor_of(k),
        }));
        // SAFETY: a live index; the callback frees the slot at thread exit.
        unsafe { FlsSetValue(k, slot.cast()) };
    }

    pub fn key_to_usize(k: Key) -> usize {
        k as usize
    }

    pub fn key_from_usize(k: usize) -> Key {
        k as Key
    }
}
