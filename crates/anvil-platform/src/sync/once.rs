//! [`Once`]: a value written once, then read with one acquire load; [`LazyLock`]: a `Once` with its initialiser.
//! A thread arriving while another initialises sleeps on the futex (no spinning). No poisoning: a panic aborts.

use super::futex;
use crate::sync::atomic::{
    AtomicU32,
    Ordering::{Acquire, Relaxed, Release},
};
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::ops::Deref;

const EMPTY: u32 = 0;
const RUNNING: u32 = 1;
/// Running, and at least one thread sleeps on the futex.
const WAITING: u32 = 2;
const DONE: u32 = 3;

pub struct Once<T> {
    state: AtomicU32,
    value: UnsafeCell<MaybeUninit<T>>,
}

// SAFETY: the value is written once before `DONE` (release) and only read after observing `DONE` (acquire).
unsafe impl<T: Send + Sync> Sync for Once<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Send for Once<T> {}

impl<T> Once<T> {
    pub const fn new() -> Self {
        Self {
            state: AtomicU32::new(EMPTY),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    pub const fn initialized(value: T) -> Self {
        Self {
            state: AtomicU32::new(DONE),
            value: UnsafeCell::new(MaybeUninit::new(value)),
        }
    }

    #[inline]
    pub fn get(&self) -> Option<&T> {
        if self.state.load(Acquire) == DONE {
            // SAFETY: `DONE` means the value is written.
            Some(unsafe { (*self.value.get()).assume_init_ref() })
        } else {
            None
        }
    }

    #[inline]
    pub fn get_mut(&mut self) -> Option<&mut T> {
        if *self.state.get_mut() == DONE {
            // SAFETY: as in `get`; `&mut self` is exclusive.
            Some(unsafe { self.value.get_mut().assume_init_mut() })
        } else {
            None
        }
    }

    /// The value, running `f` first if no thread has (one thread runs it; the others wait for its result).
    #[inline]
    pub fn call_once(&self, f: impl FnOnce() -> T) -> &T {
        match self.get() {
            Some(value) => value,
            None => self.init(f),
        }
    }

    #[cold]
    fn init(&self, f: impl FnOnce() -> T) -> &T {
        let mut f = Some(f);
        loop {
            match self
                .state
                .compare_exchange(EMPTY, RUNNING, Acquire, Acquire)
            {
                Ok(_) => {
                    // SAFETY: `RUNNING` is held by this thread alone; `f` is taken once (only this arm takes it).
                    unsafe {
                        (*self.value.get()).write(f.take().unwrap_unchecked()());
                    }
                    if self.state.swap(DONE, Release) == WAITING {
                        futex::wake_all(&self.state);
                    }
                    break;
                }
                Err(DONE) => break,
                Err(state) => {
                    if state == RUNNING {
                        let _ = self
                            .state
                            .compare_exchange(RUNNING, WAITING, Relaxed, Relaxed);
                    }
                    futex::wait(&self.state, WAITING, None);
                }
            }
        }
        // SAFETY: the loop leaves only through `DONE`.
        unsafe { (*self.value.get()).assume_init_ref() }
    }
}

impl<T> Default for Once<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Drop for Once<T> {
    fn drop(&mut self) {
        if *self.state.get_mut() == DONE {
            // SAFETY: `DONE` means the value is written; it is dropped once, here.
            unsafe { self.value.get_mut().assume_init_drop() }
        }
    }
}

/// A value built on first access by its initialiser.
pub struct LazyLock<T, F = fn() -> T> {
    once: Once<T>,
    init: UnsafeCell<Option<F>>,
}

// SAFETY: `init` is touched only by the single thread running the `Once`.
unsafe impl<T: Send + Sync, F: Send> Sync for LazyLock<T, F> {}

impl<T, F: FnOnce() -> T> LazyLock<T, F> {
    pub const fn new(init: F) -> Self {
        Self {
            once: Once::new(),
            init: UnsafeCell::new(Some(init)),
        }
    }
}

impl<T, F: FnOnce() -> T> Deref for LazyLock<T, F> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: the `Once` runs the closure on one thread, once, so `init` is taken once and never raced.
        self.once
            .call_once(|| unsafe { (*self.init.get()).take().unwrap_unchecked()() })
    }
}
