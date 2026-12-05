use crate::thread;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::cell::{Cell, UnsafeCell};

/// One slot per thread, each on its own cache line.
#[repr(align(64))]
struct Slot<T> {
    value: UnsafeCell<Option<T>>,
    busy: Cell<bool>,
}

/// A value per thread, filled in parallel without locks and drained single-threaded afterwards. A thread's slot
/// is its [`thread::index`], so the slot array holds [`thread::MAX_THREADS`] entries.
pub struct PerThread<T: Send> {
    slots: Box<[Slot<T>]>,
}

// SAFETY: a thread only touches the slot at its own unique index while `&self` is shared; `&mut self` methods
// have exclusive access to all of them.
unsafe impl<T: Send> Sync for PerThread<T> {}

impl<T: Send> Default for PerThread<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Send> PerThread<T> {
    pub fn new() -> Self {
        let slots = (0..thread::MAX_THREADS)
            .map(|_| Slot {
                value: UnsafeCell::new(None),
                busy: Cell::new(false),
            })
            .collect();
        Self { slots }
    }

    /// Runs `f` on the calling thread's value, created with `init` the first time. Not reentrant on one
    /// `PerThread` (panics).
    pub fn scope_or<R>(&self, init: impl FnOnce() -> T, f: impl FnOnce(&mut T) -> R) -> R {
        let slot = &self.slots[thread::index()];
        assert!(
            !slot.busy.replace(true),
            "PerThread::scope is not reentrant"
        );
        // SAFETY: only the owning thread reaches its slot, and `busy` rules out a second live `&mut`.
        let value = unsafe { &mut *slot.value.get() }.get_or_insert_with(init);
        let out = f(value);
        slot.busy.set(false);
        out
    }

    pub fn scope<R>(&self, f: impl FnOnce(&mut T) -> R) -> R
    where
        T: Default,
    {
        self.scope_or(T::default, f)
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        let used = thread::registered().min(self.slots.len());
        self.slots[..used]
            .iter_mut()
            .filter_map(|s| s.value.get_mut().as_mut())
    }

    /// Moves every thread's items into `out`, leaving each slot empty but allocated.
    pub fn drain_into<U>(&mut self, out: &mut Vec<U>)
    where
        T: IntoIterator<Item = U> + Default,
    {
        for v in self.iter_mut() {
            out.extend(core::mem::take(v));
        }
    }
}
