use crate::thread;
use alloc::boxed::Box;
use core::cell::UnsafeCell;

/// One slot per thread, each on its own cache line.
#[repr(align(64))]
struct Slot<T>(UnsafeCell<Option<T>>);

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
            .map(|_| Slot(UnsafeCell::new(None)))
            .collect();
        Self { slots }
    }

    /// Runs `f` on the calling thread's value, created with `init` the first time. `f` must not call
    /// `scope` / `scope_or` on the same `PerThread` (two live `&mut` to one slot).
    pub fn scope_or<R>(&self, init: impl FnOnce() -> T, f: impl FnOnce(&mut T) -> R) -> R {
        // SAFETY: `thread::index() < MAX_THREADS == slots.len()`; only the owning thread reaches its slot, and `f`
        // does not reenter.
        f(
            unsafe { &mut *self.slots.get_unchecked(thread::index()).0.get() }
                .get_or_insert_with(init),
        )
    }

    /// The calling thread's value, created with `init` the first time, as a raw pointer.
    ///
    /// # Safety
    /// The caller must not hold another reference into this thread's slot while using the pointer, nor let it
    /// outlive `&self`.
    #[inline]
    pub unsafe fn get_or_init_ptr(&self, init: impl FnOnce() -> T) -> *mut T {
        // SAFETY: `thread::index() < MAX_THREADS == slots.len()`; only the owning thread reaches its slot.
        unsafe { (*self.slots.get_unchecked(thread::index()).0.get()).get_or_insert_with(init) }
    }

    /// [`scope_or`](Self::scope_or) creating the value with `T::default()`.
    pub fn scope<R>(&self, f: impl FnOnce(&mut T) -> R) -> R
    where
        T: Default,
    {
        self.scope_or(T::default, f)
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = &mut T> {
        let used = thread::registered();
        self.slots[..used]
            .iter_mut()
            .filter_map(|s| s.0.get_mut().as_mut())
    }
}
