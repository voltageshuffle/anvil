use core::{cell::UnsafeCell, ptr};

/// An [`UnsafeCell`] that is [`Sync`] when `T` is (`std::cell::SyncUnsafeCell`); synchronization is the user's job.
#[repr(transparent)]
pub struct SyncUnsafeCell<T: ?Sized> {
    value: UnsafeCell<T>,
}

// SAFETY: `T` is Sync, caller is responsible for upholding rust safety rules
unsafe impl<T: ?Sized + Sync> Sync for SyncUnsafeCell<T> {}

impl<T> SyncUnsafeCell<T> {
    /// Wraps `value`.
    pub const fn new(value: T) -> Self {
        Self {
            value: UnsafeCell::new(value),
        }
    }
}

impl<T: ?Sized> SyncUnsafeCell<T> {
    /// A raw pointer to the wrapped value.
    #[inline]
    pub const fn get(&self) -> *mut T {
        self.value.get()
    }

    /// The wrapped value, through exclusive access.
    #[inline]
    pub fn get_mut(&mut self) -> &mut T {
        self.value.get_mut()
    }

    /// Views a mutable reference as a cell.
    #[inline]
    pub fn from_mut(t: &mut T) -> &mut SyncUnsafeCell<T> {
        let ptr = ptr::from_mut(t) as *mut SyncUnsafeCell<T>;
        // SAFETY: `SyncUnsafeCell<T>` has the same memory layout as `T` due to #[repr(transparent)].
        unsafe { &mut *ptr }
    }
}

impl<T> SyncUnsafeCell<[T]> {
    /// A `&[SyncUnsafeCell<T>]` from a `&SyncUnsafeCell<[T]>`.
    #[inline]
    pub fn as_slice_of_cells(&self) -> &[SyncUnsafeCell<T>] {
        let self_ptr: *const SyncUnsafeCell<[T]> = ptr::from_ref(self);
        let slice_ptr = self_ptr as *const [SyncUnsafeCell<T>];
        // SAFETY: both are #[repr(transparent)] over `T`, so `[T]` and `[SyncUnsafeCell<T>]` share a layout.
        unsafe { &*slice_ptr }
    }
}

impl<T: Default> Default for SyncUnsafeCell<T> {
    fn default() -> Self {
        Self::new(Default::default())
    }
}
