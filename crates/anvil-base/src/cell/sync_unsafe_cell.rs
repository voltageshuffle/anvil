use core::cell::UnsafeCell;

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
}
