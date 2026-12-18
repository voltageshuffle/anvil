//! Cells that are `Sync`: [`SyncCell`] hands out only mutable access, [`SyncUnsafeCell`] leaves synchronization to
//! the user.

use core::cell::UnsafeCell;

/// Makes any type unconditionally [`Sync`] by only handing out mutable access.
#[repr(transparent)]
pub struct SyncCell<T: ?Sized> {
    inner: T,
}

impl<T> SyncCell<T> {
    /// Wraps `inner`.
    pub fn new(inner: T) -> Self {
        Self { inner }
    }
}

impl<T: ?Sized> SyncCell<T> {
    /// The wrapped value.
    pub fn get(&mut self) -> &mut T {
        &mut self.inner
    }
}

// SAFETY: `Sync` only allows shared access, and reading the `!Sync` value needs `&mut SyncCell`.
unsafe impl<T: ?Sized> Sync for SyncCell<T> {}

/// An [`UnsafeCell`] that is [`Sync`] when `T` is; synchronization is the user's job.
#[repr(transparent)]
pub struct SyncUnsafeCell<T: ?Sized> {
    value: UnsafeCell<T>,
}

// SAFETY: `T` is `Sync`; the caller synchronizes access through the raw pointer.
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
