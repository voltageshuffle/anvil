//! [`Box`]: one value on the engine heap behind a pointer, in place of `alloc`'s. Sized values only: the engine
//! and game hold no `dyn` boxes, and owned slices and text are [`Vec`](crate::vec::Vec) and
//! [`String`](crate::string::String) (the same 16 bytes as `Box<[T]>`). It boxes large or rarely-used state out of
//! a hot struct. Zero-sized values never allocate.

use crate::heap;
use core::alloc::Layout;
use core::borrow::{Borrow, BorrowMut};
use core::cmp;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::mem::{ManuallyDrop, MaybeUninit, size_of};
use core::ops::{Deref, DerefMut};
use core::ptr::NonNull;

/// An owned `T` on the engine heap.
pub struct Box<T> {
    ptr: NonNull<T>,
    _own: PhantomData<T>,
}

// SAFETY: a `Box` owns its value.
unsafe impl<T: Send> Send for Box<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for Box<T> {}

impl<T> Box<T> {
    #[inline]
    pub fn new(x: T) -> Self {
        let ptr: NonNull<T> = if size_of::<T>() == 0 {
            NonNull::dangling()
        } else {
            // SAFETY: a non-zero layout; the heap never returns null.
            unsafe { NonNull::new_unchecked(heap::alloc(Layout::new::<T>()).cast()) }
        };
        // SAFETY: a fresh block for one `T`.
        unsafe { ptr.as_ptr().write(x) };
        Self {
            ptr,
            _own: PhantomData,
        }
    }

    /// The value, freeing the box.
    #[inline]
    pub fn into_inner(b: Self) -> T {
        let b = ManuallyDrop::new(b);
        // SAFETY: the value is read once, then its block freed.
        unsafe {
            let x = b.ptr.as_ptr().read();
            free::<T>(b.ptr);
            x
        }
    }

    /// The pointer; the caller frees it with [`Box::from_raw`].
    #[inline]
    pub fn into_raw(b: Self) -> *mut T {
        ManuallyDrop::new(b).ptr.as_ptr()
    }

    /// Takes back a pointer from [`Box::into_raw`].
    ///
    /// # Safety
    /// `p` came from `into_raw` and is not owned elsewhere.
    #[inline]
    pub unsafe fn from_raw(p: *mut T) -> Self {
        // SAFETY: by the caller.
        Self {
            ptr: unsafe { NonNull::new_unchecked(p) },
            _own: PhantomData,
        }
    }

    /// Leaks the value as `'static`.
    #[inline]
    pub fn leak<'a>(b: Self) -> &'a mut T {
        // SAFETY: nothing frees it.
        unsafe { &mut *Self::into_raw(b) }
    }

    /// A box of all-zero bytes, built on the heap (no stack copy of a large `T`).
    #[inline]
    pub fn new_zeroed() -> Box<MaybeUninit<T>> {
        let ptr: NonNull<MaybeUninit<T>> = if size_of::<T>() == 0 {
            NonNull::dangling()
        } else {
            // SAFETY: a non-zero layout; the heap never returns null.
            unsafe { NonNull::new_unchecked(heap::alloc_zeroed(Layout::new::<T>()).cast()) }
        };
        Box {
            ptr,
            _own: PhantomData,
        }
    }
}

impl<T> Box<MaybeUninit<T>> {
    /// The value, now initialised.
    ///
    /// # Safety
    /// The bytes are a valid `T`.
    #[inline]
    pub unsafe fn assume_init(self) -> Box<T> {
        let b = ManuallyDrop::new(self);
        Box {
            ptr: b.ptr.cast(),
            _own: PhantomData,
        }
    }
}

/// Frees a box's block (not its value).
///
/// # Safety
/// `p` is a live box block of `T`.
#[inline]
unsafe fn free<T>(p: NonNull<T>) {
    if size_of::<T>() != 0 {
        // SAFETY: by the caller.
        unsafe { heap::dealloc(p.as_ptr().cast(), Layout::new::<T>()) };
    }
}

// SAFETY: `#[may_dangle]`: dropping only drops the value and frees its block.
unsafe impl<#[may_dangle] T> Drop for Box<T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: the box owns a live value in its block.
        unsafe {
            self.ptr.as_ptr().drop_in_place();
            free::<T>(self.ptr);
        }
    }
}

impl<T> Deref for Box<T> {
    type Target = T;
    #[inline]
    fn deref(&self) -> &T {
        // SAFETY: a live value.
        unsafe { self.ptr.as_ref() }
    }
}

impl<T> DerefMut for Box<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: a live value, borrowed uniquely.
        unsafe { self.ptr.as_mut() }
    }
}

impl<T: Clone> Clone for Box<T> {
    #[inline]
    fn clone(&self) -> Self {
        Self::new((**self).clone())
    }
}

impl<T: Default> Default for Box<T> {
    #[inline]
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> From<T> for Box<T> {
    #[inline]
    fn from(x: T) -> Self {
        Self::new(x)
    }
}

impl<T: PartialEq> PartialEq for Box<T> {
    #[inline]
    fn eq(&self, o: &Self) -> bool {
        **self == **o
    }
}

impl<T: Eq> Eq for Box<T> {}

impl<T: PartialOrd> PartialOrd for Box<T> {
    #[inline]
    fn partial_cmp(&self, o: &Self) -> Option<cmp::Ordering> {
        (**self).partial_cmp(&**o)
    }
}

impl<T: Ord> Ord for Box<T> {
    #[inline]
    fn cmp(&self, o: &Self) -> cmp::Ordering {
        (**self).cmp(&**o)
    }
}

impl<T: Hash> Hash for Box<T> {
    #[inline]
    fn hash<H: Hasher>(&self, h: &mut H) {
        (**self).hash(h);
    }
}

impl<T> AsRef<T> for Box<T> {
    #[inline]
    fn as_ref(&self) -> &T {
        self
    }
}

impl<T> AsMut<T> for Box<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut T {
        self
    }
}

impl<T> Borrow<T> for Box<T> {
    #[inline]
    fn borrow(&self) -> &T {
        self
    }
}

impl<T> BorrowMut<T> for Box<T> {
    #[inline]
    fn borrow_mut(&mut self) -> &mut T {
        self
    }
}
