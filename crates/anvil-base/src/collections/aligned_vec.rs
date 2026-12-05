//! A byte vector with a run-time alignment, after `rkyv::util::AlignedVec` (copyright 2021 David Koloski, MIT).

use alloc::alloc::{alloc, dealloc, handle_alloc_error, realloc};
#[cfg(feature = "bytemuck")]
use alloc::vec::Vec;
use core::{
    alloc::Layout,
    fmt,
    ops::{Deref, DerefMut},
    ptr::NonNull,
    slice,
};

/// A vector of bytes whose buffer is aligned to a power of two chosen at construction.
pub struct AlignedVec {
    /// Dangling at `align` while `cap == 0`.
    ptr: NonNull<u8>,
    align: usize,
    cap: usize,
    len: usize,
}

impl Drop for AlignedVec {
    fn drop(&mut self) {
        if self.cap != 0 {
            // SAFETY: `ptr` was allocated with `layout()`.
            unsafe { dealloc(self.ptr.as_ptr(), self.layout()) };
        }
    }
}

impl AlignedVec {
    /// An empty vector; `align` must be a power of two.
    #[inline]
    pub fn new(align: usize) -> Self {
        debug_assert!(align.is_power_of_two());
        Self {
            ptr: NonNull::without_provenance(
                // SAFETY: a power of two is non-zero.
                unsafe { core::num::NonZero::<usize>::new_unchecked(align) },
            ),
            align,
            cap: 0,
            len: 0,
        }
    }

    #[inline]
    fn layout(&self) -> Layout {
        // SAFETY: `align` is a power of two and `cap` came from a successful allocation of that layout.
        unsafe { Layout::from_size_align_unchecked(self.cap, self.align) }
    }

    /// Sets the length to zero, keeping the buffer.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Makes room for `additional` more bytes.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        if additional > self.cap - self.len {
            self.grow(additional);
        }
    }

    #[cold]
    fn grow(&mut self, additional: usize) {
        let new_cap = self
            .len
            .checked_add(additional)
            .expect("cannot reserve a larger AlignedVec")
            .max(self.cap * 2)
            .max(8);
        let Ok(new_layout) = Layout::from_size_align(new_cap, self.align) else {
            panic!("cannot reserve a larger AlignedVec");
        };
        let new_ptr = if self.cap == 0 {
            // SAFETY: `new_cap` is at least 8.
            unsafe { alloc(new_layout) }
        } else {
            // SAFETY: `ptr` was allocated with `layout()` and `new_cap` is non-zero.
            unsafe { realloc(self.ptr.as_ptr(), self.layout(), new_cap) }
        };
        let Some(new_ptr) = NonNull::new(new_ptr) else {
            handle_alloc_error(new_layout);
        };
        self.ptr = new_ptr;
        self.cap = new_cap;
    }

    /// Appends `other`.
    #[inline]
    pub fn extend_from_slice(&mut self, other: &[u8]) {
        self.reserve(other.len());
        // SAFETY: room for `other` was just reserved and `other` cannot alias our buffer (`&mut self`).
        unsafe {
            core::ptr::copy_nonoverlapping(
                other.as_ptr(),
                self.ptr.as_ptr().add(self.len),
                other.len(),
            );
        }
        self.len += other.len();
    }

    /// The bytes.
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `len` initialized bytes (dangling only when `len == 0`).
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// The bytes as `T`s; panics if `T` is more aligned than the buffer or the length is not a multiple of `size_of::<T>()`.
    #[cfg(feature = "bytemuck")]
    #[inline]
    pub fn cast_slice<T: bytemuck::AnyBitPattern>(&self) -> &[T] {
        debug_assert!(align_of::<T>() <= self.align);
        bytemuck::cast_slice(self.as_slice())
    }
}

impl Deref for AlignedVec {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl DerefMut for AlignedVec {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is valid for `len` initialized bytes (dangling only when `len == 0`).
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
    }
}

impl fmt::Debug for AlignedVec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_slice().fmt(f)
    }
}

#[cfg(feature = "bytemuck")]
impl<T: bytemuck::NoUninit> From<Vec<T>> for AlignedVec {
    /// Takes over the vector's buffer, aligned to `align_of::<T>()`.
    fn from(value: Vec<T>) -> Self {
        let (ptr, len, cap) = value.into_raw_parts();
        Self {
            // SAFETY: a `Vec`'s pointer is non-null.
            ptr: unsafe { NonNull::new_unchecked(ptr.cast::<u8>()) },
            align: align_of::<T>(),
            cap: cap * size_of::<T>(),
            len: len * size_of::<T>(),
        }
    }
}

// SAFETY: `AlignedVec`, like `Vec<u8>`, is safe to send to another thread
unsafe impl Send for AlignedVec {}

// SAFETY: `AlignedVec`, like `Vec<u8>`, is safe to share between threads
unsafe impl Sync for AlignedVec {}

impl Clone for AlignedVec {
    fn clone(&self) -> Self {
        let mut copy = Self::new(self.align);
        copy.extend_from_slice(self.as_slice());
        copy
    }
}
