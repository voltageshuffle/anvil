//! A fixed-capacity stack of `Copy` values stored inline.

use core::mem::MaybeUninit;

/// At most `N` values of `T`, in an array that is never initialised past `len`. Pushing past `N` is a caller bug.
///
/// `len` comes first (`repr(C)`) so the compiler sees that a store into `items` cannot touch it and keeps the length
/// in a register across pushes.
#[repr(C)]
pub(crate) struct InlineStack<T: Copy, const N: usize> {
    len: usize,
    items: [MaybeUninit<T>; N],
}

impl<T: Copy, const N: usize> InlineStack<T, N> {
    #[inline(always)]
    pub(crate) const fn new() -> Self {
        Self {
            len: 0,
            items: [const { MaybeUninit::uninit() }; N],
        }
    }

    #[inline(always)]
    pub(crate) const fn is_full(&self) -> bool {
        self.len == N
    }

    #[inline(always)]
    pub(crate) fn clear(&mut self) {
        self.len = 0;
    }

    #[inline(always)]
    pub(crate) fn push(&mut self, item: T) {
        debug_assert!(!self.is_full());
        // SAFETY: the caller keeps `len < N`.
        unsafe { self.items.get_unchecked_mut(self.len) }.write(item);
        self.len += 1;
    }

    /// Appends all of `items` if they fit and returns whether they did; otherwise changes nothing.
    #[inline]
    pub(crate) fn try_extend_from_slice(&mut self, items: &[T]) -> bool {
        if items.len() > N - self.len {
            return false;
        }
        // SAFETY: the range `len..len + items.len()` is inside the array (checked above); `MaybeUninit<T>` has the
        // layout of `T`, and the regions cannot overlap (`&mut self` against a shared slice).
        unsafe {
            core::ptr::copy_nonoverlapping(
                items.as_ptr(),
                self.items.as_mut_ptr().add(self.len).cast::<T>(),
                items.len(),
            );
        }
        self.len += items.len();
        true
    }

    #[inline(always)]
    pub(crate) fn as_slice(&self) -> &[T] {
        // SAFETY: the first `len` items are initialised.
        unsafe { core::slice::from_raw_parts(self.items.as_ptr().cast::<T>(), self.len) }
    }
}
