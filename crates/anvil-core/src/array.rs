//! Arrays: `from_fn`, `map`, by-value iteration, and conversion from slices.

use crate::mem::{ManuallyDrop, MaybeUninit};
use crate::ops::Range;
use crate::ptr;

/// `[f(0), f(1), .., f(N - 1)]`.
#[inline(always)]
pub fn from_fn<T, const N: usize, F: FnMut(usize) -> T>(mut f: F) -> [T; N] {
    let mut out: [MaybeUninit<T>; N] = MaybeUninit::uninit_array();
    let mut i = 0;
    while i < N {
        out[i].write(f(i));
        i += 1;
    }
    // SAFETY: all `N` written (a panic aborts, so no partial state is observed).
    unsafe { out.transpose().assume_init() }
}

impl<T, const N: usize> [T; N] {
    /// Each element through `f`.
    #[inline(always)]
    pub fn map<U, F: FnMut(T) -> U>(self, mut f: F) -> [U; N] {
        let mut it = self.into_iter();
        // SAFETY: the iterator yields exactly `N` items.
        from_fn(|_| f(unsafe { it.next().unwrap_unchecked() }))
    }
    #[inline(always)]
    pub const fn as_slice(&self) -> &[T] {
        self
    }
    #[inline(always)]
    pub fn each_ref(&self) -> [&T; N] {
        from_fn(|i| &self[i])
    }
}

/// By-value iteration of an array.
pub struct IntoIter<T, const N: usize> {
    data: [MaybeUninit<T>; N],
    alive: Range<usize>,
}
impl<T, const N: usize> IntoIterator for [T; N] {
    type Item = T;
    type IntoIter = IntoIter<T, N>;
    #[inline(always)]
    fn into_iter(self) -> IntoIter<T, N> {
        // SAFETY: same layout; ownership moves into the iterator.
        let data = unsafe { crate::intrinsics::transmute_unchecked(ManuallyDrop::new(self)) };
        IntoIter { data, alive: 0..N }
    }
}
impl<'a, T, const N: usize> IntoIterator for &'a [T; N] {
    type Item = &'a T;
    type IntoIter = crate::slice::Iter<'a, T>;
    #[inline(always)]
    fn into_iter(self) -> crate::slice::Iter<'a, T> {
        self.iter()
    }
}
impl<'a, T, const N: usize> IntoIterator for &'a mut [T; N] {
    type Item = &'a mut T;
    type IntoIter = crate::slice::IterMut<'a, T>;
    #[inline(always)]
    fn into_iter(self) -> crate::slice::IterMut<'a, T> {
        self.iter_mut()
    }
}
impl<T, const N: usize> Iterator for IntoIter<T, N> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        let i = self.alive.next()?;
        // SAFETY: `i < N` is alive (initialised, not yet moved out).
        Some(unsafe { self.data.get_unchecked(i).assume_init_read() })
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.alive.end - self.alive.start;
        (n, Some(n))
    }
}
impl<T, const N: usize> DoubleEndedIterator for IntoIter<T, N> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<T> {
        let i = self.alive.next_back()?;
        // SAFETY: as above.
        Some(unsafe { self.data.get_unchecked(i).assume_init_read() })
    }
}
impl<T, const N: usize> ExactSizeIterator for IntoIter<T, N> {}
impl<T, const N: usize> Drop for IntoIter<T, N> {
    #[inline(always)]
    fn drop(&mut self) {
        if crate::mem::needs_drop::<T>() {
            // SAFETY: the alive elements are initialised; `alive` lies within `0..N`.
            unsafe {
                ptr::drop_in_place(
                    self.data
                        .get_unchecked_mut(self.alive.start..self.alive.end)
                        as *mut [MaybeUninit<T>] as *mut [T],
                )
            };
        }
    }
}
impl<T: Clone, const N: usize> Clone for IntoIter<T, N> {
    fn clone(&self) -> Self {
        let mut new = IntoIter {
            data: MaybeUninit::uninit_array(),
            alive: self.alive.start..self.alive.start,
        };
        let mut i = self.alive.start;
        while i < self.alive.end {
            // SAFETY: alive elements are initialised.
            new.data[i].write(unsafe { self.data[i].assume_init_ref() }.clone());
            new.alive.end = i + 1;
            i += 1;
        }
        new
    }
}

/// A slice that was not `N` long.
#[derive(Clone, Copy)]
pub struct TryFromSliceError(());

impl<'a, T, const N: usize> TryFrom<&'a [T]> for &'a [T; N] {
    type Error = TryFromSliceError;
    #[inline(always)]
    fn try_from(slice: &'a [T]) -> Result<&'a [T; N], TryFromSliceError> {
        if slice.len() == N {
            // SAFETY: `N` elements.
            Ok(unsafe { &*(slice.as_ptr() as *const [T; N]) })
        } else {
            Err(TryFromSliceError(()))
        }
    }
}
impl<'a, T, const N: usize> TryFrom<&'a mut [T]> for &'a mut [T; N] {
    type Error = TryFromSliceError;
    #[inline(always)]
    fn try_from(slice: &'a mut [T]) -> Result<&'a mut [T; N], TryFromSliceError> {
        if slice.len() == N {
            // SAFETY: `N` elements.
            Ok(unsafe { &mut *(slice.as_mut_ptr() as *mut [T; N]) })
        } else {
            Err(TryFromSliceError(()))
        }
    }
}
impl<T: Copy, const N: usize> TryFrom<&[T]> for [T; N] {
    type Error = TryFromSliceError;
    #[inline(always)]
    fn try_from(slice: &[T]) -> Result<[T; N], TryFromSliceError> {
        if slice.len() == N {
            // SAFETY: `N` elements; `Copy`, so a read is a copy.
            Ok(unsafe { ptr::read_unaligned(slice.as_ptr() as *const [T; N]) })
        } else {
            Err(TryFromSliceError(()))
        }
    }
}
impl<T: Copy, const N: usize> TryFrom<&mut [T]> for [T; N] {
    type Error = TryFromSliceError;
    #[inline(always)]
    fn try_from(slice: &mut [T]) -> Result<[T; N], TryFromSliceError> {
        <[T; N]>::try_from(&*slice)
    }
}
