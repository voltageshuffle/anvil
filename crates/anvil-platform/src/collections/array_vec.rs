//! [`ArrayVec`]: up to `N` elements stored inline, never on the heap. For lists with a hard bound from the code or
//! the data format (equip slots, affix fields, light slots): the bound is part of the type, and the list lives
//! where its owner does (in a component, on the stack). Exceeding `N` is a bug: it is checked in debug builds only.
//! Values from untrusted bytes go through [`ArrayVec::try_push`].

use crate::vec::range_of;
use core::hash::{Hash, Hasher};
use core::mem::MaybeUninit;
use core::ops::{Deref, DerefMut, RangeBounds};
use core::{ptr, slice};

/// Up to `N` elements, inline.
pub struct ArrayVec<T, const N: usize> {
    len: u32,
    buf: [MaybeUninit<T>; N],
}

impl<T, const N: usize> ArrayVec<T, N> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            len: 0,
            buf: [const { MaybeUninit::uninit() }; N],
        }
    }

    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub const fn is_full(&self) -> bool {
        self.len as usize == N
    }

    #[inline]
    pub const fn capacity(&self) -> usize {
        N
    }

    #[inline]
    pub const fn as_slice(&self) -> &[T] {
        // SAFETY: `len` initialised elements.
        unsafe { slice::from_raw_parts(self.buf.as_ptr().cast(), self.len as usize) }
    }

    #[inline]
    pub const fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `len` initialised elements, borrowed uniquely.
        unsafe { slice::from_raw_parts_mut(self.buf.as_mut_ptr().cast(), self.len as usize) }
    }

    /// Appends `x`; the list is not full.
    #[inline]
    pub fn push(&mut self, x: T) {
        debug_assert!(!self.is_full());
        // SAFETY: below capacity by the caller's bound.
        unsafe { self.buf.get_unchecked_mut(self.len as usize).write(x) };
        self.len += 1;
    }

    /// Appends `x`, or hands it back when full.
    #[inline]
    pub fn try_push(&mut self, x: T) -> Result<(), T> {
        if self.is_full() {
            return Err(x);
        }
        self.push(x);
        Ok(())
    }

    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: the former last element, now outside the length.
        Some(unsafe { self.buf.get_unchecked(self.len as usize).assume_init_read() })
    }

    /// Inserts at `i` (<= len), shifting the rest up; the list is not full.
    pub fn insert(&mut self, i: usize, x: T) {
        let len = self.len as usize;
        assert!(i <= len);
        debug_assert!(!self.is_full());
        // SAFETY: room for one more; the shifted range is in bounds.
        unsafe {
            let p = self.buf.as_mut_ptr().cast::<T>().add(i);
            ptr::copy(p, p.add(1), len - i);
            p.write(x);
        }
        self.len += 1;
    }

    /// Removes and returns element `i`, shifting the rest down.
    pub fn remove(&mut self, i: usize) -> T {
        let len = self.len as usize;
        assert!(i < len);
        // SAFETY: `i` is in bounds; read once, then overwritten by the shift.
        unsafe {
            let p = self.buf.as_mut_ptr().cast::<T>().add(i);
            let x = p.read();
            ptr::copy(p.add(1), p, len - i - 1);
            self.len -= 1;
            x
        }
    }

    /// Removes element `i`, moving the last one into its place.
    #[inline]
    pub fn swap_remove(&mut self, i: usize) -> T {
        let len = self.len as usize;
        assert!(i < len);
        // SAFETY: `i` and the last element are in bounds.
        unsafe {
            let p = self.buf.as_mut_ptr().cast::<T>();
            let x = p.add(i).read();
            ptr::copy(p.add(len - 1), p.add(i), 1);
            self.len -= 1;
            x
        }
    }

    #[inline]
    pub fn truncate(&mut self, n: usize) {
        if n >= self.len as usize {
            return;
        }
        let tail = self.len as usize - n;
        self.len = n as u32;
        // SAFETY: the tail is initialised and now outside the length.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.buf.as_mut_ptr().cast::<T>().add(n),
                tail,
            ))
        };
    }

    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Keeps the elements `f` accepts, in order.
    pub fn retain(&mut self, mut f: impl FnMut(&mut T) -> bool) {
        let len = self.len as usize;
        let p = self.buf.as_mut_ptr().cast::<T>();
        let mut w = 0;
        // SAFETY: every index is in bounds; a rejected element is dropped once, a kept one moved once.
        unsafe {
            for r in 0..len {
                let e = p.add(r);
                if f(&mut *e) {
                    if r != w {
                        ptr::copy_nonoverlapping(e, p.add(w), 1);
                    }
                    w += 1;
                } else {
                    ptr::drop_in_place(e);
                }
            }
        }
        self.len = w as u32;
    }

    /// Removes the elements in `r` (dropping them), closing the gap.
    pub fn remove_range(&mut self, r: impl RangeBounds<usize>) {
        let len = self.len as usize;
        let (start, end) = range_of(r, len);
        // SAFETY: the range is initialised; dropped once, then the tail moves down over it.
        unsafe {
            let p = self.buf.as_mut_ptr().cast::<T>();
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(p.add(start), end - start));
            ptr::copy(p.add(end), p.add(start), len - end);
        }
        self.len -= (end - start) as u32;
    }
}

impl<T: Clone, const N: usize> ArrayVec<T, N> {
    /// Appends clones of `s`; they fit.
    pub fn extend_from_slice(&mut self, s: &[T]) {
        debug_assert!(self.len() + s.len() <= N);
        for x in s {
            self.push(x.clone());
        }
    }
}

impl<T, const N: usize> Drop for ArrayVec<T, N> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `len` initialised elements.
        unsafe { ptr::drop_in_place(self.as_mut_slice()) };
    }
}

impl<T, const N: usize> Deref for ArrayVec<T, N> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T, const N: usize> DerefMut for ArrayVec<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T, const N: usize> Default for ArrayVec<T, N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone, const N: usize> Clone for ArrayVec<T, N> {
    #[inline]
    fn clone(&self) -> Self {
        let mut v = Self::new();
        v.extend_from_slice(self);
        v
    }
}

impl<T: PartialEq, const N: usize> PartialEq for ArrayVec<T, N> {
    #[inline]
    fn eq(&self, o: &Self) -> bool {
        self.as_slice() == o.as_slice()
    }
}

impl<T: PartialEq, const N: usize> PartialEq<[T]> for ArrayVec<T, N> {
    #[inline]
    fn eq(&self, o: &[T]) -> bool {
        self.as_slice() == o
    }
}

impl<T: Eq, const N: usize> Eq for ArrayVec<T, N> {}

impl<T: Hash, const N: usize> Hash for ArrayVec<T, N> {
    #[inline]
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.as_slice().hash(h);
    }
}

impl<T, const N: usize> Extend<T> for ArrayVec<T, N> {
    #[inline]
    fn extend<I: IntoIterator<Item = T>>(&mut self, it: I) {
        it.into_iter().for_each(|x| self.push(x));
    }
}

impl<'a, T: Copy + 'a, const N: usize> Extend<&'a T> for ArrayVec<T, N> {
    #[inline]
    fn extend<I: IntoIterator<Item = &'a T>>(&mut self, it: I) {
        it.into_iter().for_each(|&x| self.push(x));
    }
}

impl<T, const N: usize> FromIterator<T> for ArrayVec<T, N> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        let mut v = Self::new();
        v.extend(it);
        v
    }
}

impl<T: Clone, const N: usize> From<&[T]> for ArrayVec<T, N> {
    #[inline]
    fn from(s: &[T]) -> Self {
        let mut v = Self::new();
        v.extend_from_slice(s);
        v
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a ArrayVec<T, N> {
    type Item = &'a T;
    type IntoIter = slice::Iter<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T, const N: usize> IntoIterator for &'a mut ArrayVec<T, N> {
    type Item = &'a mut T;
    type IntoIter = slice::IterMut<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T, const N: usize> IntoIterator for ArrayVec<T, N> {
    type Item = T;
    type IntoIter = IntoIter<T, N>;
    #[inline]
    fn into_iter(self) -> IntoIter<T, N> {
        let v = core::mem::ManuallyDrop::new(self);
        // SAFETY: the buffer moves out whole; the iterator owns elements `0..len`.
        IntoIter {
            idx: 0,
            end: v.len,
            buf: unsafe { ptr::read(&v.buf) },
        }
    }
}

/// An [`ArrayVec`]'s elements by value.
pub struct IntoIter<T, const N: usize> {
    idx: u32,
    end: u32,
    buf: [MaybeUninit<T>; N],
}

impl<T, const N: usize> Iterator for IntoIter<T, N> {
    type Item = T;
    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.idx == self.end {
            return None;
        }
        // SAFETY: `idx < end`: initialised, read once.
        let x = unsafe { self.buf.get_unchecked(self.idx as usize).assume_init_read() };
        self.idx += 1;
        Some(x)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = (self.end - self.idx) as usize;
        (n, Some(n))
    }
}

impl<T, const N: usize> DoubleEndedIterator for IntoIter<T, N> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        if self.idx == self.end {
            return None;
        }
        self.end -= 1;
        // SAFETY: the former last remaining element, read once.
        Some(unsafe { self.buf.get_unchecked(self.end as usize).assume_init_read() })
    }
}

impl<T, const N: usize> ExactSizeIterator for IntoIter<T, N> {}

impl<T, const N: usize> Drop for IntoIter<T, N> {
    fn drop(&mut self) {
        // SAFETY: `idx..end` are initialised.
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.buf.as_mut_ptr().cast::<T>().add(self.idx as usize),
                (self.end - self.idx) as usize,
            ))
        };
    }
}
