//! [`Deque`]: a growable ring buffer (push and pop at both ends), in place of `alloc`'s `VecDeque`. Capacity is a
//! power of two, so wrapping is a mask; head and length are `u32` (24 bytes). For FIFO queues with no hard bound;
//! a bounded one is an [`ArrayVec`](super::ArrayVec) (shifted) or a fixed ring at its owner.

use crate::heap;
use core::alloc::Layout;
use core::iter::Chain;
use core::marker::PhantomData;
use core::mem::size_of;
use core::ops::{Index, IndexMut};
use core::ptr::{self, NonNull};
use core::slice;

/// A ring buffer on the engine heap.
pub struct Deque<T> {
    ptr: NonNull<T>,
    head: u32,
    len: u32,
    cap: u32,
    _own: PhantomData<T>,
}

// SAFETY: a `Deque` owns its elements.
unsafe impl<T: Send> Send for Deque<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for Deque<T> {}

/// The elements front to back.
pub type Iter<'a, T> = Chain<slice::Iter<'a, T>, slice::Iter<'a, T>>;
/// The elements front to back, mutably.
pub type IterMut<'a, T> = Chain<slice::IterMut<'a, T>, slice::IterMut<'a, T>>;

impl<T> Deque<T> {
    #[inline]
    pub const fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            head: 0,
            len: 0,
            cap: if size_of::<T>() == 0 { 1 << 31 } else { 0 },
            _own: PhantomData,
        }
    }

    pub fn with_capacity(n: usize) -> Self {
        let mut d = Self::new();
        if n != 0 && size_of::<T>() != 0 {
            d.grow_to(n.next_power_of_two());
        }
        d
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.cap as usize
    }

    /// The physical slot of logical index `i` (< cap).
    #[inline]
    fn slot(&self, i: u32) -> *mut T {
        // SAFETY: masked into the buffer.
        unsafe {
            self.ptr
                .as_ptr()
                .add(((self.head + i) & (self.cap - 1)) as usize)
        }
    }

    /// Reallocates to `cap` (a power of two > len), unwrapping the ring to start at 0.
    #[cold]
    #[inline(never)]
    fn grow_to(&mut self, cap: usize) {
        if cap > 1 << 31 {
            heap::oom();
        }
        let l = Layout::array::<T>(cap).unwrap_or_else(|_| heap::oom());
        // SAFETY: a non-zero layout; the old elements move in order and the old block is freed with its layout.
        unsafe {
            let p = heap::alloc(l).cast::<T>();
            let (a, b) = self.as_slices();
            ptr::copy_nonoverlapping(a.as_ptr(), p, a.len());
            ptr::copy_nonoverlapping(b.as_ptr(), p.add(a.len()), b.len());
            if self.cap != 0 {
                heap::dealloc(
                    self.ptr.as_ptr().cast(),
                    Layout::array::<T>(self.cap as usize).unwrap_unchecked(),
                );
            }
            self.ptr = NonNull::new_unchecked(p);
        }
        self.head = 0;
        self.cap = cap as u32;
    }

    #[inline]
    fn grow_one(&mut self) {
        if self.len == self.cap {
            self.grow_to((self.cap as usize * 2).max(4));
        }
    }

    /// Room for `additional` more elements.
    pub fn reserve(&mut self, additional: usize) {
        let need = self.len as usize + additional;
        if need > self.cap as usize {
            self.grow_to(need.next_power_of_two());
        }
    }

    #[inline]
    pub fn push_back(&mut self, x: T) {
        self.grow_one();
        // SAFETY: a free slot past the back.
        unsafe { self.slot(self.len).write(x) };
        self.len += 1;
    }

    #[inline]
    pub fn push_front(&mut self, x: T) {
        self.grow_one();
        self.head = self.head.wrapping_sub(1) & (self.cap - 1);
        // SAFETY: the free slot before the old front.
        unsafe { self.slot(0).write(x) };
        self.len += 1;
    }

    #[inline]
    pub fn pop_front(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        // SAFETY: the front is initialised; it leaves the ring.
        let x = unsafe { self.slot(0).read() };
        self.head = (self.head + 1) & (self.cap - 1);
        self.len -= 1;
        Some(x)
    }

    #[inline]
    pub fn pop_back(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: the former back, now outside the ring.
        Some(unsafe { self.slot(self.len).read() })
    }

    #[inline]
    pub fn get(&self, i: usize) -> Option<&T> {
        // SAFETY: in range.
        (i < self.len as usize).then(|| unsafe { &*self.slot(i as u32) })
    }

    #[inline]
    pub fn get_mut(&mut self, i: usize) -> Option<&mut T> {
        // SAFETY: in range, borrowed uniquely.
        (i < self.len as usize).then(|| unsafe { &mut *self.slot(i as u32) })
    }

    #[inline]
    pub fn front(&self) -> Option<&T> {
        self.get(0)
    }

    #[inline]
    pub fn back(&self) -> Option<&T> {
        self.len.checked_sub(1).and_then(|i| self.get(i as usize))
    }

    /// The elements as the ring's two contiguous runs, front first.
    #[inline]
    fn as_slices(&self) -> (&[T], &[T]) {
        let first = self.len.min(self.cap - self.head);
        // SAFETY: both runs are initialised.
        unsafe {
            (
                slice::from_raw_parts(self.ptr.as_ptr().add(self.head as usize), first as usize),
                slice::from_raw_parts(self.ptr.as_ptr(), (self.len - first) as usize),
            )
        }
    }

    /// [`Deque::as_slices`], mutably.
    #[inline]
    fn as_mut_slices(&mut self) -> (&mut [T], &mut [T]) {
        let first = self.len.min(self.cap - self.head);
        // SAFETY: both runs are initialised and disjoint.
        unsafe {
            (
                slice::from_raw_parts_mut(
                    self.ptr.as_ptr().add(self.head as usize),
                    first as usize,
                ),
                slice::from_raw_parts_mut(self.ptr.as_ptr(), (self.len - first) as usize),
            )
        }
    }

    #[inline]
    pub fn iter(&self) -> Iter<'_, T> {
        let (a, b) = self.as_slices();
        a.iter().chain(b)
    }

    #[inline]
    pub fn iter_mut(&mut self) -> IterMut<'_, T> {
        let (a, b) = self.as_mut_slices();
        a.iter_mut().chain(b)
    }

    pub fn contains(&self, x: &T) -> bool
    where
        T: PartialEq,
    {
        let (a, b) = self.as_slices();
        a.contains(x) || b.contains(x)
    }

    /// Drops the elements from `n` on (from the back).
    pub fn truncate(&mut self, n: usize) {
        while self.len as usize > n {
            drop(self.pop_back());
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        let (a, b) = self.as_mut_slices();
        // SAFETY: both runs are initialised; the ring forgets them.
        unsafe {
            ptr::drop_in_place(a);
            ptr::drop_in_place(b);
        }
        self.head = 0;
        self.len = 0;
    }

    /// Keeps the elements `f` accepts, in order.
    pub fn retain_mut(&mut self, mut f: impl FnMut(&mut T) -> bool) {
        let len = self.len;
        let mut w = 0;
        // SAFETY: logical indices below `len` are initialised; a rejected element drops once, a kept one moves once.
        unsafe {
            for r in 0..len {
                let e = self.slot(r);
                if f(&mut *e) {
                    if r != w {
                        ptr::copy_nonoverlapping(e, self.slot(w), 1);
                    }
                    w += 1;
                } else {
                    ptr::drop_in_place(e);
                }
            }
        }
        self.len = w;
    }

    #[inline]
    pub fn retain(&mut self, mut f: impl FnMut(&T) -> bool) {
        self.retain_mut(|x| f(x));
    }

    /// Removes and returns element `i`, closing the gap.
    pub fn remove(&mut self, i: usize) -> Option<T> {
        if i >= self.len as usize {
            return None;
        }
        // SAFETY: `i` is initialised; read once, then the later elements shift down over it.
        unsafe {
            let x = self.slot(i as u32).read();
            for j in i as u32..self.len - 1 {
                ptr::copy_nonoverlapping(self.slot(j + 1), self.slot(j), 1);
            }
            self.len -= 1;
            Some(x)
        }
    }

    /// Removes every element front to back.
    pub fn drain(&mut self) -> Drain<'_, T> {
        Drain { d: self }
    }
}

impl<T> Drop for Deque<T> {
    fn drop(&mut self) {
        self.clear();
        if size_of::<T>() != 0 && self.cap != 0 {
            // SAFETY: the block of this capacity.
            unsafe {
                heap::dealloc(
                    self.ptr.as_ptr().cast(),
                    Layout::array::<T>(self.cap as usize).unwrap_unchecked(),
                )
            };
        }
    }
}

/// [`Deque::drain`]'s iterator: pops from the front; what it does not yield drops with it.
pub struct Drain<'a, T> {
    d: &'a mut Deque<T>,
}

impl<T> Iterator for Drain<'_, T> {
    type Item = T;
    #[inline]
    fn next(&mut self) -> Option<T> {
        self.d.pop_front()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.d.len(), Some(self.d.len()))
    }
}

impl<T> DoubleEndedIterator for Drain<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        self.d.pop_back()
    }
}

impl<T> Drop for Drain<'_, T> {
    fn drop(&mut self) {
        self.d.clear();
    }
}

impl<T> Default for Deque<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Clone> Clone for Deque<T> {
    fn clone(&self) -> Self {
        self.iter().cloned().collect()
    }
}

impl<T: PartialEq> PartialEq for Deque<T> {
    fn eq(&self, o: &Self) -> bool {
        self.len == o.len && self.iter().eq(o.iter())
    }
}

impl<T: Eq> Eq for Deque<T> {}

impl<T> Index<usize> for Deque<T> {
    type Output = T;
    #[inline]
    fn index(&self, i: usize) -> &T {
        self.get(i).expect("Deque index out of range")
    }
}

impl<T> IndexMut<usize> for Deque<T> {
    #[inline]
    fn index_mut(&mut self, i: usize) -> &mut T {
        self.get_mut(i).expect("Deque index out of range")
    }
}

impl<T> Extend<T> for Deque<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, it: I) {
        let it = it.into_iter();
        self.reserve(it.size_hint().0);
        it.for_each(|x| self.push_back(x));
    }
}

impl<T> FromIterator<T> for Deque<T> {
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        let mut d = Self::new();
        d.extend(it);
        d
    }
}

impl<'a, T> IntoIterator for &'a Deque<T> {
    type Item = &'a T;
    type IntoIter = Iter<'a, T>;
    #[inline]
    fn into_iter(self) -> Iter<'a, T> {
        self.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut Deque<T> {
    type Item = &'a mut T;
    type IntoIter = IterMut<'a, T>;
    #[inline]
    fn into_iter(self) -> IterMut<'a, T> {
        self.iter_mut()
    }
}

/// A [`Deque`]'s elements by value, front to back.
pub struct IntoIter<T>(Deque<T>);

impl<T> Iterator for IntoIter<T> {
    type Item = T;
    #[inline]
    fn next(&mut self) -> Option<T> {
        self.0.pop_front()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.0.len(), Some(self.0.len()))
    }
}

impl<T> DoubleEndedIterator for IntoIter<T> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        self.0.pop_back()
    }
}

impl<T> IntoIterator for Deque<T> {
    type Item = T;
    type IntoIter = IntoIter<T>;
    #[inline]
    fn into_iter(self) -> IntoIter<T> {
        IntoIter(self)
    }
}
