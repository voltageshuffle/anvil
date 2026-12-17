//! [`BinaryHeap`]: a max-heap over a [`Vec`], in place of `alloc`'s. Push sifts up; pop moves the last element to
//! the root and sifts it down, each moving the displaced elements one step and writing the carried element once.
//! Wrap keys in `core::cmp::Reverse` for a min-heap.

use crate::vec::Vec;
use core::mem::ManuallyDrop;
use core::ptr;

/// A max-heap on the engine heap.
#[derive(Clone)]
pub struct BinaryHeap<T> {
    v: Vec<T>,
}

impl<T: Ord> BinaryHeap<T> {
    #[inline]
    pub const fn new() -> Self {
        Self { v: Vec::new() }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.v.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.v.is_empty()
    }

    #[inline]
    pub fn clear(&mut self) {
        self.v.clear();
    }

    pub fn push(&mut self, x: T) {
        let mut i = self.v.len();
        self.v.push(x);
        // SAFETY: `i` and every parent index are below the length; the pushed element is held out of the array and
        // written once into the hole the shifted parents leave (panics abort, so no hole guard).
        unsafe {
            let p = self.v.as_mut_ptr();
            let x = ManuallyDrop::new(p.add(i).read());
            while i > 0 {
                let parent = (i - 1) / 2;
                if *x <= *p.add(parent) {
                    break;
                }
                ptr::copy_nonoverlapping(p.add(parent), p.add(i), 1);
                i = parent;
            }
            ptr::copy_nonoverlapping(&*x, p.add(i), 1);
        }
    }

    /// Removes the greatest element.
    pub fn pop(&mut self) -> Option<T> {
        let last = self.v.pop()?;
        let len = self.v.len();
        if len == 0 {
            return Some(last);
        }
        // SAFETY: indices stay below `len`; the root leaves the array and `last` is written once into the hole
        // the shifted children leave.
        unsafe {
            let p = self.v.as_mut_ptr();
            let top = p.read();
            let x = ManuallyDrop::new(last);
            let mut i = 0;
            loop {
                let l = 2 * i + 1;
                if l >= len {
                    break;
                }
                let c = if l + 1 < len && *p.add(l + 1) > *p.add(l) {
                    l + 1
                } else {
                    l
                };
                if *p.add(c) <= *x {
                    break;
                }
                ptr::copy_nonoverlapping(p.add(c), p.add(i), 1);
                i = c;
            }
            ptr::copy_nonoverlapping(&*x, p.add(i), 1);
            Some(top)
        }
    }
}

impl<T: Ord> Default for BinaryHeap<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}
