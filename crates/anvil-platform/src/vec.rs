//! [`Vec`]: the engine's growable array, in place of `alloc`'s. 16 bytes (pointer, `u32` length, `u32`
//! capacity) instead of 24: no buffer the engine or game holds reaches 2^32 elements, and growth past it aborts.
//! It also serves where `alloc` code used `Box<[T]>`: the same 16 bytes, so there is one owned-slice type.
//!
//! It calls [`crate::heap`] directly. Growth doubles (at least 8 elements of 1 byte, 4 up to 1 KiB, else 1);
//! within one size class a reallocation is free. Panics abort (there is no unwinding), so no operation carries a
//! drop guard for a panicking `Clone` or closure. Zero-sized elements never allocate.
//!
//! `vec![x; n]` of a zero integer, float or `false` takes zeroed memory (large blocks are fresh pages: no clear).

use crate::heap;
use core::alloc::Layout;
use core::borrow::{Borrow, BorrowMut};
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::mem::{ManuallyDrop, MaybeUninit, size_of};
use core::ops::{Bound, Deref, DerefMut, RangeBounds};
use core::ptr::{self, NonNull};
use core::{cmp, slice};

/// A growable array on the engine heap (`u32` length and capacity).
pub struct Vec<T> {
    ptr: NonNull<T>,
    len: u32,
    cap: u32,
    _own: PhantomData<T>,
}

// SAFETY: a `Vec` owns its elements like `[T]` does.
unsafe impl<T: Send> Send for Vec<T> {}
// SAFETY: as above.
unsafe impl<T: Sync> Sync for Vec<T> {}

const fn zst<T>() -> bool {
    size_of::<T>() == 0
}

/// The start and end a range selects in `0..len`; out of range panics.
#[inline]
pub(crate) fn range_of(r: impl RangeBounds<usize>, len: usize) -> (usize, usize) {
    let start = match r.start_bound() {
        Bound::Included(&s) => s,
        Bound::Excluded(&s) => s + 1,
        Bound::Unbounded => 0,
    };
    let end = match r.end_bound() {
        Bound::Included(&e) => e + 1,
        Bound::Excluded(&e) => e,
        Bound::Unbounded => len,
    };
    assert!(start <= end && end <= len);
    (start, end)
}

impl<T> Vec<T> {
    /// An empty vector; allocates nothing.
    #[inline]
    pub const fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: if zst::<T>() { u32::MAX } else { 0 },
            _own: PhantomData,
        }
    }

    /// An empty vector with room for `n` elements.
    #[inline]
    pub fn with_capacity(n: usize) -> Self {
        let mut v = Self::new();
        if n != 0 && !zst::<T>() {
            v.set_cap(n);
        }
        v
    }

    /// `n` elements of all-zero bytes.
    ///
    /// # Safety
    /// All-zero bytes are a valid `T`.
    #[inline]
    pub unsafe fn zeroed(n: usize) -> Self {
        let mut v = Self::new();
        if n == 0 {
            return v;
        }
        let n32 = cap32(n);
        if !zst::<T>() {
            // SAFETY: a non-zero layout; zero bytes are valid `T`s by the caller.
            v.ptr = unsafe { NonNull::new_unchecked(heap::alloc_zeroed(layout::<T>(n)).cast()) };
            v.cap = n32;
        }
        v.len = n32;
        v
    }

    /// Takes ownership of a buffer from [`Vec::into_raw_parts`] (or a `heap` block of `cap` elements).
    ///
    /// # Safety
    /// `ptr` holds `len` initialised elements in a block of `cap` elements of this element's layout.
    #[inline]
    pub unsafe fn from_raw_parts(ptr: *mut T, len: usize, cap: usize) -> Self {
        debug_assert!(len <= cap && cap <= u32::MAX as usize);
        // SAFETY: by the caller.
        Self {
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            len: len as u32,
            cap: cap as u32,
            _own: PhantomData,
        }
    }

    /// The buffer, length and capacity; the caller frees it (or rebuilds the vector with
    /// [`Vec::from_raw_parts`]).
    #[inline]
    pub fn into_raw_parts(self) -> (*mut T, usize, usize) {
        let v = ManuallyDrop::new(self);
        (v.ptr.as_ptr(), v.len as usize, v.cap as usize)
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
    pub const fn capacity(&self) -> usize {
        self.cap as usize
    }

    #[inline]
    pub const fn as_ptr(&self) -> *const T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub const fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr.as_ptr()
    }

    #[inline]
    pub const fn as_slice(&self) -> &[T] {
        // SAFETY: `len` initialised elements.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len as usize) }
    }

    #[inline]
    pub const fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `len` initialised elements, borrowed uniquely.
        unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len as usize) }
    }

    /// Sets the length without touching the elements.
    ///
    /// # Safety
    /// `n <= capacity()`; the first `n` elements are initialised.
    #[inline]
    pub unsafe fn set_len(&mut self, n: usize) {
        debug_assert!(n <= self.cap as usize);
        self.len = n as u32;
    }

    /// The uninitialised room after the elements.
    #[inline]
    pub fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<T>] {
        // SAFETY: the capacity's tail, borrowed uniquely.
        unsafe {
            slice::from_raw_parts_mut(
                self.ptr.as_ptr().add(self.len as usize).cast(),
                (self.cap - self.len) as usize,
            )
        }
    }

    /// Reallocates to exactly `cap` (>= len, > 0) elements.
    #[inline(never)]
    fn set_cap(&mut self, cap: usize) {
        debug_assert!(!zst::<T>() && cap >= self.len as usize && cap != 0);
        let c = cap32(cap);
        // SAFETY: a non-zero layout; an existing block has the old capacity's layout.
        let p = unsafe {
            if self.cap == 0 {
                heap::alloc(layout::<T>(cap))
            } else {
                heap::realloc(
                    self.ptr.as_ptr().cast(),
                    layout::<T>(self.cap as usize),
                    cap * size_of::<T>(),
                )
            }
        };
        // SAFETY: the heap never returns null.
        self.ptr = unsafe { NonNull::new_unchecked(p.cast()) };
        self.cap = c;
    }

    /// Grows to hold at least `need` elements.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, need: usize) {
        if zst::<T>() {
            heap::oom();
        }
        let min = if size_of::<T>() == 1 {
            8
        } else if size_of::<T>() <= 1024 {
            4
        } else {
            1
        };
        let cap = cmp::max(cmp::max(self.cap as usize * 2, need), min).min(u32::MAX as usize);
        self.set_cap(cmp::max(cap, need));
    }

    /// Room for `additional` more elements.
    #[inline]
    pub fn reserve(&mut self, additional: usize) {
        if ((self.cap - self.len) as usize) < additional {
            self.grow(self.len as usize + additional);
        }
    }

    /// Room for exactly `additional` more elements if it lacks it.
    #[inline]
    pub fn reserve_exact(&mut self, additional: usize) {
        if ((self.cap - self.len) as usize) < additional {
            self.set_cap(self.len as usize + additional);
        }
    }

    /// Gives back the capacity past the length.
    pub fn shrink_to_fit(&mut self) {
        if zst::<T>() || self.cap == self.len {
            return;
        }
        if self.len == 0 {
            // SAFETY: the block of this capacity.
            unsafe { heap::dealloc(self.ptr.as_ptr().cast(), layout::<T>(self.cap as usize)) };
            self.ptr = NonNull::dangling();
            self.cap = 0;
        } else {
            self.set_cap(self.len as usize);
        }
    }

    #[inline]
    pub fn push(&mut self, x: T) {
        if self.len == self.cap {
            self.grow(self.len as usize + 1);
        }
        // SAFETY: room for one more.
        unsafe { self.ptr.as_ptr().add(self.len as usize).write(x) };
        self.len += 1;
    }

    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        // SAFETY: the former last element, now outside the length.
        Some(unsafe { self.ptr.as_ptr().add(self.len as usize).read() })
    }

    /// Inserts at `i` (<= len), shifting the rest up.
    pub fn insert(&mut self, i: usize, x: T) {
        let len = self.len as usize;
        assert!(i <= len);
        self.reserve(1);
        // SAFETY: room for one more; the shifted range is in bounds.
        unsafe {
            let p = self.ptr.as_ptr().add(i);
            ptr::copy(p, p.add(1), len - i);
            p.write(x);
        }
        self.len += 1;
    }

    /// Removes and returns element `i`, shifting the rest down.
    pub fn remove(&mut self, i: usize) -> T {
        let len = self.len as usize;
        assert!(i < len);
        // SAFETY: `i` is in bounds; the element is read once, then overwritten by the shift.
        unsafe {
            let p = self.ptr.as_ptr().add(i);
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
            let p = self.ptr.as_ptr();
            let x = p.add(i).read();
            ptr::copy(p.add(len - 1), p.add(i), 1);
            self.len -= 1;
            x
        }
    }

    /// Drops the elements from `n` on.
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
                self.ptr.as_ptr().add(n),
                tail,
            ))
        };
    }

    #[inline]
    pub fn clear(&mut self) {
        self.truncate(0);
    }

    /// Keeps the elements `f` accepts, in order.
    #[inline]
    pub fn retain(&mut self, mut f: impl FnMut(&T) -> bool) {
        self.retain_mut(|x| f(x));
    }

    /// Keeps the elements `f` accepts, in order; `f` may change them.
    pub fn retain_mut(&mut self, mut f: impl FnMut(&mut T) -> bool) {
        let len = self.len as usize;
        let p = self.ptr.as_ptr();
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

    /// Removes consecutive elements `same` calls equal (its first argument is the later one).
    pub fn dedup_by(&mut self, mut same: impl FnMut(&mut T, &mut T) -> bool) {
        let len = self.len as usize;
        if len < 2 {
            return;
        }
        let p = self.ptr.as_ptr();
        let mut w = 1;
        // SAFETY: every index is in bounds; a duplicate is dropped once, a kept element moved once.
        unsafe {
            for r in 1..len {
                if same(&mut *p.add(r), &mut *p.add(w - 1)) {
                    ptr::drop_in_place(p.add(r));
                } else {
                    if r != w {
                        ptr::copy_nonoverlapping(p.add(r), p.add(w), 1);
                    }
                    w += 1;
                }
            }
        }
        self.len = w as u32;
    }

    #[inline]
    pub fn dedup_by_key<K: PartialEq>(&mut self, mut key: impl FnMut(&mut T) -> K) {
        self.dedup_by(|a, b| key(a) == key(b));
    }

    /// Moves `other`'s elements to the end, leaving it empty.
    pub fn append(&mut self, other: &mut Self) {
        let n = other.len as usize;
        self.reserve(n);
        // SAFETY: room for `n`; `other`'s elements move and it forgets them.
        unsafe {
            ptr::copy_nonoverlapping(
                other.ptr.as_ptr(),
                self.ptr.as_ptr().add(self.len as usize),
                n,
            );
            other.len = 0;
        }
        self.len += n as u32;
    }

    /// Splits off the elements from `at` into a new vector.
    pub fn split_off(&mut self, at: usize) -> Self {
        let len = self.len as usize;
        assert!(at <= len);
        let n = len - at;
        let mut out = Self::with_capacity(n);
        // SAFETY: the tail moves to `out`, which has room for it.
        unsafe {
            ptr::copy_nonoverlapping(self.ptr.as_ptr().add(at), out.ptr.as_ptr(), n);
            out.len = n as u32;
        }
        self.len = at as u32;
        out
    }

    /// Resizes to `n`, filling new slots with `f()`.
    pub fn resize_with(&mut self, n: usize, mut f: impl FnMut() -> T) {
        let len = self.len as usize;
        if n <= len {
            self.truncate(n);
            return;
        }
        self.reserve(n - len);
        // SAFETY: room for `n`; each slot is written once before the length covers it.
        unsafe {
            let p = self.ptr.as_ptr();
            for i in len..n {
                p.add(i).write(f());
            }
        }
        self.len = n as u32;
    }

    /// Removes the elements in `r`; the returned iterator yields them, and the rest close the gap when it drops.
    pub fn drain(&mut self, r: impl RangeBounds<usize>) -> Drain<'_, T> {
        let len = self.len as usize;
        let (start, end) = range_of(r, len);
        // The vector forgets the drained elements and the tail until the drain drops.
        self.len = start as u32;
        Drain {
            vec: NonNull::from(self),
            idx: start as u32,
            end: end as u32,
            tail: end as u32,
            tail_len: (len - end) as u32,
            _l: PhantomData,
        }
    }

    /// Leaks the buffer as a `'static` slice.
    pub fn leak(self) -> &'static mut [T] {
        let v = ManuallyDrop::new(self);
        // SAFETY: the elements live forever; nothing frees the buffer.
        unsafe { slice::from_raw_parts_mut(v.ptr.as_ptr(), v.len as usize) }
    }

    /// Builds from an array, moving its elements.
    #[inline]
    pub fn from_array<const N: usize>(a: [T; N]) -> Self {
        let mut v = Self::with_capacity(N);
        let a = ManuallyDrop::new(a);
        // SAFETY: room for `N`; the array's elements move and it forgets them.
        unsafe {
            ptr::copy_nonoverlapping(a.as_ptr(), v.ptr.as_ptr(), N);
        }
        v.len = N as u32;
        v
    }
}

impl<T: Clone> Vec<T> {
    /// Appends clones of `s`'s elements (a copy for `Copy` elements).
    #[inline]
    pub fn extend_from_slice(&mut self, s: &[T]) {
        self.reserve(s.len());
        // SAFETY: room for `s.len()` more, each written once before the length covers it.
        unsafe { T::clone_into_raw(s, self.ptr.as_ptr().add(self.len as usize)) };
        self.len += s.len() as u32;
    }

    /// Resizes to `n`, filling new slots with clones of `x`.
    pub fn resize(&mut self, n: usize, x: T) {
        let len = self.len as usize;
        if n <= len {
            self.truncate(n);
            return;
        }
        self.reserve(n - len);
        // SAFETY: room for `n`; each slot is written once before the length covers it.
        unsafe {
            let p = self.ptr.as_ptr();
            for i in len..n - 1 {
                p.add(i).write(x.clone());
            }
            p.add(n - 1).write(x);
        }
        self.len = n as u32;
    }
}

impl<T: PartialEq> Vec<T> {
    /// Removes consecutive equal elements.
    #[inline]
    pub fn dedup(&mut self) {
        self.dedup_by(|a, b| a == b);
    }
}

/// The layout of `n` elements.
#[inline]
fn layout<T>(n: usize) -> Layout {
    // SAFETY: `n <= u32::MAX`, so `n * size` fits `isize` for any element under 2 GiB.
    unsafe { Layout::from_size_align_unchecked(n * size_of::<T>(), align_of::<T>()) }
}

/// `n` as a capacity; past `u32::MAX` aborts.
#[inline]
fn cap32(n: usize) -> u32 {
    if n > u32::MAX as usize {
        heap::oom();
    }
    n as u32
}

/// Clones a slice into raw memory: a plain copy for trivially cloned (`Copy`) elements.
pub(crate) trait CloneIntoRaw: Sized {
    /// # Safety
    /// `dst` has room for `src.len()` elements and does not overlap `src`.
    unsafe fn clone_into_raw(src: &[Self], dst: *mut Self);
}

impl<T: Clone> CloneIntoRaw for T {
    #[inline]
    default unsafe fn clone_into_raw(src: &[T], dst: *mut T) {
        for (i, x) in src.iter().enumerate() {
            // SAFETY: by the caller.
            unsafe { dst.add(i).write(x.clone()) };
        }
    }
}

impl<T: core::clone::TrivialClone> CloneIntoRaw for T {
    #[inline]
    unsafe fn clone_into_raw(src: &[T], dst: *mut T) {
        // SAFETY: by the caller.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
    }
}

/// `vec![x; n]`: zero scalars take zeroed memory.
pub trait FromElem: Sized {
    fn from_elem(x: Self, n: usize) -> Vec<Self>;
}

impl<T: Clone> FromElem for T {
    #[inline]
    default fn from_elem(x: T, n: usize) -> Vec<T> {
        let mut v = Vec::with_capacity(n);
        if n != 0 {
            v.resize(n, x);
        }
        v
    }
}

macro_rules! zero_elem {
    ($($t:ty: $zero:expr),*) => {$(
        impl FromElem for $t {
            #[inline]
            fn from_elem(x: $t, n: usize) -> Vec<$t> {
                #[allow(clippy::redundant_closure_call)]
                if ($zero)(x) {
                    // SAFETY: all-zero bytes are this scalar's zero.
                    unsafe { Vec::zeroed(n) }
                } else {
                    let mut v = Vec::with_capacity(n);
                    v.resize(n, x);
                    v
                }
            }
        }
    )*};
}
zero_elem!(
    u8: |x| x == 0, i8: |x| x == 0, u16: |x| x == 0, i16: |x| x == 0, u32: |x| x == 0, i32: |x| x == 0,
    u64: |x| x == 0, i64: |x| x == 0, usize: |x| x == 0, isize: |x| x == 0, bool: |x| !x,
    f32: |x: f32| x.to_bits() == 0, f64: |x: f64| x.to_bits() == 0
);

/// `vec![]`: empty, the listed elements, or `n` clones of one element.
#[macro_export]
macro_rules! vec {
    () => {
        $crate::vec::Vec::new()
    };
    ($x:expr; $n:expr) => {
        $crate::vec::FromElem::from_elem($x, $n)
    };
    ($($x:expr),+ $(,)?) => {
        $crate::vec::Vec::from_array([$($x),+])
    };
}

// SAFETY: `#[may_dangle]`: dropping only drops the elements (`T`'s own drop) and frees the buffer.
unsafe impl<#[may_dangle] T> Drop for Vec<T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: `len` initialised elements in a block of `cap` elements (none for zero-sized `T`).
        unsafe {
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                self.ptr.as_ptr(),
                self.len as usize,
            ));
            if !zst::<T>() && self.cap != 0 {
                heap::dealloc(self.ptr.as_ptr().cast(), layout::<T>(self.cap as usize));
            }
        }
    }
}

impl<T> Deref for Vec<T> {
    type Target = [T];
    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T> DerefMut for Vec<T> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

impl<T: Clone> Clone for Vec<T> {
    #[inline]
    fn clone(&self) -> Self {
        let mut v = Self::with_capacity(self.len as usize);
        v.extend_from_slice(self);
        v
    }

    fn clone_from(&mut self, src: &Self) {
        self.clear();
        self.extend_from_slice(src);
    }
}

impl<T> Default for Vec<T> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T: Hash> Hash for Vec<T> {
    #[inline]
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.as_slice().hash(h);
    }
}

impl<T: Eq> Eq for Vec<T> {}

impl<T: PartialOrd> PartialOrd for Vec<T> {
    #[inline]
    fn partial_cmp(&self, o: &Self) -> Option<cmp::Ordering> {
        self.as_slice().partial_cmp(o.as_slice())
    }
}

impl<T: Ord> Ord for Vec<T> {
    #[inline]
    fn cmp(&self, o: &Self) -> cmp::Ordering {
        self.as_slice().cmp(o.as_slice())
    }
}

macro_rules! eq_impls {
    ($([$($lt:lifetime),*; $($n:ident),*] $l:ty, $r:ty;)*) => {$(
        impl<$($lt,)* T: PartialEq<U>, U $(, const $n: usize)*> PartialEq<$r> for $l {
            #[inline]
            fn eq(&self, o: &$r) -> bool {
                self[..] == o[..]
            }
        }
    )*};
}
eq_impls! {
    [;] Vec<T>, Vec<U>;
    [;] Vec<T>, [U];
    ['a;] Vec<T>, &'a [U];
    ['a;] Vec<T>, &'a mut [U];
    [; N] Vec<T>, [U; N];
    ['a; N] Vec<T>, &'a [U; N];
    [;] [T], Vec<U>;
    ['a;] &'a [T], Vec<U>;
    ['a;] &'a mut [T], Vec<U>;
}

impl<T> AsRef<[T]> for Vec<T> {
    #[inline]
    fn as_ref(&self) -> &[T] {
        self
    }
}

impl<T> AsMut<[T]> for Vec<T> {
    #[inline]
    fn as_mut(&mut self) -> &mut [T] {
        self
    }
}

impl<T> AsRef<Vec<T>> for Vec<T> {
    #[inline]
    fn as_ref(&self) -> &Vec<T> {
        self
    }
}

impl<T> Borrow<[T]> for Vec<T> {
    #[inline]
    fn borrow(&self) -> &[T] {
        self
    }
}

impl<T> BorrowMut<[T]> for Vec<T> {
    #[inline]
    fn borrow_mut(&mut self) -> &mut [T] {
        self
    }
}

impl<T: Clone> From<&[T]> for Vec<T> {
    #[inline]
    fn from(s: &[T]) -> Self {
        let mut v = Self::with_capacity(s.len());
        v.extend_from_slice(s);
        v
    }
}

impl<T: Clone> From<&mut [T]> for Vec<T> {
    #[inline]
    fn from(s: &mut [T]) -> Self {
        Self::from(&*s)
    }
}

impl<T: Clone, const N: usize> From<&[T; N]> for Vec<T> {
    #[inline]
    fn from(s: &[T; N]) -> Self {
        Self::from(&s[..])
    }
}

impl<T, const N: usize> From<[T; N]> for Vec<T> {
    #[inline]
    fn from(a: [T; N]) -> Self {
        Self::from_array(a)
    }
}

impl<T> FromIterator<T> for Vec<T> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = T>>(it: I) -> Self {
        let mut v = Self::new();
        v.extend(it);
        v
    }
}

impl<T> Extend<T> for Vec<T> {
    #[inline]
    fn extend<I: IntoIterator<Item = T>>(&mut self, it: I) {
        let it = it.into_iter();
        self.reserve(it.size_hint().0);
        it.for_each(|x| self.push(x));
    }
}

impl<'a, T: Copy + 'a> Extend<&'a T> for Vec<T> {
    #[inline]
    fn extend<I: IntoIterator<Item = &'a T>>(&mut self, it: I) {
        self.extend(it.into_iter().copied());
    }
}

impl<'a, T> IntoIterator for &'a Vec<T> {
    type Item = &'a T;
    type IntoIter = slice::Iter<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a, T> IntoIterator for &'a mut Vec<T> {
    type Item = &'a mut T;
    type IntoIter = slice::IterMut<'a, T>;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl<T> IntoIterator for Vec<T> {
    type Item = T;
    type IntoIter = IntoIter<T>;
    #[inline]
    fn into_iter(self) -> IntoIter<T> {
        let v = ManuallyDrop::new(self);
        IntoIter {
            buf: v.ptr,
            cap: v.cap,
            idx: 0,
            end: v.len,
            _own: PhantomData,
        }
    }
}

/// A vector's elements by value.
pub struct IntoIter<T> {
    buf: NonNull<T>,
    cap: u32,
    idx: u32,
    end: u32,
    _own: PhantomData<T>,
}

// SAFETY: as `Vec`.
unsafe impl<T: Send> Send for IntoIter<T> {}
// SAFETY: as `Vec`.
unsafe impl<T: Sync> Sync for IntoIter<T> {}

impl<T> IntoIter<T> {
    /// The elements not yet yielded.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `idx..end` are initialised.
        unsafe {
            slice::from_raw_parts(
                self.buf.as_ptr().add(self.idx as usize),
                (self.end - self.idx) as usize,
            )
        }
    }

    /// The elements not yet yielded, mutably.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: `idx..end` are initialised, borrowed uniquely.
        unsafe {
            slice::from_raw_parts_mut(
                self.buf.as_ptr().add(self.idx as usize),
                (self.end - self.idx) as usize,
            )
        }
    }
}

impl<T> Iterator for IntoIter<T> {
    type Item = T;
    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.idx == self.end {
            return None;
        }
        // SAFETY: `idx < end`: initialised and read once.
        let x = unsafe { self.buf.as_ptr().add(self.idx as usize).read() };
        self.idx += 1;
        Some(x)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = (self.end - self.idx) as usize;
        (n, Some(n))
    }
}

impl<T> DoubleEndedIterator for IntoIter<T> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        if self.idx == self.end {
            return None;
        }
        self.end -= 1;
        // SAFETY: the former last remaining element, read once.
        Some(unsafe { self.buf.as_ptr().add(self.end as usize).read() })
    }
}

impl<T> ExactSizeIterator for IntoIter<T> {}
impl<T> core::iter::FusedIterator for IntoIter<T> {}

impl<T: Clone> Clone for IntoIter<T> {
    fn clone(&self) -> Self {
        Vec::from(self.as_slice()).into_iter()
    }
}

impl<T> Default for IntoIter<T> {
    fn default() -> Self {
        Vec::new().into_iter()
    }
}

// SAFETY: `#[may_dangle]`: drops the remaining elements and frees the buffer.
unsafe impl<#[may_dangle] T> Drop for IntoIter<T> {
    fn drop(&mut self) {
        // SAFETY: `idx..end` are initialised; the block has the capacity's layout.
        unsafe {
            ptr::drop_in_place(self.as_mut_slice());
            if !zst::<T>() && self.cap != 0 {
                heap::dealloc(self.buf.as_ptr().cast(), layout::<T>(self.cap as usize));
            }
        }
    }
}

/// [`Vec::drain`]'s iterator.
pub struct Drain<'a, T> {
    vec: NonNull<Vec<T>>,
    idx: u32,
    end: u32,
    tail: u32,
    tail_len: u32,
    _l: PhantomData<&'a mut Vec<T>>,
}

impl<T> Drain<'_, T> {
    #[inline]
    fn base(&self) -> *mut T {
        // SAFETY: the vector outlives the drain and nothing else touches it.
        unsafe { (*self.vec.as_ptr()).ptr.as_ptr() }
    }

    /// The elements not yet yielded.
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `idx..end` are initialised.
        unsafe {
            slice::from_raw_parts(
                self.base().add(self.idx as usize),
                (self.end - self.idx) as usize,
            )
        }
    }
}

impl<T> Iterator for Drain<'_, T> {
    type Item = T;
    #[inline]
    fn next(&mut self) -> Option<T> {
        if self.idx == self.end {
            return None;
        }
        // SAFETY: `idx < end`: initialised and read once.
        let x = unsafe { self.base().add(self.idx as usize).read() };
        self.idx += 1;
        Some(x)
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = (self.end - self.idx) as usize;
        (n, Some(n))
    }
}

impl<T> DoubleEndedIterator for Drain<'_, T> {
    #[inline]
    fn next_back(&mut self) -> Option<T> {
        if self.idx == self.end {
            return None;
        }
        self.end -= 1;
        // SAFETY: the former last remaining element, read once.
        Some(unsafe { self.base().add(self.end as usize).read() })
    }
}

impl<T> ExactSizeIterator for Drain<'_, T> {}
impl<T> core::iter::FusedIterator for Drain<'_, T> {}

impl<T> Drop for Drain<'_, T> {
    fn drop(&mut self) {
        // SAFETY: drops the unyielded elements, then moves the tail down to the vector's length.
        unsafe {
            let p = self.base();
            ptr::drop_in_place(ptr::slice_from_raw_parts_mut(
                p.add(self.idx as usize),
                (self.end - self.idx) as usize,
            ));
            let v = &mut *self.vec.as_ptr();
            let at = v.len as usize;
            if self.tail as usize != at {
                ptr::copy(p.add(self.tail as usize), p.add(at), self.tail_len as usize);
            }
            v.len += self.tail_len;
        }
    }
}
