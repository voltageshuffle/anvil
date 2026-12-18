//! Slices: construction from raw parts, indexing, the inherent methods in use and the iterators. Indexing keeps
//! the language's bounds check (one compare and a trap); `get_unchecked` is a plain access. The sorts and
//! searches are [`SliceSort`] ([`sort`]).

pub mod sort;
pub use sort::SliceSort;

use crate::intrinsics;
use crate::marker::PhantomData;
use crate::ops::{self, Range, RangeFrom, RangeFull, RangeInclusive, RangeTo, RangeToInclusive};
use crate::panicking::panic_explicit;
use crate::ptr::{self, NonNull};

/// # Safety
/// `data` is valid for reads of `len` elements for `'a`.
#[inline(always)]
pub const unsafe fn from_raw_parts<'a, T>(data: *const T, len: usize) -> &'a [T] {
    // SAFETY: caller.
    unsafe { &*ptr::slice_from_raw_parts(data, len) }
}
/// # Safety
/// `data` is valid for reads and writes of `len` elements, uniquely, for `'a`.
#[inline(always)]
pub const unsafe fn from_raw_parts_mut<'a, T>(data: *mut T, len: usize) -> &'a mut [T] {
    // SAFETY: caller.
    unsafe { &mut *ptr::slice_from_raw_parts_mut(data, len) }
}
/// A one-element slice.
#[inline(always)]
pub const fn from_ref<T>(s: &T) -> &[T] {
    // SAFETY: one valid element.
    unsafe { from_raw_parts(s, 1) }
}
#[inline(always)]
pub const fn from_mut<T>(s: &mut T) -> &mut [T] {
    // SAFETY: one valid element.
    unsafe { from_raw_parts_mut(s, 1) }
}

// ---------------------------------------------------------------- indexing

/// What can index a slice: a position or a range.
pub trait SliceIndex<T: ?Sized> {
    type Output: ?Sized;
    fn get(self, slice: &T) -> Option<&Self::Output>;
    fn get_mut(self, slice: &mut T) -> Option<&mut Self::Output>;
    /// # Safety
    /// In bounds.
    unsafe fn get_unchecked(self, slice: *const T) -> *const Self::Output;
    /// # Safety
    /// In bounds.
    unsafe fn get_unchecked_mut(self, slice: *mut T) -> *mut Self::Output;
    fn index(self, slice: &T) -> &Self::Output;
    fn index_mut(self, slice: &mut T) -> &mut Self::Output;
}

impl<T> SliceIndex<[T]> for usize {
    type Output = T;
    #[inline(always)]
    fn get(self, slice: &[T]) -> Option<&T> {
        // SAFETY: checked.
        if self < slice.len() {
            Some(unsafe { &*self.get_unchecked(slice) })
        } else {
            None
        }
    }
    #[inline(always)]
    fn get_mut(self, slice: &mut [T]) -> Option<&mut T> {
        // SAFETY: checked.
        if self < slice.len() {
            Some(unsafe { &mut *self.get_unchecked_mut(slice) })
        } else {
            None
        }
    }
    #[inline(always)]
    unsafe fn get_unchecked(self, slice: *const [T]) -> *const T {
        // SAFETY: caller.
        unsafe { slice.as_ptr().add(self) }
    }
    #[inline(always)]
    unsafe fn get_unchecked_mut(self, slice: *mut [T]) -> *mut T {
        // SAFETY: caller.
        unsafe { slice.as_mut_ptr().add(self) }
    }
    #[inline(always)]
    fn index(self, slice: &[T]) -> &T {
        &(*slice)[self]
    }
    #[inline(always)]
    fn index_mut(self, slice: &mut [T]) -> &mut T {
        &mut (*slice)[self]
    }
}
impl<T> SliceIndex<[T]> for Range<usize> {
    type Output = [T];
    #[inline(always)]
    fn get(self, slice: &[T]) -> Option<&[T]> {
        // SAFETY: checked.
        if self.start <= self.end && self.end <= slice.len() {
            Some(unsafe { &*self.get_unchecked(slice) })
        } else {
            None
        }
    }
    #[inline(always)]
    fn get_mut(self, slice: &mut [T]) -> Option<&mut [T]> {
        if self.start <= self.end && self.end <= slice.len() {
            // SAFETY: checked.
            Some(unsafe { &mut *self.get_unchecked_mut(slice) })
        } else {
            None
        }
    }
    #[inline(always)]
    unsafe fn get_unchecked(self, slice: *const [T]) -> *const [T] {
        // SAFETY: caller.
        unsafe { ptr::slice_from_raw_parts(slice.as_ptr().add(self.start), self.end - self.start) }
    }
    #[inline(always)]
    unsafe fn get_unchecked_mut(self, slice: *mut [T]) -> *mut [T] {
        // SAFETY: caller.
        unsafe {
            ptr::slice_from_raw_parts_mut(slice.as_mut_ptr().add(self.start), self.end - self.start)
        }
    }
    #[inline(always)]
    fn index(self, slice: &[T]) -> &[T] {
        if self.start > self.end || self.end > slice.len() {
            panic_explicit()
        }
        // SAFETY: checked.
        unsafe { &*self.get_unchecked(slice) }
    }
    #[inline(always)]
    fn index_mut(self, slice: &mut [T]) -> &mut [T] {
        if self.start > self.end || self.end > slice.len() {
            panic_explicit()
        }
        // SAFETY: checked.
        unsafe { &mut *self.get_unchecked_mut(slice) }
    }
}
/// The other range forms as `Range<usize>`.
macro_rules! range_index {
    ($($R:ty => |$r:ident, $len:ident| $to:expr;)*) => {$(
        impl<T> SliceIndex<[T]> for $R {
            type Output = [T];
            #[inline(always)]
            fn get(self, slice: &[T]) -> Option<&[T]> {
                let ($r, $len) = (self, slice.len());
                ($to).get(slice)
            }
            #[inline(always)]
            fn get_mut(self, slice: &mut [T]) -> Option<&mut [T]> {
                let ($r, $len) = (self, slice.len());
                ($to).get_mut(slice)
            }
            #[inline(always)]
            unsafe fn get_unchecked(self, slice: *const [T]) -> *const [T] {
                let ($r, $len) = (self, slice.len());
                // SAFETY: caller.
                unsafe { ($to).get_unchecked(slice) }
            }
            #[inline(always)]
            unsafe fn get_unchecked_mut(self, slice: *mut [T]) -> *mut [T] {
                let ($r, $len) = (self, slice.len());
                // SAFETY: caller.
                unsafe { ($to).get_unchecked_mut(slice) }
            }
            #[inline(always)]
            fn index(self, slice: &[T]) -> &[T] {
                let ($r, $len) = (self, slice.len());
                ($to).index(slice)
            }
            #[inline(always)]
            fn index_mut(self, slice: &mut [T]) -> &mut [T] {
                let ($r, $len) = (self, slice.len());
                ($to).index_mut(slice)
            }
        }
    )*};
}
range_index! {
    RangeFrom<usize> => |r, len| r.start..len;
    RangeTo<usize> => |r, _len| 0..r.end;
    RangeFull => |_r, len| 0..len;
    RangeInclusive<usize> => |r, _len| r.start..r.end + 1;
    RangeToInclusive<usize> => |r, _len| 0..r.end + 1;
}

impl<T, I: SliceIndex<[T]>> ops::Index<I> for [T] {
    type Output = I::Output;
    #[inline(always)]
    fn index(&self, index: I) -> &I::Output {
        index.index(self)
    }
}
impl<T, I: SliceIndex<[T]>> ops::IndexMut<I> for [T] {
    #[inline(always)]
    fn index_mut(&mut self, index: I) -> &mut I::Output {
        index.index_mut(self)
    }
}
impl<T, I: SliceIndex<[T]>, const N: usize> ops::Index<I> for [T; N] {
    type Output = I::Output;
    #[inline(always)]
    fn index(&self, index: I) -> &I::Output {
        index.index(self as &[T])
    }
}
impl<T, I: SliceIndex<[T]>, const N: usize> ops::IndexMut<I> for [T; N] {
    #[inline(always)]
    fn index_mut(&mut self, index: I) -> &mut I::Output {
        index.index_mut(self as &mut [T])
    }
}

// ---------------------------------------------------------------- inherent methods

impl<T> [T] {
    #[inline(always)]
    pub const fn len(&self) -> usize {
        ptr::metadata(self)
    }
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
    #[inline(always)]
    pub const fn as_ptr(&self) -> *const T {
        self as *const [T] as *const T
    }
    #[inline(always)]
    pub const fn as_mut_ptr(&mut self) -> *mut T {
        self as *mut [T] as *mut T
    }
    #[inline(always)]
    pub const fn as_ptr_range(&self) -> Range<*const T> {
        let start = self.as_ptr();
        // SAFETY: one past the end of the same allocation.
        Range {
            start,
            end: unsafe { start.add(self.len()) },
        }
    }
    #[inline(always)]
    pub fn get<I: SliceIndex<[T]>>(&self, index: I) -> Option<&I::Output> {
        index.get(self)
    }
    #[inline(always)]
    pub fn get_mut<I: SliceIndex<[T]>>(&mut self, index: I) -> Option<&mut I::Output> {
        index.get_mut(self)
    }
    /// # Safety
    /// In bounds.
    #[inline(always)]
    pub unsafe fn get_unchecked<I: SliceIndex<[T]>>(&self, index: I) -> &I::Output {
        // SAFETY: caller.
        unsafe { &*index.get_unchecked(self) }
    }
    /// # Safety
    /// In bounds.
    #[inline(always)]
    pub unsafe fn get_unchecked_mut<I: SliceIndex<[T]>>(&mut self, index: I) -> &mut I::Output {
        // SAFETY: caller.
        unsafe { &mut *index.get_unchecked_mut(self) }
    }
    #[inline(always)]
    pub const fn first(&self) -> Option<&T> {
        if let [first, ..] = self {
            Some(first)
        } else {
            None
        }
    }
    #[inline(always)]
    pub const fn last(&self) -> Option<&T> {
        if let [.., last] = self {
            Some(last)
        } else {
            None
        }
    }
    #[inline(always)]
    pub const fn last_mut(&mut self) -> Option<&mut T> {
        if let [.., last] = self {
            Some(last)
        } else {
            None
        }
    }
    #[inline(always)]
    pub const fn split_first(&self) -> Option<(&T, &[T])> {
        if let [first, tail @ ..] = self {
            Some((first, tail))
        } else {
            None
        }
    }
    #[inline(always)]
    pub const fn split_last(&self) -> Option<(&T, &[T])> {
        if let [init @ .., last] = self {
            Some((last, init))
        } else {
            None
        }
    }
    /// `(self[..mid], self[mid..])`; traps if `mid > len`.
    #[inline(always)]
    pub const fn split_at(&self, mid: usize) -> (&[T], &[T]) {
        if mid > self.len() {
            panic_explicit()
        }
        // SAFETY: checked.
        unsafe { self.split_at_unchecked(mid) }
    }
    /// `(self[..mid], self[mid..])`; traps if `mid > len`.
    #[inline(always)]
    pub const fn split_at_mut(&mut self, mid: usize) -> (&mut [T], &mut [T]) {
        if mid > self.len() {
            panic_explicit()
        }
        // SAFETY: checked.
        unsafe { self.split_at_mut_unchecked(mid) }
    }
    /// # Safety
    /// `mid <= len`.
    #[inline(always)]
    pub const unsafe fn split_at_unchecked(&self, mid: usize) -> (&[T], &[T]) {
        let (len, p) = (self.len(), self.as_ptr());
        // SAFETY: caller.
        unsafe {
            (
                from_raw_parts(p, mid),
                from_raw_parts(p.add(mid), len - mid),
            )
        }
    }
    /// # Safety
    /// `mid <= len`.
    #[inline(always)]
    pub const unsafe fn split_at_mut_unchecked(&mut self, mid: usize) -> (&mut [T], &mut [T]) {
        let (len, p) = (self.len(), self.as_mut_ptr());
        // SAFETY: caller; the halves are disjoint.
        unsafe {
            (
                from_raw_parts_mut(p, mid),
                from_raw_parts_mut(p.add(mid), len - mid),
            )
        }
    }
    #[inline(always)]
    pub const fn split_at_checked(&self, mid: usize) -> Option<(&[T], &[T])> {
        // SAFETY: checked.
        if mid <= self.len() {
            Some(unsafe { self.split_at_unchecked(mid) })
        } else {
            None
        }
    }
    /// `N` unique references at `indices`.
    ///
    /// # Safety
    /// Every index is in bounds and they are pairwise distinct.
    #[inline(always)]
    pub unsafe fn get_disjoint_unchecked_mut<const N: usize>(
        &mut self,
        indices: [usize; N],
    ) -> [&mut T; N] {
        let p = self.as_mut_ptr();
        // SAFETY: caller: in bounds and distinct, so the references do not alias.
        crate::array::from_fn(|i| unsafe { &mut *p.add(indices[i]) })
    }
    /// Swaps two elements; traps if either is out of bounds.
    #[inline(always)]
    pub const fn swap(&mut self, a: usize, b: usize) {
        if a >= self.len() || b >= self.len() {
            panic_explicit()
        }
        // SAFETY: checked; `ptr::swap` allows `a == b`.
        unsafe { ptr::swap(self.as_mut_ptr().add(a), self.as_mut_ptr().add(b)) }
    }
    #[inline]
    pub const fn reverse(&mut self) {
        let n = self.len();
        let mut i = 0;
        while i < n / 2 {
            // SAFETY: `i < n / 2`, so `i` and `n - 1 - i` are distinct and in bounds.
            unsafe {
                ptr::swap_nonoverlapping(
                    self.as_mut_ptr().add(i),
                    self.as_mut_ptr().add(n - 1 - i),
                    1,
                )
            };
            i += 1;
        }
    }
    #[inline(always)]
    pub fn iter(&self) -> Iter<'_, T> {
        Iter::new(self)
    }
    #[inline(always)]
    pub fn iter_mut(&mut self) -> IterMut<'_, T> {
        IterMut::new(self)
    }
    /// Copies `src` in; traps unless the lengths match.
    #[inline(always)]
    pub fn copy_from_slice(&mut self, src: &[T])
    where
        T: Copy,
    {
        if self.len() != src.len() {
            panic_explicit()
        }
        // SAFETY: same length; a `&mut` and a `&` cannot overlap.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), self.as_mut_ptr(), self.len()) }
    }
    /// Copies `self[src]` to `self[dest..]` (overlap allowed); traps when out of bounds.
    #[inline]
    pub fn copy_within<R: ops::RangeBounds<usize>>(&mut self, src: R, dest: usize)
    where
        T: Copy,
    {
        let start = match src.start_bound() {
            ops::Bound::Included(&s) => s,
            ops::Bound::Excluded(&s) => s + 1,
            ops::Bound::Unbounded => 0,
        };
        let end = match src.end_bound() {
            ops::Bound::Included(&e) => e + 1,
            ops::Bound::Excluded(&e) => e,
            ops::Bound::Unbounded => self.len(),
        };
        let count = end - start;
        if start > end || end > self.len() || dest > self.len() - count {
            panic_explicit()
        }
        // SAFETY: both ranges checked; `copy` handles overlap.
        unsafe { ptr::copy(self.as_ptr().add(start), self.as_mut_ptr().add(dest), count) }
    }
    #[inline]
    pub fn fill(&mut self, value: T)
    where
        T: Clone,
    {
        let mut i = 0;
        while i < self.len() {
            // SAFETY: `i < len`.
            unsafe { *self.get_unchecked_mut(i) = value.clone() };
            i += 1;
        }
    }
    #[inline]
    pub fn fill_with(&mut self, mut f: impl FnMut() -> T) {
        let mut i = 0;
        while i < self.len() {
            // SAFETY: `i < len`.
            unsafe { *self.get_unchecked_mut(i) = f() };
            i += 1;
        }
    }
    #[inline]
    pub fn contains(&self, x: &T) -> bool
    where
        T: PartialEq,
    {
        let mut i = 0;
        while i < self.len() {
            // SAFETY: `i < len`.
            if unsafe { self.get_unchecked(i) } == x {
                return true;
            }
            i += 1;
        }
        false
    }
    #[inline]
    pub fn starts_with(&self, needle: &[T]) -> bool
    where
        T: PartialEq,
    {
        self.len() >= needle.len() && needle == &self[..needle.len()]
    }
    #[inline]
    pub fn ends_with(&self, needle: &[T]) -> bool
    where
        T: PartialEq,
    {
        let (m, n) = (self.len(), needle.len());
        m >= n && needle == &self[m - n..]
    }
    #[inline]
    pub fn strip_prefix(&self, prefix: &[T]) -> Option<&[T]>
    where
        T: PartialEq,
    {
        if self.starts_with(prefix) {
            Some(&self[prefix.len()..])
        } else {
            None
        }
    }
    #[inline]
    pub fn strip_suffix(&self, suffix: &[T]) -> Option<&[T]>
    where
        T: PartialEq,
    {
        if self.ends_with(suffix) {
            Some(&self[..self.len() - suffix.len()])
        } else {
            None
        }
    }
    /// Rotates left by `mid` (`mid <= len`): three reversals, in place.
    #[inline]
    pub fn rotate_left(&mut self, mid: usize) {
        if mid > self.len() {
            panic_explicit()
        }
        self[..mid].reverse();
        self[mid..].reverse();
        self.reverse();
    }
    #[inline]
    pub fn rotate_right(&mut self, k: usize) {
        if k > self.len() {
            panic_explicit()
        }
        let mid = self.len() - k;
        self.rotate_left(mid);
    }
    /// Non-overlapping chunks of `chunk_size` (> 0); the last may be shorter.
    #[inline(always)]
    pub fn chunks(&self, chunk_size: usize) -> Chunks<'_, T> {
        debug_assert!(chunk_size > 0);
        Chunks {
            v: self,
            size: chunk_size,
        }
    }
    #[inline(always)]
    pub fn chunks_mut(&mut self, chunk_size: usize) -> ChunksMut<'_, T> {
        debug_assert!(chunk_size > 0);
        ChunksMut {
            v: self,
            size: chunk_size,
        }
    }
    /// Non-overlapping chunks of exactly `chunk_size` (> 0); a shorter tail is skipped.
    #[inline(always)]
    pub fn chunks_exact(&self, chunk_size: usize) -> ChunksExact<'_, T> {
        let len = self.len() - self.len() % chunk_size;
        ChunksExact {
            // SAFETY: `len <= self.len()`.
            v: unsafe { self.get_unchecked(..len) },
            size: chunk_size,
        }
    }
    #[inline(always)]
    pub fn chunks_exact_mut(&mut self, chunk_size: usize) -> ChunksExactMut<'_, T> {
        let len = self.len() - self.len() % chunk_size;
        ChunksExactMut {
            // SAFETY: `len <= self.len()`.
            v: unsafe { self.get_unchecked_mut(..len) },
            size: chunk_size,
        }
    }
    /// Overlapping windows of `size` (> 0).
    #[inline(always)]
    pub fn windows(&self, size: usize) -> Windows<'_, T> {
        debug_assert!(size > 0);
        Windows { v: self, size }
    }
    /// The slice as `N`-element arrays and the leftover tail.
    #[inline(always)]
    pub const fn as_chunks<const N: usize>(&self) -> (&[[T; N]], &[T]) {
        let len = self.len() / N;
        // SAFETY: `len * N <= self.len()`.
        let (multiple, rem) = unsafe { self.split_at_unchecked(len * N) };
        // SAFETY: `[[T; N]]` of `len` is the same memory as `[T]` of `len * N`.
        (
            unsafe { from_raw_parts(multiple.as_ptr() as *const [T; N], len) },
            rem,
        )
    }
    #[inline(always)]
    pub const fn as_chunks_mut<const N: usize>(&mut self) -> (&mut [[T; N]], &mut [T]) {
        let len = self.len() / N;
        // SAFETY: `len * N <= self.len()`.
        let (multiple, rem) = unsafe { self.split_at_mut_unchecked(len * N) };
        // SAFETY: as above.
        (
            unsafe { from_raw_parts_mut(multiple.as_mut_ptr() as *mut [T; N], len) },
            rem,
        )
    }
    /// The first `N` elements as an array, if there are that many.
    #[inline(always)]
    pub const fn first_chunk<const N: usize>(&self) -> Option<&[T; N]> {
        // SAFETY: checked.
        if self.len() >= N {
            Some(unsafe { &*(self.as_ptr() as *const [T; N]) })
        } else {
            None
        }
    }
    #[inline(always)]
    pub const fn split_first_chunk<const N: usize>(&self) -> Option<(&[T; N], &[T])> {
        if self.len() < N {
            return None;
        }
        // SAFETY: checked.
        let (first, tail) = unsafe { self.split_at_unchecked(N) };
        // SAFETY: `first` has `N` elements.
        Some((unsafe { &*(first.as_ptr() as *const [T; N]) }, tail))
    }
    #[inline(always)]
    pub const fn split_first_chunk_mut<const N: usize>(
        &mut self,
    ) -> Option<(&mut [T; N], &mut [T])> {
        if self.len() < N {
            return None;
        }
        // SAFETY: checked.
        let (first, tail) = unsafe { self.split_at_mut_unchecked(N) };
        // SAFETY: `first` has `N` elements.
        Some((unsafe { &mut *(first.as_mut_ptr() as *mut [T; N]) }, tail))
    }
    #[inline(always)]
    pub const fn last_chunk<const N: usize>(&self) -> Option<&[T; N]> {
        // SAFETY: checked.
        if self.len() >= N {
            Some(unsafe { &*(self.as_ptr().add(self.len() - N) as *const [T; N]) })
        } else {
            None
        }
    }
    /// The runs in which `pred` holds for every pair of neighbours.
    #[inline(always)]
    pub fn chunk_by<F: FnMut(&T, &T) -> bool>(&self, pred: F) -> ChunkBy<'_, T, F> {
        ChunkBy { v: self, pred }
    }
    /// Sub-slices between elements matching `pred`.
    #[inline(always)]
    pub fn split<F: FnMut(&T) -> bool>(&self, pred: F) -> Split<'_, T, F> {
        Split {
            v: self,
            pred,
            finished: false,
        }
    }
    /// The index of the first element for which `pred` is false, where `pred` is true for a prefix and false
    /// after it. Branchless halving: `log2(len)` steps of one compare and a conditional move.
    #[inline]
    pub fn partition_point(&self, mut pred: impl FnMut(&T) -> bool) -> usize {
        let mut base = 0usize;
        let mut size = self.len();
        while size > 1 {
            let half = size / 2;
            let mid = base + half;
            // SAFETY: `mid < base + size <= len`.
            base = crate::hint::select_unpredictable(
                pred(unsafe { self.get_unchecked(mid) }),
                mid,
                base,
            );
            size -= half;
        }
        // SAFETY: `size == 1` means `base < len`.
        if size == 1 && pred(unsafe { self.get_unchecked(base) }) {
            base + 1
        } else {
            base
        }
    }
    /// Index of the first element matching `pred`.
    #[inline]
    pub fn position(&self, mut pred: impl FnMut(&T) -> bool) -> Option<usize> {
        let mut i = 0;
        while i < self.len() {
            // SAFETY: `i < len`.
            if pred(unsafe { self.get_unchecked(i) }) {
                return Some(i);
            }
            i += 1;
        }
        None
    }
}
impl [u8] {
    /// ORs 32-byte blocks (one vector OR each) and tests the high bit once per block.
    #[inline]
    pub fn is_ascii(&self) -> bool {
        let (blocks, tail) = self.as_chunks::<32>();
        for b in blocks {
            if b.iter().fold(0, |a, &c| a | c) >= 0x80 {
                return false;
            }
        }
        tail.iter().fold(0, |a, &c| a | c) < 0x80
    }
    #[inline]
    pub fn eq_ignore_ascii_case(&self, other: &[u8]) -> bool {
        if self.len() != other.len() {
            return false;
        }
        let mut i = 0;
        while i < self.len() {
            if !self[i].eq_ignore_ascii_case(&other[i]) {
                return false;
            }
            i += 1;
        }
        true
    }
    #[inline]
    pub fn make_ascii_lowercase(&mut self) {
        let mut i = 0;
        while i < self.len() {
            self[i].make_ascii_lowercase();
            i += 1;
        }
    }
    #[inline]
    pub fn make_ascii_uppercase(&mut self) {
        let mut i = 0;
        while i < self.len() {
            self[i].make_ascii_uppercase();
            i += 1;
        }
    }
    /// Without leading ASCII whitespace.
    #[inline]
    pub const fn trim_ascii_start(&self) -> &[u8] {
        let mut b = self;
        while let [first, rest @ ..] = b {
            if first.is_ascii_whitespace() {
                b = rest;
            } else {
                break;
            }
        }
        b
    }
    /// Without trailing ASCII whitespace.
    #[inline]
    pub const fn trim_ascii_end(&self) -> &[u8] {
        let mut b = self;
        while let [rest @ .., last] = b {
            if last.is_ascii_whitespace() {
                b = rest;
            } else {
                break;
            }
        }
        b
    }
    #[inline]
    pub const fn trim_ascii(&self) -> &[u8] {
        self.trim_ascii_start().trim_ascii_end()
    }
}

// ---------------------------------------------------------------- iterators

/// Iterates `&T`: a begin/end pointer pair (no index, no bounds check per step).
pub struct Iter<'a, T> {
    ptr: NonNull<T>,
    end: *const T,
    _marker: PhantomData<&'a T>,
}
unsafe impl<T: Sync> Sync for Iter<'_, T> {}
unsafe impl<T: Sync> Send for Iter<'_, T> {}
impl<T> Clone for Iter<'_, T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Iter {
            ptr: self.ptr,
            end: self.end,
            _marker: PhantomData,
        }
    }
}
impl<'a, T> Iter<'a, T> {
    #[inline(always)]
    fn new(s: &'a [T]) -> Self {
        let p = s.as_ptr();
        // ZSTs: `end` counts elements as a byte offset of the address (no real memory is touched).
        let end = if const { intrinsics::size_of::<T>() } == 0 {
            (p as *const u8).wrapping_add(s.len()) as *const T
        } else {
            // SAFETY: one past the end.
            unsafe { p.add(s.len()) }
        };
        // SAFETY: slice pointers are non-null.
        Iter {
            ptr: unsafe { NonNull::new_unchecked(p as *mut T) },
            end,
            _marker: PhantomData,
        }
    }
    /// What is left, as a slice.
    #[inline(always)]
    pub fn as_slice(&self) -> &'a [T] {
        // SAFETY: `ptr..end` is the unread part of the original slice.
        unsafe { from_raw_parts(self.ptr.as_ptr(), self.len_()) }
    }
    #[inline(always)]
    fn len_(&self) -> usize {
        if const { intrinsics::size_of::<T>() } == 0 {
            (self.end as *const u8).addr() - (self.ptr.as_ptr() as *const u8).addr()
        } else {
            // SAFETY: same allocation, `ptr <= end`.
            unsafe { self.end.offset_from_unsigned(self.ptr.as_ptr()) }
        }
    }
}
impl<'a, T> Iterator for Iter<'a, T> {
    type Item = &'a T;
    #[inline(always)]
    fn next(&mut self) -> Option<&'a T> {
        if self.ptr.as_ptr() as *const T == self.end {
            return None;
        }
        let cur = self.ptr.as_ptr();
        if const { intrinsics::size_of::<T>() } == 0 {
            self.end = (self.end as *const u8).wrapping_sub(1) as *const T;
            // SAFETY: a ZST reference may be dangling-but-aligned.
            return Some(unsafe { &*NonNull::<T>::dangling().as_ptr() });
        }
        // SAFETY: `cur < end`, so it is an element and `cur + 1 <= end`.
        unsafe {
            self.ptr = self.ptr.add(1);
            Some(&*cur)
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len_();
        (n, Some(n))
    }
    #[inline(always)]
    fn count(self) -> usize {
        self.len_()
    }
    #[inline(always)]
    fn nth(&mut self, n: usize) -> Option<&'a T> {
        if n >= self.len_() {
            // SAFETY: `end` is non-null (one past a slice, or a ZST count above a non-null address).
            self.ptr = unsafe { NonNull::new_unchecked(self.end as *mut T) };
            return None;
        }
        if const { intrinsics::size_of::<T>() } == 0 {
            self.end = (self.end as *const u8).wrapping_sub(n) as *const T;
            return self.next();
        }
        // SAFETY: `n < len`.
        unsafe { self.ptr = self.ptr.add(n) };
        self.next()
    }
    #[inline(always)]
    fn last(mut self) -> Option<&'a T> {
        self.next_back()
    }
}
impl<'a, T> DoubleEndedIterator for Iter<'a, T> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<&'a T> {
        if self.ptr.as_ptr() as *const T == self.end {
            return None;
        }
        if const { intrinsics::size_of::<T>() } == 0 {
            self.end = (self.end as *const u8).wrapping_sub(1) as *const T;
            // SAFETY: a ZST reference may be dangling-but-aligned.
            return Some(unsafe { &*NonNull::<T>::dangling().as_ptr() });
        }
        // SAFETY: `ptr < end`, so `end - 1` is an element.
        unsafe {
            self.end = self.end.sub(1);
            Some(&*self.end)
        }
    }
}
impl<T> ExactSizeIterator for Iter<'_, T> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len_()
    }
}

/// Iterates `&mut T`.
pub struct IterMut<'a, T> {
    ptr: NonNull<T>,
    end: *mut T,
    _marker: PhantomData<&'a mut T>,
}
unsafe impl<T: Sync> Sync for IterMut<'_, T> {}
unsafe impl<T: Send> Send for IterMut<'_, T> {}
impl<'a, T> IterMut<'a, T> {
    #[inline(always)]
    fn new(s: &'a mut [T]) -> Self {
        let len = s.len();
        let p = s.as_mut_ptr();
        let end = if const { intrinsics::size_of::<T>() } == 0 {
            (p as *mut u8).wrapping_add(len) as *mut T
        } else {
            // SAFETY: one past the end.
            unsafe { p.add(len) }
        };
        // SAFETY: slice pointers are non-null.
        IterMut {
            ptr: unsafe { NonNull::new_unchecked(p) },
            end,
            _marker: PhantomData,
        }
    }
    #[inline(always)]
    fn len_(&self) -> usize {
        if const { intrinsics::size_of::<T>() } == 0 {
            (self.end as *const u8).addr() - (self.ptr.as_ptr() as *const u8).addr()
        } else {
            // SAFETY: same allocation, `ptr <= end`.
            unsafe { self.end.offset_from_unsigned(self.ptr.as_ptr()) }
        }
    }
}
impl<'a, T> Iterator for IterMut<'a, T> {
    type Item = &'a mut T;
    #[inline(always)]
    fn next(&mut self) -> Option<&'a mut T> {
        if self.ptr.as_ptr() == self.end {
            return None;
        }
        let cur = self.ptr.as_ptr();
        if const { intrinsics::size_of::<T>() } == 0 {
            self.end = (self.end as *mut u8).wrapping_sub(1) as *mut T;
            // SAFETY: a ZST reference may be dangling-but-aligned.
            return Some(unsafe { &mut *NonNull::<T>::dangling().as_ptr() });
        }
        // SAFETY: `cur < end`; each element is handed out once.
        unsafe {
            self.ptr = self.ptr.add(1);
            Some(&mut *cur)
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.len_();
        (n, Some(n))
    }
}
impl<'a, T> DoubleEndedIterator for IterMut<'a, T> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<&'a mut T> {
        if self.ptr.as_ptr() == self.end {
            return None;
        }
        if const { intrinsics::size_of::<T>() } == 0 {
            self.end = (self.end as *mut u8).wrapping_sub(1) as *mut T;
            // SAFETY: a ZST reference may be dangling-but-aligned.
            return Some(unsafe { &mut *NonNull::<T>::dangling().as_ptr() });
        }
        // SAFETY: `ptr < end`.
        unsafe {
            self.end = self.end.sub(1);
            Some(&mut *self.end)
        }
    }
}
impl<T> ExactSizeIterator for IterMut<'_, T> {
    #[inline(always)]
    fn len(&self) -> usize {
        self.len_()
    }
}

impl<'a, T> IntoIterator for &'a [T] {
    type Item = &'a T;
    type IntoIter = Iter<'a, T>;
    #[inline(always)]
    fn into_iter(self) -> Iter<'a, T> {
        self.iter()
    }
}
impl<'a, T> IntoIterator for &'a mut [T] {
    type Item = &'a mut T;
    type IntoIter = IterMut<'a, T>;
    #[inline(always)]
    fn into_iter(self) -> IterMut<'a, T> {
        self.iter_mut()
    }
}

/// `chunks`.
#[derive(Clone)]
pub struct Chunks<'a, T> {
    v: &'a [T],
    size: usize,
}
impl<'a, T> Iterator for Chunks<'a, T> {
    type Item = &'a [T];
    #[inline(always)]
    fn next(&mut self) -> Option<&'a [T]> {
        if self.v.is_empty() {
            return None;
        }
        let n = if self.v.len() < self.size {
            self.v.len()
        } else {
            self.size
        };
        // SAFETY: `n <= len`.
        let (head, tail) = unsafe { self.v.split_at_unchecked(n) };
        self.v = tail;
        Some(head)
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.v.len().div_ceil(self.size);
        (n, Some(n))
    }
}
impl<T> ExactSizeIterator for Chunks<'_, T> {}
impl<'a, T> DoubleEndedIterator for Chunks<'a, T> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<&'a [T]> {
        if self.v.is_empty() {
            return None;
        }
        let rem = self.v.len() % self.size;
        let n = if rem == 0 { self.size } else { rem };
        // SAFETY: `n <= len`.
        let (head, tail) = unsafe { self.v.split_at_unchecked(self.v.len() - n) };
        self.v = head;
        Some(tail)
    }
}
/// `chunks_mut`.
pub struct ChunksMut<'a, T> {
    v: &'a mut [T],
    size: usize,
}
impl<'a, T> Iterator for ChunksMut<'a, T> {
    type Item = &'a mut [T];
    #[inline(always)]
    fn next(&mut self) -> Option<&'a mut [T]> {
        if self.v.is_empty() {
            return None;
        }
        let n = if self.v.len() < self.size {
            self.v.len()
        } else {
            self.size
        };
        let v = crate::mem::take(&mut self.v);
        // SAFETY: `n <= len`.
        let (head, tail) = unsafe { v.split_at_mut_unchecked(n) };
        self.v = tail;
        Some(head)
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.v.len().div_ceil(self.size);
        (n, Some(n))
    }
}
impl<T> ExactSizeIterator for ChunksMut<'_, T> {}
/// `chunks_exact`.
#[derive(Clone)]
pub struct ChunksExact<'a, T> {
    v: &'a [T],
    size: usize,
}
impl<'a, T> Iterator for ChunksExact<'a, T> {
    type Item = &'a [T];
    #[inline(always)]
    fn next(&mut self) -> Option<&'a [T]> {
        if self.v.len() < self.size {
            return None;
        }
        // SAFETY: `size <= len`.
        let (head, tail) = unsafe { self.v.split_at_unchecked(self.size) };
        self.v = tail;
        Some(head)
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.v.len() / self.size;
        (n, Some(n))
    }
}
impl<T> ExactSizeIterator for ChunksExact<'_, T> {}
impl<'a, T> DoubleEndedIterator for ChunksExact<'a, T> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<&'a [T]> {
        if self.v.len() < self.size {
            return None;
        }
        // SAFETY: `size <= len`.
        let (head, tail) = unsafe { self.v.split_at_unchecked(self.v.len() - self.size) };
        self.v = head;
        Some(tail)
    }
}
/// `chunks_exact_mut`.
pub struct ChunksExactMut<'a, T> {
    v: &'a mut [T],
    size: usize,
}
impl<'a, T> Iterator for ChunksExactMut<'a, T> {
    type Item = &'a mut [T];
    #[inline(always)]
    fn next(&mut self) -> Option<&'a mut [T]> {
        if self.v.len() < self.size {
            return None;
        }
        let v = crate::mem::take(&mut self.v);
        // SAFETY: `size <= len`.
        let (head, tail) = unsafe { v.split_at_mut_unchecked(self.size) };
        self.v = tail;
        Some(head)
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.v.len() / self.size;
        (n, Some(n))
    }
}
impl<T> ExactSizeIterator for ChunksExactMut<'_, T> {}
/// `windows`.
#[derive(Clone)]
pub struct Windows<'a, T> {
    v: &'a [T],
    size: usize,
}
impl<'a, T> Iterator for Windows<'a, T> {
    type Item = &'a [T];
    #[inline(always)]
    fn next(&mut self) -> Option<&'a [T]> {
        if self.size > self.v.len() {
            return None;
        }
        // SAFETY: `size <= len`, and `len >= 1` since `size > 0`.
        unsafe {
            let w = from_raw_parts(self.v.as_ptr(), self.size);
            self.v = from_raw_parts(self.v.as_ptr().add(1), self.v.len() - 1);
            Some(w)
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = if self.size > self.v.len() {
            0
        } else {
            self.v.len() - self.size + 1
        };
        (n, Some(n))
    }
}
impl<T> ExactSizeIterator for Windows<'_, T> {}
/// `chunk_by`.
pub struct ChunkBy<'a, T, P> {
    v: &'a [T],
    pred: P,
}
impl<'a, T, P: FnMut(&T, &T) -> bool> Iterator for ChunkBy<'a, T, P> {
    type Item = &'a [T];
    #[inline]
    fn next(&mut self) -> Option<&'a [T]> {
        if self.v.is_empty() {
            return None;
        }
        let mut len = 1;
        while len < self.v.len() {
            // SAFETY: `len < v.len()`, so `len - 1` and `len` are in bounds.
            if !(self.pred)(unsafe { self.v.get_unchecked(len - 1) }, unsafe {
                self.v.get_unchecked(len)
            }) {
                break;
            }
            len += 1;
        }
        // SAFETY: `len <= v.len()`.
        let (head, tail) = unsafe { self.v.split_at_unchecked(len) };
        self.v = tail;
        Some(head)
    }
}
/// `split`.
pub struct Split<'a, T, P> {
    v: &'a [T],
    pred: P,
    finished: bool,
}
impl<'a, T, P: FnMut(&T) -> bool> Iterator for Split<'a, T, P> {
    type Item = &'a [T];
    #[inline]
    fn next(&mut self) -> Option<&'a [T]> {
        if self.finished {
            return None;
        }
        match self.v.position(&mut self.pred) {
            None => {
                self.finished = true;
                Some(self.v)
            }
            Some(i) => {
                // SAFETY: `position` returned `i < len`.
                let (head, tail) =
                    unsafe { (self.v.get_unchecked(..i), self.v.get_unchecked(i + 1..)) };
                self.v = tail;
                Some(head)
            }
        }
    }
}
