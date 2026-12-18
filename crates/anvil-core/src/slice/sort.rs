//! [`SliceSort`]: the slice sorts, selection and searches that do not allocate. The names differ from Rust's
//! `core`'s, so code written against it does not silently pick a different sort.
//!
//! There is no one sort for every input: the caller knows its data and picks the sort by name, with a one-line
//! reason at the call when it is not the default, as with the hash tables in `anvil_platform::collections`.
//! Strengths are relative to `core::sort_unstable`:
//!
//! | sort | data | strength |
//! |------|------|----------|
//! | [`SliceSort::sort_small`] | at most [`LEAF`] (24) elements, any order | insertion below 16, branchless network and merge from 16: no run check, no partition. Even with `core` below 16, faster from 16 to 24 |
//! | [`SliceSort::sort_presorted_by_key`] | almost in order: re-sorted every frame, a sorted list with a few appended; stable | insertion, `O(n + inversions)`: far faster than `core` when few keys moved. Quadratic on random input |
//! | `SliceExt::radix_sort_by_key` (`anvil-platform`, needs a scratch `Vec`) | `RadixKey` integer or float key, at least a few hundred elements; stable | no compares: faster than `core` on 32-bit keys, about even on 64-bit keys (eight passes; bytes all keys share are skipped) |
//! | [`SliceSort::unstable_sort`] | anything else: unknown size or order, compare keys (tuples, `total_cmp`) | introsort below; on par with `core` on small and on sorted, reversed, few-distinct input, somewhat slower on large random input |
//! | `SliceExt::sort` (`anvil-platform`) | as `unstable_sort`, when equal keys must keep their order | merge sort, allocates scratch |
//!
//! - [`SliceSort::unstable_sort_by`]: introsort in the shape of pdqsort. Input that is already one ascending or
//!   descending run is finished (or reversed) after one pass. Pivot: median of three, or the median of three
//!   medians from 64 elements up. Partition: cyclic branchless Lomuto (a gap walks along the scan; each element moves
//!   twice, the boundary advances by the compare's result, no branch depends on the data). Equal keys: when the pivot equals
//!   the pivot an ancestor partition left as the lower bound, everything equal to it is split off in one pass and
//!   never touched again, so many duplicates cost `O(n)`, not `O(n²)`. Leaves ([`LEAF`] or fewer) go to
//!   `small_sort` (as [`SliceSort::sort_small`]); after `2·log2(n)` bad partitions the range is heapsorted
//!   (`O(n log n)` worst case).
//! - [`SliceSort::select_nth_by`]: the same partition, recursing only into the side holding `n`.
//! - [`SliceSort::search_by`]: branchless binary search (halve the range, select the base with a conditional
//!   move), `Ok` at a match or `Err` at the insertion point.

use core::cmp::Ordering;
use core::ptr;

/// Runs this long or shorter are leaves, sorted by [`small_sort`]; also the limit of [`SliceSort::sort_small`].
/// (Insertion is fastest up to 16, the network path from 20 to 24; at 32 both lose to a partition.)
pub const LEAF: usize = 24;
/// Below this many elements [`small_sort`] is a plain insertion sort.
const SMALL_NET_MIN: usize = 16;
/// Largest element [`small_sort`] sorts through its stack buffer; bigger ones are insertion-sorted.
const SMALL_MAX_SIZE: usize = 32;

/// The non-allocating slice algorithms.
pub trait SliceSort<T> {
    /// Ascending, unstable.
    fn unstable_sort(&mut self)
    where
        T: Ord;
    /// By `cmp`, unstable.
    fn unstable_sort_by(&mut self, cmp: impl FnMut(&T, &T) -> Ordering);
    /// By a key computed at each compare, unstable.
    fn unstable_sort_by_key<K: Ord>(&mut self, key: impl FnMut(&T) -> K);
    /// Ascending, unstable, for at most [`LEAF`] (24) elements: no run check, no partitioning.
    fn sort_small(&mut self)
    where
        T: Ord;
    /// By a key computed at each compare, stable, for input already almost in order (a list re-sorted every
    /// frame, a sorted list with a few appended): insertion sort, `O(n + inversions)`, quadratic on random input.
    fn sort_presorted_by_key<K: Ord>(&mut self, key: impl FnMut(&T) -> K);
    /// Reorders so `self[n]` is the element a sort by `cmp` would put there, none after it less and none before
    /// it greater. `n < len`.
    fn select_nth_by(&mut self, n: usize, cmp: impl FnMut(&T, &T) -> Ordering);
    /// Binary search of an ascending slice: `Ok(index)` of a match, else `Err(insertion point)`.
    fn search(&self, x: &T) -> Result<usize, usize>
    where
        T: Ord;
    /// [`SliceSort::search`] by `f(element)` compared to the target.
    fn search_by(&self, f: impl FnMut(&T) -> Ordering) -> Result<usize, usize>;
    /// [`SliceSort::search`] of the slice ordered by `key`.
    fn search_by_key<K: Ord>(&self, k: &K, key: impl FnMut(&T) -> K) -> Result<usize, usize>;
    /// No element is less than the one before it.
    fn is_ascending(&self) -> bool
    where
        T: PartialOrd;
}

impl<T> SliceSort<T> for [T] {
    #[inline]
    fn unstable_sort(&mut self)
    where
        T: Ord,
    {
        sort(self, &mut |a: &T, b: &T| a < b);
    }

    #[inline]
    fn unstable_sort_by(&mut self, mut cmp: impl FnMut(&T, &T) -> Ordering) {
        sort(self, &mut |a: &T, b: &T| cmp(a, b) == Ordering::Less);
    }

    #[inline]
    fn unstable_sort_by_key<K: Ord>(&mut self, mut key: impl FnMut(&T) -> K) {
        sort(self, &mut |a: &T, b: &T| key(a) < key(b));
    }

    #[inline]
    fn sort_small(&mut self)
    where
        T: Ord,
    {
        debug_assert!(self.len() <= LEAF);
        small_sort(self, &mut |a: &T, b: &T| a < b);
    }

    #[inline]
    fn sort_presorted_by_key<K: Ord>(&mut self, mut key: impl FnMut(&T) -> K) {
        insertion(self, &mut |a: &T, b: &T| key(a) < key(b));
    }

    fn select_nth_by(&mut self, n: usize, mut cmp: impl FnMut(&T, &T) -> Ordering) {
        debug_assert!(n < self.len());
        let is_less = &mut |a: &T, b: &T| cmp(a, b) == Ordering::Less;
        let mut v = &mut *self;
        let mut n = n;
        let mut limit = 2 * log2(v.len());
        loop {
            if v.len() <= LEAF {
                small_sort(v, is_less);
                return;
            }
            if limit == 0 {
                heapsort(v, is_less);
                return;
            }
            limit -= 1;
            let p = choose_pivot(v, is_less);
            v.swap(0, p);
            let mid = partition(v, is_less);
            if mid == n {
                return;
            }
            v = if n < mid {
                &mut v[..mid]
            } else {
                n -= mid + 1;
                &mut v[mid + 1..]
            };
        }
    }

    #[inline]
    fn search(&self, x: &T) -> Result<usize, usize>
    where
        T: Ord,
    {
        self.search_by(|e| e.cmp(x))
    }

    #[inline]
    fn search_by(&self, mut f: impl FnMut(&T) -> Ordering) -> Result<usize, usize> {
        let mut size = self.len();
        if size == 0 {
            return Err(0);
        }
        let mut base = 0;
        while size > 1 {
            let half = size / 2;
            let mid = base + half;
            // SAFETY: `mid < base + size <= len`.
            let c = f(unsafe { self.get_unchecked(mid) });
            base = if c == Ordering::Greater { base } else { mid };
            size -= half;
        }
        // SAFETY: `base < len`.
        let c = f(unsafe { self.get_unchecked(base) });
        if c == Ordering::Equal {
            Ok(base)
        } else {
            Err(base + usize::from(c == Ordering::Less))
        }
    }

    #[inline]
    fn search_by_key<K: Ord>(&self, k: &K, mut key: impl FnMut(&T) -> K) -> Result<usize, usize> {
        self.search_by(|e| key(e).cmp(k))
    }

    #[inline]
    fn is_ascending(&self) -> bool
    where
        T: PartialOrd,
    {
        let mut i = 1;
        while i < self.len() {
            if self[i] < self[i - 1] {
                return false;
            }
            i += 1;
        }
        true
    }
}

#[inline]
fn log2(n: usize) -> u32 {
    usize::BITS - (n | 1).leading_zeros()
}

/// Introsort entry.
#[inline]
fn sort<T>(v: &mut [T], is_less: &mut impl FnMut(&T, &T) -> bool) {
    if v.len() < 2 {
        return;
    }
    if v.len() <= LEAF {
        small_sort(v, is_less);
        return;
    }
    // One ascending (non-descending) or strictly-then-non-increasing run covering all of `v`: done in one pass.
    // Random input leaves this at the second or third element.
    let len = v.len();
    let desc = is_less(&v[1], &v[0]);
    let mut run = 2;
    if desc {
        while run < len && !is_less(&v[run - 1], &v[run]) {
            run += 1;
        }
    } else {
        while run < len && !is_less(&v[run], &v[run - 1]) {
            run += 1;
        }
    }
    if run == len {
        if desc {
            v.reverse();
        }
        return;
    }
    quicksort(v, None, 2 * log2(len), is_less);
}

/// Sorts `v`. `pred`: the pivot of an ancestor partition that bounds `v` from below (every element `>=` it).
fn quicksort<'a, T>(
    mut v: &'a mut [T],
    mut pred: Option<&'a T>,
    mut limit: u32,
    is_less: &mut impl FnMut(&T, &T) -> bool,
) {
    loop {
        if v.len() <= LEAF {
            small_sort(v, is_less);
            return;
        }
        if limit == 0 {
            heapsort(v, is_less);
            return;
        }
        limit -= 1;
        let p = choose_pivot(v, is_less);
        v.swap(0, p);
        // The pivot equals the lower bound: split off everything equal to it (all `<=` pivot) and go on with the
        // rest, all greater.
        if let Some(pr) = pred
            && !is_less(pr, &v[0])
        {
            let mid = partition_le(v, is_less);
            v = &mut v[mid + 1..];
            continue;
        }
        let mid = partition(v, is_less);
        let (left, right) = v.split_at_mut(mid);
        let (pivot, right) = right.split_at_mut(1);
        let pivot = &pivot[0];
        // Recurse into the smaller side, loop on the larger (stack depth `O(log n)`).
        if left.len() < right.len() {
            quicksort(left, pred, limit, is_less);
            v = right;
            pred = Some(pivot);
        } else {
            quicksort(right, Some(pivot), limit, is_less);
            v = left;
        }
    }
}

/// Index of a good pivot: median of 3, or the pseudo-median of 9 from 64 elements up. (Recursive sampling over the
/// whole range is no faster.)
#[inline]
fn choose_pivot<T>(v: &[T], is_less: &mut impl FnMut(&T, &T) -> bool) -> usize {
    let len = v.len();
    let (a, b, c) = (len / 4, len / 2, len / 4 * 3);
    if len >= 64 {
        let a = median3(v, a - 1, a, a + 1, is_less);
        let b = median3(v, b - 1, b, b + 1, is_less);
        let c = median3(v, c - 1, c, c + 1, is_less);
        median3(v, a, b, c, is_less)
    } else {
        median3(v, a, b, c, is_less)
    }
}

#[inline]
fn median3<T>(
    v: &[T],
    a: usize,
    b: usize,
    c: usize,
    is_less: &mut impl FnMut(&T, &T) -> bool,
) -> usize {
    let x = is_less(&v[a], &v[b]);
    let y = is_less(&v[a], &v[c]);
    if x == y {
        // `a` is the smallest or the largest: the median is the larger / smaller of `b`, `c`.
        let z = is_less(&v[b], &v[c]);
        if z ^ x { c } else { b }
    } else {
        a
    }
}

/// Partitions around the pivot `v[0]`: elements less than it, the pivot, the rest. Returns the pivot's index.
#[inline]
fn partition<T>(v: &mut [T], is_less: &mut impl FnMut(&T, &T) -> bool) -> usize {
    let p = v.as_mut_ptr();
    // SAFETY: `len >= 2` (callers partition only runs longer than `LEAF`); the pivot at 0 is not in the range.
    // Compares read a bitwise stack copy of the pivot (never dropped: `v[0]` keeps ownership), which no store in the
    // loop can alias, so it stays in registers.
    let lt = unsafe {
        let pivot = core::mem::ManuallyDrop::new(ptr::read(p));
        lomuto(p.add(1), v.len() - 1, &mut |x: &T| is_less(x, &pivot))
    };
    v.swap(0, lt);
    lt
}

/// Partitions around the pivot `v[0]` into elements `<=` it, then greater. Returns the index of the last `<=`
/// element (a copy of the pivot's value).
#[inline]
fn partition_le<T>(v: &mut [T], is_less: &mut impl FnMut(&T, &T) -> bool) -> usize {
    let p = v.as_mut_ptr();
    // SAFETY: as in `partition`.
    unsafe {
        let pivot = core::mem::ManuallyDrop::new(ptr::read(p));
        lomuto(p.add(1), v.len() - 1, &mut |x: &T| !is_less(&pivot, x))
    }
}

/// Moves the `n >= 1` elements at `base` for which `left` holds to the front, the rest after them; returns how many
/// hold. Cyclic branchless Lomuto: the first element is lifted out, leaving a gap; at each scanned element the first
/// not-`left` element moves into the gap and the scanned one into its slot, the gap moves to the scanned slot and the
/// boundary advances by `left`'s result. The lifted element is placed last.
///
/// # Safety
/// `base..base + n` is valid and initialised; `left` reads nothing in it (the pivot lives outside).
#[inline]
unsafe fn lomuto<T>(base: *mut T, n: usize, left: &mut impl FnMut(&T) -> bool) -> usize {
    // SAFETY: indices `< n`; the gap holds a moved-out value until the final write, and `left` cannot panic into it
    // (panics abort). `ptr::copy` because `base + lt` may be the gap itself.
    unsafe {
        let lifted = ptr::read(base);
        let mut gap = base;
        let mut lt = 0;
        let mut i = 1;
        while i < n {
            let scan = base.add(i);
            let is_left = left(&*scan);
            let l = base.add(lt);
            ptr::copy(l, gap, 1);
            ptr::copy(scan, l, 1);
            gap = scan;
            lt += usize::from(is_left);
            i += 1;
        }
        let is_left = left(&lifted);
        let l = base.add(lt);
        ptr::copy(l, gap, 1);
        ptr::write(l, lifted);
        lt + usize::from(is_left)
    }
}

/// Sorts a leaf (at most [`LEAF`] elements) with few data-dependent branches: on random keys an insertion sort
/// mispredicts about once per element, which would be most of the sort's mispredicts. Small elements: each half is
/// sorted in place by a branchless network over its first 8 elements plus insertion of the few left over,
/// then one branchless bidirectional merge of the halves goes through a stack buffer and back.
#[inline]
fn small_sort<T>(v: &mut [T], is_less: &mut impl FnMut(&T, &T) -> bool) {
    let n = v.len();
    if n < SMALL_NET_MIN || size_of::<T>() > SMALL_MAX_SIZE {
        insertion(v, is_less);
        return;
    }
    debug_assert!(n <= LEAF);
    let half = n / 2;
    let p = v.as_mut_ptr();
    let mut buf = core::mem::MaybeUninit::<[T; LEAF]>::uninit();
    let s = buf.as_mut_ptr().cast::<T>();
    // SAFETY: halves are `8..=12` elements; every index `< n <= LEAF`. Elements move bitwise into `buf` and back, each
    // living in exactly one place at the end. Compares cannot panic into a half-moved state (panics abort).
    unsafe {
        sort_run(p, half, is_less);
        sort_run(p.add(half), n - half, is_less);
        bidirectional_merge(p, n, half, s, is_less);
        ptr::copy_nonoverlapping(s, p, n);
    }
}

/// Sorts the `8..=12` elements at `p` in place: a network over the first 8, then insertion of the rest.
///
/// # Safety
/// `p..p + n` is valid, `8 <= n <= 12`.
#[inline(always)]
unsafe fn sort_run<T>(p: *mut T, n: usize, is_less: &mut impl FnMut(&T, &T) -> bool) {
    // SAFETY: indices `< n`.
    unsafe {
        debug_assert!((8..=12).contains(&n));
        sort8(p, is_less);
        let mut i = 8;
        while i < n {
            insert_tail(p, i, is_less);
            i += 1;
        }
    }
}

/// Sorts 8 elements: the optimal 19-comparator network (depth 6).
///
/// # Safety
/// `p..p + 8` is valid.
#[inline(always)]
unsafe fn sort8<T>(p: *mut T, is_less: &mut impl FnMut(&T, &T) -> bool) {
    const NET: [(usize, usize); 19] = [
        (0, 2),
        (1, 3),
        (4, 6),
        (5, 7),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
        (0, 1),
        (2, 3),
        (4, 5),
        (6, 7),
        (2, 4),
        (3, 5),
        (1, 4),
        (3, 6),
        (1, 2),
        (3, 4),
        (5, 6),
    ];
    let mut k = 0;
    while k < NET.len() {
        // SAFETY: indices `< 8`, distinct within a pair.
        unsafe { cswap(p.add(NET[k].0), p.add(NET[k].1), is_less) };
        k += 1;
    }
}

/// Orders `*a`, `*b` by a branchless compare-exchange.
///
/// # Safety
/// `a`, `b` are distinct valid elements.
#[inline(always)]
unsafe fn cswap<T>(a: *mut T, b: *mut T, is_less: &mut impl FnMut(&T, &T) -> bool) {
    // SAFETY: bitwise copies of two distinct elements, written back as a permutation of themselves.
    unsafe {
        let x = core::mem::ManuallyDrop::new(ptr::read(a));
        let y = core::mem::ManuallyDrop::new(ptr::read(b));
        let swap = is_less(&y, &x);
        let lo: *const T = core::hint::select_unpredictable(swap, &*y, &*x);
        let hi: *const T = core::hint::select_unpredictable(swap, &*x, &*y);
        ptr::copy_nonoverlapping(lo, a, 1);
        ptr::copy_nonoverlapping(hi, b, 1);
    }
}

/// Inserts `p[i]` into the sorted `p[..i]`.
///
/// # Safety
/// `p..=p + i` is valid, `i >= 1`.
#[inline(always)]
unsafe fn insert_tail<T>(p: *mut T, i: usize, is_less: &mut impl FnMut(&T, &T) -> bool) {
    // SAFETY: indices `<= i`; the lifted element is written back before any read of its slot.
    unsafe {
        if !is_less(&*p.add(i), &*p.add(i - 1)) {
            return;
        }
        let x = ptr::read(p.add(i));
        let mut j = i;
        while j > 0 && is_less(&x, &*p.add(j - 1)) {
            ptr::copy_nonoverlapping(p.add(j - 1), p.add(j), 1);
            j -= 1;
        }
        ptr::write(p.add(j), x);
    }
}

/// Merges the sorted runs `src[..half]` and `src[half..n]` (`half == n / 2`) into `dst[..n]` from both ends at
/// once: each step places the smallest remaining element at the front and the largest at the back with one
/// compare, a pointer select and a copy each. The two chains are independent (twice the throughput of a one-sided
/// merge) and need no bounds checks: with a consistent order, `n / 2` steps from each end meet exactly, and the
/// middle element of an odd `n` comes from whichever run still has one.
///
/// # Safety
/// `src..src + n` is valid; `dst` has room for `n` and does not overlap it.
#[inline(always)]
unsafe fn bidirectional_merge<T>(
    src: *const T,
    n: usize,
    half: usize,
    dst: *mut T,
    is_less: &mut impl FnMut(&T, &T) -> bool,
) {
    // SAFETY: with `half == n / 2` and sorted runs, the front pointers stay below their run's end and the back
    // pointers at or above their run's start over `n / 2` steps.
    unsafe {
        let (mut l, mut r) = (src, src.add(half));
        let (mut l_rev, mut r_rev) = (src.add(half - 1), src.add(n - 1));
        let (mut d, mut d_rev) = (dst, dst.add(n - 1));
        let mut k = 0;
        while k < n / 2 {
            let take_r = is_less(&*r, &*l);
            ptr::copy_nonoverlapping(core::hint::select_unpredictable(take_r, r, l), d, 1);
            r = r.add(usize::from(take_r));
            l = l.add(usize::from(!take_r));
            d = d.add(1);

            let take_l = is_less(&*r_rev, &*l_rev);
            ptr::copy_nonoverlapping(
                core::hint::select_unpredictable(take_l, l_rev, r_rev),
                d_rev,
                1,
            );
            l_rev = l_rev.wrapping_sub(usize::from(take_l));
            r_rev = r_rev.wrapping_sub(usize::from(!take_l));
            d_rev = d_rev.sub(1);
            k += 1;
        }
        if n % 2 != 0 {
            let left_has = l <= l_rev;
            ptr::copy_nonoverlapping(core::hint::select_unpredictable(left_has, l, r), d, 1);
        }
    }
}

/// Insertion sort.
#[inline]
fn insertion<T>(v: &mut [T], is_less: &mut impl FnMut(&T, &T) -> bool) {
    let p = v.as_mut_ptr();
    for i in 1..v.len() {
        // SAFETY: `1 <= i < len`.
        unsafe { insert_tail(p, i, is_less) };
    }
}

/// Heapsort: the `O(n log n)` fallback.
fn heapsort<T>(v: &mut [T], is_less: &mut impl FnMut(&T, &T) -> bool) {
    let len = v.len();
    for i in (0..len / 2).rev() {
        sift(v, i, len, is_less);
    }
    for end in (1..len).rev() {
        v.swap(0, end);
        sift(v, 0, end, is_less);
    }
}

/// Moves `v[node]` down the max-heap `v[..end]`.
#[inline]
fn sift<T>(v: &mut [T], mut node: usize, end: usize, is_less: &mut impl FnMut(&T, &T) -> bool) {
    loop {
        let mut child = 2 * node + 1;
        if child >= end {
            return;
        }
        if child + 1 < end && is_less(&v[child], &v[child + 1]) {
            child += 1;
        }
        if !is_less(&v[node], &v[child]) {
            return;
        }
        v.swap(node, child);
        node = child;
    }
}
