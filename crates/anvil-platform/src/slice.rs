//! [`SliceExt`]: the slice methods `alloc` adds (owned copies, joins, the stable sorts), for any slice, array or
//! [`Vec`]. `core::slice::SliceSort`'s `unstable_sort*` (in the prelude) are the choice where equal elements
//! are interchangeable.
//!
//! The stable sort is a top-down merge sort: runs of up to [`INSERTION`] elements by insertion sort, halves whose
//! boundary is already ordered are not merged (sorted and presorted input costs one compare per run), and a merge
//! copies the left half to one scratch buffer of `len / 2` allocated once per sort. Panics abort, so no merge
//! carries a hole guard.

use crate::heap;
use crate::string::String;
use crate::vec::{CloneIntoRaw, Vec};
use core::alloc::Layout;
use core::borrow::Borrow;
use core::cmp::Ordering;
use core::mem::{MaybeUninit, size_of};
use core::ptr;

/// Runs this long or shorter are insertion-sorted.
const INSERTION: usize = 20;

pub use core::slice::SliceSort;

/// A key [`SliceExt::radix_sort_by_key`] sorts by: `BYTES` low bytes of `bits()`, whose unsigned order is the
/// key's order (signed integers flip the sign bit, floats map to their total order).
pub trait RadixKey: Copy {
    const BYTES: usize;
    fn bits(self) -> u64;
}

macro_rules! radix_unsigned {
    ($($t:ty),*) => {$(
        impl RadixKey for $t {
            const BYTES: usize = size_of::<$t>();
            #[inline(always)]
            fn bits(self) -> u64 {
                self as u64
            }
        }
    )*};
}
radix_unsigned!(u8, u16, u32, u64, usize);

macro_rules! radix_signed {
    ($($t:ty => $u:ty),*) => {$(
        impl RadixKey for $t {
            const BYTES: usize = size_of::<$t>();
            #[inline(always)]
            fn bits(self) -> u64 {
                ((self as $u) ^ (1 << (<$u>::BITS - 1))) as u64
            }
        }
    )*};
}
radix_signed!(i8 => u8, i16 => u16, i32 => u32, i64 => u64, isize => usize);

impl RadixKey for f32 {
    const BYTES: usize = 4;
    /// `total_cmp` order: negatives have every bit flipped, positives only the sign bit.
    #[inline(always)]
    fn bits(self) -> u64 {
        let b = self.to_bits();
        u64::from(b ^ (((b as i32 >> 31) as u32) | 0x8000_0000))
    }
}

impl RadixKey for f64 {
    const BYTES: usize = 8;
    /// `total_cmp` order, as for `f32`.
    #[inline(always)]
    fn bits(self) -> u64 {
        let b = self.to_bits();
        b ^ (((b as i64 >> 63) as u64) | 0x8000_0000_0000_0000)
    }
}

/// Slice methods that allocate or sort stably.
pub trait SliceExt<T> {
    /// Stable sort by an integer or float key ([`RadixKey`]), for many elements: least-significant-digit radix
    /// sort by bytes. One pass counts every byte of every key; then one scatter per byte, skipping bytes every key
    /// shares. No compares, so its time does not depend on the order of the input. `scratch` is reused buffer
    /// space (cleared, grown to `len`). Up to [`RADIX_MIN`] elements it insertion-sorts instead (stable, no
    /// allocation).
    fn radix_sort_by_key<K: RadixKey>(&mut self, scratch: &mut Vec<T>, key: impl FnMut(&T) -> K)
    where
        T: Copy;
    /// An owned copy (a `memcpy` for `Copy` elements).
    fn to_vec(&self) -> Vec<T>
    where
        T: Clone;
    /// `n` copies one after another.
    fn repeat(&self, n: usize) -> Vec<T>
    where
        T: Copy;
    /// Stable ascending sort.
    fn sort(&mut self)
    where
        T: Ord;
    /// Stable sort by `cmp`.
    fn sort_by(&mut self, cmp: impl FnMut(&T, &T) -> Ordering);
    /// Stable sort by a key, computed for each compare.
    fn sort_by_key<K: Ord>(&mut self, key: impl FnMut(&T) -> K);
    /// Stable sort by a key, computed once per element.
    fn sort_by_cached_key<K: Ord>(&mut self, key: impl FnMut(&T) -> K);
    /// The parts joined by `sep`: text for `str` parts, a vector for slice parts.
    fn join<Sep>(&self, sep: Sep) -> <Self as Join<Sep>>::Output
    where
        Self: Join<Sep>;
    /// The parts one after another.
    fn concat<Item: ?Sized>(&self) -> <Self as Concat<Item>>::Output
    where
        Self: Concat<Item>;
}

/// Up to this many elements [`SliceExt::radix_sort_by_key`] insertion-sorts: the histogram clear and prefix sums
/// cost more than the compares.
pub const RADIX_MIN: usize = core::slice::sort::LEAF;

impl<T> SliceExt<T> for [T] {
    fn radix_sort_by_key<K: RadixKey>(&mut self, scratch: &mut Vec<T>, mut key: impl FnMut(&T) -> K)
    where
        T: Copy,
    {
        let n = self.len();
        if n <= RADIX_MIN {
            self.sort_presorted_by_key(|x| key(x).bits());
            return;
        }
        debug_assert!(n <= u32::MAX as usize);
        let mut hist = [[0u32; 256]; 8];
        for x in self.iter() {
            let k = key(x).bits();
            for (d, h) in hist.iter_mut().enumerate().take(K::BYTES) {
                h[(k >> (8 * d)) as usize & 0xFF] += 1;
            }
        }
        scratch.clear();
        scratch.reserve(n);
        let first = key(&self[0]).bits();
        let (mut src, mut dst) = (self.as_mut_ptr(), scratch.as_mut_ptr());
        let mut in_scratch = false;
        for (d, h) in hist.iter().enumerate().take(K::BYTES) {
            // Every key has the same byte here: the pass would not move anything.
            if h[(first >> (8 * d)) as usize & 0xFF] as usize == n {
                continue;
            }
            let mut off = [0u32; 256];
            let mut sum = 0;
            for (o, &c) in off.iter_mut().zip(h) {
                *o = sum;
                sum += c;
            }
            // SAFETY: `src` holds `n` elements, `dst` has room for `n`; the offsets of all bytes sum to `n`, so every
            // write lands below `dst + n`, each slot once. `T: Copy`: bitwise copies.
            unsafe {
                for i in 0..n {
                    let x = src.add(i);
                    let b = (key(&*x).bits() >> (8 * d)) as usize & 0xFF;
                    let o = off.get_unchecked_mut(b);
                    ptr::copy_nonoverlapping(x, dst.add(*o as usize), 1);
                    *o += 1;
                }
            }
            (src, dst) = (dst, src);
            in_scratch = !in_scratch;
        }
        if in_scratch {
            // SAFETY: `src` is the scratch buffer holding all `n` sorted elements.
            unsafe { ptr::copy_nonoverlapping(src, self.as_mut_ptr(), n) };
        }
    }

    #[inline]
    fn to_vec(&self) -> Vec<T>
    where
        T: Clone,
    {
        let mut v = Vec::with_capacity(self.len());
        // SAFETY: room for `len` elements, written before the length covers them.
        unsafe {
            T::clone_into_raw(self, v.as_mut_ptr());
            v.set_len(self.len());
        }
        v
    }

    fn repeat(&self, n: usize) -> Vec<T>
    where
        T: Copy,
    {
        let mut v = Vec::with_capacity(self.len() * n);
        for _ in 0..n {
            v.extend_from_slice(self);
        }
        v
    }

    #[inline]
    fn sort(&mut self)
    where
        T: Ord,
    {
        stable_sort(self, &mut |a: &T, b: &T| a.lt(b));
    }

    #[inline]
    fn sort_by(&mut self, mut cmp: impl FnMut(&T, &T) -> Ordering) {
        stable_sort(self, &mut |a: &T, b: &T| cmp(a, b) == Ordering::Less);
    }

    #[inline]
    fn sort_by_key<K: Ord>(&mut self, mut key: impl FnMut(&T) -> K) {
        stable_sort(self, &mut |a: &T, b: &T| key(a).lt(&key(b)));
    }

    fn sort_by_cached_key<K: Ord>(&mut self, mut key: impl FnMut(&T) -> K) {
        let len = self.len();
        if len < 2 {
            return;
        }
        let mut keys: Vec<(K, u32)> = self
            .iter()
            .enumerate()
            .map(|(i, x)| (key(x), i as u32))
            .collect();
        // Index order breaks ties, so an unstable sort of the pairs is stable for the elements.
        SliceSort::unstable_sort(&mut keys[..]);
        for i in 0..len {
            let mut j = keys[i].1 as usize;
            while j < i {
                j = keys[j].1 as usize;
            }
            keys[i].1 = j as u32;
            self.swap(i, j);
        }
    }

    #[inline]
    fn join<Sep>(&self, sep: Sep) -> <Self as Join<Sep>>::Output
    where
        Self: Join<Sep>,
    {
        Join::join(self, sep)
    }

    #[inline]
    fn concat<Item: ?Sized>(&self) -> <Self as Concat<Item>>::Output
    where
        Self: Concat<Item>,
    {
        Concat::concat(self)
    }
}

/// Joining a slice's parts with a separator.
pub trait Join<Sep> {
    type Output;
    fn join(slice: &Self, sep: Sep) -> Self::Output;
}

impl<S: Borrow<str>> Join<&str> for [S] {
    type Output = String;
    fn join(slice: &Self, sep: &str) -> String {
        let n = slice.iter().map(|s| s.borrow().len()).sum::<usize>()
            + sep.len() * slice.len().saturating_sub(1);
        let mut out = String::with_capacity(n);
        for (i, s) in slice.iter().enumerate() {
            if i != 0 {
                out.push_str(sep);
            }
            out.push_str(s.borrow());
        }
        out
    }
}

impl<S: Borrow<str>> Join<char> for [S] {
    type Output = String;
    fn join(slice: &Self, sep: char) -> String {
        Join::join(slice, &*sep.encode_utf8(&mut [0; 4]))
    }
}

impl<T: Clone, V: Borrow<[T]>> Join<&T> for [V] {
    type Output = Vec<T>;
    fn join(slice: &Self, sep: &T) -> Vec<T> {
        let mut out = Vec::new();
        for (i, s) in slice.iter().enumerate() {
            if i != 0 {
                out.push(sep.clone());
            }
            out.extend_from_slice(s.borrow());
        }
        out
    }
}

impl<T: Clone, V: Borrow<[T]>> Join<&[T]> for [V] {
    type Output = Vec<T>;
    fn join(slice: &Self, sep: &[T]) -> Vec<T> {
        let mut out = Vec::new();
        for (i, s) in slice.iter().enumerate() {
            if i != 0 {
                out.extend_from_slice(sep);
            }
            out.extend_from_slice(s.borrow());
        }
        out
    }
}

/// Concatenating a slice's parts.
pub trait Concat<Item: ?Sized> {
    type Output;
    fn concat(slice: &Self) -> Self::Output;
}

impl<S: Borrow<str>> Concat<str> for [S] {
    type Output = String;
    fn concat(slice: &Self) -> String {
        Join::join(slice, "")
    }
}

impl<T: Clone, V: Borrow<[T]>> Concat<T> for [V] {
    type Output = Vec<T>;
    fn concat(slice: &Self) -> Vec<T> {
        let mut out = Vec::with_capacity(slice.iter().map(|s| s.borrow().len()).sum());
        for s in slice {
            out.extend_from_slice(s.borrow());
        }
        out
    }
}

/// Stable sort by `is_less`.
pub fn stable_sort<T>(v: &mut [T], is_less: &mut impl FnMut(&T, &T) -> bool) {
    let len = v.len();
    if len < 2 || size_of::<T>() == 0 {
        return;
    }
    if len <= INSERTION {
        insertion(v, is_less);
        return;
    }
    let half = len / 2;
    let l = Layout::array::<T>(half).unwrap_or_else(|_| heap::oom());
    // SAFETY: a non-zero layout for `half` elements, freed below with the same layout.
    unsafe {
        let buf = heap::alloc(l).cast::<MaybeUninit<T>>();
        merge_sort(v, buf, is_less);
        heap::dealloc(buf.cast(), l);
    }
}

/// Sorts `v` (longer than [`INSERTION`]) with scratch `buf` of `v.len() / 2` elements.
///
/// # Safety
/// `buf` has room for `v.len() / 2` elements and does not overlap `v`.
unsafe fn merge_sort<T>(
    v: &mut [T],
    buf: *mut MaybeUninit<T>,
    is_less: &mut impl FnMut(&T, &T) -> bool,
) {
    let len = v.len();
    if len <= INSERTION {
        insertion(v, is_less);
        return;
    }
    let mid = len / 2;
    // SAFETY: each half needs at most `mid / 2 + 1 <= len / 2` scratch elements.
    unsafe {
        merge_sort(&mut v[..mid], buf, is_less);
        merge_sort(&mut v[mid..], buf, is_less);
    }
    if !is_less(&v[mid], &v[mid - 1]) {
        return;
    }
    // SAFETY: the left half moves to `buf`; each output slot is written once from the left copy or the right
    // half (whose read cursor stays at or ahead of the write cursor); the left remainder fills the end.
    unsafe {
        let p = v.as_mut_ptr();
        let b = buf.cast::<T>();
        ptr::copy_nonoverlapping(p, b, mid);
        let (mut l, le) = (b, b.add(mid));
        let (mut r, re) = (p.add(mid), p.add(len));
        let mut o = p;
        while l < le && r < re {
            let take_r = is_less(&*r, &*l);
            let src = if take_r { r } else { l };
            ptr::copy_nonoverlapping(src, o, 1);
            r = r.add(take_r as usize);
            l = l.add(!take_r as usize);
            o = o.add(1);
        }
        ptr::copy_nonoverlapping(l, o, le.offset_from_unsigned(l));
    }
}

/// Insertion sort, stable.
fn insertion<T>(v: &mut [T], is_less: &mut impl FnMut(&T, &T) -> bool) {
    let p = v.as_mut_ptr();
    for i in 1..v.len() {
        // SAFETY: indices below `i + 1` are in bounds; the taken element fills the hole the shifts leave.
        unsafe {
            if !is_less(&*p.add(i), &*p.add(i - 1)) {
                continue;
            }
            let x = core::mem::ManuallyDrop::new(p.add(i).read());
            let mut j = i;
            while j > 0 && is_less(&x, &*p.add(j - 1)) {
                ptr::copy_nonoverlapping(p.add(j - 1), p.add(j), 1);
                j -= 1;
            }
            ptr::copy_nonoverlapping(&*x, p.add(j), 1);
        }
    }
}
