//! `str`: the inherent methods in use and the pattern searches behind `find` / `split` / `trim`. A pattern is a
//! `char`, a `&str`, a `&[char]` or a `FnMut(char) -> bool`; each searches with its own specialised loop:
//! - an ASCII `char` is a byte search ([`find_byte`] / [`rfind_byte`]: 32 bytes per AVX2 compare); ASCII bytes never
//!   occur inside a multibyte sequence, so every hit is a char;
//! - `&str` compares its first and last byte at 32 positions per step ([`find_str`]) and checks the middle of each
//!   candidate;
//! - other char predicates decode one char per step.
//!
//! UTF-8 validation and the byte → `str` casts are [`crate::utf8`].

use crate::arch::{
    _mm256_and_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256, _mm256_movemask_epi8, _mm256_set1_epi8,
};
use crate::ops::Range;
use crate::panicking::panic_explicit;
use crate::slice::{self, SliceIndex};
use crate::utf8::{unchecked as from_utf8_unchecked, unchecked_mut as from_utf8_unchecked_mut};

/// Bit `k` set when `p[k] == x`, for the 32 bytes at `p`.
///
/// # Safety
/// `p..p + 32` is readable.
#[inline(always)]
unsafe fn eq_mask(p: *const u8, x: crate::arch::__m256i) -> u32 {
    // SAFETY: caller; unaligned load.
    _mm256_movemask_epi8(_mm256_cmpeq_epi8(
        unsafe { _mm256_loadu_si256(p.cast()) },
        x,
    )) as u32
}

/// Index of the first `x` in `h`.
#[inline]
fn find_byte(h: &[u8], x: u8) -> Option<usize> {
    let (n, p) = (h.len(), h.as_ptr());
    if n < 32 {
        return h.position(|&c| c == x);
    }
    let v = _mm256_set1_epi8(x as i8);
    let mut i = 0;
    while i + 32 <= n {
        // SAFETY: `i + 32 <= n`.
        let m = unsafe { eq_mask(p.add(i), v) };
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 32;
    }
    if i == n {
        return None;
    }
    // The last 32 bytes, minus the `i - (n - 32)` (1 to 31) already searched.
    // SAFETY: `n >= 32`.
    let m = unsafe { eq_mask(p.add(n - 32), v) } >> (i - (n - 32));
    if m != 0 {
        Some(i + m.trailing_zeros() as usize)
    } else {
        None
    }
}

/// Index of the last `x` in `h`.
#[inline]
fn rfind_byte(h: &[u8], x: u8) -> Option<usize> {
    let (n, p) = (h.len(), h.as_ptr());
    if n < 32 {
        let mut i = n;
        while i > 0 {
            i -= 1;
            if h[i] == x {
                return Some(i);
            }
        }
        return None;
    }
    let v = _mm256_set1_epi8(x as i8);
    let mut end = n;
    while end >= 32 {
        // SAFETY: `end <= n`.
        let m = unsafe { eq_mask(p.add(end - 32), v) };
        if m != 0 {
            return Some(end - 1 - m.leading_zeros() as usize);
        }
        end -= 32;
    }
    if end == 0 {
        return None;
    }
    // The first 32 bytes, of which only `..end` (1 to 31) are unsearched.
    // SAFETY: `n >= 32`.
    let m = unsafe { eq_mask(p, v) } << (32 - end);
    if m != 0 {
        Some(end - 1 - m.leading_zeros() as usize)
    } else {
        None
    }
}

/// Index of the first `n` in `h` (`1 <= n.len() <= h.len()`): candidates are the positions where the first and the
/// last byte of `n` both match, 32 positions per step; each is confirmed by comparing the bytes between.
#[inline]
fn find_str(h: &[u8], n: &[u8]) -> Option<usize> {
    debug_assert!(!n.is_empty() && n.len() <= h.len());
    let k = n.len() - 1;
    let starts = h.len() - k;
    let p = h.as_ptr();
    // SAFETY: `n` is nonempty.
    let (first, last) = unsafe { (*n.get_unchecked(0), *n.get_unchecked(k)) };
    // The bytes after the first (the last again, so a one-byte needle compares an empty range).
    // SAFETY (each `get_unchecked`): a start `j < starts` keeps `j..=j + k` inside `h`; `k + 1 == n.len()`.
    let mid = |j: usize| unsafe { h.get_unchecked(j + 1..j + k + 1) == n.get_unchecked(1..) };
    let mut i = 0;
    if starts >= 32 {
        let (vf, vl) = (_mm256_set1_epi8(first as i8), _mm256_set1_epi8(last as i8));
        while i + 32 <= starts {
            // SAFETY: the loads cover `i..i + 32` and `i + k..i + k + 32`, both inside `h` as `i + 32 <= starts`.
            let mut m = unsafe {
                let a = _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(i).cast()), vf);
                let b = _mm256_cmpeq_epi8(_mm256_loadu_si256(p.add(i + k).cast()), vl);
                _mm256_movemask_epi8(_mm256_and_si256(a, b)) as u32
            };
            while m != 0 {
                let j = i + m.trailing_zeros() as usize;
                if mid(j) {
                    return Some(j);
                }
                m &= m - 1;
            }
            i += 32;
        }
    }
    while i < starts {
        // SAFETY: `i < starts`.
        if unsafe { *h.get_unchecked(i) == first && *h.get_unchecked(i + k) == last } && mid(i) {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Whether `b` starts a UTF-8 sequence (is not a continuation byte).
#[inline(always)]
const fn is_boundary_byte(b: u8) -> bool {
    (b as i8) >= -0x40
}

impl SliceIndex<str> for Range<usize> {
    type Output = str;
    #[inline(always)]
    fn get(self, s: &str) -> Option<&str> {
        if self.start <= self.end && s.is_char_boundary(self.start) && s.is_char_boundary(self.end)
        {
            // SAFETY: both ends are boundaries in bounds.
            Some(unsafe { &*self.get_unchecked(s) })
        } else {
            None
        }
    }
    #[inline(always)]
    fn get_mut(self, s: &mut str) -> Option<&mut str> {
        if self.start <= self.end && s.is_char_boundary(self.start) && s.is_char_boundary(self.end)
        {
            // SAFETY: as above.
            Some(unsafe { &mut *self.get_unchecked_mut(s) })
        } else {
            None
        }
    }
    #[inline(always)]
    unsafe fn get_unchecked(self, s: *const str) -> *const str {
        // SAFETY: caller.
        unsafe { (self.get_unchecked(s as *const [u8])) as *const str }
    }
    #[inline(always)]
    unsafe fn get_unchecked_mut(self, s: *mut str) -> *mut str {
        // SAFETY: caller.
        unsafe { (self.get_unchecked_mut(s as *mut [u8])) as *mut str }
    }
    #[inline(always)]
    fn index(self, s: &str) -> &str {
        match self.get(s) {
            Some(r) => r,
            None => panic_explicit(),
        }
    }
    #[inline(always)]
    fn index_mut(self, s: &mut str) -> &mut str {
        match self.get_mut(s) {
            Some(r) => r,
            None => panic_explicit(),
        }
    }
}
macro_rules! str_range_index {
    ($($R:ty => |$r:ident, $len:ident| $to:expr;)*) => {$(
        impl SliceIndex<str> for $R {
            type Output = str;
            #[inline(always)]
            fn get(self, s: &str) -> Option<&str> { let ($r, $len) = (self, s.len()); ($to).get(s) }
            #[inline(always)]
            fn get_mut(self, s: &mut str) -> Option<&mut str> { let ($r, $len) = (self, s.len()); ($to).get_mut(s) }
            #[inline(always)]
            unsafe fn get_unchecked(self, s: *const str) -> *const str {
                let ($r, $len) = (self, (s as *const [u8]).len());
                // SAFETY: caller.
                unsafe { ($to).get_unchecked(s) }
            }
            #[inline(always)]
            unsafe fn get_unchecked_mut(self, s: *mut str) -> *mut str {
                let ($r, $len) = (self, (s as *mut [u8]).len());
                // SAFETY: caller.
                unsafe { ($to).get_unchecked_mut(s) }
            }
            #[inline(always)]
            fn index(self, s: &str) -> &str { let ($r, $len) = (self, s.len()); ($to).index(s) }
            #[inline(always)]
            fn index_mut(self, s: &mut str) -> &mut str { let ($r, $len) = (self, s.len()); ($to).index_mut(s) }
        }
    )*};
}
str_range_index! {
    crate::ops::RangeFrom<usize> => |r, len| r.start..len;
    crate::ops::RangeTo<usize> => |r, _len| 0..r.end;
    crate::ops::RangeFull => |_r, len| 0..len;
    crate::ops::RangeInclusive<usize> => |r, _len| r.start..r.end + 1;
    crate::ops::RangeToInclusive<usize> => |r, _len| 0..r.end + 1;
}
impl<I: SliceIndex<str>> crate::ops::Index<I> for str {
    type Output = I::Output;
    #[inline(always)]
    fn index(&self, index: I) -> &I::Output {
        index.index(self)
    }
}
impl<I: SliceIndex<str>> crate::ops::IndexMut<I> for str {
    #[inline(always)]
    fn index_mut(&mut self, index: I) -> &mut I::Output {
        index.index_mut(self)
    }
}

// ---------------------------------------------------------------- patterns

/// `core::str::pattern::Pattern`, the path code implementing patterns names.
pub mod pattern {
    pub use super::Pattern;
}

/// A string pattern: finds the first / last match as a byte range.
pub trait Pattern: Sized {
    /// The first match at or after the start of `haystack`.
    fn find_in(&mut self, haystack: &str) -> Option<(usize, usize)>;
    /// The last match.
    fn rfind_in(&mut self, haystack: &str) -> Option<(usize, usize)>;
    /// Whether `haystack` starts with a match; its length.
    fn prefix_len(&mut self, haystack: &str) -> Option<usize>;
    /// Whether `haystack` ends with a match; its length.
    fn suffix_len(&mut self, haystack: &str) -> Option<usize>;
}

/// A predicate over chars (`char`, `&[char]`, `[char; N]`, closures): one decode per step, unless [`Self::ascii`].
pub trait CharPredicate {
    fn matches(&mut self, c: char) -> bool;
    /// `Some(b)` when the predicate matches exactly the ASCII char `b`: the searches scan bytes.
    #[inline(always)]
    fn ascii(&self) -> Option<u8> {
        None
    }
}
impl CharPredicate for char {
    #[inline(always)]
    fn matches(&mut self, c: char) -> bool {
        *self == c
    }
    #[inline(always)]
    fn ascii(&self) -> Option<u8> {
        if self.is_ascii() {
            Some(*self as u8)
        } else {
            None
        }
    }
}
impl CharPredicate for &[char] {
    #[inline(always)]
    fn matches(&mut self, c: char) -> bool {
        self.contains(&c)
    }
}
impl<const N: usize> CharPredicate for [char; N] {
    #[inline(always)]
    fn matches(&mut self, c: char) -> bool {
        self.contains(&c)
    }
}
impl<const N: usize> CharPredicate for &[char; N] {
    #[inline(always)]
    fn matches(&mut self, c: char) -> bool {
        self.contains(&c)
    }
}
impl<F: FnMut(char) -> bool> CharPredicate for F {
    #[inline(always)]
    fn matches(&mut self, c: char) -> bool {
        self(c)
    }
}

/// Char predicates: an ASCII char by a byte search, others decode.
impl<P: CharPredicate> Pattern for P {
    #[inline]
    fn find_in(&mut self, haystack: &str) -> Option<(usize, usize)> {
        if let Some(b) = self.ascii() {
            return find_byte(haystack.as_bytes(), b).map(|i| (i, i + 1));
        }
        let mut it = haystack.char_indices();
        while let Some((i, c)) = it.next() {
            if self.matches(c) {
                return Some((i, i + c.len_utf8()));
            }
        }
        None
    }
    #[inline]
    fn rfind_in(&mut self, haystack: &str) -> Option<(usize, usize)> {
        if let Some(b) = self.ascii() {
            return rfind_byte(haystack.as_bytes(), b).map(|i| (i, i + 1));
        }
        let mut it = haystack.char_indices();
        while let Some((i, c)) = it.next_back() {
            if self.matches(c) {
                return Some((i, i + c.len_utf8()));
            }
        }
        None
    }
    #[inline]
    fn prefix_len(&mut self, haystack: &str) -> Option<usize> {
        if let Some(b) = self.ascii() {
            return if haystack.as_bytes().first() == Some(&b) {
                Some(1)
            } else {
                None
            };
        }
        match haystack.chars().next() {
            Some(c) if self.matches(c) => Some(c.len_utf8()),
            _ => None,
        }
    }
    #[inline]
    fn suffix_len(&mut self, haystack: &str) -> Option<usize> {
        if let Some(b) = self.ascii() {
            return if haystack.as_bytes().last() == Some(&b) {
                Some(1)
            } else {
                None
            };
        }
        match haystack.chars().next_back() {
            Some(c) if self.matches(c) => Some(c.len_utf8()),
            _ => None,
        }
    }
}
/// Substrings: [`find_str`] forward, a plain compare per position backward.
impl Pattern for &str {
    #[inline]
    fn find_in(&mut self, haystack: &str) -> Option<(usize, usize)> {
        let (h, n) = (haystack.as_bytes(), self.as_bytes());
        if n.is_empty() {
            return Some((0, 0));
        }
        if n.len() > h.len() {
            return None;
        }
        let i = find_str(h, n)?;
        Some((i, i + n.len()))
    }
    #[inline]
    fn rfind_in(&mut self, haystack: &str) -> Option<(usize, usize)> {
        let (h, n) = (haystack.as_bytes(), self.as_bytes());
        if n.len() > h.len() {
            return None;
        }
        let mut i = h.len() - n.len() + 1;
        while i > 0 {
            i -= 1;
            // SAFETY: `i <= h.len() - n.len()`.
            if unsafe { h.get_unchecked(i..i + n.len()) } == n {
                return Some((i, i + n.len()));
            }
        }
        None
    }
    #[inline(always)]
    fn prefix_len(&mut self, haystack: &str) -> Option<usize> {
        if haystack.as_bytes().starts_with(self.as_bytes()) {
            Some(self.len())
        } else {
            None
        }
    }
    #[inline(always)]
    fn suffix_len(&mut self, haystack: &str) -> Option<usize> {
        if haystack.as_bytes().ends_with(self.as_bytes()) {
            Some(self.len())
        } else {
            None
        }
    }
}
impl Pattern for &&str {
    #[inline(always)]
    fn find_in(&mut self, haystack: &str) -> Option<(usize, usize)> {
        let mut s: &str = self;
        s.find_in(haystack)
    }
    #[inline(always)]
    fn rfind_in(&mut self, haystack: &str) -> Option<(usize, usize)> {
        let mut s: &str = self;
        s.rfind_in(haystack)
    }
    #[inline(always)]
    fn prefix_len(&mut self, haystack: &str) -> Option<usize> {
        let mut s: &str = self;
        s.prefix_len(haystack)
    }
    #[inline(always)]
    fn suffix_len(&mut self, haystack: &str) -> Option<usize> {
        let mut s: &str = self;
        s.suffix_len(haystack)
    }
}

// ---------------------------------------------------------------- inherent methods

impl str {
    #[inline(always)]
    pub const fn len(&self) -> usize {
        self.as_bytes().len()
    }
    #[inline(always)]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }
    #[inline(always)]
    pub const fn as_bytes(&self) -> &[u8] {
        // SAFETY: same layout.
        unsafe { &*(self as *const str as *const [u8]) }
    }
    /// # Safety
    /// The bytes stay UTF-8.
    #[inline(always)]
    pub const unsafe fn as_bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: same layout; caller keeps the invariant.
        unsafe { &mut *(self as *mut str as *mut [u8]) }
    }
    #[inline(always)]
    pub const fn as_ptr(&self) -> *const u8 {
        self as *const str as *const u8
    }
    #[inline(always)]
    pub const fn as_mut_ptr(&mut self) -> *mut u8 {
        self as *mut str as *mut u8
    }
    #[inline(always)]
    pub const fn as_str(&self) -> &str {
        self
    }
    /// Whether `index` is 0, `len`, or starts a char.
    #[inline(always)]
    pub const fn is_char_boundary(&self, index: usize) -> bool {
        if index == 0 {
            return true;
        }
        if index >= self.len() {
            return index == self.len();
        }
        is_boundary_byte(self.as_bytes()[index])
    }
    #[inline(always)]
    pub fn get<I: SliceIndex<str>>(&self, i: I) -> Option<&I::Output> {
        i.get(self)
    }
    #[inline(always)]
    pub fn get_mut<I: SliceIndex<str>>(&mut self, i: I) -> Option<&mut I::Output> {
        i.get_mut(self)
    }
    /// # Safety
    /// In bounds, on boundaries.
    #[inline(always)]
    pub unsafe fn get_unchecked<I: SliceIndex<str>>(&self, i: I) -> &I::Output {
        // SAFETY: caller.
        unsafe { &*i.get_unchecked(self) }
    }
    /// `(self[..mid], self[mid..])`; traps unless `mid` is a boundary.
    #[inline(always)]
    pub fn split_at(&self, mid: usize) -> (&str, &str) {
        if !self.is_char_boundary(mid) {
            panic_explicit()
        }
        // SAFETY: a boundary in bounds.
        unsafe {
            (
                from_utf8_unchecked(self.as_bytes().get_unchecked(..mid)),
                from_utf8_unchecked(self.as_bytes().get_unchecked(mid..)),
            )
        }
    }
    #[inline(always)]
    pub fn split_at_mut(&mut self, mid: usize) -> (&mut str, &mut str) {
        if !self.is_char_boundary(mid) {
            panic_explicit()
        }
        // SAFETY: a boundary in bounds; the halves are disjoint.
        unsafe {
            let (a, b) = self.as_bytes_mut().split_at_mut_unchecked(mid);
            (from_utf8_unchecked_mut(a), from_utf8_unchecked_mut(b))
        }
    }
    #[inline(always)]
    pub fn chars(&self) -> Chars<'_> {
        Chars {
            iter: self.as_bytes().iter(),
        }
    }
    #[inline(always)]
    pub fn char_indices(&self) -> CharIndices<'_> {
        CharIndices {
            front: 0,
            iter: self.chars(),
        }
    }
    #[inline(always)]
    pub fn bytes(&self) -> Bytes<'_> {
        Bytes(self.as_bytes().iter())
    }
    /// The UTF-16 code units.
    #[inline(always)]
    pub fn encode_utf16(&self) -> EncodeUtf16<'_> {
        EncodeUtf16 {
            chars: self.chars(),
            extra: 0,
        }
    }
    #[inline(always)]
    pub fn contains<P: Pattern>(&self, mut pat: P) -> bool {
        pat.find_in(self).is_some()
    }
    #[inline(always)]
    pub fn starts_with<P: Pattern>(&self, mut pat: P) -> bool {
        pat.prefix_len(self).is_some()
    }
    #[inline(always)]
    pub fn ends_with<P: Pattern>(&self, mut pat: P) -> bool {
        pat.suffix_len(self).is_some()
    }
    #[inline(always)]
    pub fn find<P: Pattern>(&self, mut pat: P) -> Option<usize> {
        match pat.find_in(self) {
            Some((a, _)) => Some(a),
            None => None,
        }
    }
    #[inline(always)]
    pub fn rfind<P: Pattern>(&self, mut pat: P) -> Option<usize> {
        match pat.rfind_in(self) {
            Some((a, _)) => Some(a),
            None => None,
        }
    }
    #[inline(always)]
    pub fn strip_prefix<P: Pattern>(&self, mut prefix: P) -> Option<&str> {
        match prefix.prefix_len(self) {
            // SAFETY: a match ends on a boundary.
            Some(n) => Some(unsafe { self.get_unchecked(n..) }),
            None => None,
        }
    }
    #[inline(always)]
    pub fn strip_suffix<P: Pattern>(&self, mut suffix: P) -> Option<&str> {
        match suffix.suffix_len(self) {
            // SAFETY: a match starts on a boundary.
            Some(n) => Some(unsafe { self.get_unchecked(..self.len() - n) }),
            None => None,
        }
    }
    /// Before and after the first match.
    #[inline(always)]
    pub fn split_once<P: Pattern>(&self, mut delimiter: P) -> Option<(&str, &str)> {
        match delimiter.find_in(self) {
            // SAFETY: match ends are boundaries.
            Some((a, b)) => Some(unsafe { (self.get_unchecked(..a), self.get_unchecked(b..)) }),
            None => None,
        }
    }
    /// Before and after the last match.
    #[inline(always)]
    pub fn rsplit_once<P: Pattern>(&self, mut delimiter: P) -> Option<(&str, &str)> {
        match delimiter.rfind_in(self) {
            // SAFETY: match ends are boundaries.
            Some((a, b)) => Some(unsafe { (self.get_unchecked(..a), self.get_unchecked(b..)) }),
            None => None,
        }
    }
    #[inline(always)]
    pub fn split<P: Pattern>(&self, pat: P) -> Split<'_, P> {
        Split {
            rest: self,
            pat,
            done: false,
            limit: usize::MAX,
        }
    }
    /// At most `n` pieces; the last holds the rest.
    #[inline(always)]
    pub fn splitn<P: Pattern>(&self, n: usize, pat: P) -> Split<'_, P> {
        Split {
            rest: self,
            pat,
            done: n == 0,
            limit: n,
        }
    }
    #[inline(always)]
    pub fn rsplit<P: Pattern>(&self, pat: P) -> RSplit<'_, P> {
        RSplit {
            rest: self,
            pat,
            done: false,
        }
    }
    /// Pieces between runs of Unicode whitespace, none empty.
    #[inline(always)]
    pub fn split_whitespace(&self) -> SplitWhitespace<'_> {
        SplitWhitespace { rest: self }
    }
    /// Lines, without `\n` / `\r\n`; no final empty line.
    #[inline(always)]
    pub fn lines(&self) -> Lines<'_> {
        Lines { rest: self }
    }
    /// The matches of `pat` with their byte offsets, in order.
    #[inline(always)]
    pub fn match_indices<P: Pattern>(&self, pat: P) -> MatchIndices<'_, P> {
        MatchIndices {
            inner: Matches { rest: self, pat },
            base: self.as_ptr(),
        }
    }
    #[inline]
    pub fn trim(&self) -> &str {
        self.trim_start().trim_end()
    }
    #[inline]
    pub fn trim_start(&self) -> &str {
        let mut it = self.char_indices();
        while let Some((i, c)) = it.next() {
            if !c.is_whitespace() {
                // SAFETY: `i` is a boundary.
                return unsafe { self.get_unchecked(i..) };
            }
        }
        ""
    }
    #[inline]
    pub fn trim_end(&self) -> &str {
        let mut it = self.char_indices();
        while let Some((i, c)) = it.next_back() {
            if !c.is_whitespace() {
                // SAFETY: `i + len` is a boundary.
                return unsafe { self.get_unchecked(..i + c.len_utf8()) };
            }
        }
        ""
    }
    #[inline]
    pub fn trim_ascii(&self) -> &str {
        // SAFETY: trimming ASCII bytes keeps UTF-8.
        unsafe { from_utf8_unchecked(self.as_bytes().trim_ascii()) }
    }
    #[inline]
    pub fn trim_ascii_start(&self) -> &str {
        // SAFETY: as above.
        unsafe { from_utf8_unchecked(self.as_bytes().trim_ascii_start()) }
    }
    #[inline]
    pub fn trim_ascii_end(&self) -> &str {
        // SAFETY: as above.
        unsafe { from_utf8_unchecked(self.as_bytes().trim_ascii_end()) }
    }
    /// Without every leading and trailing match.
    #[inline]
    pub fn trim_matches<P: Pattern>(&self, mut pat: P) -> &str {
        let mut s = self;
        while let Some(n) = pat.prefix_len(s) {
            if n == 0 {
                break;
            }
            // SAFETY: a match ends on a boundary.
            s = unsafe { s.get_unchecked(n..) };
        }
        while let Some(n) = pat.suffix_len(s) {
            if n == 0 {
                break;
            }
            // SAFETY: a match starts on a boundary.
            s = unsafe { s.get_unchecked(..s.len() - n) };
        }
        s
    }
    #[inline]
    pub fn trim_start_matches<P: Pattern>(&self, mut pat: P) -> &str {
        let mut s = self;
        while let Some(n) = pat.prefix_len(s) {
            if n == 0 {
                break;
            }
            // SAFETY: a match ends on a boundary.
            s = unsafe { s.get_unchecked(n..) };
        }
        s
    }
    #[inline]
    pub fn trim_end_matches<P: Pattern>(&self, mut pat: P) -> &str {
        let mut s = self;
        while let Some(n) = pat.suffix_len(s) {
            if n == 0 {
                break;
            }
            // SAFETY: a match starts on a boundary.
            s = unsafe { s.get_unchecked(..s.len() - n) };
        }
        s
    }
    #[inline(always)]
    pub fn is_ascii(&self) -> bool {
        self.as_bytes().is_ascii()
    }
    #[inline(always)]
    pub fn eq_ignore_ascii_case(&self, other: &str) -> bool {
        self.as_bytes().eq_ignore_ascii_case(other.as_bytes())
    }
    #[inline(always)]
    pub fn make_ascii_lowercase(&mut self) {
        // SAFETY: ASCII case changes keep UTF-8.
        unsafe { self.as_bytes_mut().make_ascii_lowercase() }
    }
    #[inline(always)]
    pub fn make_ascii_uppercase(&mut self) {
        // SAFETY: as above.
        unsafe { self.as_bytes_mut().make_ascii_uppercase() }
    }
}

impl Default for &mut str {
    #[inline(always)]
    fn default() -> Self {
        // SAFETY: the empty slice is UTF-8.
        unsafe { from_utf8_unchecked_mut(&mut []) }
    }
}

// ---------------------------------------------------------------- iterators

/// Decodes the next char from a byte iterator over valid UTF-8.
#[inline(always)]
fn next_code_point(bytes: &mut slice::Iter<'_, u8>) -> Option<u32> {
    let x = *bytes.next()?;
    if x < 0x80 {
        return Some(x as u32);
    }
    // SAFETY (all `unwrap_unchecked`): valid UTF-8 has the continuation bytes the lead byte announces.
    let y = unsafe { *bytes.next().unwrap_unchecked() } as u32 & 0x3f;
    if x < 0xe0 {
        return Some(((x as u32 & 0x1f) << 6) | y);
    }
    let z = unsafe { *bytes.next().unwrap_unchecked() } as u32 & 0x3f;
    if x < 0xf0 {
        return Some(((x as u32 & 0x0f) << 12) | (y << 6) | z);
    }
    let w = unsafe { *bytes.next().unwrap_unchecked() } as u32 & 0x3f;
    Some(((x as u32 & 0x07) << 18) | (y << 12) | (z << 6) | w)
}
/// Decodes the previous char.
#[inline(always)]
fn next_code_point_reverse(bytes: &mut slice::Iter<'_, u8>) -> Option<u32> {
    let w = *bytes.next_back()?;
    if w < 0x80 {
        return Some(w as u32);
    }
    // SAFETY: valid UTF-8 has the lead byte before its continuation bytes.
    let mut acc = w as u32 & 0x3f;
    let mut shift = 6;
    loop {
        let b = unsafe { *bytes.next_back().unwrap_unchecked() };
        if is_boundary_byte(b) {
            let lead_bits = match shift {
                6 => 0x1f,
                12 => 0x0f,
                _ => 0x07,
            };
            return Some(((b as u32 & lead_bits) << shift) | acc);
        }
        acc |= (b as u32 & 0x3f) << shift;
        shift += 6;
    }
}

/// `str::chars`.
#[derive(Clone)]
pub struct Chars<'a> {
    iter: slice::Iter<'a, u8>,
}
impl<'a> Chars<'a> {
    #[inline(always)]
    pub fn as_str(&self) -> &'a str {
        // SAFETY: the rest of a valid string, from a boundary.
        unsafe { from_utf8_unchecked(self.iter.as_slice()) }
    }
}
impl Iterator for Chars<'_> {
    type Item = char;
    #[inline(always)]
    fn next(&mut self) -> Option<char> {
        // SAFETY: decoded from valid UTF-8.
        next_code_point(&mut self.iter).map(|c| unsafe { char::from_u32_unchecked(c) })
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.iter.len();
        (n.div_ceil(4), Some(n))
    }
    /// The bytes that start a char: one vectorised pass, no decoding.
    #[inline]
    fn count(self) -> usize {
        self.iter
            .as_slice()
            .iter()
            .filter(|&&b| is_boundary_byte(b))
            .count()
    }
}
impl DoubleEndedIterator for Chars<'_> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<char> {
        // SAFETY: decoded from valid UTF-8.
        next_code_point_reverse(&mut self.iter).map(|c| unsafe { char::from_u32_unchecked(c) })
    }
}
/// `str::char_indices`.
#[derive(Clone)]
pub struct CharIndices<'a> {
    front: usize,
    iter: Chars<'a>,
}
impl<'a> CharIndices<'a> {
    #[inline(always)]
    pub fn as_str(&self) -> &'a str {
        self.iter.as_str()
    }
}
impl Iterator for CharIndices<'_> {
    type Item = (usize, char);
    #[inline(always)]
    fn next(&mut self) -> Option<(usize, char)> {
        let before = self.iter.iter.len();
        let c = self.iter.next()?;
        let i = self.front;
        self.front += before - self.iter.iter.len();
        Some((i, c))
    }
}
impl DoubleEndedIterator for CharIndices<'_> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<(usize, char)> {
        let c = self.iter.next_back()?;
        Some((self.front + self.iter.iter.len(), c))
    }
}
/// `str::encode_utf16`: the second unit of a surrogate pair waits in `extra`.
#[derive(Clone)]
pub struct EncodeUtf16<'a> {
    chars: Chars<'a>,
    extra: u16,
}
impl Iterator for EncodeUtf16<'_> {
    type Item = u16;
    #[inline]
    fn next(&mut self) -> Option<u16> {
        if self.extra != 0 {
            let u = self.extra;
            self.extra = 0;
            return Some(u);
        }
        let mut buf = [0u16; 2];
        let n = self.chars.next()?.encode_utf16(&mut buf).len();
        if n == 2 {
            self.extra = buf[1];
        }
        Some(buf[0])
    }
}
/// `str::bytes`.
#[derive(Clone)]
pub struct Bytes<'a>(slice::Iter<'a, u8>);
impl Iterator for Bytes<'_> {
    type Item = u8;
    #[inline(always)]
    fn next(&mut self) -> Option<u8> {
        self.0.next().copied()
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.0.size_hint()
    }
}
impl DoubleEndedIterator for Bytes<'_> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<u8> {
        self.0.next_back().copied()
    }
}
impl ExactSizeIterator for Bytes<'_> {}

/// `str::split` / `splitn`.
pub struct Split<'a, P> {
    rest: &'a str,
    pat: P,
    done: bool,
    limit: usize,
}
impl<'a, P: Pattern> Iterator for Split<'a, P> {
    type Item = &'a str;
    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        if self.done {
            return None;
        }
        if self.limit == 1 {
            self.done = true;
            return Some(self.rest);
        }
        match self.pat.find_in(self.rest) {
            Some((a, b)) => {
                // SAFETY: match ends are boundaries.
                let (head, tail) =
                    unsafe { (self.rest.get_unchecked(..a), self.rest.get_unchecked(b..)) };
                self.rest = tail;
                self.limit -= 1;
                // An empty match never advances; end there instead of looping.
                if a == b {
                    self.done = true;
                }
                Some(head)
            }
            None => {
                self.done = true;
                Some(self.rest)
            }
        }
    }
}
/// `str::rsplit`.
pub struct RSplit<'a, P> {
    rest: &'a str,
    pat: P,
    done: bool,
}
impl<'a, P: Pattern> Iterator for RSplit<'a, P> {
    type Item = &'a str;
    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        if self.done {
            return None;
        }
        match self.pat.rfind_in(self.rest) {
            Some((a, b)) => {
                // SAFETY: match ends are boundaries.
                let (head, tail) =
                    unsafe { (self.rest.get_unchecked(..a), self.rest.get_unchecked(b..)) };
                self.rest = head;
                if a == b {
                    self.done = true;
                }
                Some(tail)
            }
            None => {
                self.done = true;
                Some(self.rest)
            }
        }
    }
}
/// `str::split_whitespace`.
#[derive(Clone)]
pub struct SplitWhitespace<'a> {
    rest: &'a str,
}
impl<'a> Iterator for SplitWhitespace<'a> {
    type Item = &'a str;
    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        let s = self.rest.trim_start();
        if s.is_empty() {
            self.rest = s;
            return None;
        }
        let mut it = s.char_indices();
        while let Some((i, c)) = it.next() {
            if c.is_whitespace() {
                // SAFETY: `i` is a boundary.
                let (word, tail) = unsafe { (s.get_unchecked(..i), s.get_unchecked(i..)) };
                self.rest = tail;
                return Some(word);
            }
        }
        self.rest = "";
        Some(s)
    }
}
/// `str::lines`.
#[derive(Clone)]
pub struct Lines<'a> {
    rest: &'a str,
}
impl<'a> Iterator for Lines<'a> {
    type Item = &'a str;
    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        if self.rest.is_empty() {
            return None;
        }
        let (mut line, tail) = match find_byte(self.rest.as_bytes(), b'\n') {
            // SAFETY: `\n` is ASCII, so `i` and `i + 1` are boundaries.
            Some(i) => unsafe {
                (
                    self.rest.get_unchecked(..i),
                    self.rest.get_unchecked(i + 1..),
                )
            },
            None => (self.rest, ""),
        };
        if line.as_bytes().last() == Some(&b'\r') {
            // SAFETY: `\r` is ASCII.
            line = unsafe { line.get_unchecked(..line.len() - 1) };
        }
        self.rest = tail;
        Some(line)
    }
}
/// `str::match_indices`: `matches` with each match's offset from the haystack start.
pub struct MatchIndices<'a, P> {
    inner: Matches<'a, P>,
    base: *const u8,
}
impl<'a, P: Pattern> Iterator for MatchIndices<'a, P> {
    type Item = (usize, &'a str);
    #[inline]
    fn next(&mut self) -> Option<(usize, &'a str)> {
        let m = self.inner.next()?;
        Some((m.as_ptr().addr() - self.base.addr(), m))
    }
}
/// The matches of a pattern, in order (behind [`MatchIndices`]).
pub struct Matches<'a, P> {
    rest: &'a str,
    pat: P,
}
impl<'a, P: Pattern> Iterator for Matches<'a, P> {
    type Item = &'a str;
    #[inline]
    fn next(&mut self) -> Option<&'a str> {
        let (a, b) = self.pat.find_in(self.rest)?;
        // SAFETY: match ends are boundaries.
        let m = unsafe { self.rest.get_unchecked(a..b) };
        // SAFETY: as above; an empty match advances one char to make progress.
        self.rest = unsafe {
            if b > a {
                self.rest.get_unchecked(b..)
            } else {
                match self.rest.get(b..).and_then(|r| r.chars().next()) {
                    Some(c) => self.rest.get_unchecked(b + c.len_utf8()..),
                    None => "",
                }
            }
        };
        Some(m)
    }
}
