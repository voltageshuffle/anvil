//! [`String`]: UTF-8 text over [`Vec<u8>`](crate::vec::Vec), in place of `alloc`'s; 16 bytes. It also serves where
//! `alloc` code uses `Box<str>`. [`format!`](crate::format) builds one from pieces, [`ToString`] from any
//! [`Fmt`](crate::fmt::Fmt) value, and [`StrExt`] holds the `str` methods that return owned text.
//!
//! Hashing a `String` hashes its `str`, so maps keyed by `String` look up by `&str`.
//!
//! `to_lowercase`/`to_uppercase` map each character on its own (Unicode's simple and special mappings from
//! `core`); unlike `alloc`'s they skip the Greek final-sigma context rule, which no engine or game text needs.

use crate::borrow::Cow;
use crate::vec::{Vec, range_of};
use core::borrow::{Borrow, BorrowMut};
use core::hash::{Hash, Hasher};
use core::ops::{Add, AddAssign, Deref, DerefMut, RangeBounds};
use core::str;
use core::str::pattern::Pattern;

/// Owned UTF-8 text on the engine heap.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct String {
    v: Vec<u8>,
}

impl String {
    #[inline]
    pub const fn new() -> Self {
        Self { v: Vec::new() }
    }

    #[inline]
    pub fn with_capacity(n: usize) -> Self {
        Self {
            v: Vec::with_capacity(n),
        }
    }

    /// Text from bytes that must be UTF-8.
    pub fn from_utf8(v: Vec<u8>) -> Result<Self, FromUtf8Error> {
        let valid_up_to = crate::utf8::valid_up_to(&v);
        if valid_up_to == v.len() {
            Ok(Self { v })
        } else {
            Err(FromUtf8Error {
                bytes: v,
                valid_up_to,
            })
        }
    }

    /// Text from bytes, each maximal ill-formed subpart replaced by one U+FFFD; borrows when the bytes are valid.
    pub fn from_utf8_lossy(b: &[u8]) -> Cow<'_, str> {
        let (valid, bad) = crate::utf8::chunk(b);
        if bad == 0 {
            // SAFETY: all of `b` is UTF-8.
            return Cow::Borrowed(unsafe { crate::utf8::unchecked(b) });
        }
        let mut s = Self::with_capacity(b.len() + 2);
        let mut rest = b;
        let (mut valid, mut bad) = (valid, bad);
        loop {
            // SAFETY: `chunk`'s prefix is UTF-8.
            s.push_str(unsafe { crate::utf8::unchecked(&rest[..valid]) });
            if bad == 0 {
                break;
            }
            s.push_str("\u{FFFD}");
            rest = &rest[valid + bad..];
            (valid, bad) = crate::utf8::chunk(rest);
        }
        Cow::Owned(s)
    }

    /// Text from UTF-16 units, unpaired surrogates replaced by U+FFFD.
    pub fn from_utf16_lossy(v: &[u16]) -> Self {
        let mut s = Self::with_capacity(v.len());
        s.extend(
            char::decode_utf16(v.iter().copied()).map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER)),
        );
        s
    }

    /// Text from bytes known to be UTF-8.
    ///
    /// # Safety
    /// `v` is UTF-8.
    #[inline]
    pub const unsafe fn from_utf8_unchecked(v: Vec<u8>) -> Self {
        Self { v }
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
    pub fn capacity(&self) -> usize {
        self.v.capacity()
    }

    #[inline]
    pub fn reserve(&mut self, n: usize) {
        self.v.reserve(n);
    }

    #[inline]
    pub fn shrink_to_fit(&mut self) {
        self.v.shrink_to_fit();
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        // SAFETY: always UTF-8.
        unsafe { crate::utf8::unchecked(&self.v) }
    }

    #[inline]
    pub fn as_mut_str(&mut self) -> &mut str {
        // SAFETY: always UTF-8; a `&mut str` keeps it so.
        unsafe { crate::utf8::unchecked_mut(&mut self.v) }
    }

    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.v
    }

    #[inline]
    pub fn push_str(&mut self, s: &str) {
        self.v.extend_from_slice(s.as_bytes());
    }

    #[inline]
    pub fn push(&mut self, c: char) {
        if c.is_ascii() {
            self.v.push(c as u8);
        } else {
            self.push_str(c.encode_utf8(&mut [0; 4]));
        }
    }

    pub fn pop(&mut self) -> Option<char> {
        let c = self.chars().next_back()?;
        self.v.truncate(self.len() - c.len_utf8());
        Some(c)
    }

    /// Cuts to `n` bytes (a character boundary).
    #[inline]
    pub fn truncate(&mut self, n: usize) {
        if n < self.len() {
            assert!(self.is_char_boundary(n));
            self.v.truncate(n);
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.v.clear();
    }

    /// Inserts `s` at byte `i` (a character boundary).
    pub fn insert_str(&mut self, i: usize, s: &str) {
        assert!(self.is_char_boundary(i));
        let n = s.len();
        let len = self.len();
        self.v.reserve(n);
        // SAFETY: room for `n` more; the tail shifts up and `s` fills the gap, all UTF-8 at boundaries.
        unsafe {
            let p = self.v.as_mut_ptr();
            core::ptr::copy(p.add(i), p.add(i + n), len - i);
            core::ptr::copy_nonoverlapping(s.as_ptr(), p.add(i), n);
            self.v.set_len(len + n);
        }
    }

    #[inline]
    pub fn insert(&mut self, i: usize, c: char) {
        self.insert_str(i, c.encode_utf8(&mut [0; 4]));
    }

    /// Removes and returns the character at byte `i`.
    pub fn remove(&mut self, i: usize) -> char {
        let c = self[i..].chars().next().unwrap();
        self.v.drain(i..i + c.len_utf8());
        c
    }

    /// Keeps the characters `f` accepts.
    pub fn retain(&mut self, mut f: impl FnMut(char) -> bool) {
        let len = self.len();
        let mut r = 0;
        let mut w = 0;
        // SAFETY: kept characters are copied whole, in order, to a position at or before their own.
        unsafe {
            let p = self.v.as_mut_ptr();
            while r < len {
                let c = crate::utf8::unchecked(core::slice::from_raw_parts(p.add(r), len - r))
                    .chars()
                    .next()
                    .unwrap_unchecked();
                let n = c.len_utf8();
                if f(c) {
                    core::ptr::copy(p.add(r), p.add(w), n);
                    w += n;
                }
                r += n;
            }
            self.v.set_len(w);
        }
    }

    /// Removes byte range `r` (character boundaries); the iterator yields its characters.
    pub fn drain(&mut self, r: impl RangeBounds<usize>) -> Drain<'_> {
        let (start, end) = range_of(r, self.len());
        assert!(self.is_char_boundary(start) && self.is_char_boundary(end));
        let chars = self[start..end].chars();
        // SAFETY: the characters borrow bytes the drain removes only when it drops.
        let chars = unsafe { core::mem::transmute::<str::Chars<'_>, str::Chars<'static>>(chars) };
        Drain {
            s: self,
            start,
            end,
            chars,
        }
    }

    /// Replaces byte range `r` (character boundaries) with `with`.
    pub fn replace_range(&mut self, r: impl RangeBounds<usize>, with: &str) {
        let (start, end) = range_of(r, self.len());
        assert!(self.is_char_boundary(start) && self.is_char_boundary(end));
        let len = self.len();
        let new_len = len - (end - start) + with.len();
        self.v.reserve(new_len.saturating_sub(len));
        // SAFETY: the capacity covers `max(len, new_len)`; the tail moves to its final offset, then `with` fills
        // the gap (`with` cannot alias `self`); the cut is at character boundaries, so the text stays UTF-8.
        unsafe {
            let p = self.v.as_mut_ptr();
            core::ptr::copy(p.add(end), p.add(start + with.len()), len - end);
            core::ptr::copy_nonoverlapping(with.as_ptr(), p.add(start), with.len());
            self.v.set_len(new_len);
        }
    }

    /// Splits off the text from byte `at` (a character boundary).
    pub fn split_off(&mut self, at: usize) -> Self {
        assert!(self.is_char_boundary(at));
        Self {
            v: self.v.split_off(at),
        }
    }

    /// Leaks the buffer as `'static` text.
    pub fn leak(self) -> &'static mut str {
        // SAFETY: UTF-8.
        unsafe { crate::utf8::unchecked_mut(self.v.leak()) }
    }
}

/// [`String::from_utf8`]'s error: the bytes, and where they stop being UTF-8.
#[derive(Clone, PartialEq, Eq)]
pub struct FromUtf8Error {
    bytes: Vec<u8>,
    valid_up_to: usize,
}

impl FromUtf8Error {
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

impl crate::fmt::Fmt for FromUtf8Error {
    fn fmt<S: crate::fmt::Sink + ?Sized>(&self, out: &mut S) {
        crate::fmt!(out, "invalid utf-8 sequence from index ", self.valid_up_to);
    }
}

impl crate::error::Cause for FromUtf8Error {}

/// [`String::drain`]'s iterator.
pub struct Drain<'a> {
    s: &'a mut String,
    start: usize,
    end: usize,
    chars: str::Chars<'static>,
}

impl Iterator for Drain<'_> {
    type Item = char;
    #[inline]
    fn next(&mut self) -> Option<char> {
        self.chars.next()
    }
}

impl DoubleEndedIterator for Drain<'_> {
    #[inline]
    fn next_back(&mut self) -> Option<char> {
        self.chars.next_back()
    }
}

impl Drop for Drain<'_> {
    fn drop(&mut self) {
        self.s.v.drain(self.start..self.end);
    }
}

impl Deref for String {
    type Target = str;
    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl DerefMut for String {
    #[inline]
    fn deref_mut(&mut self) -> &mut str {
        self.as_mut_str()
    }
}

impl Hash for String {
    #[inline]
    fn hash<H: Hasher>(&self, h: &mut H) {
        self.as_str().hash(h);
    }
}

impl AsRef<str> for String {
    #[inline]
    fn as_ref(&self) -> &str {
        self
    }
}

impl AsMut<str> for String {
    #[inline]
    fn as_mut(&mut self) -> &mut str {
        self
    }
}

impl AsRef<[u8]> for String {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl Borrow<str> for String {
    #[inline]
    fn borrow(&self) -> &str {
        self
    }
}

impl BorrowMut<str> for String {
    #[inline]
    fn borrow_mut(&mut self) -> &mut str {
        self
    }
}

impl From<&str> for String {
    #[inline]
    fn from(s: &str) -> Self {
        Self {
            v: Vec::from(s.as_bytes()),
        }
    }
}

impl From<&mut str> for String {
    #[inline]
    fn from(s: &mut str) -> Self {
        Self::from(&*s)
    }
}

impl From<&String> for String {
    #[inline]
    fn from(s: &String) -> Self {
        s.clone()
    }
}

impl From<char> for String {
    #[inline]
    fn from(c: char) -> Self {
        Self::from(&*c.encode_utf8(&mut [0; 4]))
    }
}

impl<'a> From<Cow<'a, str>> for String {
    #[inline]
    fn from(c: Cow<'a, str>) -> Self {
        c.into_owned()
    }
}

impl From<String> for Vec<u8> {
    #[inline]
    fn from(s: String) -> Self {
        s.v
    }
}

impl Add<&str> for String {
    type Output = Self;
    #[inline]
    fn add(mut self, s: &str) -> Self {
        self.push_str(s);
        self
    }
}

impl AddAssign<&str> for String {
    #[inline]
    fn add_assign(&mut self, s: &str) {
        self.push_str(s);
    }
}

impl Extend<char> for String {
    #[inline]
    fn extend<I: IntoIterator<Item = char>>(&mut self, it: I) {
        let it = it.into_iter();
        self.reserve(it.size_hint().0);
        it.for_each(|c| self.push(c));
    }
}

impl<'a> Extend<&'a char> for String {
    #[inline]
    fn extend<I: IntoIterator<Item = &'a char>>(&mut self, it: I) {
        self.extend(it.into_iter().copied());
    }
}

impl<'a> Extend<&'a str> for String {
    #[inline]
    fn extend<I: IntoIterator<Item = &'a str>>(&mut self, it: I) {
        it.into_iter().for_each(|s| self.push_str(s));
    }
}

impl Extend<String> for String {
    #[inline]
    fn extend<I: IntoIterator<Item = String>>(&mut self, it: I) {
        it.into_iter().for_each(|s| self.push_str(&s));
    }
}

impl<'a> Extend<Cow<'a, str>> for String {
    #[inline]
    fn extend<I: IntoIterator<Item = Cow<'a, str>>>(&mut self, it: I) {
        it.into_iter().for_each(|s| self.push_str(&s));
    }
}

macro_rules! from_iter {
    ($($t:ty),*) => {$(
        impl<'a> FromIterator<$t> for String {
            #[inline]
            fn from_iter<I: IntoIterator<Item = $t>>(it: I) -> Self {
                let mut s = Self::new();
                s.extend(it);
                s
            }
        }
    )*};
}
from_iter!(char, &'a char, &'a str, String, Cow<'a, str>);

macro_rules! str_eq {
    ($($l:ty, $r:ty;)*) => {$(
        impl<'a, 'b> PartialEq<$r> for $l {
            #[inline]
            fn eq(&self, o: &$r) -> bool {
                PartialEq::eq(&self[..], &o[..])
            }
        }
    )*};
}
str_eq! {
    String, str;
    String, &'a str;
    str, String;
    &'a str, String;
    String, Cow<'a, str>;
    Cow<'a, str>, String;
    Cow<'a, str>, str;
    Cow<'a, str>, &'b str;
    str, Cow<'a, str>;
    &'b str, Cow<'a, str>;
}

/// NUL-terminated bytes for C calls (window titles, PipeWire properties, environment names).
#[derive(Clone, PartialEq, Eq)]
pub struct CString {
    b: Vec<u8>,
}

/// [`CString::new`]'s error: the bytes hold a NUL.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NulError;

impl CString {
    /// The bytes plus a terminating NUL; an interior NUL is an error.
    pub fn new(s: impl AsRef<[u8]>) -> Result<Self, NulError> {
        let s = s.as_ref();
        if s.contains(&0) {
            return Err(NulError);
        }
        let mut b = Vec::with_capacity(s.len() + 1);
        b.extend_from_slice(s);
        b.push(0);
        Ok(Self { b })
    }

    #[inline]
    pub fn as_ptr(&self) -> *const core::ffi::c_char {
        self.b.as_ptr().cast()
    }

    #[inline]
    pub fn as_c_str(&self) -> &core::ffi::CStr {
        // SAFETY: one terminating NUL, none inside.
        unsafe { core::ffi::CStr::from_bytes_with_nul_unchecked(&self.b) }
    }
}

impl Default for CString {
    #[inline]
    fn default() -> Self {
        Self {
            b: Vec::from_array([0]),
        }
    }
}

impl Deref for CString {
    type Target = core::ffi::CStr;
    #[inline]
    fn deref(&self) -> &core::ffi::CStr {
        self.as_c_str()
    }
}

/// `CStr` text: borrowed when it is UTF-8, else with invalid sequences replaced by U+FFFD.
pub trait CStrExt {
    fn to_string_lossy(&self) -> Cow<'_, str>;
}

impl CStrExt for core::ffi::CStr {
    #[inline]
    fn to_string_lossy(&self) -> Cow<'_, str> {
        String::from_utf8_lossy(self.to_bytes())
    }
}

/// `&String` searches like the `&str` it holds (`text.contains(&name)`).
impl Pattern for &String {
    #[inline(always)]
    fn find_in(&mut self, haystack: &str) -> Option<(usize, usize)> {
        self.as_str().find_in(haystack)
    }
    #[inline(always)]
    fn rfind_in(&mut self, haystack: &str) -> Option<(usize, usize)> {
        self.as_str().rfind_in(haystack)
    }
    #[inline(always)]
    fn prefix_len(&mut self, haystack: &str) -> Option<usize> {
        self.as_str().prefix_len(haystack)
    }
    #[inline(always)]
    fn suffix_len(&mut self, haystack: &str) -> Option<usize> {
        self.as_str().suffix_len(haystack)
    }
}

/// Text from a value's [`Fmt`](crate::fmt::Fmt).
pub trait ToString {
    fn to_string(&self) -> String;
}

impl<T: crate::fmt::Fmt + ?Sized> ToString for T {
    #[inline]
    fn to_string(&self) -> String {
        let mut s = String::new();
        self.fmt(&mut s);
        s
    }
}

/// The `str` methods that return owned text, and [`StrExt::parse_as`].
pub trait StrExt {
    /// The whole text as a `T` ([`crate::parse`]: fast floats; `parse::f64_exact` / `f32_exact` round exactly).
    fn parse_as<T: crate::parse::Parse>(&self) -> Option<T>;
    fn to_lowercase(&self) -> String;
    fn to_uppercase(&self) -> String;
    fn to_ascii_lowercase(&self) -> String;
    fn to_ascii_uppercase(&self) -> String;
    /// Every match of `from` replaced by `to`.
    fn replace<P: Pattern>(&self, from: P, to: &str) -> String;
    /// The first `n` matches of `from` replaced by `to`.
    fn replacen<P: Pattern>(&self, from: P, to: &str, n: usize) -> String;
    fn repeat(&self, n: usize) -> String;
}

impl StrExt for str {
    #[inline]
    fn parse_as<T: crate::parse::Parse>(&self) -> Option<T> {
        T::parse(self.as_bytes())
    }

    fn to_lowercase(&self) -> String {
        let mut s = String::with_capacity(self.len());
        for c in self.chars() {
            if c.is_ascii() {
                s.v.push(c.to_ascii_lowercase() as u8);
            } else {
                s.extend(c.to_lowercase());
            }
        }
        s
    }

    fn to_uppercase(&self) -> String {
        let mut s = String::with_capacity(self.len());
        for c in self.chars() {
            if c.is_ascii() {
                s.v.push(c.to_ascii_uppercase() as u8);
            } else {
                s.extend(c.to_uppercase());
            }
        }
        s
    }

    #[inline]
    fn to_ascii_lowercase(&self) -> String {
        let mut s = String::from(self);
        s.make_ascii_lowercase();
        s
    }

    #[inline]
    fn to_ascii_uppercase(&self) -> String {
        let mut s = String::from(self);
        s.make_ascii_uppercase();
        s
    }

    fn replace<P: Pattern>(&self, from: P, to: &str) -> String {
        let mut s = String::with_capacity(self.len());
        let mut last = 0;
        for (i, m) in self.match_indices(from) {
            s.push_str(&self[last..i]);
            s.push_str(to);
            last = i + m.len();
        }
        s.push_str(&self[last..]);
        s
    }

    fn replacen<P: Pattern>(&self, from: P, to: &str, n: usize) -> String {
        let mut s = String::with_capacity(self.len());
        let mut last = 0;
        for (i, m) in self.match_indices(from).take(n) {
            s.push_str(&self[last..i]);
            s.push_str(to);
            last = i + m.len();
        }
        s.push_str(&self[last..]);
        s
    }

    fn repeat(&self, n: usize) -> String {
        let mut s = String::with_capacity(self.len() * n);
        for _ in 0..n {
            s.push_str(self);
        }
        s
    }
}
