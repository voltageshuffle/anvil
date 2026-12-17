//! Text formatting without `core::fmt`: [`Fmt`] writes a value into a [`Sink`] (`String`, `Vec<u8>`, [`StrBuf`],
//! the print and log line buffers). Both traits are generic, so a format call is a chain of direct, inlinable calls:
//! no `fmt::Arguments`, no vtables, no format string read at run time.
//!
//! The macros take a comma list of pieces instead of a format string: `format!("loaded ", n, " records from ",
//! path)`. [`fmt!`](crate::fmt!) / [`fmtln!`](crate::fmtln!) append to a sink, `format!` builds a `String`,
//! [`text!`](crate::text!) a [`StrBuf`] (stack text for a lookup key or a label: `rec.f32(&text!(key, "Color"))`);
//! the print family (`io`), the log macros (`log`) and `err!` / `bail!` / `ensure!` (`error`) take the same pieces.
//! A string-literal piece may not hold `{` or `}` (a compile-time check, so text written for `core::fmt` fails to
//! build instead of printing its placeholders); a brace is a char piece, `'{'`.
//!
//! | `core::fmt` | here |
//! |---|---|
//! | `{x}` | `x` |
//! | `{x:.2}` | `Fixed(x, 2)` |
//! | `{x:03}` | `Zeros(x, 3)` (integers; the width counts the sign) |
//! | `{x:x}` / `{x:#x}` / `{x:08x}` | `Hex(x)` / `"0x", Hex(x)` / `HexW(x, 8)` |
//! | `{x:>8}` / `{x:<8}` | `Right(x, 8)` / `Left(x, 8)` (`core::fmt` right-aligned numbers and left-aligned text) |
//! | `{list:?}` | `Join(list, ", ")` |
//! | `{p:p}` | `"0x", Hex(p as usize)` |
//!
//! Only what the code prints exists: integers up to 64 bits (no `u128`/`i128`/`NonZero` text), floats, text.
//! Numbers print as `core::fmt`'s `Display` did: integers in decimal; a float as the shortest text that reads back
//! as the same value, positional, no exponent (`1`, `0.1`, `-0`, `1e20` as `100000000000000000000`, `NaN`, `inf`);
//! `Fixed` rounds the exact binary value half to even ([`float`]).

pub mod float;

use crate::borrow::{Cow, ToOwned};
use crate::string::String;
use crate::vec::Vec;
use core::mem::MaybeUninit;
use core::str;

pub use float::Fixed;

/// Where text goes. One method; everything else is built on it.
pub trait Sink {
    fn put(&mut self, s: &str);

    #[inline]
    fn put_char(&mut self, c: char) {
        self.put(c.encode_utf8(&mut [0; 4]));
    }

    /// The macros' receiver: method syntax reborrows `out: &mut S` and borrows `buf: String` alike.
    #[doc(hidden)]
    #[inline(always)]
    fn __sink(&mut self) -> &mut Self {
        self
    }
}

/// A value as text.
pub trait Fmt {
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S);
}

impl Sink for String {
    #[inline]
    fn put(&mut self, s: &str) {
        self.push_str(s);
    }

    #[inline]
    fn put_char(&mut self, c: char) {
        self.push(c);
    }
}

impl Sink for Vec<u8> {
    #[inline]
    fn put(&mut self, s: &str) {
        self.extend_from_slice(s.as_bytes());
    }
}

/// Bytes [`StrBuf`] holds without a heap allocation: every record field name, record path, number and label the
/// game builds fits.
const INLINE: usize = 128;

/// Short text on the stack: up to [`INLINE`] bytes in place (never zero-filled), longer text moves to a heap
/// `String` once. Dereferences to `str`, so `&text!(..)` stands wherever `&format!(..)` fed a `&str`.
pub struct StrBuf {
    /// Bytes in `inline`; unused once `heap` holds the text.
    len: usize,
    inline: [MaybeUninit<u8>; INLINE],
    /// The text once it outgrew `inline` (non-empty exactly then).
    heap: String,
}

impl StrBuf {
    #[inline]
    pub const fn new() -> Self {
        Self {
            len: 0,
            inline: [const { MaybeUninit::uninit() }; INLINE],
            heap: String::new(),
        }
    }

    #[inline]
    pub fn as_str(&self) -> &str {
        if self.heap.is_empty() {
            self.as_inline()
        } else {
            &self.heap
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.heap.clear();
    }

    /// Keeps the first `len` bytes (`len <= self.len()`, on a char boundary).
    #[inline]
    pub fn truncate(&mut self, len: usize) {
        if self.heap.is_empty() {
            debug_assert!(len <= self.len);
            self.len = len;
        } else {
            self.heap.truncate(len);
        }
    }

    #[cold]
    #[inline(never)]
    fn spill(&mut self, s: &str) {
        // SAFETY: `inline[..len]` holds whole `str`s; a field borrow apart from `heap`.
        let old = unsafe {
            str::from_utf8_unchecked(core::slice::from_raw_parts(
                self.inline.as_ptr().cast::<u8>(),
                self.len,
            ))
        };
        self.heap.reserve(2 * INLINE + s.len());
        self.heap.push_str(old);
        self.heap.push_str(s);
    }

    #[inline]
    fn as_inline(&self) -> &str {
        // SAFETY: `inline[..len]` was written from whole `str`s.
        unsafe {
            str::from_utf8_unchecked(core::slice::from_raw_parts(
                self.inline.as_ptr().cast::<u8>(),
                self.len,
            ))
        }
    }
}

impl Default for StrBuf {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl core::ops::Deref for StrBuf {
    type Target = str;

    #[inline]
    fn deref(&self) -> &str {
        self.as_str()
    }
}

impl Sink for StrBuf {
    #[inline]
    fn put(&mut self, s: &str) {
        if !self.heap.is_empty() {
            return self.heap.push_str(s);
        }
        let end = self.len + s.len();
        if end > INLINE {
            return self.spill(s);
        }
        // SAFETY: `end <= INLINE`; source and buffer do not overlap.
        unsafe {
            core::ptr::copy_nonoverlapping(
                s.as_ptr(),
                self.inline.as_mut_ptr().add(self.len).cast::<u8>(),
                s.len(),
            );
        }
        self.len = end;
    }
}

impl Fmt for StrBuf {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        out.put(self.as_str());
    }
}

/// Counts the chars written (for [`Right`] / [`Left`]).
struct Count(usize);

impl Sink for Count {
    #[inline]
    fn put(&mut self, s: &str) {
        self.0 += s.chars().count();
    }
}

/// `true` unless `token` (a `stringify!`ed literal) is a string literal holding `{` or `}` outside a `\u{..}`
/// escape.
#[doc(hidden)]
pub const fn lit_ok(token: &str) -> bool {
    let b = token.as_bytes();
    if b.is_empty() || !matches!(b[0], b'"' | b'r') {
        return true;
    }
    let raw = b[0] == b'r';
    let mut i = 0;
    while i < b.len() {
        match b[i] {
            b'\\' if !raw => {
                i += 2;
                if b[i - 1] == b'u' {
                    while b[i] != b'}' {
                        i += 1;
                    }
                    i += 1;
                }
                continue;
            }
            b'{' | b'}' => return false,
            _ => i += 1,
        }
    }
    true
}

/// The pieces of every format macro, written in order to the sink `$o` (an identifier holding `&mut impl Sink`).
#[doc(hidden)]
#[macro_export]
macro_rules! __fmt {
    ($o:ident;) => {};
    ($o:ident; $l:literal $(, $($r:tt)*)?) => {
        const _: () = ::core::assert!($crate::fmt::lit_ok(::core::stringify!($l)));
        $crate::fmt::Fmt::fmt(&$l, &mut *$o);
        $crate::__fmt!($o; $($($r)*)?);
    };
    ($o:ident; $e:expr $(, $($r:tt)*)?) => {
        $crate::fmt::Fmt::fmt(&$e, &mut *$o);
        $crate::__fmt!($o; $($($r)*)?);
    };
}

/// Appends pieces to a sink: `fmt!(out, "x = ", x)`.
#[macro_export]
macro_rules! fmt {
    ($dst:expr, $($a:tt)*) => {{
        #[allow(unused_imports, reason = "a generic `S: Sink` sink already has the method")]
        use $crate::fmt::Sink as _;
        let __o = ($dst).__sink();
        $crate::__fmt!(__o; $($a)*);
    }};
}

/// [`fmt!`](crate::fmt!) plus a newline.
#[macro_export]
macro_rules! fmtln {
    ($dst:expr $(, $($a:tt)*)?) => {{
        #[allow(unused_imports, reason = "a generic `S: Sink` sink already has the method")]
        use $crate::fmt::Sink as _;
        let __o = ($dst).__sink();
        $crate::__fmt!(__o; $($($a)*)?);
        __o.put("\n");
    }};
}

/// A [`String`] from pieces.
#[macro_export]
macro_rules! format {
    ($($a:tt)*) => {{
        let mut __s = $crate::string::String::new();
        {
            let __o = &mut __s;
            $crate::__fmt!(__o; $($a)*);
        }
        __s
    }};
}

/// A [`StrBuf`] from pieces: text that is only read (`&text!(..)` as a `&str`) without a heap allocation.
#[macro_export]
macro_rules! text {
    ($($a:tt)*) => {{
        let mut __s = $crate::fmt::StrBuf::new();
        {
            let __o = &mut __s;
            $crate::__fmt!(__o; $($a)*);
        }
        __s
    }};
}

// Text.

impl Fmt for str {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        out.put(self);
    }
}

impl Fmt for String {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        out.put(self);
    }
}

impl Fmt for char {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        out.put_char(*self);
    }
}

impl Fmt for bool {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        out.put(if *self { "true" } else { "false" });
    }
}

impl<T: Fmt + ?Sized> Fmt for &T {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        (**self).fmt(out);
    }
}

impl<T: Fmt + ?Sized> Fmt for &mut T {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        (**self).fmt(out);
    }
}

impl<B: ToOwned + Fmt + ?Sized> Fmt for Cow<'_, B> {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        (**self).fmt(out);
    }
}

// Integers.

const PAIRS: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

/// Decimal digits of `n` at the end of `buf`, at least `min` of them (zero-padded); returns where they start.
#[inline]
pub(crate) fn dec(mut n: u64, min: usize, buf: &mut [u8]) -> usize {
    let mut i = buf.len();
    while n >= 100 {
        let r = (n % 100) as usize * 2;
        n /= 100;
        i -= 2;
        buf[i] = PAIRS[r];
        buf[i + 1] = PAIRS[r + 1];
    }
    if n >= 10 {
        let r = n as usize * 2;
        i -= 2;
        buf[i] = PAIRS[r];
        buf[i + 1] = PAIRS[r + 1];
    } else {
        i -= 1;
        buf[i] = b'0' + n as u8;
    }
    let start = buf.len() - min.min(buf.len());
    while i > start {
        i -= 1;
        buf[i] = b'0';
    }
    i
}

#[inline]
fn put_ascii<S: Sink + ?Sized>(out: &mut S, b: &[u8]) {
    // SAFETY: callers pass ASCII digits and signs.
    out.put(unsafe { str::from_utf8_unchecked(b) });
}

/// Writes `neg` as a sign, then `mag`'s digits, zero-padded to `width` chars in all (`width <= 40`).
#[inline]
fn put_int<S: Sink + ?Sized>(out: &mut S, neg: bool, mag: u64, width: usize) {
    let mut buf = [0u8; 41];
    let min = width.saturating_sub(neg as usize);
    let mut i = dec(mag, min, &mut buf);
    if neg {
        i -= 1;
        buf[i] = b'-';
    }
    put_ascii(out, &buf[i..]);
}

macro_rules! unsigned {
    ($($t:ty),*) => {$(
        impl Fmt for $t {
            #[inline]
            fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
                put_int(out, false, *self as u64, 0);
            }
        }
        impl Fmt for Zeros<$t> {
            #[inline]
            fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
                put_int(out, false, self.0 as u64, self.1);
            }
        }
        impl Fmt for Hex<$t> {
            #[inline]
            fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
                put_hex(out, self.0 as u64, 1);
            }
        }
        impl Fmt for HexW<$t> {
            #[inline]
            fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
                put_hex(out, self.0 as u64, self.1);
            }
        }
    )*};
}

macro_rules! signed {
    ($($t:ty => $u:ty),*) => {$(
        impl Fmt for $t {
            #[inline]
            fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
                put_int(out, *self < 0, self.unsigned_abs() as u64, 0);
            }
        }
        impl Fmt for Zeros<$t> {
            #[inline]
            fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
                put_int(out, self.0 < 0, self.0.unsigned_abs() as u64, self.1);
            }
        }
        /// Two's complement, as `core::fmt`'s `{:x}` printed a negative value.
        impl Fmt for Hex<$t> {
            #[inline]
            fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
                put_hex(out, self.0 as $u as u64, 1);
            }
        }
        impl Fmt for HexW<$t> {
            #[inline]
            fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
                put_hex(out, self.0 as $u as u64, self.1);
            }
        }
    )*};
}

unsigned!(u8, u16, u32, u64, usize);
signed!(i8 => u8, i16 => u16, i32 => u32, i64 => u64, isize => usize);

/// An integer zero-padded to a width that counts the sign (`{:03}`: `-5` as `-05`).
#[derive(Clone, Copy)]
pub struct Zeros<T>(pub T, pub usize);

/// Lowercase hex digits, no prefix (`{:x}`).
#[derive(Clone, Copy)]
pub struct Hex<T>(pub T);

/// Lowercase hex zero-padded to at least this many digits, no prefix (`{:08x}`; `{:#010x}` is `"0x", HexW(x, 8)`).
#[derive(Clone, Copy)]
pub struct HexW<T>(pub T, pub usize);

#[inline]
fn put_hex<S: Sink + ?Sized>(out: &mut S, mut n: u64, min: usize) {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [b'0'; 16];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = DIGITS[(n & 15) as usize];
        n >>= 4;
        if n == 0 {
            break;
        }
    }
    put_ascii(out, &buf[i.min(buf.len() - min.min(buf.len()))..]);
}

// Layout.

/// Right-aligned in a field of this many chars (spaces before).
#[derive(Clone, Copy)]
pub struct Right<T>(pub T, pub usize);

/// Left-aligned in a field of this many chars (spaces after).
#[derive(Clone, Copy)]
pub struct Left<T>(pub T, pub usize);

const SPACES: &str = "                                                                ";

/// Writes `n` copies of the single-char string `unit` (a 64-char run of it is `run`).
#[inline]
pub(crate) fn repeat<S: Sink + ?Sized>(out: &mut S, run: &str, mut n: usize) {
    while n > 0 {
        let k = n.min(run.len());
        out.put(&run[..k]);
        n -= k;
    }
}

impl<T: Fmt> Fmt for Right<T> {
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        let mut c = Count(0);
        self.0.fmt(&mut c);
        repeat(out, SPACES, self.1.saturating_sub(c.0));
        self.0.fmt(out);
    }
}

impl<T: Fmt> Fmt for Left<T> {
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        let mut c = Count(0);
        self.0.fmt(&mut c);
        self.0.fmt(out);
        repeat(out, SPACES, self.1.saturating_sub(c.0));
    }
}

/// The items of a list with a separator between them: `Join(&names, ", ")`.
#[derive(Clone, Copy)]
pub struct Join<I>(pub I, pub &'static str);

impl<I> Fmt for Join<I>
where
    I: Clone + IntoIterator,
    I::Item: Fmt,
{
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        let mut first = true;
        for x in self.0.clone() {
            if !first {
                out.put(self.1);
            }
            first = false;
            x.fmt(out);
        }
    }
}

impl Fmt for core::str::Utf8Error {
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        crate::fmt!(
            out,
            "invalid utf-8 sequence from index ",
            self.valid_up_to()
        );
    }
}
