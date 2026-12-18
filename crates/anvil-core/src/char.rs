//! `char`: conversion, UTF-8 encoding and the classification in use. Case mapping and `is_alphabetic` /
//! `is_alphanumeric` cover ASCII and Latin-1 (what the game's text uses; other scripts keep their case and count as
//! letters); `is_whitespace` is Unicode's `White_Space`.

/// `u32` is not a Unicode scalar value.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CharTryFromError(pub(crate) ());

/// `i` as a char, if it is a scalar value (not a surrogate, at most `0x10FFFF`).
#[inline(always)]
pub const fn from_u32(i: u32) -> Option<char> {
    if (i ^ 0xd800).wrapping_sub(0x800) >= 0x10f800 {
        None
    } else {
        // SAFETY: checked.
        Some(unsafe { from_u32_unchecked(i) })
    }
}
/// # Safety
/// `i` is a scalar value.
#[inline(always)]
pub const unsafe fn from_u32_unchecked(i: u32) -> char {
    // SAFETY: caller.
    unsafe { crate::intrinsics::transmute(i) }
}

impl char {
    pub const MAX: char = '\u{10FFFF}';
    pub const REPLACEMENT_CHARACTER: char = '\u{FFFD}';

    #[inline(always)]
    pub const fn from_u32(i: u32) -> Option<char> {
        from_u32(i)
    }
    /// # Safety
    /// `i` is a scalar value.
    #[inline(always)]
    pub const unsafe fn from_u32_unchecked(i: u32) -> char {
        // SAFETY: caller.
        unsafe { from_u32_unchecked(i) }
    }
    /// The value of the digit in `radix` (2..=36).
    #[inline(always)]
    pub const fn to_digit(self, radix: u32) -> Option<u32> {
        let c = self as u32;
        let d = if c.wrapping_sub('0' as u32) < 10 {
            c - '0' as u32
        } else {
            let l = (c | 0x20).wrapping_sub('a' as u32);
            if l < 26 { l + 10 } else { return None }
        };
        if d < radix { Some(d) } else { None }
    }
    /// Bytes in UTF-8.
    #[inline(always)]
    pub const fn len_utf8(self) -> usize {
        let c = self as u32;
        if c < 0x80 {
            1
        } else if c < 0x800 {
            2
        } else if c < 0x10000 {
            3
        } else {
            4
        }
    }
    /// Writes the UTF-8 bytes to the start of `dst` (which must hold `len_utf8()`; traps otherwise).
    #[inline(always)]
    pub fn encode_utf8(self, dst: &mut [u8]) -> &mut str {
        let c = self as u32;
        let n = self.len_utf8();
        if dst.len() < n {
            crate::panicking::panic_explicit()
        }
        match n {
            1 => dst[0] = c as u8,
            2 => {
                dst[0] = 0xc0 | (c >> 6) as u8;
                dst[1] = 0x80 | (c & 0x3f) as u8;
            }
            3 => {
                dst[0] = 0xe0 | (c >> 12) as u8;
                dst[1] = 0x80 | ((c >> 6) & 0x3f) as u8;
                dst[2] = 0x80 | (c & 0x3f) as u8;
            }
            _ => {
                dst[0] = 0xf0 | (c >> 18) as u8;
                dst[1] = 0x80 | ((c >> 12) & 0x3f) as u8;
                dst[2] = 0x80 | ((c >> 6) & 0x3f) as u8;
                dst[3] = 0x80 | (c & 0x3f) as u8;
            }
        }
        // SAFETY: just encoded.
        unsafe { crate::utf8::unchecked_mut(&mut dst[..n]) }
    }
    /// Writes the UTF-16 units to the start of `dst`.
    #[inline(always)]
    pub fn encode_utf16(self, dst: &mut [u16]) -> &mut [u16] {
        let c = self as u32;
        if c < 0x10000 {
            dst[0] = c as u16;
            &mut dst[..1]
        } else {
            let c = c - 0x10000;
            dst[0] = 0xd800 | (c >> 10) as u16;
            dst[1] = 0xdc00 | (c & 0x3ff) as u16;
            &mut dst[..2]
        }
    }
    #[inline(always)]
    pub const fn is_ascii(&self) -> bool {
        (*self as u32) < 0x80
    }
    #[inline(always)]
    pub const fn is_ascii_digit(&self) -> bool {
        self.is_ascii() && (*self as u8).is_ascii_digit()
    }
    #[inline(always)]
    pub const fn is_ascii_alphabetic(&self) -> bool {
        self.is_ascii() && (*self as u8).is_ascii_alphabetic()
    }
    #[inline(always)]
    pub const fn is_ascii_alphanumeric(&self) -> bool {
        self.is_ascii() && (*self as u8).is_ascii_alphanumeric()
    }
    #[inline(always)]
    pub const fn is_ascii_uppercase(&self) -> bool {
        self.is_ascii() && (*self as u8).is_ascii_uppercase()
    }
    #[inline(always)]
    pub const fn is_ascii_lowercase(&self) -> bool {
        self.is_ascii() && (*self as u8).is_ascii_lowercase()
    }
    #[inline(always)]
    pub const fn is_ascii_whitespace(&self) -> bool {
        self.is_ascii() && (*self as u8).is_ascii_whitespace()
    }
    #[inline(always)]
    pub const fn is_ascii_punctuation(&self) -> bool {
        self.is_ascii() && (*self as u8).is_ascii_punctuation()
    }
    #[inline(always)]
    pub const fn to_ascii_lowercase(&self) -> char {
        if self.is_ascii() {
            (*self as u8).to_ascii_lowercase() as char
        } else {
            *self
        }
    }
    #[inline(always)]
    pub const fn to_ascii_uppercase(&self) -> char {
        if self.is_ascii() {
            (*self as u8).to_ascii_uppercase() as char
        } else {
            *self
        }
    }
    #[inline(always)]
    pub const fn eq_ignore_ascii_case(&self, other: &char) -> bool {
        self.to_ascii_lowercase() == other.to_ascii_lowercase()
    }
    #[inline(always)]
    pub const fn make_ascii_lowercase(&mut self) {
        *self = self.to_ascii_lowercase();
    }
    #[inline(always)]
    pub const fn make_ascii_uppercase(&mut self) {
        *self = self.to_ascii_uppercase();
    }
    /// Unicode `White_Space`.
    #[inline(always)]
    pub const fn is_whitespace(self) -> bool {
        match self as u32 {
            0x09..=0x0d
            | 0x20
            | 0x85
            | 0xa0
            | 0x1680
            | 0x2000..=0x200a
            | 0x2028
            | 0x2029
            | 0x202f
            | 0x205f
            | 0x3000 => true,
            _ => false,
        }
    }
    /// Letters: ASCII and Latin-1 exactly, everything above Latin-1 counted as a letter (the game's text uses
    /// these only to split words).
    #[inline(always)]
    pub const fn is_alphabetic(self) -> bool {
        let c = self as u32;
        (c | 0x20).wrapping_sub('a' as u32) < 26
            || c == 0xaa
            || c == 0xb5
            || c == 0xba
            || (c >= 0xc0 && c != 0xd7 && c != 0xf7)
    }
    /// [`char::is_alphabetic`] or a Latin-1 digit (`0-9`, `²`, `³`, `¹`, `¼`, `½`, `¾`).
    #[inline(always)]
    pub const fn is_alphanumeric(self) -> bool {
        let c = self as u32;
        self.is_alphabetic()
            || c.wrapping_sub('0' as u32) < 10
            || c == 0xb2
            || c == 0xb3
            || c == 0xb9
            || (c >= 0xbc && c <= 0xbe)
    }
    #[inline(always)]
    pub const fn is_control(self) -> bool {
        let c = self as u32;
        c < 0x20 || (c >= 0x7f && c < 0xa0)
    }
    #[inline(always)]
    pub const fn is_uppercase(self) -> bool {
        let c = self as u32;
        c.wrapping_sub('A' as u32) < 26 || (c >= 0xc0 && c <= 0xde && c != 0xd7)
    }
    /// The lowercase char (ASCII and Latin-1; others unchanged).
    #[inline(always)]
    pub const fn to_lowercase(self) -> ToLowercase {
        let c = self as u32;
        let l = if c.wrapping_sub('A' as u32) < 26 || (c >= 0xc0 && c <= 0xde && c != 0xd7) {
            c | 0x20
        } else {
            c
        };
        // SAFETY: maps scalar values to scalar values.
        ToLowercase(Some(unsafe { from_u32_unchecked(l) }))
    }
    /// The uppercase char (ASCII and Latin-1 except `ß`/`ÿ`; others unchanged).
    #[inline(always)]
    pub const fn to_uppercase(self) -> ToUppercase {
        let c = self as u32;
        let u = if c.wrapping_sub('a' as u32) < 26 || (c >= 0xe0 && c <= 0xfe && c != 0xf7) {
            c & !0x20
        } else {
            c
        };
        // SAFETY: as above.
        ToUppercase(Some(unsafe { from_u32_unchecked(u) }))
    }
}

/// `char::to_lowercase` (always one char here).
#[derive(Clone)]
pub struct ToLowercase(Option<char>);
impl Iterator for ToLowercase {
    type Item = char;
    #[inline(always)]
    fn next(&mut self) -> Option<char> {
        self.0.take()
    }
}
/// `char::to_uppercase` (always one char here).
#[derive(Clone)]
pub struct ToUppercase(Option<char>);
impl Iterator for ToUppercase {
    type Item = char;
    #[inline(always)]
    fn next(&mut self) -> Option<char> {
        self.0.take()
    }
}

impl bool {
    /// `Some(t)` when true.
    #[inline(always)]
    pub fn then_some<T>(self, t: T) -> Option<T> {
        if self { Some(t) } else { None }
    }
    /// `Some(f())` when true.
    #[inline(always)]
    pub fn then<T, F: FnOnce() -> T>(self, f: F) -> Option<T> {
        if self { Some(f()) } else { None }
    }
}

/// A UTF-16 unit that is not part of a valid pair.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct DecodeUtf16Error(());
/// `char::decode_utf16`: chars from UTF-16 units; unpaired surrogates as errors.
#[derive(Clone)]
pub struct DecodeUtf16<I: Iterator<Item = u16>> {
    iter: I,
    buf: Option<u16>,
}
impl<I: Iterator<Item = u16>> Iterator for DecodeUtf16<I> {
    type Item = Result<char, DecodeUtf16Error>;
    #[inline]
    fn next(&mut self) -> Option<Result<char, DecodeUtf16Error>> {
        let u = match self.buf.take() {
            Some(buf) => buf,
            None => self.iter.next()?,
        };
        if (u & 0xf800) != 0xd800 {
            // SAFETY: not a surrogate.
            return Some(Ok(unsafe { from_u32_unchecked(u as u32) }));
        }
        if u >= 0xdc00 {
            return Some(Err(DecodeUtf16Error(())));
        }
        let u2 = match self.iter.next() {
            Some(u2) => u2,
            None => return Some(Err(DecodeUtf16Error(()))),
        };
        if !(0xdc00..=0xdfff).contains(&u2) {
            self.buf = Some(u2);
            return Some(Err(DecodeUtf16Error(())));
        }
        let c = (((u & 0x3ff) as u32) << 10 | (u2 & 0x3ff) as u32) + 0x1_0000;
        // SAFETY: a valid surrogate pair decodes to a scalar value.
        Some(Ok(unsafe { from_u32_unchecked(c) }))
    }
}
impl char {
    /// Decodes UTF-16 units.
    #[inline(always)]
    pub fn decode_utf16<I: IntoIterator<Item = u16>>(iter: I) -> DecodeUtf16<I::IntoIter> {
        DecodeUtf16 {
            iter: iter.into_iter(),
            buf: None,
        }
    }
}
