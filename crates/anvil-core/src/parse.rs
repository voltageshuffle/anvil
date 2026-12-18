//! Number and `bool` text → value: [`Parse`] for every integer, `f32`, `f64` and `bool`, and [`radix_u64`]. Input
//! is bytes (text read from files never needs a UTF-8 check to be parsed).
//!
//! Grammar (Rust's `str::parse`): no surrounding whitespace; integers `[+-]digits` (`-` only for signed types),
//! out of range is `None`; floats `[+-]` then `inf` / `infinity` / `nan` (any case) or `digits[.digits]`,
//! `.digits` or `digits.`, with an optional `e` / `E` `[+-]digits`; `bool` is `true` / `false`.
//!
//! Floats are fast by default and exact by request:
//! - [`Parse`] for `f64`: the first 19 significant digits as an integer `m`, scaled by `10^e`. When `m ≤ 2^53`, no
//!   digit was dropped and `|e| ≤ 22`, one multiply or divide by an exact power of ten is correctly rounded (Clinger's
//!   fast path); this is every number game data, options and scripts hold. Otherwise the scaling takes up to 18 more
//!   steps of `10^22`, a few ulps off at worst. `f32` parses as `f64` and rounds, so it can be one ulp off on
//!   halfway inputs.
//! - [`f64_exact`] / [`f32_exact`]: correctly rounded (round half to even) for any input. The fast path where it is
//!   exact, otherwise the decimal shift algorithm (Nigel Tao's "simple decimal conversion"): the digits are halved or
//!   doubled in binary steps until the value is in `[1, 2)`, then the mantissa is rounded off the decimal. Slow (up to
//!   800 digits, many shifts), for the few callers that must round-trip bits (float formatting).

/// Parses a whole byte string as `Self`; `None` when it is not one.
pub trait Parse: Sized {
    fn parse(s: &[u8]) -> Option<Self>;
}

/// `s` in `base` (2 to 36, digits then letters in either case), unsigned with an optional `+`; `None` when empty, on
/// any other byte or past `u64::MAX`.
pub fn radix_u64(s: &[u8], base: u32) -> Option<u64> {
    debug_assert!((2..=36).contains(&base));
    let s = match s.first() {
        Some(b'+') => &s[1..],
        _ => s,
    };
    if s.is_empty() {
        return None;
    }
    let base = u64::from(base);
    let mut v: u64 = 0;
    for &c in s {
        let d = match c {
            b'0'..=b'9' => c - b'0',
            b'a'..=b'z' => c - b'a' + 10,
            b'A'..=b'Z' => c - b'A' + 10,
            _ => return None,
        };
        if u64::from(d) >= base {
            return None;
        }
        // 128-bit multiply (no division): exact, so overflow is one compare.
        let w = u128::from(v) * u128::from(base) + u128::from(d);
        if w > u128::from(u64::MAX) {
            return None;
        }
        v = w as u64;
    }
    Some(v)
}

/// Decimal digits only, nonempty, ≤ `u64::MAX`.
#[inline]
fn digits_u64(s: &[u8]) -> Option<u64> {
    if s.is_empty() || s.len() > 20 + leading_zeros(s) {
        return None;
    }
    let mut v: u64 = 0;
    let mut bad = 0u8;
    let n = s.len().min(19);
    for &c in &s[..n] {
        let d = c.wrapping_sub(b'0');
        bad |= u8::from(d > 9);
        v = v.wrapping_mul(10).wrapping_add(u64::from(d));
    }
    // Up to 19 digits cannot overflow; the rest (a 20th digit after leading zeros) is checked in 128 bits.
    for &c in &s[n..] {
        let d = c.wrapping_sub(b'0');
        bad |= u8::from(d > 9);
        let w = u128::from(v) * 10 + u128::from(d);
        if w > u128::from(u64::MAX) {
            return None;
        }
        v = w as u64;
    }
    if bad != 0 { None } else { Some(v) }
}

#[inline]
fn leading_zeros(s: &[u8]) -> usize {
    let mut i = 0;
    while i < s.len() && s[i] == b'0' {
        i += 1;
    }
    i
}

macro_rules! unsigned {
    ($($t:ty),*) => {$(
        impl Parse for $t {
            #[inline]
            fn parse(s: &[u8]) -> Option<Self> {
                let s = match s.first() {
                    Some(b'+') => &s[1..],
                    _ => s,
                };
                let v = digits_u64(s)?;
                if v > <$t>::MAX as u64 { None } else { Some(v as $t) }
            }
        }
    )*};
}
unsigned!(u8, u16, u32, u64, usize);

macro_rules! signed {
    ($($t:ty),*) => {$(
        impl Parse for $t {
            #[inline]
            fn parse(s: &[u8]) -> Option<Self> {
                let (neg, s) = match s.first() {
                    Some(b'-') => (true, &s[1..]),
                    Some(b'+') => (false, &s[1..]),
                    _ => (false, s),
                };
                let v = digits_u64(s)?;
                // The magnitude may reach `MAX + 1` only when negative.
                if v > <$t>::MAX as u64 + u64::from(neg) {
                    return None;
                }
                Some(if neg { (v as $t).wrapping_neg() } else { v as $t })
            }
        }
    )*};
}
signed!(i8, i16, i32, i64, isize);

impl Parse for bool {
    #[inline]
    fn parse(s: &[u8]) -> Option<Self> {
        match s {
            b"true" => Some(true),
            b"false" => Some(false),
            _ => None,
        }
    }
}

impl Parse for f64 {
    #[inline]
    fn parse(s: &[u8]) -> Option<Self> {
        Some(match scan(s)? {
            Scan::Num(d) => signed_f64(fast_f64(&d), d.neg),
            Scan::Inf(neg) => signed_f64(f64::INFINITY, neg),
            Scan::Nan => f64::NAN,
        })
    }
}

impl Parse for f32 {
    #[inline]
    fn parse(s: &[u8]) -> Option<Self> {
        Some(match scan(s)? {
            Scan::Num(d) => signed_f64(fast_f64(&d), d.neg) as f32,
            Scan::Inf(neg) => signed_f64(f64::INFINITY, neg) as f32,
            Scan::Nan => f32::NAN,
        })
    }
}

/// `s` as the nearest `f64` (ties to even), for any number of digits and any exponent.
pub fn f64_exact(s: &[u8]) -> Option<f64> {
    Some(match scan(s)? {
        Scan::Num(d) => {
            let v = if d.exact_f64() {
                fast_f64(&d)
            } else {
                f64::from_bits(Decimal::read(&s[d.body..]).bits(52, 11, -1023))
            };
            signed_f64(v, d.neg)
        }
        Scan::Inf(neg) => signed_f64(f64::INFINITY, neg),
        Scan::Nan => f64::NAN,
    })
}

/// `s` as the nearest `f32` (ties to even), for any number of digits and any exponent.
pub fn f32_exact(s: &[u8]) -> Option<f32> {
    Some(match scan(s)? {
        Scan::Num(d) => {
            // `m < 2^24` and `10^|e| ≤ 10^10` are exact `f32`s: one correctly rounded operation.
            let v = if !d.many && d.m <= 1 << 24 && d.e.unsigned_abs() <= 10 {
                let m = d.m as f32;
                if d.e >= 0 {
                    m * POW10_F32[d.e as usize]
                } else {
                    m / POW10_F32[(-d.e) as usize]
                }
            } else {
                f32::from_bits(Decimal::read(&s[d.body..]).bits(23, 8, -127) as u32)
            };
            if d.neg { -v } else { v }
        }
        Scan::Inf(neg) => {
            if neg {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            }
        }
        Scan::Nan => f32::NAN,
    })
}

#[inline]
fn signed_f64(v: f64, neg: bool) -> f64 {
    if neg { -v } else { v }
}

/// A float's digits read once: `m · 10^e`.
struct Dec {
    /// The first (at most 19) significant digits.
    m: u64,
    e: i32,
    /// A nonzero digit past the 19th was dropped.
    many: bool,
    neg: bool,
    /// Where the unsigned body starts in the input (for [`Decimal::read`]).
    body: usize,
}

impl Dec {
    /// The fast path rounds correctly: `m` and `10^|e|` are exact `f64`s.
    #[inline]
    fn exact_f64(&self) -> bool {
        !self.many && self.m <= 1 << 53 && self.e.unsigned_abs() <= 22
    }
}

enum Scan {
    Num(Dec),
    Inf(bool),
    Nan,
}

/// Validates `s` against the float grammar and reads its leading digits.
fn scan(s: &[u8]) -> Option<Scan> {
    let (neg, body) = match s.first() {
        Some(b'-') => (true, 1),
        Some(b'+') => (false, 1),
        _ => (false, 0),
    };
    let b = &s[body..];
    if b.first()
        .is_some_and(|c| c | 0x20 == b'i' || c | 0x20 == b'n')
    {
        return if b.eq_ignore_ascii_case(b"inf") || b.eq_ignore_ascii_case(b"infinity") {
            Some(Scan::Inf(neg))
        } else if b.eq_ignore_ascii_case(b"nan") {
            Some(Scan::Nan)
        } else {
            None
        };
    }
    let mut d = Dec {
        m: 0,
        e: 0,
        many: false,
        neg,
        body,
    };
    let mut nd = 0u32;
    let mut any = false;
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        let c = u64::from(b[i] - b'0');
        any = true;
        if nd < 19 {
            d.m = d.m * 10 + c;
            nd += u32::from(d.m != 0);
        } else {
            d.many |= c != 0;
            d.e += 1;
        }
        i += 1;
    }
    if i < b.len() && b[i] == b'.' {
        i += 1;
        while i < b.len() && b[i].is_ascii_digit() {
            let c = u64::from(b[i] - b'0');
            any = true;
            if nd < 19 {
                d.m = d.m * 10 + c;
                nd += u32::from(d.m != 0);
                d.e -= 1;
            } else {
                d.many |= c != 0;
            }
            i += 1;
        }
    }
    if !any {
        return None;
    }
    if i < b.len() && b[i] | 0x20 == b'e' {
        i += 1;
        let eneg = match b.get(i) {
            Some(b'-') => {
                i += 1;
                true
            }
            Some(b'+') => {
                i += 1;
                false
            }
            _ => false,
        };
        let start = i;
        let mut x: i32 = 0;
        while i < b.len() && b[i].is_ascii_digit() {
            // Saturates far past any finite or nonzero result.
            x = (x * 10 + i32::from(b[i] - b'0')).min(100_000);
            i += 1;
        }
        if i == start {
            return None;
        }
        d.e += if eneg { -x } else { x };
    }
    if i != b.len() {
        return None;
    }
    Some(Scan::Num(d))
}

const POW10: [f64; 23] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15, 1e16,
    1e17, 1e18, 1e19, 1e20, 1e21, 1e22,
];
const POW10_F32: [f32; 11] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10];

/// `m · 10^e`: correctly rounded when [`Dec::exact_f64`], else a few ulps off.
#[inline]
fn fast_f64(d: &Dec) -> f64 {
    let mut v = d.m as f64;
    if d.m == 0 {
        return 0.0;
    }
    // Past ±400 the result is 0 or infinite for any 19-digit `m`.
    let mut e = d.e.clamp(-400, 400);
    if e >= 0 {
        while e > 22 {
            v *= 1e22;
            e -= 22;
        }
        v * POW10[e as usize]
    } else {
        // Dividing by the exact power keeps the fast path correctly rounded (`10^-k` is inexact).
        while e < -22 {
            v /= 1e22;
            e += 22;
        }
        v / POW10[(-e) as usize]
    }
}

/// Most decimal digits [`Decimal`] keeps; more only set `trunc` (enough for every halfway case of an f64).
const DIGITS: usize = 800;
/// Largest binary shift per step: `9 · 2^60` plus a carry stays below `2^64`.
const MAX_SHIFT: i32 = 60;
/// Binary shift that moves the decimal point by about `i` digits (`powtab` of Go's `strconv`).
const POWTAB: [i32; 9] = [1, 3, 6, 9, 13, 16, 19, 23, 26];

/// A nonnegative decimal `0.d[0]d[1]... · 10^dp` (digit values, not ASCII), for [`f64_exact`] / [`f32_exact`].
struct Decimal {
    d: [u8; DIGITS],
    nd: usize,
    dp: i32,
    /// A nonzero digit past `DIGITS` was dropped.
    trunc: bool,
}

impl Decimal {
    /// `b`: an unsigned body [`scan`] accepted as a number.
    fn read(b: &[u8]) -> Self {
        let mut x = Decimal {
            d: [0; DIGITS],
            nd: 0,
            dp: 0,
            trunc: false,
        };
        let mut dot = false;
        let mut i = 0;
        while i < b.len() {
            let c = b[i];
            if c == b'.' {
                dot = true;
                x.dp = x.nd as i32;
            } else if c.is_ascii_digit() {
                if c == b'0' && x.nd == 0 {
                    x.dp -= 1;
                } else if x.nd < DIGITS {
                    x.d[x.nd] = c - b'0';
                    x.nd += 1;
                } else if c != b'0' {
                    x.trunc = true;
                }
            } else {
                break;
            }
            i += 1;
        }
        if !dot {
            x.dp = x.nd as i32;
        }
        if i < b.len() {
            // `e`, sign, digits (validated by `scan`).
            i += 1;
            let neg = b[i] == b'-';
            i += usize::from(b[i] == b'-' || b[i] == b'+');
            let mut e: i32 = 0;
            while i < b.len() {
                e = (e * 10 + i32::from(b[i] - b'0')).min(100_000);
                i += 1;
            }
            x.dp += if neg { -e } else { e };
        }
        x.trim();
        x
    }

    #[inline]
    fn trim(&mut self) {
        while self.nd > 0 && self.d[self.nd - 1] == 0 {
            self.nd -= 1;
        }
        if self.nd == 0 {
            self.dp = 0;
        }
    }

    fn shift(&mut self, mut k: i32) {
        if self.nd == 0 {
            return;
        }
        while k > MAX_SHIFT {
            self.lsh(MAX_SHIFT as u32);
            k -= MAX_SHIFT;
        }
        while k < -MAX_SHIFT {
            self.rsh(MAX_SHIFT as u32);
            k += MAX_SHIFT;
        }
        if k > 0 {
            self.lsh(k as u32);
        } else if k < 0 {
            self.rsh((-k) as u32);
        }
    }

    /// `self · 2^k`, digits built right to left in a scratch buffer.
    fn lsh(&mut self, k: u32) {
        let mut out = [0u8; DIGITS + 20];
        let mut w = out.len();
        let mut n: u64 = 0;
        let mut r = self.nd;
        while r > 0 {
            r -= 1;
            n += u64::from(self.d[r]) << k;
            w -= 1;
            out[w] = (n % 10) as u8;
            n /= 10;
        }
        while n > 0 {
            w -= 1;
            out[w] = (n % 10) as u8;
            n /= 10;
        }
        let len = out.len() - w;
        self.dp += (len - self.nd) as i32;
        let keep = if len < DIGITS { len } else { DIGITS };
        let mut j = w + keep;
        while j < out.len() {
            self.trunc |= out[j] != 0;
            j += 1;
        }
        self.d[..keep].copy_from_slice(&out[w..w + keep]);
        self.nd = keep;
        self.trim();
    }

    /// `self / 2^k`, in place.
    fn rsh(&mut self, k: u32) {
        let mut r = 0;
        let mut w = 0;
        let mut n: u64 = 0;
        while n >> k == 0 {
            if r >= self.nd {
                if n == 0 {
                    self.nd = 0;
                    return;
                }
                while n >> k == 0 {
                    n *= 10;
                    r += 1;
                }
                break;
            }
            n = n * 10 + u64::from(self.d[r]);
            r += 1;
        }
        self.dp -= r as i32 - 1;
        let mask = (1u64 << k) - 1;
        while r < self.nd {
            let c = u64::from(self.d[r]);
            self.d[w] = (n >> k) as u8;
            w += 1;
            n = (n & mask) * 10 + c;
            r += 1;
        }
        while n > 0 {
            let dig = (n >> k) as u8;
            n &= mask;
            if w < DIGITS {
                self.d[w] = dig;
                w += 1;
            } else {
                self.trunc |= dig > 0;
            }
            n *= 10;
        }
        self.nd = w;
        self.trim();
    }

    /// Whether the integer part rounds up at digit `nd` (half to even; a dropped digit breaks a tie upward).
    #[inline]
    fn round_up(&self, nd: i32) -> bool {
        if nd < 0 || nd as usize >= self.nd {
            return false;
        }
        let nd = nd as usize;
        if self.d[nd] == 5 && nd + 1 == self.nd {
            return self.trunc || (nd > 0 && self.d[nd - 1] % 2 != 0);
        }
        self.d[nd] >= 5
    }

    /// The integer part, rounded.
    fn rounded_integer(&self) -> u64 {
        if self.dp > 20 {
            return u64::MAX;
        }
        let mut n: u64 = 0;
        let mut i = 0i32;
        while i < self.dp && (i as usize) < self.nd {
            n = n * 10 + u64::from(self.d[i as usize]);
            i += 1;
        }
        while i < self.dp {
            n *= 10;
            i += 1;
        }
        n + u64::from(self.round_up(self.dp))
    }

    /// The IEEE bits (positive) of the nearest float with `mb` mantissa bits, `eb` exponent bits and `bias`.
    fn bits(&mut self, mb: u32, eb: u32, bias: i32) -> u64 {
        let inf = ((1u64 << eb) - 1) << mb;
        if self.nd == 0 || self.dp < -330 {
            return 0;
        }
        if self.dp > 310 {
            return inf;
        }
        let mut exp: i32 = 0;
        while self.dp > 0 {
            let n = if self.dp as usize >= POWTAB.len() {
                27
            } else {
                POWTAB[self.dp as usize]
            };
            self.shift(-n);
            exp += n;
        }
        while self.dp < 0 || (self.dp == 0 && self.d[0] < 5) {
            let n = if (-self.dp) as usize >= POWTAB.len() {
                27
            } else {
                POWTAB[(-self.dp) as usize]
            };
            self.shift(n);
            exp -= n;
        }
        // In [0.5, 1): to [1, 2).
        exp -= 1;
        if exp < bias + 1 {
            let n = bias + 1 - exp;
            self.shift(-n);
            exp += n;
        }
        let top = (1i32 << eb) - 1;
        if exp - bias >= top {
            return inf;
        }
        self.shift(mb as i32 + 1);
        let mut mant = self.rounded_integer();
        if mant == 2 << mb {
            mant >>= 1;
            exp += 1;
            if exp - bias >= top {
                return inf;
            }
        }
        if mant & (1 << mb) == 0 {
            // Subnormal.
            exp = bias;
        }
        (mant & ((1 << mb) - 1)) | ((((exp - bias) as u64) & ((1 << eb) - 1)) << mb)
    }
}
