//! Float text from the exact decimal expansion of the binary value, so every result is correctly rounded.
//!
//! A finite float is `m·2^e`. Its integer part comes from `m << e` (`u64`, or a fixed-size [`Big`] past 2^64) by
//! repeated division by 10^9; its fraction `f / 2^k` yields nine digits per step (`f·10^9`, take the bits at and
//! above `k`). Values from 2^-11 up to 2^64 never leave the first two or three limbs; the rest stay exact at the
//! same cost per limb.
//!
//! - Plain `Fmt` ([`shortest`]): the fewest significant digits that read back (`str::parse`) as the same value,
//!   tried from one digit up; at each length the nearest candidate (a tie rounds up, as `core::fmt` did), then the
//!   one on the other side of the value (the interval is lopsided at powers of two). `f32` checks against `f32`,
//!   so `0.1f32` prints `0.1`.
//! - [`Fixed`] (`{:.p}`) and [`significant`] (`%.Ng`) round half to even on the exact value, as `core::fmt` and C's
//!   `printf` do. `Fixed` (every number the UI shows) first tries `m·10^p / 2^-e` in one 128-bit multiply and
//!   shift, exact whenever `p ≤ 19` and the scaled result fits a `u64`; only larger values take the expansion.

use super::{Fmt, Sink, dec, put_ascii, repeat};

/// A float with this many digits after the point (`{:.p}`).
#[derive(Clone, Copy)]
pub struct Fixed<T>(pub T, pub usize);

const LIMBS: usize = 40;
/// Most integer digits of a finite f64 (`f64::MAX` has 309).
const INT_MAX: usize = 310;
/// Significant digits kept from the expansion: more than any rounding here needs (17 plus a guard digit).
const SIG: usize = 20;
/// Longest [`Fixed`] precision.
const MAX_PREC: usize = 64;
const ZEROS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// An unsigned big integer: `n` little-endian `u32` limbs in use, the top one nonzero. Holds `m·2^e` for any finite
/// f64 (≤ 1024 bits) and a scaled fraction (< 2^(1074 + 30)).
struct Big {
    d: [u32; LIMBS],
    n: usize,
}

impl Big {
    #[inline]
    fn from_u64(v: u64) -> Self {
        let mut d = [0; LIMBS];
        d[0] = v as u32;
        d[1] = (v >> 32) as u32;
        Big {
            d,
            n: if v >> 32 != 0 { 2 } else { (v != 0) as usize },
        }
    }

    #[inline]
    fn trim(&mut self) {
        while self.n > 0 && self.d[self.n - 1] == 0 {
            self.n -= 1;
        }
    }

    fn shl(&mut self, bits: u32) {
        let limbs = (bits / 32) as usize;
        let b = bits % 32;
        if b != 0 {
            let mut carry = 0;
            for x in &mut self.d[..self.n] {
                let v = *x;
                *x = (v << b) | carry;
                carry = v >> (32 - b);
            }
            if carry != 0 {
                self.d[self.n] = carry;
                self.n += 1;
            }
        }
        if limbs != 0 && self.n != 0 {
            self.d.copy_within(0..self.n, limbs);
            self.d[..limbs].fill(0);
            self.n += limbs;
        }
    }

    #[inline]
    fn mul_small(&mut self, m: u32) {
        let mut carry = 0u64;
        for x in &mut self.d[..self.n] {
            let v = *x as u64 * m as u64 + carry;
            *x = v as u32;
            carry = v >> 32;
        }
        if carry != 0 {
            self.d[self.n] = carry as u32;
            self.n += 1;
        }
    }

    /// Divides in place; returns the remainder.
    fn div_small(&mut self, div: u32) -> u32 {
        let mut rem = 0u64;
        for x in self.d[..self.n].iter_mut().rev() {
            let v = (rem << 32) | *x as u64;
            *x = (v / div as u64) as u32;
            rem = v % div as u64;
        }
        self.trim();
        rem as u32
    }

    /// Removes and returns the bits at and above bit `k`; the value is below 2^(k + 32).
    #[inline]
    fn take_above(&mut self, k: u32) -> u32 {
        let li = (k / 32) as usize;
        if li >= self.n {
            return 0;
        }
        let b = k % 32;
        let hi = if li + 1 < self.n {
            (self.d[li + 1] as u64) << 32
        } else {
            0
        };
        let top = ((self.d[li] as u64 | hi) >> b) as u32;
        self.d[li] &= ((1u64 << b) - 1) as u32;
        self.n = li + 1;
        self.trim();
        top
    }
}

/// `|x| = m·2^e`.
#[inline]
fn decompose(bits: u64) -> (u64, i32) {
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1 << 52) - 1);
    if exp == 0 {
        (frac, -1074)
    } else {
        (frac | 1 << 52, exp - 1075)
    }
}

/// Nine digits of `v < 10^9`, zero-padded.
#[inline]
fn nine(mut v: u32, out: &mut [u8]) {
    for i in (0..9).rev() {
        out[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
}

/// The digits of `⌊m·2^e⌋` at the start of `out`, no leading zeros; returns how many (0 when it is 0).
fn int_digits(m: u64, e: i32, out: &mut [u8]) -> usize {
    let small = if e < 0 {
        Some(if -e >= 64 { 0 } else { m >> -e })
    } else if e <= 11 {
        Some(m << e)
    } else {
        None
    };
    if let Some(v) = small {
        if v == 0 {
            return 0;
        }
        let mut buf = [0u8; 40];
        let s = dec(v, 0, &mut buf);
        let n = 40 - s;
        out[..n].copy_from_slice(&buf[s..]);
        return n;
    }
    let mut b = Big::from_u64(m);
    b.shl(e as u32);
    let mut chunks = [0u32; INT_MAX / 9 + 1];
    let mut c = 0;
    while b.n != 0 {
        chunks[c] = b.div_small(1_000_000_000);
        c += 1;
    }
    let mut buf = [0u8; 40];
    let s = dec(chunks[c - 1] as u64, 0, &mut buf);
    let mut n = 40 - s;
    out[..n].copy_from_slice(&buf[s..]);
    for &ch in chunks[..c - 1].iter().rev() {
        nine(ch, &mut out[n..n + 9]);
        n += 9;
    }
    n
}

/// The fraction of `m·2^e` as `f / 2^k`, read nine digits at a time.
struct Frac {
    f: Big,
    k: u32,
}

impl Frac {
    #[inline]
    fn new(m: u64, e: i32) -> Self {
        if e >= 0 {
            return Frac {
                f: Big::from_u64(0),
                k: 0,
            };
        }
        let k = -e as u32;
        Frac {
            f: Big::from_u64(if k >= 64 { m } else { m & ((1 << k) - 1) }),
            k,
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.f.n == 0
    }

    #[inline]
    fn next9(&mut self) -> u32 {
        if self.f.n == 0 {
            return 0;
        }
        self.f.mul_small(1_000_000_000);
        self.f.take_above(self.k)
    }
}

/// Decimal digits of a value: `0.d₁d₂…dₙ × 10^exp`, ASCII, `len ≥ 1`, no trailing zeros (zero is `0`, `exp` 1).
#[derive(Clone, Copy)]
pub struct Digits {
    pub d: [u8; SIG],
    pub len: usize,
    pub exp: i32,
}

impl Digits {
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.d[..self.len]
    }

    const ZERO: Digits = Digits {
        d: [b'0'; SIG],
        len: 1,
        exp: 1,
    };
}

/// The first [`SIG`] significant digits of a nonzero `m·2^e` and whether a nonzero digit follows.
struct Lead {
    d: [u8; SIG],
    len: usize,
    exp: i32,
    sticky: bool,
}

fn lead(m: u64, e: i32) -> Lead {
    debug_assert!(m != 0);
    let mut l = Lead {
        d: [b'0'; SIG],
        len: 0,
        exp: 0,
        sticky: false,
    };
    let mut int = [0u8; INT_MAX];
    let c = int_digits(m, e, &mut int);
    if c > 0 {
        let take = c.min(SIG);
        l.d[..take].copy_from_slice(&int[..take]);
        l.len = take;
        l.exp = c as i32;
        l.sticky = int[take..c].iter().any(|&x| x != b'0');
    }
    let mut fr = Frac::new(m, e);
    while l.len < SIG && !fr.is_zero() {
        let mut chunk = [0u8; 9];
        nine(fr.next9(), &mut chunk);
        for &ch in &chunk {
            if l.len == 0 && ch == b'0' {
                l.exp -= 1;
            } else if l.len < SIG {
                l.d[l.len] = ch;
                l.len += 1;
            } else if ch != b'0' {
                l.sticky = true;
            }
        }
    }
    l.sticky |= !fr.is_zero();
    l
}

/// How [`cut`] rounds the digits it drops.
#[derive(Clone, Copy, PartialEq)]
enum Mode {
    HalfEven,
    HalfUp,
    Down,
    Up,
}

/// `l` cut to `n` significant digits (`1 ≤ n < SIG`), rounded by `mode`; `None` when nothing nonzero is dropped
/// and `mode` is a directed one (the value is exact, no second candidate).
fn cut(l: &Lead, n: usize, mode: Mode) -> Option<Digits> {
    debug_assert!((1..SIG).contains(&n));
    let mut r = Digits {
        d: l.d,
        len: n.min(l.len),
        exp: l.exp,
    };
    let next = if n < l.len { l.d[n] } else { b'0' };
    let rest = l.sticky || (n + 1 < l.len && l.d[n + 1..l.len].iter().any(|&x| x != b'0'));
    let inexact = next != b'0' || rest;
    if !inexact && matches!(mode, Mode::Down | Mode::Up) {
        return None;
    }
    let up = match mode {
        Mode::HalfEven => next > b'5' || (next == b'5' && (rest || (l.d[n - 1] - b'0') & 1 == 1)),
        Mode::HalfUp => next >= b'5',
        Mode::Down => false,
        Mode::Up => true,
    };
    if up {
        let mut i = n;
        loop {
            if i == 0 {
                r.d[0] = b'1';
                r.len = 1;
                r.exp += 1;
                break;
            }
            i -= 1;
            if r.d[i] == b'9' {
                r.d[i] = b'0';
            } else {
                r.d[i] += 1;
                break;
            }
        }
        r.len = r.len.max(1);
    }
    while r.len > 1 && r.d[r.len - 1] == b'0' {
        r.len -= 1;
    }
    Some(r)
}

/// The shortest candidate that reads back as `bits`, trying `1..=max` digits.
fn shortest_of(l: &Lead, bits: u64, f32: bool, max: usize) -> Digits {
    for n in 1..=max {
        // `HalfUp` always yields a candidate.
        let near = cut(l, n, Mode::HalfUp).unwrap();
        if reads_back(&near, bits, f32) {
            return near;
        }
        let rounded_up = l.len > n && l.d[n] >= b'5';
        if let Some(far) = cut(l, n, if rounded_up { Mode::Down } else { Mode::Up })
            && reads_back(&far, bits, f32)
        {
            return far;
        }
    }
    cut(l, max, Mode::HalfEven).unwrap()
}

/// `true` when `0.digits e exp` parses back to `bits` (as f64, or as f32 when `f32`).
fn reads_back(r: &Digits, bits: u64, f32: bool) -> bool {
    let mut b = [0u8; 40];
    b[..2].copy_from_slice(b"0.");
    b[2..2 + r.len].copy_from_slice(r.as_bytes());
    let mut n = 2 + r.len;
    b[n] = b'e';
    n += 1;
    if r.exp < 0 {
        b[n] = b'-';
        n += 1;
    }
    let mut eb = [0u8; 40];
    let s = dec(r.exp.unsigned_abs() as u64, 0, &mut eb);
    b[n..n + 40 - s].copy_from_slice(&eb[s..]);
    n += 40 - s;
    // SAFETY: ASCII digits, point, sign and `e`.
    let t = unsafe { core::str::from_utf8_unchecked(&b[..n]) };
    if f32 {
        t.parse::<f32>().is_ok_and(|v| v.to_bits() as u64 == bits)
    } else {
        t.parse::<f64>().is_ok_and(|v| v.to_bits() == bits)
    }
}

/// The shortest digits that read back as `|x|` (finite).
pub fn shortest(x: f64) -> Digits {
    let a = x.abs();
    if a == 0.0 {
        return Digits::ZERO;
    }
    let (m, e) = decompose(a.to_bits());
    shortest_of(&lead(m, e), a.to_bits(), false, 17)
}

/// [`shortest`] for an `f32`: the fewest digits that read back as the same `f32`.
pub fn shortest_f32(x: f32) -> Digits {
    let a = x.abs();
    if a == 0.0 {
        return Digits::ZERO;
    }
    let (m, e) = decompose((a as f64).to_bits());
    shortest_of(&lead(m, e), a.to_bits() as u64, true, 9)
}

/// `|x|` (finite) rounded half to even to `n` significant digits (`1 ≤ n ≤ 19`; C's `%.{n}g` digits).
pub fn significant(x: f64, n: usize) -> Digits {
    let a = x.abs();
    if a == 0.0 {
        return Digits::ZERO;
    }
    let (m, e) = decompose(a.to_bits());
    cut(&lead(m, e), n, Mode::HalfEven).unwrap()
}

/// `NaN`, `inf`, `-inf` as `core::fmt` wrote them; `false` for a finite value.
#[inline]
fn special<S: Sink + ?Sized>(out: &mut S, x: f64) -> bool {
    if x.is_finite() {
        return false;
    }
    out.put(if x.is_nan() {
        "NaN"
    } else if x < 0.0 {
        "-inf"
    } else {
        "inf"
    });
    true
}

/// `digits` positionally, no exponent: `0.00ddd`, `dd.ddd`, `ddd000`.
pub fn put_positional<S: Sink + ?Sized>(out: &mut S, neg: bool, r: &Digits) {
    if neg {
        out.put("-");
    }
    let d = r.as_bytes();
    if r.exp <= 0 {
        out.put("0.");
        repeat(out, ZEROS, r.exp.unsigned_abs() as usize);
        put_ascii(out, d);
    } else if (r.exp as usize) < d.len() {
        let p = r.exp as usize;
        put_ascii(out, &d[..p]);
        out.put(".");
        put_ascii(out, &d[p..]);
    } else {
        put_ascii(out, d);
        repeat(out, ZEROS, r.exp as usize - d.len());
    }
}

const POW10: [u64; 20] = {
    let mut t = [1u64; 20];
    let mut i = 1;
    while i < 20 {
        t[i] = t[i - 1] * 10;
        i += 1;
    }
    t
};

/// `m·2^e·10^p` rounded half to even, when `p ≤ 19` and it fits a `u64`.
#[inline]
fn scaled(m: u64, e: i32, p: usize) -> Option<u64> {
    if p > 19 {
        return None;
    }
    // < 2^53 · 10^19 < 2^117.
    let prod = m as u128 * POW10[p] as u128;
    if e >= 0 {
        let e = e as u32;
        return if e < 64 && prod >> (64 - e) == 0 {
            Some((prod << e) as u64)
        } else {
            None
        };
    }
    let s = e.unsigned_abs();
    if s > 117 {
        // Below half a unit: rounds to zero.
        return Some(0);
    }
    let q = prod >> s;
    let r = prod & ((1u128 << s) - 1);
    let half = 1u128 << (s - 1);
    let q = q + (r > half || (r == half && q & 1 == 1)) as u128;
    if q > u64::MAX as u128 {
        None
    } else {
        Some(q as u64)
    }
}

/// `x` with `p` digits after the point, rounded half to even on the exact value; a negative value keeps its sign
/// even when it rounds to zero (`-0.0`).
#[inline]
pub fn put_fixed<S: Sink + ?Sized>(out: &mut S, x: f64, p: usize) {
    if special(out, x) {
        return;
    }
    let (m, e) = decompose(x.to_bits() & !(1 << 63));
    let Some(q) = scaled(m, e, p) else {
        return put_fixed_big(out, x.is_sign_negative(), m, e, p);
    };
    // Sign, ≤ 20 integer digits, point, ≤ 19 fraction digits.
    let mut b = [0u8; 41];
    let mut i = if p == 0 {
        dec(q, 0, &mut b)
    } else {
        let pw = POW10[p];
        let f = dec(q % pw, p, &mut b) - 1;
        b[f] = b'.';
        dec(q / pw, 1, &mut b[..f])
    };
    if x.is_sign_negative() {
        i -= 1;
        b[i] = b'-';
    }
    put_ascii(out, &b[i..]);
}

/// [`put_fixed`] past the 128-bit path: `p > 19` or a scaled value of 2^64 and more.
#[cold]
#[inline(never)]
fn put_fixed_big<S: Sink + ?Sized>(out: &mut S, neg: bool, m: u64, e: i32, p: usize) {
    debug_assert!(p <= MAX_PREC);
    let p = p.min(MAX_PREC);
    // b[0] takes a carry out of the top digit.
    let mut b = [b'0'; 1 + INT_MAX + MAX_PREC];
    let c = int_digits(m, e, &mut b[1..]).max(1);
    let mut fr = Frac::new(m, e);
    let (mut got, mut guard, mut sticky) = (0, b'0', false);
    while got <= p && !fr.is_zero() {
        let mut chunk = [0u8; 9];
        nine(fr.next9(), &mut chunk);
        for &ch in &chunk {
            if got < p {
                b[1 + c + got] = ch;
            } else if got == p {
                guard = ch;
            } else {
                sticky |= ch != b'0';
            }
            got += 1;
        }
    }
    sticky |= !fr.is_zero();
    let end = 1 + c + p;
    if guard > b'5' || (guard == b'5' && (sticky || (b[end - 1] - b'0') & 1 == 1)) {
        let mut i = end;
        loop {
            i -= 1;
            if b[i] == b'9' {
                b[i] = b'0';
            } else {
                b[i] = if i == 0 { b'1' } else { b[i] + 1 };
                break;
            }
        }
    }
    let start = if b[0] == b'1' { 0 } else { 1 };
    if neg {
        out.put("-");
    }
    put_ascii(out, &b[start..1 + c]);
    if p > 0 {
        out.put(".");
        put_ascii(out, &b[1 + c..end]);
    }
}

impl Fmt for f64 {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        if !special(out, *self) {
            put_positional(out, self.is_sign_negative(), &shortest(*self));
        }
    }
}

impl Fmt for f32 {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        if !special(out, *self as f64) {
            put_positional(out, self.is_sign_negative(), &shortest_f32(*self));
        }
    }
}

impl Fmt for Fixed<f64> {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        put_fixed(out, self.0, self.1);
    }
}

impl Fmt for Fixed<f32> {
    #[inline]
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        put_fixed(out, self.0 as f64, self.1);
    }
}
