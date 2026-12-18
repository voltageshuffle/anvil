//! UTF-8 validation and the byte ↔ `str` casts.
//!
//! [`valid_up_to`] skips ASCII 32 bytes per step (four `u64` loads, one OR, one high-bit test: text here is almost
//! all ASCII), then checks one multibyte sequence by the table of well-formed sequences (Unicode 15, table 3-7: no
//! overlongs, surrogates or code points past U+10FFFF), and goes back to skipping. The error length is the maximal
//! subpart of an ill-formed sequence (Unicode 3.9, "U+FFFD substitution of maximal subparts"), which lossy decoding
//! replaces with one U+FFFD.

/// Bytes before the first ill-formed sequence (`b.len()` when all of `b` is UTF-8).
pub fn valid_up_to(b: &[u8]) -> usize {
    let n = b.len();
    let p = b.as_ptr();
    let mut i = 0;
    loop {
        while i + 32 <= n {
            // SAFETY: `i + 32 <= n`; unaligned reads.
            let w = unsafe {
                let q = p.add(i).cast::<u64>();
                q.read_unaligned()
                    | q.add(1).read_unaligned()
                    | q.add(2).read_unaligned()
                    | q.add(3).read_unaligned()
            };
            if w & 0x8080_8080_8080_8080 != 0 {
                break;
            }
            i += 32;
        }
        while i < n && b[i] < 0x80 {
            i += 1;
        }
        if i == n {
            return n;
        }
        match seq(b, i) {
            Ok(len) => i += len,
            Err(_) => return i,
        }
    }
}

/// The multibyte sequence at `b[i]` (a non-ASCII byte): `Ok(length)` when well formed, else `Err(length of its
/// maximal subpart)`, at least 1.
#[inline]
fn seq(b: &[u8], i: usize) -> Result<usize, usize> {
    let c = b[i];
    // Total length and the range of the second byte (the others are always 0x80..=0xBF).
    let (len, lo, hi) = match c {
        0xC2..=0xDF => (2, 0x80, 0xBF),
        0xE0 => (3, 0xA0, 0xBF),
        0xE1..=0xEC | 0xEE..=0xEF => (3, 0x80, 0xBF),
        0xED => (3, 0x80, 0x9F),
        0xF0 => (4, 0x90, 0xBF),
        0xF1..=0xF3 => (4, 0x80, 0xBF),
        0xF4 => (4, 0x80, 0x8F),
        _ => return Err(1),
    };
    match b.get(i + 1) {
        Some(&x) if x >= lo && x <= hi => {}
        _ => return Err(1),
    }
    let mut k = 2;
    while k < len {
        match b.get(i + k) {
            Some(&x) if x & 0xC0 == 0x80 => k += 1,
            _ => return Err(k),
        }
    }
    Ok(len)
}

/// `b` as text when it is all UTF-8.
#[inline]
pub fn str(b: &[u8]) -> Option<&str> {
    // SAFETY: just validated.
    (valid_up_to(b) == b.len()).then(|| unsafe { unchecked(b) })
}

/// `b` as text, unchecked.
///
/// # Safety
/// `b` is UTF-8.
#[inline(always)]
pub const unsafe fn unchecked(b: &[u8]) -> &str {
    // SAFETY: `str` is `[u8]` with the UTF-8 invariant, which the caller upholds.
    unsafe { &*(b as *const [u8] as *const str) }
}

/// [`unchecked`], mutable.
///
/// # Safety
/// `b` is UTF-8.
#[inline(always)]
pub const unsafe fn unchecked_mut(b: &mut [u8]) -> &mut str {
    // SAFETY: as `unchecked`.
    unsafe { &mut *(b as *mut [u8] as *mut str) }
}

/// Splits `b` into its well-formed prefix and the ill-formed run after it, `(valid, invalid)` in bytes:
/// `invalid` is 0 only at the end of `b`, else one maximal subpart (one U+FFFD when decoding lossily).
#[inline]
pub fn chunk(b: &[u8]) -> (usize, usize) {
    let v = valid_up_to(b);
    if v == b.len() {
        return (v, 0);
    }
    match seq(b, v) {
        Err(bad) => (v, bad),
        // SAFETY: `valid_up_to` stopped here, so the sequence is ill-formed.
        Ok(_) => unsafe { core::hint::unreachable_unchecked() },
    }
}
