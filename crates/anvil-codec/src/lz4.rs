//! LZ4 block format (no frame): a greedy single-probe compressor and a bounds-checked decoder.
//!
//! A block is a run of sequences `token, [literal length extension], literals, offset (u16 LE),
//! [match length extension]`; the last sequence has literals only. The token's high nibble is the
//! literal length and the low nibble the match length minus 4; a nibble of 15 continues in bytes
//! of 255 up to a final byte below 255.
//!
//! # Decoder
//! Assumes blocks of mostly short literal runs and matches (both nibbles below 15 in most tokens)
//! in buffers of tens of kilobytes or more. A sequence with both nibbles below 15 and slack at
//! both ends takes a branch-light path of fixed-size literal and match copies; offsets below 8
//! are expanded with a byte shuffle. Sequences with length extensions take the same wild-copy
//! route when the slack is there, and the last few dozen bytes of either buffer fall back to exact
//! copies. Every offset and length is validated against the buffers, so untrusted blocks are safe
//! to decode; malformed ones return `None`.
//!
//! # Compressor
//! Assumes binary data of a few hundred bytes up to a few megabytes, much of it compressible.
//! One probe per position into a table of `u16` slots (8 KiB at most, so it stays in L1 next to
//! the input): the first candidate whose 4 bytes match is taken, extended backwards over pending
//! literals and forwards 32 bytes at a time, and a match at the same offset directly after it is
//! emitted without a probe. After 56 probes without a match the search steps 2, 3, ... positions,
//! so incompressible data is skipped quickly.
//!
//! The hash and table depend on the input size, matching what each size can use:
//! - Under 65536 bytes every position fits a slot: the slot is the position, and the table is
//!   `1 << 10` to `1 << 12` slots by input size (small inputs pay little to clear it). The hash
//!   covers 4 bytes, which finds the short matches such inputs are full of.
//! - Larger inputs hash 5 bytes (fewer false candidates) and a slot holds the position minus a
//!   `base` that moves forward by 16384 whenever a position no longer fits, shifting the slots
//!   with it; slots older than the window read as `base`, and every candidate is verified.
//!
//! Output is written through a raw pointer into a buffer allocated at the format's worst-case size.
use anvil_platform::arch::{
    _mm_loadu_si128, _mm256_broadcastsi128_si256, _mm256_cmpeq_epi8, _mm256_loadu_si256,
    _mm256_movemask_epi8, _mm256_set1_epi16, _mm256_shuffle_epi8, _mm256_storeu_si256,
    _mm256_subs_epu16,
};
use anvil_platform::vec::Vec;

const MIN_MATCH: usize = 4;
/// A match must start at least this many bytes before the end of the input.
const MF_LIMIT: usize = 12;
/// The last bytes of the input are always literals.
const LAST_LITERALS: usize = 5;
const MAX_OFFSET: usize = 65535;
/// Probes at step 1 after a match before the step starts to grow.
const DENSE: usize = 56;
/// After the dense probes the step is `skip >> SKIP_BITS` and `skip` grows by 1 per probe, from
/// `SKIP_START`: step 2 at first, then one more every `1 << SKIP_BITS` probes.
const SKIP_BITS: u32 = 5;
const SKIP_START: usize = 2 << SKIP_BITS;
/// Table size (log2 of the slot count) for inputs that move `base`.
const LARGE_BITS: u32 = 12;

/// Input a fast-path sequence may touch: token, 16 literal bytes (14 used), offset.
const FAST_IN: usize = 17;
/// Output a fast-path sequence may touch: up to 14 literals, then a 32-byte wild match copy.
const FAST_OUT: usize = 48;
/// Wild copies write up to this many bytes past the end of a match or literal run.
const WILD: usize = 32;

/// `PATTERN[off]` (`off` in 1..16) shuffles a 16-byte load of the `off` bytes before the write
/// position into the next 32 output bytes: byte `i` is the load's byte `i % off`.
static PATTERN: [[u8; 32]; 16] = {
    let mut t = [[0u8; 32]; 16];
    let mut off = 1;
    while off < 16 {
        let mut i = 0;
        while i < 32 {
            t[off][i] = (i % off) as u8;
            i += 1;
        }
        off += 1;
    }
    t
};

/// `STEP[off]`: the smallest multiple of `off` that is at least 32. Output at distance `STEP[off]`
/// repeats the pattern of period `off`, and 32-byte chunks at that distance never overlap.
static STEP: [u8; 16] = {
    let mut t = [0u8; 16];
    let mut off = 1;
    while off < 16 {
        t[off] = (32usize.div_ceil(off) * off) as u8;
        off += 1;
    }
    t
};

#[inline(always)]
unsafe fn copy16(s: *const u8, d: *mut u8) {
    // SAFETY: the caller guarantees 16 readable bytes at `s` and 16 writable at `d`, not overlapping.
    unsafe { core::ptr::copy_nonoverlapping(s, d, 16) }
}

#[inline(always)]
unsafe fn copy32(s: *const u8, d: *mut u8) {
    // SAFETY: the caller guarantees 32 readable bytes at `s` and 32 writable at `d`, not overlapping.
    unsafe { core::ptr::copy_nonoverlapping(s, d, 32) }
}

/// Writes the 32 bytes at `d` of the match repeating the `off` (< 16) bytes before `d`.
///
/// SAFETY: `d - off` is inside the buffer, 16 bytes are readable at `d - off` (the bytes past
/// the first `off` are ignored) and 32 are writable at `d`.
#[inline(always)]
unsafe fn pattern32(d: *mut u8, off: usize) {
    debug_assert!((1..16).contains(&off));
    unsafe {
        let v = _mm256_broadcastsi128_si256(_mm_loadu_si128(d.sub(off).cast()));
        let m = _mm256_loadu_si256(PATTERN.as_ptr().add(off).cast());
        _mm256_storeu_si256(d.cast(), _mm256_shuffle_epi8(v, m));
    }
}

/// Copies a match of `mlen` bytes at `off` to `d`, writing up to 31 bytes past its end.
///
/// SAFETY: `0 < off`, `d - off` is inside the buffer, and `mlen + WILD` bytes are writable at `d`.
#[inline(always)]
unsafe fn wild_match(d: *mut u8, off: usize, mlen: usize) {
    unsafe {
        if off >= 32 {
            let m = d.sub(off);
            let mut i = 0;
            loop {
                copy32(m.add(i), d.add(i));
                i += 32;
                if i >= mlen {
                    return;
                }
            }
        } else if off >= 16 {
            let m = d.sub(off);
            let mut i = 0;
            loop {
                copy16(m.add(i), d.add(i));
                i += 16;
                if i >= mlen {
                    return;
                }
            }
        }
        pattern32(d, off);
        let step = *STEP.get_unchecked(off) as usize;
        let mut i = 32;
        while i < mlen {
            copy32(d.add(i).sub(step), d.add(i));
            i += 32;
        }
    }
}

/// Reads a length extension at `*ip`, returning the sum of its bytes.
///
/// SAFETY: `*ip..iend` is readable.
#[inline(always)]
unsafe fn read_ext(ip: &mut *const u8, iend: *const u8) -> Option<usize> {
    let mut n = 0usize;
    loop {
        if *ip >= iend {
            return None;
        }
        // SAFETY: `*ip < iend`.
        let b = unsafe { **ip };
        *ip = unsafe { ip.add(1) };
        n += b as usize;
        if b != 255 {
            return Some(n);
        }
    }
}

/// Decodes the block `sp[..sl]` into `dp[..dl]`; returns the bytes written. Bytes of `dp` past
/// that are unspecified, and writes stay inside `dp[..dl]`.
///
/// SAFETY: `sp` is readable for `sl` bytes and `dp` writable for `dl`, not overlapping.
unsafe fn decode(sp: *const u8, sl: usize, dp: *mut u8, dl: usize) -> Option<usize> {
    if sl == 0 {
        return Some(0);
    }
    unsafe {
        let iend = sp.add(sl);
        let oend = dp.add(dl);
        // The fast path runs while `ip <= ilim && op <= olim`; for buffers too short to leave
        // that slack the limits fall just below the start (a dangling pointer of an empty slice
        // is 1, so the limit is the wrapping `start - 1` and never wraps below 0).
        let ilim = if sl >= FAST_IN {
            iend.sub(FAST_IN)
        } else {
            sp.wrapping_sub(1)
        };
        let olim = if dl >= FAST_OUT {
            oend.sub(FAST_OUT)
        } else {
            dp.wrapping_sub(1)
        };
        let mut ip = sp;
        let mut op = dp;
        loop {
            // Fast path: slack for fixed-size reads and writes on both sides. Anything it cannot
            // take (it has not committed `ip`/`op` then) goes to the exact sequence below.
            'fast: while ip <= ilim && op <= olim {
                let token = *ip as usize;
                let mut i = ip.add(1);
                let mut o = op;
                let mut lit = token >> 4;
                if lit != 15 {
                    copy16(i, o);
                    i = i.add(lit);
                    o = o.add(lit);
                } else {
                    let Some(e) = read_ext(&mut i, iend) else {
                        break 'fast;
                    };
                    lit += e;
                    // The literals, the offset and a 32-byte read past them in the input; the
                    // literals and a match's worth of slack in the output.
                    if lit + 34 > iend.offset_from(i) as usize
                        || lit + FAST_OUT > oend.offset_from(o) as usize
                    {
                        break 'fast;
                    }
                    if lit <= 64 {
                        let mut k = 0;
                        loop {
                            copy32(i.add(k), o.add(k));
                            k += 32;
                            if k >= lit {
                                break;
                            }
                        }
                    } else {
                        core::ptr::copy_nonoverlapping(i, o, lit);
                    }
                    i = i.add(lit);
                    o = o.add(lit);
                }
                // `i + 2 <= iend` here: the guards above leave the offset inside the input.
                let off = u16::from_le(i.cast::<u16>().read_unaligned()) as usize;
                i = i.add(2);
                // `off == 0 || off > o - dp`
                if off.wrapping_sub(1) >= o.offset_from(dp) as usize {
                    return None;
                }
                let mut mlen = token & 15;
                if mlen != 15 {
                    // At most 18 bytes: the loop guard covers the wild copies.
                    mlen += MIN_MATCH;
                    if off >= 8 {
                        let m = o.sub(off);
                        core::ptr::copy_nonoverlapping(m, o, 8);
                        core::ptr::copy_nonoverlapping(m.add(8), o.add(8), 8);
                        core::ptr::copy_nonoverlapping(m.add(16), o.add(16), 8);
                    } else {
                        pattern32(o, off);
                    }
                } else {
                    let Some(e) = read_ext(&mut i, iend) else {
                        break 'fast;
                    };
                    mlen += e + MIN_MATCH;
                    if mlen + WILD > oend.offset_from(o) as usize {
                        break 'fast;
                    }
                    wild_match(o, off, mlen);
                }
                ip = i;
                op = o.add(mlen);
            }

            // One exact sequence.
            if ip >= iend {
                return None;
            }
            let token = *ip as usize;
            ip = ip.add(1);
            let mut lit = token >> 4;
            if lit == 15 {
                lit += read_ext(&mut ip, iend)?;
            }
            if lit > iend.offset_from(ip) as usize || lit > oend.offset_from(op) as usize {
                return None;
            }
            core::ptr::copy_nonoverlapping(ip, op, lit);
            ip = ip.add(lit);
            op = op.add(lit);
            if ip == iend {
                return Some(op.offset_from(dp) as usize);
            }
            if iend.offset_from(ip) < 2 {
                return None;
            }
            let off = u16::from_le(ip.cast::<u16>().read_unaligned()) as usize;
            ip = ip.add(2);
            if off == 0 || off > op.offset_from(dp) as usize {
                return None;
            }
            let mut mlen = token & 15;
            if mlen == 15 {
                mlen += read_ext(&mut ip, iend)?;
            }
            mlen += MIN_MATCH;
            if mlen > oend.offset_from(op) as usize {
                return None;
            }
            let m = op.sub(off);
            if off >= mlen {
                core::ptr::copy_nonoverlapping(m, op, mlen);
            } else if off == 1 {
                core::ptr::write_bytes(op, *m, mlen);
            } else {
                // The output so far repeats with period `off`: double the repeated run.
                core::ptr::copy_nonoverlapping(m, op, off);
                let mut done = off;
                while done < mlen {
                    let n = done.min(mlen - done);
                    core::ptr::copy_nonoverlapping(op, op.add(done), n);
                    done += n;
                }
            }
            op = op.add(mlen);
        }
    }
}

/// Decodes the block `src` into the start of `dst`; returns the bytes written, or `None` if the
/// block is malformed or does not fit. Bytes of `dst` past the returned length are unspecified.
pub fn decompress_into(src: &[u8], dst: &mut [u8]) -> Option<usize> {
    // SAFETY: the slices are distinct, valid buffers of the lengths passed.
    unsafe { decode(src.as_ptr(), src.len(), dst.as_mut_ptr(), dst.len()) }
}

/// Decodes `src` into exactly `size` bytes; `None` if it is malformed or decodes to another size.
pub fn decompress(src: &[u8], size: usize) -> Option<Vec<u8>> {
    let mut v = Vec::with_capacity(size);
    // SAFETY: `v` has room for `size` bytes; on success all of them were written.
    unsafe {
        if decode(src.as_ptr(), src.len(), v.as_mut_ptr(), size)? != size {
            return None;
        }
        v.set_len(size);
    }
    Some(v)
}

#[inline(always)]
unsafe fn rd32(p: *const u8) -> u32 {
    // SAFETY: the caller guarantees 4 readable bytes.
    u32::from_le(unsafe { p.cast::<u32>().read_unaligned() })
}

#[inline(always)]
unsafe fn rd64(p: *const u8) -> u64 {
    // SAFETY: the caller guarantees 8 readable bytes.
    u64::from_le(unsafe { p.cast::<u64>().read_unaligned() })
}

/// Writes the length extension of `n` (the part of a length past a nibble of 15) at `op`.
#[inline(always)]
unsafe fn put_ext(mut op: *mut u8, mut n: usize) -> *mut u8 {
    // SAFETY: the caller reserved the bytes: `n / 255 + 1`.
    unsafe {
        while n >= 255 {
            *op = 255;
            op = op.add(1);
            n -= 255;
        }
        *op = n as u8;
        op.add(1)
    }
}

/// Appends a sequence of the `lit` bytes at `lits` and a match of `mlen4 + 4` bytes at `off`.
///
/// SAFETY: `op` has room for the sequence (plus `WILD` bytes when `wide`), `lits` is readable for
/// `lit` bytes, and for `lit.next_multiple_of(32)` of them when `wide`.
#[inline(always)]
unsafe fn put_seq(
    mut op: *mut u8,
    lits: *const u8,
    lit: usize,
    off: usize,
    mlen4: usize,
    wide: bool,
) -> *mut u8 {
    unsafe {
        if wide & (lit < 15) & (mlen4 < 15) {
            // The common sequence: no length extensions, literals fit one 16-byte copy.
            *op = (lit << 4 | mlen4) as u8;
            copy16(lits, op.add(1));
            op = op.add(1 + lit);
            op.cast::<u16>().write_unaligned((off as u16).to_le());
            return op.add(2);
        }
        let token = op;
        op = op.add(1);
        if lit >= 15 {
            op = put_ext(op, lit - 15);
        }
        if !wide {
            core::ptr::copy_nonoverlapping(lits, op, lit);
        } else if lit <= 16 {
            copy16(lits, op);
        } else {
            let mut k = 0;
            loop {
                copy32(lits.add(k), op.add(k));
                k += 32;
                if k >= lit {
                    break;
                }
            }
        }
        op = op.add(lit);
        op.cast::<u16>().write_unaligned((off as u16).to_le());
        op = op.add(2);
        if mlen4 >= 15 {
            op = put_ext(op, mlen4 - 15);
        }
        *token = (lit.min(15) << 4 | mlen4.min(15)) as u8;
        op
    }
}

/// The end of the match of `sp[p..]` against `sp[e..]` (`p < e`), at most `limit`; `n` is the
/// input length, `limit <= n`.
#[inline(always)]
unsafe fn match_end(sp: *const u8, mut e: usize, mut p: usize, n: usize, limit: usize) -> usize {
    unsafe {
        // Most matches are short: one 8-byte word settles them.
        if e + 8 <= n {
            let x = rd64(sp.add(e)) ^ rd64(sp.add(p));
            if x != 0 {
                return (e + (x.trailing_zeros() / 8) as usize).min(limit);
            }
            e += 8;
            p += 8;
        }
        while e + 32 <= n {
            let eq = _mm256_cmpeq_epi8(
                _mm256_loadu_si256(sp.add(e).cast()),
                _mm256_loadu_si256(sp.add(p).cast()),
            );
            let miss = !(_mm256_movemask_epi8(eq) as u32);
            if miss != 0 {
                return (e + miss.trailing_zeros() as usize).min(limit);
            }
            e += 32;
            p += 32;
        }
        while e < limit && *sp.add(e) == *sp.add(p) {
            e += 1;
            p += 1;
        }
        e
    }
}

/// Compresses `src` into a block any conforming decoder reads back to `src`.
pub fn compress(src: &[u8]) -> Vec<u8> {
    // The module docs describe the variants: `<table bits, hash of 5 bytes, positions fit a slot>`.
    match src.len() {
        0..2048 => compress_with::<10, false, true>(src),
        2048..4096 => compress_with::<11, false, true>(src),
        4096..65536 => compress_with::<12, false, true>(src),
        _ => compress_with::<LARGE_BITS, true, false>(src),
    }
}

fn compress_with<const BITS: u32, const HASH5: bool, const SMALL: bool>(src: &[u8]) -> Vec<u8> {
    let n = src.len();
    // The format's worst case (all literals), plus the room wild literal copies overrun by.
    let mut out: Vec<u8> = Vec::with_capacity(n + n / 255 + 16 + WILD);
    let obase = out.as_mut_ptr();
    let sp = src.as_ptr();
    let mut op = obase;
    let mut anchor = 0usize;
    // SAFETY: reads stay inside `src` (positions up to `n - MF_LIMIT` plus at most 8 bytes, and
    // literal copies are wide only with 32 bytes to spare), writes stay inside the allocation
    // (no block exceeds the all-literals size, and wild copies add at most `WILD`).
    unsafe {
        if n > MF_LIMIT {
            // A slot holds a position minus `base`, so `base + slot` is an earlier position at most
            // 65535 back (an empty slot reads as `base` itself). Inputs of at most 65536 bytes
            // never move `base`; larger ones move it by 16384 whenever a position no longer fits.
            let mut table = anvil_platform::vec![0u16; 1 << BITS];
            let tp = table.as_mut_ptr();
            let hash = |p: *const u8| {
                if HASH5 {
                    ((rd64(p) << 24).wrapping_mul(889_523_592_379) >> (64 - BITS)) as usize
                } else {
                    (rd32(p).wrapping_mul(2_654_435_761) >> (32 - BITS)) as usize
                }
            };
            // Matches start at or before `last_start` and end at or before `limit`.
            let last_start = n - MF_LIMIT;
            let limit = n - LAST_LITERALS;
            let mut base = 0usize;
            // The last position a slot can hold, and the last one the search probes.
            let mut lim = if SMALL { n } else { MAX_OFFSET };
            let mut seg_limit = last_start.min(lim);
            let mut ip = 1usize;
            'blocks: loop {
                let mut cand;
                // Looks up and updates the slot of `ip`; true when the candidate matches 4 bytes.
                macro_rules! probe {
                    () => {{
                        let h = hash(sp.add(ip));
                        cand = base + *tp.add(h) as usize;
                        *tp.add(h) = (ip - base) as u16;
                        rd32(sp.add(cand)) == rd32(sp.add(ip))
                    }};
                }
                // `ip` is past the last probe position: the input is done, or `base` moves.
                macro_rules! past_limit {
                    () => {
                        // A small input never moves `base`: its limit is the last match start.
                        if SMALL || ip > last_start {
                            break 'blocks;
                        }
                        rebase(tp, 1 << BITS, &mut base, ip);
                        lim = base + MAX_OFFSET;
                        seg_limit = last_start.min(lim);
                    };
                }
                'search: {
                    // The first `DENSE` probes after a match step by 1, then the step grows.
                    let dense_end = (ip + DENSE).min(seg_limit + 1);
                    while ip < dense_end {
                        if probe!() {
                            break 'search;
                        }
                        ip += 1;
                    }
                    if ip > seg_limit {
                        past_limit!();
                    }
                    let mut skip = SKIP_START;
                    loop {
                        if probe!() {
                            break 'search;
                        }
                        ip += skip >> SKIP_BITS;
                        skip += 1;
                        if ip > seg_limit {
                            past_limit!();
                        }
                    }
                }
                // Extend backwards over pending literals.
                let mut s = ip;
                while s > anchor && cand > 0 && *sp.add(s - 1) == *sp.add(cand - 1) {
                    s -= 1;
                    cand -= 1;
                }
                let off = s - cand;
                // Emit the match, then every match at the same offset that follows it directly.
                loop {
                    let e = match_end(sp, s + MIN_MATCH, s + MIN_MATCH - off, n, limit);
                    op = put_seq(
                        op,
                        sp.add(anchor),
                        s - anchor,
                        off,
                        e - s - MIN_MATCH,
                        s + WILD <= n,
                    );
                    anchor = e;
                    ip = e;
                    if e + 6 <= n {
                        if !SMALL && e - 2 > lim {
                            rebase(tp, 1 << BITS, &mut base, e - 2);
                            lim = base + MAX_OFFSET;
                            seg_limit = last_start.min(lim);
                        }
                        *tp.add(hash(sp.add(e - 2))) = (e - 2 - base) as u16;
                    }
                    if e > last_start || rd32(sp.add(e)) != rd32(sp.add(e - off)) {
                        break;
                    }
                    s = e;
                }
            }
        }
        let lit = n - anchor;
        *op = (lit.min(15) << 4) as u8;
        op = op.add(1);
        if lit >= 15 {
            op = put_ext(op, lit - 15);
        }
        core::ptr::copy_nonoverlapping(sp.add(anchor), op, lit);
        op = op.add(lit);
        out.set_len(op.offset_from(obase) as usize);
    }
    out
}

/// Moves `base` forward, in steps of 16384, until `pos - base` fits a slot, and rewrites the
/// `len` slots of the table `tp` to match: slots older than the new `base` become 0.
#[cold]
unsafe fn rebase(tp: *mut u16, len: usize, base: &mut usize, pos: usize) {
    debug_assert!(pos > *base + MAX_OFFSET);
    let shift = (pos - *base - MAX_OFFSET).next_multiple_of(16384);
    *base += shift;
    // SAFETY: `len` is a multiple of 16 and `tp` holds `len` slots.
    unsafe {
        let sub = _mm256_set1_epi16(shift.min(65535) as i16);
        let mut i = 0;
        while i < len {
            let v = _mm256_loadu_si256(tp.add(i).cast());
            _mm256_storeu_si256(tp.add(i).cast(), _mm256_subs_epu16(v, sub));
            i += 16;
        }
    }
}
