//! An LZ4 block encoder for the shader table: an optimal parse (the cheapest path over the longest earlier match at
//! every position, priced in output bytes) over an exact match finder. The output is a standard LZ4 block, decoded at
//! run time by `anvil_codec::lz4`.
//!
//! The match finder sorts the positions into buckets by the hash of their first 4 bytes (a counting sort: each bucket
//! is a contiguous run in position order) and keeps each entry's first 16 bytes as four `u32` columns. A position's
//! longest match is then the best of the entries before it in its bucket, which is found by a vector scan over the
//! columns, one column at a time while the earlier columns are equal. Every earlier position is looked at, up to
//! [`DEPTH`], so the length is exact, and the distance of a match of 4 to 15 bytes is only worked out for the
//! matches the parse keeps. The scans use AVX2 when the build enables it (the engine's baseline does).
//!
//! Two variants of the finder: modules of up to a window (64 KiB) need no distance check, and larger inputs bound
//! each scan by the window.
//!
//! An [`Encoder`] owns the working arrays so that compressing many modules in a row reuses them.

use anvil_platform::vec::Vec;

/// Longest back-reference distance (a 16-bit offset).
const WINDOW: usize = 65535;
const MIN_MATCH: usize = 4;
/// The format's end-of-block rules: the last match starts at least this many bytes before the end ...
const MF_LIMIT: usize = 12;
/// ... and the last bytes are literals.
const LAST_LITERALS: usize = 5;
/// Earlier entries of a bucket scanned per position (the nearest ones; a bucket this long is a run of repeats).
const DEPTH: usize = 1024;
/// A match this long is taken whole: the parse skips the shorter lengths, and the next positions inherit it.
const TAKE_WHOLE: u32 = 1024;
/// Longest match found; longer runs are split (bounds the comparison cost on long runs, which cost a few bytes more).
const MAX_MATCH: usize = 4096;
/// `Node` info bit: the last step was a match (its length in the low bits); otherwise the info is the literal run.
const MATCH: u32 = 1 << 31;
/// Match length bits of a packed [`Encoder::best`] entry; the distance is above them.
const LEN_BITS: u32 = 13;
/// Bytes of an entry's columns.
const COLUMNS: usize = 4;

/// Extra length bytes of a match of `len` (>= `MIN_MATCH`).
fn match_extra(len: u32) -> u32 {
    let l = len - MIN_MATCH as u32;
    if l >= 15 { 1 + (l - 15) / 255 } else { 0 }
}

/// Bytes `a` and `b` share, at most `max`; `a + max` and `b + max` must be within `s`.
#[inline(always)]
fn common(s: &[u8], a: usize, b: usize, max: usize) -> usize {
    debug_assert!(a.max(b) + max <= s.len());
    let mut n = 0;
    while n + 8 <= max {
        // SAFETY: `a + max` and `b + max` are within `s` (the caller's bound), and `n + 8 <= max`.
        let x = unsafe {
            s.as_ptr().add(a + n).cast::<u64>().read_unaligned()
                ^ s.as_ptr().add(b + n).cast::<u64>().read_unaligned()
        };
        if x != 0 {
            return n + (x.trailing_zeros() / 8) as usize;
        }
        n += 8;
    }
    while n < max && s[a + n] == s[b + n] {
        n += 1;
    }
    n
}

/// Over the entries `lo..hi` of a bucket: the best score of those whose `prefix` columns all equal the wanted values,
/// scoring `t ^ (t - 1)` with `t = last ^ last_w`: all ones when `last` is equal (or differs in bit 31 alone), otherwise
/// a run of ones one longer than the equal low bits, so a larger score is a longer shared prefix; 0 when no entry
/// qualifies. The columns carry 8 spare entries past the last position.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn top_score<const K: usize>(
    prefix: [(&[u32], u32); K],
    last: &[u32],
    last_w: u32,
    lo: usize,
    hi: usize,
) -> u32 {
    use core::arch::x86_64::*;
    debug_assert!(prefix.iter().all(|c| hi + 8 <= c.0.len()) && hi + 8 <= last.len());
    // SAFETY: AVX2 is enabled for the whole crate; every 8-entry load from `j < hi` stays inside the columns' spare
    // entries; lanes at or past `hi` are masked out.
    unsafe {
        let vl = _mm256_set1_epi32(last_w as i32);
        let one = _mm256_set1_epi32(1);
        let mut best = _mm256_setzero_si256();
        let mut j = lo;
        while j < hi {
            // Whole vectors are all in range; the last one is masked down to the entries before `hi`.
            let mut valid = if j + 8 <= hi {
                _mm256_set1_epi32(-1)
            } else {
                let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
                _mm256_cmpgt_epi32(_mm256_set1_epi32((hi - j) as i32), lane)
            };
            for (col, w) in prefix {
                let c = _mm256_loadu_si256(col.as_ptr().add(j).cast());
                valid = _mm256_and_si256(valid, _mm256_cmpeq_epi32(c, _mm256_set1_epi32(w as i32)));
            }
            let t = _mm256_loadu_si256(last.as_ptr().add(j).cast());
            let x = _mm256_xor_si256(t, vl);
            let score = _mm256_xor_si256(x, _mm256_sub_epi32(x, one));
            best = _mm256_max_epu32(best, _mm256_and_si256(score, valid));
            j += 8;
        }
        let m = _mm_max_epu32(
            _mm256_castsi256_si128(best),
            _mm256_extracti128_si256(best, 1),
        );
        let m = _mm_max_epu32(m, _mm_shuffle_epi32(m, 0b01_00_11_10));
        let m = _mm_max_epu32(m, _mm_shuffle_epi32(m, 0b10_11_00_01));
        _mm_cvtsi128_si32(m) as u32
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn top_score<const K: usize>(
    prefix: [(&[u32], u32); K],
    last: &[u32],
    last_w: u32,
    lo: usize,
    hi: usize,
) -> u32 {
    let mut best = 0;
    for j in lo..hi {
        if prefix.iter().all(|(col, w)| col[j] == *w) {
            let x = last[j] ^ last_w;
            best = best.max(x ^ x.wrapping_sub(1));
        }
    }
    best
}

/// The whole bytes a [`top_score`] result says the two columns share, at most 3 (a difference in bit 31 alone and an
/// equal column both give all ones, which this reads as 3: the caller looks further for equal columns).
#[inline(always)]
fn shared(score: u32) -> usize {
    (score.count_ones().min(31) as usize - 1) / 8
}

/// Bit `k` set when entry `j + k` of the columns holds `key_w` and `tail_w` (entries at or past `hi` are not reported).
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn equal_mask(key: &[u32], tail: &[u32], j: usize, hi: usize, key_w: u32, tail_w: u32) -> u32 {
    use core::arch::x86_64::*;
    debug_assert!(hi + 8 <= key.len() && hi + 8 <= tail.len());
    // SAFETY: AVX2 is enabled for the whole crate; `j < hi` and the columns carry 8 spare entries.
    unsafe {
        let k = _mm256_loadu_si256(key.as_ptr().add(j).cast());
        let t = _mm256_loadu_si256(tail.as_ptr().add(j).cast());
        let hit = _mm256_and_si256(
            _mm256_cmpeq_epi32(k, _mm256_set1_epi32(key_w as i32)),
            _mm256_cmpeq_epi32(t, _mm256_set1_epi32(tail_w as i32)),
        );
        (_mm256_movemask_ps(_mm256_castsi256_ps(hit)) as u32) & (u32::MAX >> (32 - (hi - j).min(8)))
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn equal_mask(key: &[u32], tail: &[u32], j: usize, hi: usize, key_w: u32, tail_w: u32) -> u32 {
    let mut mask = 0;
    for k in 0..(hi - j).min(8) {
        mask |= u32::from(key[j + k] == key_w && tail[j + k] == tail_w) << k;
    }
    mask
}

/// Lowers `price[at..at + count]` to `step` where it is higher, recording a match of length `len0`, `len0 + 1`, ... in
/// `info`. Prices stay below 2^31; both arrays carry 8 spare entries past the last position.
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline(always)]
fn relax(price: &mut [u32], info: &mut [u32], at: usize, count: usize, step: u32, len0: u32) {
    use core::arch::x86_64::*;
    debug_assert!(at + count + 8 <= price.len() && price.len() == info.len());
    // SAFETY: AVX2 is enabled for the whole crate; the masked stores write only inside `at..at + count`, and the
    // 8-entry loads end at most 7 entries past it, inside the spare entries.
    unsafe {
        let vstep = _mm256_set1_epi32(step as i32);
        let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        let mut lens = _mm256_add_epi32(_mm256_set1_epi32((MATCH | len0) as i32), lane);
        let eight = _mm256_set1_epi32(8);
        let mut left = _mm256_set1_epi32(count as i32);
        let mut k = 0;
        while k < count {
            let p = _mm256_loadu_si256(price.as_ptr().add(at + k).cast());
            let better =
                _mm256_and_si256(_mm256_cmpgt_epi32(p, vstep), _mm256_cmpgt_epi32(left, lane));
            _mm256_maskstore_epi32(price.as_mut_ptr().add(at + k).cast(), better, vstep);
            _mm256_maskstore_epi32(info.as_mut_ptr().add(at + k).cast(), better, lens);
            lens = _mm256_add_epi32(lens, eight);
            left = _mm256_sub_epi32(left, eight);
            k += 8;
        }
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
#[inline(always)]
fn relax(price: &mut [u32], info: &mut [u32], at: usize, count: usize, step: u32, len0: u32) {
    for (k, (p, i)) in price[at..at + count]
        .iter_mut()
        .zip(&mut info[at..at + count])
        .enumerate()
    {
        if step < *p {
            *p = step;
            *i = MATCH | (len0 + k as u32);
        }
    }
}

/// The working arrays of the encoder, kept between blocks.
#[derive(Default)]
pub(crate) struct Encoder {
    /// First slot of each bucket (and the end of the last).
    start: Vec<u32>,
    /// Next free slot of each bucket while sorting.
    fill: Vec<u32>,
    /// The position of each slot.
    pos: Vec<u32>,
    /// The slot of each position.
    slot_of: Vec<u32>,
    /// Each slot's bytes 0..4, 4..8, 8..12 and 12..16, with 8 spare entries.
    cols: [Vec<u32>; COLUMNS],
    /// The source with 16 zero bytes after it, so every position reads 16 bytes.
    padded: Vec<u8>,
    /// The longest earlier match of every position: its length, and above `LEN_BITS` its distance (0 when not worked
    /// out, see [`Encoder::nearest`]).
    best: Vec<u32>,
    /// Per position: the cheapest price found to reach it (output bytes, the trailing literal run included), and how
    /// the last step went (`MATCH | length`, or the literals since the last match). 8 spare entries.
    price: Vec<u32>,
    info: Vec<u32>,
    /// The parse: (start, length, distance) of each match, last first.
    matches: Vec<(usize, usize, usize)>,
    /// The bucket hash shift of the current block.
    shift: u32,
}

impl Encoder {
    fn hash(&self, key: u32) -> usize {
        (u64::from(key).wrapping_mul(0x9E37_79B1_85EB_CA87) >> self.shift) as usize
    }

    /// Sorts the positions `0..m` into buckets and fills the columns.
    fn sort(&mut self, src: &[u8], m: usize) {
        // About one bucket per 8 positions: collisions cost a few masked lanes, a bigger table costs cache misses.
        let bits = (usize::BITS - m.leading_zeros())
            .saturating_sub(3)
            .clamp(8, 22);
        self.shift = 64 - bits;
        self.padded.clear();
        self.padded.extend_from_slice(src);
        self.padded.resize(src.len() + 16, 0);
        let key = |p: usize| u32::from_le_bytes(self.padded[p..p + 4].try_into().expect("4 bytes"));
        let mut start = core::mem::take(&mut self.start);
        start.clear();
        start.resize((1 << bits) + 1, 0);
        for p in 0..m {
            start[self.hash(key(p)) + 1] += 1;
        }
        for i in 0..1 << bits {
            start[i + 1] += start[i];
        }
        self.fill.clear();
        self.fill.extend_from_slice(&start);
        self.pos.resize(m, 0);
        for p in 0..m {
            let h = self.hash(key(p));
            self.pos[self.fill[h] as usize] = p as u32;
            self.fill[h] += 1;
        }
        self.start = start;
        for c in &mut self.cols {
            c.resize(m + 8, 0);
        }
        let [k0, k1, k2, k3] = &mut self.cols;
        for (s, &p) in self.pos.iter().enumerate() {
            let (words, _) = self.padded[p as usize..p as usize + 16].as_chunks::<4>();
            k0[s] = u32::from_le_bytes(words[0]);
            k1[s] = u32::from_le_bytes(words[1]);
            k2[s] = u32::from_le_bytes(words[2]);
            k3[s] = u32::from_le_bytes(words[3]);
        }
        self.slot_of.resize(m, 0);
        for (s, &p) in self.pos.iter().enumerate() {
            self.slot_of[p as usize] = s as u32;
        }
    }

    /// Fills `best` for the positions `0..m`. `WINDOWED` bounds the scans by the window.
    fn find_matches<const WINDOWED: bool>(&mut self, src: &[u8], m: usize) {
        let n = src.len();
        self.sort(src, m);
        self.best.resize(m, 0);
        let [key, tail, c2, c3] = &self.cols;
        let (pos, best) = (&self.pos, &mut self.best);
        for b in 0..self.start.len() - 1 {
            let (s, e) = (self.start[b] as usize, self.start[b + 1] as usize);
            if s == e {
                continue;
            }
            best[pos[s] as usize] = 0;
            let mut first = s;
            for i in s + 1..e {
                let p = pos[i] as usize;
                if WINDOWED {
                    while pos[first] as usize + WINDOW < p {
                        first += 1;
                    }
                }
                // Inside a match long enough to be taken whole, the next position's match is the same one, shorter
                // by a byte.
                if pos[i - 1] as usize + 1 == p && best[p - 1] & ((1 << LEN_BITS) - 1) >= TAKE_WHOLE
                {
                    best[p] = best[p - 1] - 1;
                    continue;
                }
                let lo = first.max(i.saturating_sub(DEPTH));
                let (kw, tw, w2, w3) = (key[i], tail[i], c2[i], c3[i]);
                let max = (n - LAST_LITERALS - p).min(MAX_MATCH);
                let mut off = 0;
                let mut len = 0;
                // Each column that matches whole sends the search on to the next one.
                let s1 = top_score([(key, kw)], tail, tw, lo, i);
                if s1 != 0 {
                    len = MIN_MATCH + shared(s1);
                    if s1 == u32::MAX && max >= 8 {
                        let s2 = top_score([(key, kw), (tail, tw)], c2, w2, lo, i);
                        if s2 != 0 {
                            len = 8 + shared(s2);
                            if s2 == u32::MAX {
                                let s3 =
                                    top_score([(key, kw), (tail, tw), (c2, w2)], c3, w3, lo, i);
                                if s3 != 0 {
                                    len = 12 + shared(s3);
                                    if s3 == u32::MAX && max >= 16 {
                                        // 16 bytes or more: extend every entry that shares them.
                                        let mut longest = 0;
                                        let mut j = lo;
                                        'scan: while j < i {
                                            let mut hits = equal_mask(key, tail, j, i, kw, tw);
                                            while hits != 0 {
                                                let k = j + hits.trailing_zeros() as usize;
                                                hits &= hits - 1;
                                                if c2[k] != w2 || c3[k] != w3 {
                                                    continue;
                                                }
                                                let q = pos[k] as usize;
                                                if longest <= 16
                                                    || src[q + longest] == src[p + longest]
                                                {
                                                    let c =
                                                        16 + common(src, q + 16, p + 16, max - 16);
                                                    if c > longest {
                                                        (longest, off) = (c, p - q);
                                                        if longest == max
                                                            || longest >= TAKE_WHOLE as usize
                                                        {
                                                            break 'scan;
                                                        }
                                                    }
                                                }
                                            }
                                            j += 8;
                                        }
                                        if longest != 0 {
                                            len = longest;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    len = len.min(max);
                }
                best[p] = if len >= MIN_MATCH {
                    len as u32 | (off as u32) << LEN_BITS
                } else {
                    0
                };
            }
        }
    }

    /// The distance to the nearest earlier position that shares `len` (at most 16) bytes with `p`.
    fn nearest(&self, p: usize, len: usize) -> usize {
        let i = self.slot_of[p] as usize;
        let [key, tail, c2, c3] = &self.cols;
        let lo = self.start[self.hash(key[i])] as usize;
        // The bits of each column the match covers.
        let mask = |c: usize| match len.saturating_sub(4 * c).min(4) {
            0 => 0,
            4 => u32::MAX,
            bytes => (1 << (8 * bytes)) - 1,
        };
        let (m1, m2, m3) = (mask(1), mask(2), mask(3));
        for j in (lo..i).rev() {
            if key[j] == key[i]
                && (tail[j] ^ tail[i]) & m1 == 0
                && (c2[j] ^ c2[i]) & m2 == 0
                && (c3[j] ^ c3[i]) & m3 == 0
            {
                return p - self.pos[j] as usize;
            }
        }
        unreachable!()
    }

    /// `src` as one LZ4 block, appended to `out`.
    pub(crate) fn compress(&mut self, src: &[u8], out: &mut Vec<u8>) {
        let n = src.len();
        assert!(n < i32::MAX as usize / 2);
        if n <= MF_LIMIT {
            last_literals(out, src);
            return;
        }
        let last = n - MF_LIMIT;
        if n > WINDOW + MF_LIMIT {
            self.find_matches::<true>(src, last + 1);
        } else {
            self.find_matches::<false>(src, last + 1);
        }
        let best = &self.best;

        let (price, info) = (&mut self.price, &mut self.info);
        price.clear();
        price.resize(n + 1 + 8, i32::MAX as u32);
        // Every position's info is written before it is read.
        info.resize(n + 1 + 8, 0);
        price[0] = 0;
        info[0] = 0;
        // The cheapest way to reach `cur` by a literal step from `cur - 1`: its price and literal run.
        let (mut by_literal, mut run) = (u32::MAX, 0);
        for cur in 0..=n {
            let by_match = price[cur];
            let (here, litlen) = if by_literal < by_match {
                info[cur] = run;
                (by_literal, run)
            } else {
                (by_match, 0)
            };
            if cur == n {
                break;
            }
            // One more literal byte, and the run's length bytes grow at 15 literals and every 255 after.
            by_literal = here + 1 + u32::from(litlen >= 14 && (litlen - 14) % 255 == 0);
            run = litlen + 1;
            if cur > last || best[cur] == 0 {
                continue;
            }
            // The path so far (its literal run included), plus the match's token and offset.
            let seq = here + 1 + 2;
            let longest = best[cur] & ((1 << LEN_BITS) - 1);
            let mut from = if longest >= TAKE_WHOLE {
                longest
            } else {
                MIN_MATCH as u32
            };
            // The price steps up by one per 255 bytes of length past 18.
            while from <= longest {
                let step = seq + match_extra(from);
                let to = if from < 19 {
                    18
                } else {
                    from + 254 - (from - 19) % 255
                }
                .min(longest);
                relax(
                    price,
                    info,
                    cur + from as usize,
                    (to - from + 1) as usize,
                    step,
                    from,
                );
                from = to + 1;
            }
        }

        // Matches back to front, then the sequences forward.
        self.matches.clear();
        let mut cur = n;
        while cur > 0 {
            let info = self.info[cur];
            if info & MATCH == 0 {
                cur -= 1;
            } else {
                let len = (info & !MATCH) as usize;
                cur -= len;
                let mut dist = (self.best[cur] >> LEN_BITS) as usize;
                if dist == 0 {
                    dist = self.nearest(cur, len);
                }
                self.matches.push((cur, len, dist));
            }
        }
        let mut anchor = 0;
        for &(start, len, dist) in self.matches.iter().rev() {
            let literals = &src[anchor..start];
            let extra = len - MIN_MATCH;
            out.push((literals.len().min(15) as u8) << 4 | extra.min(15) as u8);
            length_bytes(out, literals.len());
            out.extend_from_slice(literals);
            out.extend_from_slice(&(dist as u16).to_le_bytes());
            length_bytes(out, extra);
            anchor = start + len;
        }
        last_literals(out, &src[anchor..]);
    }
}

/// The bytes after a nibble that saturated at 15.
fn length_bytes(out: &mut Vec<u8>, len: usize) {
    if len >= 15 {
        let mut rest = len - 15;
        while rest >= 255 {
            out.push(255);
            rest -= 255;
        }
        out.push(rest as u8);
    }
}

/// The closing sequence: literals only.
fn last_literals(out: &mut Vec<u8>, literals: &[u8]) {
    out.push((literals.len().min(15) as u8) << 4);
    length_bytes(out, literals.len());
    out.extend_from_slice(literals);
}
