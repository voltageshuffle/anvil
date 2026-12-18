//! The setup header (spec sections 3, 4.2.4, 6-8): codebooks, floors, residues, mappings and modes, parsed once into
//! tables the packet decoder indexes directly.

use super::Error;
use super::bits::Bits;
use anvil_platform::slice::{SliceExt as _, SliceSort as _};
use anvil_platform::vec;
use anvil_platform::vec::Vec;

/// "No book" in a book number list.
pub(super) const NONE: u16 = u16::MAX;
/// Codeword bits resolved by one table lookup; longer codewords take the sorted-code search.
pub(super) const FAST_BITS: u32 = 10;
const FAST_MASK: u32 = (1 << FAST_BITS) - 1;
/// An entry no codeword decodes to.
pub(super) const INVALID: u32 = u32::MAX;
/// Most entries in a codebook, and most floats in a VQ table (fail-closed bounds on the allocations a header can
/// ask for).
const MAX_ENTRIES: u32 = 1 << 22;
const MAX_VQ: u64 = 1 << 24;

#[inline]
pub(super) fn ilog(x: u32) -> u32 {
    32 - x.leading_zeros()
}

/// A codeword longer than [`FAST_BITS`]: its code left-aligned in 32 bits (first bit read = top bit).
#[derive(Clone, Copy)]
pub(super) struct Long {
    code: u32,
    len: u8,
    entry: u32,
}

pub(super) struct Codebook {
    pub dims: u32,
    pub entries: u32,
    /// Indexed by the next [`FAST_BITS`] bits of the packet: `entry << 5 | length`, 0 when the codeword is longer.
    fast: Vec<u32>,
    /// The codewords over [`FAST_BITS`] long, by code.
    long: Vec<Long>,
    /// `dims` values per entry (lookup types 1 and 2 unpacked); empty without a lookup.
    pub vq: Vec<f32>,
}

impl Codebook {
    /// The entry the next codeword decodes to, [`INVALID`] when no codeword matches (only a codebook with no used
    /// entry; zero padding past the end of a packet decodes like any bits).
    #[inline(always)]
    pub fn scalar(&self, br: &mut Bits) -> u32 {
        br.ensure();
        // SAFETY: the index is masked to the table's length.
        let e = unsafe { *self.fast.get_unchecked((br.peek() & FAST_MASK) as usize) };
        if e != 0 {
            br.skip(e & 31);
            return e >> 5;
        }
        self.scalar_long(br)
    }

    #[cold]
    #[inline(never)]
    fn scalar_long(&self, br: &mut Bits) -> u32 {
        let bits = br.peek().reverse_bits();
        let at = self.long.partition_point(|c| c.code <= bits);
        let Some(c) = at.checked_sub(1).map(|i| &self.long[i]) else {
            return INVALID;
        };
        if (bits ^ c.code) >> (32 - u32::from(c.len)) != 0 {
            return INVALID;
        }
        br.skip(u32::from(c.len));
        c.entry
    }

    /// The `dims` values of `entry`.
    #[inline(always)]
    pub fn vector(&self, entry: u32) -> &[f32] {
        let d = self.dims as usize;
        let at = entry as usize * d;
        debug_assert!(at + d <= self.vq.len());
        // SAFETY: `entry` came from `scalar` on this book, so it is below `entries`, and a book with a lookup
        // holds `entries * dims` values (callers use books with a lookup only, checked in the setup).
        unsafe { self.vq.get_unchecked(at..at + d) }
    }

    /// `scratch`: the radix buffer, shared by the header's codebooks.
    fn read(br: &mut Bits, scratch: &mut Vec<Long>) -> Result<Codebook, Error> {
        if br.read(24) != 0x56_43_42 {
            return Err(Error::Header);
        }
        let dims = br.read(16);
        let entries = br.read(24);
        if dims == 0 || entries > MAX_ENTRIES {
            return Err(Error::Header);
        }
        let mut lens = vec![0u8; entries as usize];
        if !br.bit() {
            let sparse = br.bit();
            for l in &mut lens {
                if !sparse || br.bit() {
                    *l = br.read(5) as u8 + 1;
                }
                if br.overrun() {
                    return Err(Error::Header);
                }
            }
        } else {
            let (mut at, mut len) = (0u32, br.read(5) + 1);
            while at < entries {
                if len > 32 {
                    return Err(Error::Header);
                }
                let n = br.read(ilog(entries - at));
                if n > entries - at || br.overrun() {
                    return Err(Error::Header);
                }
                lens[at as usize..(at + n) as usize].fill(len as u8);
                at += n;
                len += 1;
            }
        }
        let used = lens.iter().filter(|&&l| l != 0).count();
        let codes = assign_codes(&lens, used)?;

        let mut fast = vec![0u32; 1 << FAST_BITS];
        let mut long = Vec::new();
        for (entry, (&l, &code)) in lens.iter().zip(&codes).enumerate() {
            if l == 0 {
                continue;
            }
            let l = u32::from(l);
            if used == 1 {
                // The one codeword is a single bit; a stream may write either value.
                fast.fill((entry as u32) << 5 | 1);
            } else if l <= FAST_BITS {
                let rev = code.reverse_bits() >> (32 - l);
                let v = (entry as u32) << 5 | l;
                for i in (rev..1 << FAST_BITS).step_by(1 << l) {
                    fast[i as usize] = v;
                }
            } else {
                long.push(Long {
                    code: code << (32 - l),
                    len: l as u8,
                    entry: entry as u32,
                });
            }
        }
        // Unique u32 codes, up to thousands per book.
        long.radix_sort_by_key(scratch, |c| c.code);

        let vq = match br.read(4) {
            0 => Vec::new(),
            kind @ (1 | 2) => {
                let min = unpack_float(br.read(32));
                let delta = unpack_float(br.read(32));
                let value_bits = br.read(4) + 1;
                let sequence = br.bit();
                let values = if kind == 1 {
                    lookup1_values(entries, dims)
                } else {
                    u64::from(entries) * u64::from(dims)
                };
                if values > MAX_VQ || u64::from(entries) * u64::from(dims) > MAX_VQ {
                    return Err(Error::Header);
                }
                let mut mult = Vec::with_capacity(values as usize);
                for _ in 0..values {
                    mult.push(br.read(value_bits));
                }
                if br.overrun() {
                    return Err(Error::Header);
                }
                let mut vq = vec![0f32; entries as usize * dims as usize];
                for e in 0..entries as usize {
                    if lens[e] == 0 {
                        continue;
                    }
                    let out = &mut vq[e * dims as usize..(e + 1) * dims as usize];
                    let mut last = 0f32;
                    let mut div = 1u64;
                    for (j, o) in out.iter_mut().enumerate() {
                        let m = if kind == 1 {
                            let m = (e as u64 / div) % values;
                            div = div.saturating_mul(values);
                            m
                        } else {
                            (e * dims as usize + j) as u64
                        };
                        let v = mult[m as usize] as f32 * delta + min + last;
                        if sequence {
                            last = v;
                        }
                        *o = v;
                    }
                }
                vq
            }
            _ => return Err(Error::Header),
        };
        if br.overrun() {
            return Err(Error::Header);
        }
        Ok(Codebook {
            dims,
            entries,
            fast,
            long,
            vq,
        })
    }
}

/// The codeword of every entry (first bit read = top of the `length`-bit value): each used entry in turn takes the
/// leftmost free node of its depth. A tree left unfilled or overfull is an error, except the one-codeword book.
fn assign_codes(lens: &[u8], used: usize) -> Result<Vec<u32>, Error> {
    let mut codes = vec![0u32; lens.len()];
    if used <= 1 {
        return if used == 1 && lens.iter().any(|&l| l > 1) {
            Err(Error::Header)
        } else {
            Ok(codes)
        };
    }
    // `free[d]`: the free node at depth `d` (as a d-bit value), if any. After the first codeword the free nodes
    // are the siblings along its path: at most one per depth, the deeper ones further left.
    let mut free = [None::<u32>; 33];
    let mut first = true;
    let mut kraft = 0u64;
    for (code, &l) in codes.iter_mut().zip(lens) {
        if l == 0 {
            continue;
        }
        let l = l as usize;
        kraft += 1u64 << (32 - l);
        if first {
            first = false;
            for slot in &mut free[1..=l] {
                *slot = Some(1);
            }
            continue;
        }
        let Some(d) = (1..=l).rev().find(|&d| free[d].is_some()) else {
            return Err(Error::Header);
        };
        let v = free[d].take().unwrap();
        *code = v << (l - d);
        for (k, slot) in free.iter_mut().enumerate().take(l + 1).skip(d + 1) {
            *slot = Some(v << (k - d) | 1);
        }
    }
    if kraft != 1 << 32 {
        return Err(Error::Header);
    }
    Ok(codes)
}

/// The largest `v` with `v^dims <= entries`.
fn lookup1_values(entries: u32, dims: u32) -> u64 {
    let (mut lo, mut hi) = (1u64, u64::from(entries).max(1));
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let fits = mid
            .checked_pow(dims)
            .is_some_and(|p| p <= u64::from(entries));
        if fits {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    lo
}

/// The Vorbis 32-bit float (21-bit mantissa, 10-bit exponent biased by 788).
fn unpack_float(x: u32) -> f32 {
    let mantissa = (x & 0x1f_ffff) as f64;
    let exponent = (x >> 21) & 0x3ff;
    let m = if x & 0x8000_0000 != 0 {
        -mantissa
    } else {
        mantissa
    };
    // 2^(exponent - 788) as an f64 (exponent + 235 is always a normal biased exponent).
    (m * f64::from_bits(u64::from(exponent + 235) << 52)) as f32
}

/// Floor type 1 (section 7): the X list with its sorted order and neighbours, and the Y decoding classes.
pub(super) struct Floor1 {
    pub partitions: usize,
    pub part_class: [u8; 32],
    pub dim: [u8; 16],
    /// Bits of the subclass selector.
    pub sub: [u8; 16],
    pub master: [u8; 16],
    pub books: [[u16; 8]; 16],
    pub mult: i32,
    pub range: i32,
    pub y_bits: u32,
    /// Points, including the two end points.
    pub values: usize,
    pub xs: [u16; 65],
    /// Point indices by ascending X.
    pub order: [u8; 65],
    /// For points 2.. the nearest lower and higher X among the points before them.
    pub low: [u8; 65],
    pub high: [u8; 65],
}

impl Floor1 {
    fn read(br: &mut Bits, nbooks: usize) -> Result<Floor1, Error> {
        let mut f = Floor1 {
            partitions: br.read(5) as usize,
            part_class: [0; 32],
            dim: [0; 16],
            sub: [0; 16],
            master: [0; 16],
            books: [[NONE; 8]; 16],
            mult: 0,
            range: 0,
            y_bits: 0,
            values: 2,
            xs: [0; 65],
            order: [0; 65],
            low: [0; 65],
            high: [0; 65],
        };
        let mut classes = 0;
        for i in 0..f.partitions {
            let c = br.read(4) as u8;
            f.part_class[i] = c;
            classes = classes.max(c as usize + 1);
        }
        for c in 0..classes {
            f.dim[c] = br.read(3) as u8 + 1;
            f.sub[c] = br.read(2) as u8;
            if f.sub[c] != 0 {
                f.master[c] = br.read(8) as u8;
                if f.master[c] as usize >= nbooks {
                    return Err(Error::Header);
                }
            }
            for j in 0..1 << f.sub[c] {
                let b = br.read(8) as i32 - 1;
                if b >= nbooks as i32 {
                    return Err(Error::Header);
                }
                if b >= 0 {
                    f.books[c][j] = b as u16;
                }
            }
        }
        f.mult = br.read(2) as i32 + 1;
        f.range = [256, 128, 86, 64][f.mult as usize - 1];
        f.y_bits = ilog(f.range as u32 - 1);
        let range_bits = br.read(4);
        f.xs[1] = 1 << range_bits;
        for i in 0..f.partitions {
            for _ in 0..f.dim[f.part_class[i] as usize] {
                if f.values >= 65 {
                    return Err(Error::Header);
                }
                f.xs[f.values] = br.read(range_bits) as u16;
                f.values += 1;
            }
        }
        if br.overrun() {
            return Err(Error::Header);
        }
        let n = f.values;
        for i in 0..n {
            if f.xs[..i].contains(&f.xs[i]) {
                return Err(Error::Header);
            }
        }
        for (i, o) in f.order[..n].iter_mut().enumerate() {
            *o = i as u8;
        }
        let xs = f.xs;
        f.order[..n].unstable_sort_by_key(|&i| xs[i as usize]);
        for i in 2..n {
            let (mut lo, mut hi) = (0usize, 1usize);
            for j in 0..i {
                if xs[j] < xs[i] && xs[j] > xs[lo] {
                    lo = j;
                }
                if xs[j] > xs[i] && xs[j] < xs[hi] {
                    hi = j;
                }
            }
            f.low[i] = lo as u8;
            f.high[i] = hi as u8;
        }
        Ok(f)
    }
}

pub(super) struct Residue {
    pub kind: u8,
    pub begin: u32,
    pub end: u32,
    pub part_size: u32,
    pub classes: u32,
    pub classbook: u16,
    /// Book of each class in each of the eight passes.
    pub books: Vec<[u16; 8]>,
    /// Bit per pass: some class codes values in it.
    pub passes: u8,
}

impl Residue {
    fn read(br: &mut Bits, kind: u8, books: &[Codebook]) -> Result<Residue, Error> {
        let begin = br.read(24);
        let end = br.read(24);
        let part_size = br.read(24) + 1;
        let classes = br.read(6) + 1;
        let classbook = br.read(8) as usize;
        let Some(cb) = books.get(classbook) else {
            return Err(Error::Header);
        };
        if u64::from(classes).saturating_pow(cb.dims) > u64::from(cb.entries) {
            return Err(Error::Header);
        }
        let mut cascade = Vec::with_capacity(classes as usize);
        for _ in 0..classes {
            let low = br.read(3);
            let high = if br.bit() { br.read(5) } else { 0 };
            cascade.push((high * 8 + low) as u8);
        }
        let mut table = Vec::with_capacity(classes as usize);
        let mut passes = 0u8;
        for &c in &cascade {
            let mut row = [NONE; 8];
            for (j, slot) in row.iter_mut().enumerate() {
                if c >> j & 1 != 0 {
                    let b = br.read(8) as usize;
                    // A residue book needs a value mapping.
                    if books.get(b).is_none_or(|b| b.vq.is_empty()) {
                        return Err(Error::Header);
                    }
                    *slot = b as u16;
                    passes |= 1 << j;
                }
            }
            table.push(row);
        }
        if br.overrun() {
            return Err(Error::Header);
        }
        Ok(Residue {
            kind,
            begin,
            end,
            part_size,
            classes,
            classbook: classbook as u16,
            books: table,
            passes,
        })
    }
}

pub(super) struct Mapping {
    pub submaps: usize,
    /// (magnitude, angle) channel pairs.
    pub coupling: Vec<(u8, u8)>,
    /// Submap of each channel.
    pub mux: Vec<u8>,
    pub floor: [u8; 16],
    pub residue: [u8; 16],
}

pub(super) struct Mode {
    pub long: bool,
    pub mapping: u8,
}

pub(super) struct Setup {
    pub books: Vec<Codebook>,
    pub floors: Vec<Floor1>,
    pub residues: Vec<Residue>,
    pub mappings: Vec<Mapping>,
    pub modes: Vec<Mode>,
    /// Bits of a packet's mode number.
    pub mode_bits: u32,
}

impl Setup {
    pub fn empty() -> Setup {
        Setup {
            books: Vec::new(),
            floors: Vec::new(),
            residues: Vec::new(),
            mappings: Vec::new(),
            modes: Vec::new(),
            mode_bits: 0,
        }
    }

    pub fn read(packet: &[u8], channels: usize) -> Result<Setup, Error> {
        let mut br = Bits::new(packet);
        if br.read(8) != 5 || !is_vorbis_tag(&mut br) {
            return Err(Error::Header);
        }
        let nbooks = br.read(8) as usize + 1;
        let mut books = Vec::with_capacity(nbooks);
        let mut scratch = Vec::new();
        for _ in 0..nbooks {
            books.push(Codebook::read(&mut br, &mut scratch)?);
        }
        for _ in 0..br.read(6) + 1 {
            if br.read(16) != 0 {
                return Err(Error::Header);
            }
        }
        let nfloors = br.read(6) as usize + 1;
        let mut floors = Vec::with_capacity(nfloors);
        for _ in 0..nfloors {
            match br.read(16) {
                1 => floors.push(Floor1::read(&mut br, nbooks)?),
                // Floor type 0 (LSP) is not read (module doc).
                0 => return Err(Error::Unsupported),
                _ => return Err(Error::Header),
            }
        }
        let nres = br.read(6) as usize + 1;
        let mut residues = Vec::with_capacity(nres);
        for _ in 0..nres {
            let kind = br.read(16);
            if kind > 2 {
                return Err(Error::Header);
            }
            residues.push(Residue::read(&mut br, kind as u8, &books)?);
        }
        let nmaps = br.read(6) as usize + 1;
        let mut mappings = Vec::with_capacity(nmaps);
        for _ in 0..nmaps {
            if br.read(16) != 0 {
                return Err(Error::Header);
            }
            let submaps = if br.bit() { br.read(4) as usize + 1 } else { 1 };
            let mut coupling = Vec::new();
            if br.bit() {
                let steps = br.read(8) + 1;
                let bits = ilog(channels as u32 - 1);
                for _ in 0..steps {
                    let m = br.read(bits) as usize;
                    let a = br.read(bits) as usize;
                    if m == a || m >= channels || a >= channels {
                        return Err(Error::Header);
                    }
                    coupling.push((m as u8, a as u8));
                }
            }
            if br.read(2) != 0 {
                return Err(Error::Header);
            }
            let mut mux = vec![0u8; channels];
            if submaps > 1 {
                for m in &mut mux {
                    *m = br.read(4) as u8;
                    if *m as usize >= submaps {
                        return Err(Error::Header);
                    }
                }
            }
            let (mut floor, mut residue) = ([0u8; 16], [0u8; 16]);
            for s in 0..submaps {
                br.read(8);
                floor[s] = br.read(8) as u8;
                residue[s] = br.read(8) as u8;
                if floor[s] as usize >= nfloors || residue[s] as usize >= nres {
                    return Err(Error::Header);
                }
            }
            if br.overrun() {
                return Err(Error::Header);
            }
            mappings.push(Mapping {
                submaps,
                coupling,
                mux,
                floor,
                residue,
            });
        }
        let nmodes = br.read(6) as usize + 1;
        let mut modes = Vec::with_capacity(nmodes);
        for _ in 0..nmodes {
            let long = br.bit();
            let (window, transform, mapping) = (br.read(16), br.read(16), br.read(8) as usize);
            if window != 0 || transform != 0 || mapping >= nmaps {
                return Err(Error::Header);
            }
            modes.push(Mode {
                long,
                mapping: mapping as u8,
            });
        }
        if !br.bit() || br.overrun() {
            return Err(Error::Header);
        }
        Ok(Setup {
            books,
            floors,
            residues,
            mappings,
            modes,
            mode_bits: ilog(nmodes as u32 - 1),
        })
    }
}

/// The six letters "vorbis" after a header's type byte.
fn is_vorbis_tag(br: &mut Bits) -> bool {
    (0..6).all(|i| br.read(8) as u8 == b"vorbis"[i])
}
