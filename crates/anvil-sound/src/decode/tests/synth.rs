//! Hand-built Ogg Vorbis: a tiny complete codec setup (one floor 1, one residue, one mapping, a short and a long
//! mode) and audio packets that are seeded noise or silence. Plain Rust, so it needs nothing from the engine.

use anvil_platform::math::Float;
use anvil_platform::vec::Vec;

/// A little-endian bit packer, the way Vorbis packs its headers and packets.
pub struct Bits {
    bytes: Vec<u8>,
    len: usize,
}

impl Bits {
    pub fn new() -> Bits {
        Bits {
            bytes: Vec::new(),
            len: 0,
        }
    }

    pub fn put(&mut self, value: u64, bits: u32) {
        for i in 0..bits {
            if self.len % 8 == 0 {
                self.bytes.push(0);
            }
            if (value >> i) & 1 == 1 {
                *self.bytes.last_mut().unwrap() |= 1 << (self.len % 8);
            }
            self.len += 1;
        }
    }

    pub fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// The Vorbis 32-bit float of `x` (a power of two times a small integer is exact).
fn pack_float(x: f32) -> u64 {
    let sign = (x < 0.0) as u64;
    let mag = x.abs() as f64;
    let mut k = 0;
    while mag * 2f64.powi(k) < (1 << 20) as f64 {
        k += 1;
    }
    let mantissa = (mag * 2f64.powi(k)) as u64;
    (sign << 31) | ((788 - k as u64) << 21) | mantissa
}

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn ilog(mut x: u32) -> u32 {
    let mut n = 0;
    while x > 0 {
        n += 1;
        x >>= 1;
    }
    n
}

/// The stream's shape: `channels`, block sizes as powers of two, and the residue type (0, 1 or 2).
#[derive(Clone, Copy)]
pub struct Shape {
    pub channels: u8,
    pub rate: u32,
    pub bs0: u8,
    pub bs1: u8,
    pub residue: u16,
}

impl Shape {
    pub fn block(&self, long: bool) -> usize {
        1 << if long { self.bs1 } else { self.bs0 }
    }
}

fn header_start(kind: u8) -> Bits {
    let mut b = Bits::new();
    b.put(kind as u64, 8);
    for c in b"vorbis" {
        b.put(*c as u64, 8);
    }
    b
}

pub fn ident(s: &Shape) -> Vec<u8> {
    let mut b = header_start(1);
    b.put(0, 32);
    b.put(s.channels as u64, 8);
    b.put(s.rate as u64, 32);
    b.put(0, 32);
    b.put(0, 32);
    b.put(0, 32);
    b.put(s.bs0 as u64, 4);
    b.put(s.bs1 as u64, 4);
    b.put(1, 8);
    b.finish()
}

pub fn comment() -> Vec<u8> {
    let mut b = header_start(3);
    b.put(0, 32);
    b.put(0, 32);
    b.put(1, 8);
    b.finish()
}

/// Entries of a 4-entry codebook: all codewords 2 bits long.
fn codebook(b: &mut Bits, dims: u64, vq: bool) {
    b.put(0x564342, 24);
    b.put(dims, 16);
    b.put(4, 24);
    b.put(0, 1);
    b.put(0, 1);
    for _ in 0..4 {
        b.put(1, 5);
    }
    if !vq {
        b.put(0, 4);
        return;
    }
    b.put(2, 4);
    b.put(pack_float(-1.0), 32);
    b.put(pack_float(0.5), 32);
    b.put(3, 4);
    b.put(0, 1);
    for m in [0u64, 2, 4, 6, 8, 10, 12, 14] {
        b.put(m, 4);
    }
}

/// Setup: book 0 (scalar, 4 entries) feeds the floor and classifies the residue, book 1 (2-dimensional VQ) is the
/// residue's; floor 1 has one partition and three points; residue class 0 is empty, class 1 has one pass; the
/// channels are coupled in pairs (0, 1) when there are two or more; mode 0 is short, mode 1 long.
pub fn setup(s: &Shape) -> Vec<u8> {
    let mut b = header_start(5);
    b.put(1, 8);
    codebook(&mut b, 1, false);
    codebook(&mut b, 2, true);
    b.put(0, 6);
    b.put(0, 16);
    // floor
    b.put(0, 6);
    b.put(1, 16);
    b.put(1, 5);
    b.put(0, 4);
    b.put(0, 3);
    b.put(0, 2);
    b.put(1, 8);
    b.put(0, 2);
    b.put(6, 4);
    b.put(20, 6);
    // residue
    b.put(0, 6);
    b.put(s.residue as u64, 16);
    b.put(0, 24);
    b.put(128, 24);
    b.put(7, 24);
    b.put(1, 6);
    b.put(0, 8);
    b.put(0, 3);
    b.put(0, 1);
    b.put(1, 3);
    b.put(0, 1);
    b.put(1, 8);
    // mapping
    b.put(0, 6);
    b.put(0, 16);
    b.put(0, 1);
    if s.channels > 1 {
        b.put(1, 1);
        b.put(0, 8);
        let bits = ilog(s.channels as u32 - 1);
        b.put(0, bits);
        b.put(1, bits);
    } else {
        b.put(0, 1);
    }
    b.put(0, 2);
    b.put(0, 8);
    b.put(0, 8);
    b.put(0, 8);
    // modes
    b.put(1, 6);
    for long in [0, 1] {
        b.put(long, 1);
        b.put(0, 16);
        b.put(0, 16);
        b.put(0, 8);
    }
    b.put(1, 1);
    b.finish()
}

/// One audio packet to make: its block size and the channels (bit mask) whose floor is in use.
#[derive(Clone, Copy)]
pub struct Pkt {
    pub long: bool,
    pub floors: u32,
}

/// Audio packets for `seq`: a packet's window flags follow its neighbours; a channel with its floor in use gets
/// noise for floor and residue, one without it nothing.
pub fn audio(s: &Shape, seq: &[Pkt], seed: u64) -> Vec<Vec<u8>> {
    let mut rng = seed | 1;
    (0..seq.len())
        .map(|k| {
            let p = seq[k];
            let mut b = Bits::new();
            b.put(0, 1);
            b.put(p.long as u64, 1);
            if p.long {
                b.put(k.checked_sub(1).is_none_or(|j| seq[j].long) as u64, 1);
                b.put(seq.get(k + 1).is_none_or(|n| n.long) as u64, 1);
            }
            for c in 0..s.channels {
                if p.floors >> c & 1 == 1 {
                    b.put(1, 1);
                    b.put(xorshift(&mut rng) & 0xFFFF, 16);
                    b.put(xorshift(&mut rng) & 3, 2);
                } else {
                    b.put(0, 1);
                }
            }
            if p.floors != 0 {
                for _ in 0..24 {
                    b.put(xorshift(&mut rng) & 0xFFFF_FFFF, 32);
                }
            }
            b.finish()
        })
        .collect()
}
