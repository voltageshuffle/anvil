//! Residue decode (spec section 8), formats 0, 1 and 2 (format 2 is format 1 over the interleaved bundle, which the
//! caller arranges).

use super::bits::Bits;
use super::setup::{Codebook, INVALID, NONE, Residue};
use anvil_platform::vec::Vec;

impl Residue {
    /// Adds the residue of `offs.len()` vectors of `len` values into `v` (vector `j` starts at `v[offs[j]]`; the
    /// caller zeroed them), skipping the ones `skip` marks. `class` is scratch. A packet that ends early leaves
    /// the rest zero.
    pub fn decode(
        &self,
        books: &[Codebook],
        br: &mut Bits,
        v: &mut [f32],
        len: usize,
        offs: &[usize],
        skip: &[bool],
        class: &mut Vec<u8>,
    ) {
        let part_size = self.part_size as usize;
        let begin = (self.begin as usize).min(len);
        let end = (self.end as usize).min(len);
        if end <= begin {
            return;
        }
        let parts = (end - begin) / part_size;
        if parts == 0 {
            return;
        }
        let count = offs.len();
        let cb = &books[self.classbook as usize];
        let words = cb.dims as usize;
        let nclass = self.classes;
        let stride = parts + words;
        class.clear();
        class.resize(count * stride, 0);
        for pass in 0..8 {
            if pass > 0 && self.passes >> pass & 1 == 0 {
                continue;
            }
            let mut p = 0;
            while p < parts {
                if pass == 0 {
                    for j in 0..count {
                        if skip[j] {
                            continue;
                        }
                        let mut t = cb.scalar(br);
                        if t == INVALID {
                            return;
                        }
                        for i in (0..words).rev() {
                            class[j * stride + p + i] = (t % nclass) as u8;
                            t /= nclass;
                        }
                    }
                }
                let mut i = 0;
                while i < words && p < parts {
                    for j in 0..count {
                        if skip[j] {
                            continue;
                        }
                        let book = self.books[class[j * stride + p] as usize][pass];
                        if book == NONE {
                            continue;
                        }
                        let at = offs[j] + begin + p * part_size;
                        let dst = &mut v[at..at + part_size];
                        if !partition(self.kind, &books[book as usize], br, dst) {
                            return;
                        }
                    }
                    p += 1;
                    i += 1;
                }
                if br.overrun() {
                    return;
                }
            }
        }
    }
}

/// Adds one partition's vectors to `dst`; false when a codeword matches no entry.
#[inline(always)]
fn partition(kind: u8, book: &Codebook, br: &mut Bits, dst: &mut [f32]) -> bool {
    let dims = book.dims as usize;
    if kind == 0 {
        // Format 0: the vector's elements are `step` apart.
        let step = dst.len() / dims;
        for i in 0..step {
            let e = book.scalar(br);
            if e == INVALID {
                return false;
            }
            for (j, &x) in book.vector(e).iter().enumerate() {
                dst[i + j * step] += x;
            }
        }
        return true;
    }
    match dims {
        1 => add::<1>(book, br, dst),
        2 => add::<2>(book, br, dst),
        4 => add::<4>(book, br, dst),
        8 => add::<8>(book, br, dst),
        _ => add_any(book, br, dst),
    }
}

/// Format 1 with `D`-value vectors.
#[inline(always)]
fn add<const D: usize>(book: &Codebook, br: &mut Bits, dst: &mut [f32]) -> bool {
    let (full, rest) = dst.as_chunks_mut::<D>();
    for chunk in full {
        let e = book.scalar(br);
        if e == INVALID {
            return false;
        }
        debug_assert!(book.vector(e).len() == D);
        // SAFETY: the book has `dims == D` values per entry.
        let x = unsafe { &*book.vector(e).as_ptr().cast::<[f32; D]>() };
        for (d, s) in chunk.iter_mut().zip(x) {
            *d += *s;
        }
    }
    rest.is_empty() || add_any(book, br, rest)
}

/// Format 1, any number of values per vector; the last vector may be cut short by the partition's end.
fn add_any(book: &Codebook, br: &mut Bits, dst: &mut [f32]) -> bool {
    for chunk in dst.chunks_mut(book.dims as usize) {
        let e = book.scalar(br);
        if e == INVALID {
            return false;
        }
        for (d, s) in chunk.iter_mut().zip(book.vector(e)) {
            *d += *s;
        }
    }
    true
}
