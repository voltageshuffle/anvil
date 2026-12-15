//! The load-time passes as a cache entry: [`Mesh::prepare`] runs [`Mesh::optimize`] and, when asked,
//! [`Mesh::generate_shadow`], and appends what they did to a byte buffer; [`Mesh::replay`] applies such an entry to
//! the same input mesh without running them, with a bit-identical result (same vertex order, indices, shadow
//! vertices and lists). Where entries are stored and the checksum that guards them are the application's.
//!
//! Key ([`Mesh::prepare_key`]): a 128-bit content hash ([`KeyHasher`]) of [`ALGO_VERSION`], the [`Prepare`]
//! parameters and every input array the passes read (each attribute's length and bits, the index width, count and
//! values), never the asset's path or time, so a file replaced under the same path is a new key. [`KeyHasher`] is
//! foldhash under two fixed seeds; foldhash promises no stability across its versions, so a dependency update can
//! turn every entry into a miss (rebuilt and rewritten), not into a wrong hit.
//!
//! Entry, native byte order (little-endian on every target the engine builds for), unaligned:
//! - 7 × u32: the input's vertex count `n` and index count, the kept vertex count `m`, the index count, the shadow
//!   vertex count `sv`, shadow index count and `cut_len` (the last three 0 without the shadow pass).
//! - The fetch order: `m` input vertex numbers (kept vertex `i` takes input vertex `order[i]`'s attributes), u16 when
//!   `n <= 65536`, else u32.
//! - The optimised indices, in the mesh's own index width.
//! - The shadow vertices as `sv` kept-vertex numbers (each takes that vertex's position and uv0), u16 when
//!   `m <= 65536`, then the shadow indices, u16 when `sv <= 65536` ([`Mesh::generate_shadow`]'s rule).
//!
//! Vertex numbers instead of vertex values keep an entry about the size of the index lists; the gather that rebuilds
//! the values is the cheap part of the passes.
//!
//! [`Mesh::replay`] treats the entry as untrusted: the counts must match the mesh being loaded and each other, each
//! list must fit the bytes and hold only numbers in range (a 16-bit mesh keeps at most 65536 vertices); otherwise it
//! returns `None` with the mesh untouched, and the caller runs the passes. A well-formed entry with other in-range
//! numbers is not detectable here: that is the caller's checksum.

use alloc::vec::Vec;
use core::hash::{BuildHasher, Hasher};

use super::{Indices, Mesh, MeshScratch};

/// The version of the passes' output, part of every [`Mesh::prepare_key`]. Bump it on any change to what
/// [`Mesh::optimize`] or [`Mesh::generate_shadow`] output (weld rules, Tipsify, fetch order, `Simplify` and its
/// constants, the shadow lists) or to the entry layout: entries written before then become misses.
pub const ALGO_VERSION: u32 = 2;

/// The passes [`Mesh::prepare`] runs: [`Mesh::optimize`] with `order_free`, then [`Mesh::generate_shadow`] with
/// `shadow_error` when set.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prepare {
    pub order_free: bool,
    pub shadow_error: Option<f32>,
}

/// A 128-bit content hash for cache keys: foldhash under two fixed seeds (module doc).
#[derive(Clone)]
pub struct KeyHasher([foldhash::fast::FoldHasher<'static>; 2]);

impl Default for KeyHasher {
    fn default() -> Self {
        Self(
            [0x6d65_7368_6b65_7931, 0x9e37_79b9_7f4a_7c15]
                .map(|s| foldhash::fast::FixedState::with_seed(s).build_hasher()),
        )
    }
}

impl KeyHasher {
    #[inline]
    pub fn write(&mut self, bytes: &[u8]) {
        for h in &mut self.0 {
            h.write(bytes);
        }
    }

    #[inline]
    pub fn write_u64(&mut self, v: u64) {
        for h in &mut self.0 {
            h.write_u64(v);
        }
    }

    #[inline]
    pub fn finish(&self) -> [u64; 2] {
        [self.0[0].finish(), self.0[1].finish()]
    }

    /// A length-prefixed byte run (so adjacent arrays cannot trade bytes).
    #[inline]
    fn array(&mut self, bytes: &[u8]) {
        self.write_u64(bytes.len() as u64);
        self.write(bytes);
    }
}

/// Bytes of an entry's count header.
const HEADER: usize = 7 * 4;
/// The most vertices 16-bit numbers address.
const NARROW: usize = 1 << 16;

/// The bytes of plain-data arrays (`f32`, `u16`, `u32` and arrays of them: no padding).
#[inline]
fn bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: callers pass arrays of `f32`, `u16` and `u32`, which have no padding; every byte is initialised and
    // `u8` has no invalid values.
    unsafe { core::slice::from_raw_parts(v.as_ptr().cast(), size_of_val(v)) }
}

fn put_list(entry: &mut Vec<u8>, list: impl ExactSizeIterator<Item = u32>, wide: bool) {
    if wide {
        entry.reserve(list.len() * 4);
        for x in list {
            entry.extend_from_slice(&x.to_ne_bytes());
        }
    } else {
        entry.reserve(list.len() * 2);
        for x in list {
            entry.extend_from_slice(&(x as u16).to_ne_bytes());
        }
    }
}

/// Reads `count` numbers (u32 when `wide`, else u16) from the front of `src` into `dst`; the rest of `src`, or
/// `None` when the bytes are short (or the byte length overflows) or a number is not below `bound`.
fn take_list<'a>(
    src: &'a [u8],
    count: usize,
    wide: bool,
    bound: usize,
    dst: &mut Vec<u32>,
) -> Option<&'a [u8]> {
    let (head, rest) = src.split_at_checked(count.checked_mul(if wide { 4 } else { 2 })?)?;
    dst.clear();
    if wide {
        dst.extend(
            head.as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_ne_bytes(*c)),
        );
    } else {
        dst.extend(
            head.as_chunks::<2>()
                .0
                .iter()
                .map(|c| u32::from(u16::from_ne_bytes(*c))),
        );
    }
    // A max reduction vectorises; an early-exit `all` would not.
    let max = dst.iter().fold(0, |a, &b| a.max(b));
    (dst.is_empty() || (max as usize) < bound).then_some(rest)
}

impl Mesh {
    /// The cache key of [`Mesh::prepare`] with `p` on this mesh as it is now (module doc).
    pub fn prepare_key(&self, p: Prepare) -> [u64; 2] {
        let mut h = KeyHasher::default();
        h.write_u64(
            u64::from(ALGO_VERSION) << 32
                | u64::from(p.shadow_error.is_some()) << 1
                | u64::from(p.order_free),
        );
        h.write_u64(u64::from(p.shadow_error.map_or(0, f32::to_bits)));
        h.array(bytes(&self.positions));
        h.array(bytes(&self.normals));
        h.array(bytes(&self.uv0));
        h.array(bytes(&self.uv1));
        h.array(bytes(&self.tangents));
        h.array(bytes(&self.colors));
        h.array(bytes(&self.joints));
        h.array(bytes(&self.weights));
        match &self.indices {
            Indices::U16(v) => {
                h.write_u64(16);
                h.array(bytes(v));
            }
            Indices::U32(v) => {
                h.write_u64(32);
                h.array(bytes(v));
            }
        }
        h.finish()
    }

    /// Runs the passes `p` names and appends their entry (module doc) to `entry`. Indices must be in range (the
    /// builders' invariant). `scratch` is the caller's, reused across meshes.
    pub fn prepare(&mut self, p: Prepare, scratch: &mut MeshScratch, entry: &mut Vec<u8>) {
        let n = self.positions.len();
        let ni = self.indices.len();
        self.optimize(p.order_free, scratch);
        let m = scratch.order.len();
        let start = entry.len();
        entry.resize(start + HEADER, 0);
        put_list(entry, scratch.order.iter().copied(), n > NARROW);
        match &self.indices {
            Indices::U16(v) => entry.extend_from_slice(bytes(v)),
            Indices::U32(v) => entry.extend_from_slice(bytes(v)),
        }
        let mut counts = [n, ni, m, self.indices.len(), 0, 0, 0];
        if let Some(error) = p.shadow_error {
            self.generate_shadow(error, scratch);
            let MeshScratch { order, sources, .. } = &*scratch;
            let sv = order.len();
            debug_assert_eq!(
                sv,
                self.shadow.vertices.len(),
                "one source per shadow vertex"
            );
            put_list(
                entry,
                order.iter().map(|&w| sources[w as usize]),
                m > NARROW,
            );
            match &self.shadow.indices {
                Indices::U16(v) => entry.extend_from_slice(bytes(v)),
                Indices::U32(v) => entry.extend_from_slice(bytes(v)),
            }
            counts[4..].copy_from_slice(&[
                sv,
                self.shadow.indices.len(),
                self.shadow.cut_len as usize,
            ]);
        }
        for (d, c) in entry[start..start + HEADER]
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(counts)
        {
            *d = (c as u32).to_ne_bytes();
        }
    }

    /// Applies the entry at the front of `entry` that [`Mesh::prepare`] with `p` wrote for this mesh (module doc):
    /// the bytes it took, or `None` with the mesh untouched when it does not fit. `scratch` is the caller's.
    pub fn replay(&mut self, p: Prepare, entry: &[u8], scratch: &mut MeshScratch) -> Option<usize> {
        let (head, rest) = entry.split_first_chunk::<HEADER>()?;
        let mut counts = [0usize; 7];
        for (c, b) in counts.iter_mut().zip(head.as_chunks::<4>().0) {
            *c = u32::from_ne_bytes(*b) as usize;
        }
        let [n, ni, m, len, sv, shadow_len, cut] = counts;
        let narrow = matches!(self.indices, Indices::U16(_));
        if n != self.positions.len()
            || ni != self.indices.len()
            || m > n
            || len > ni
            || len % 3 != 0
            || (narrow && m > NARROW)
            || (p.shadow_error.is_none() && (sv | shadow_len | cut) != 0)
            || sv > m
            || shadow_len % 3 != 0
            || cut > shadow_len
            || cut % 3 != 0
        {
            return None;
        }
        let MeshScratch {
            order,
            out,
            corners,
            solid,
            words,
            ..
        } = scratch;
        let rest = take_list(rest, m, n > NARROW, n, order)?;
        let rest = take_list(rest, len, !narrow, m, out)?;
        let rest = take_list(rest, sv, m > NARROW, m, corners)?;
        let rest = take_list(rest, shadow_len, sv > NARROW, sv, solid)?;
        self.reorder(order, words);
        self.set_indices(out);
        if p.shadow_error.is_some() {
            let Mesh {
                positions,
                uv0,
                shadow,
                ..
            } = self;
            shadow.vertices.clear();
            shadow.vertices.reserve_exact(sv);
            if uv0.is_empty() {
                shadow.vertices.extend(corners.iter().map(|&v| {
                    let p = positions[v as usize];
                    [p[0], p[1], p[2], 0.0, 0.0]
                }));
            } else {
                shadow.vertices.extend(corners.iter().map(|&v| {
                    let (p, t) = (positions[v as usize], uv0[v as usize]);
                    [p[0], p[1], p[2], t[0], t[1]]
                }));
            }
            shadow.cut_len = cut as u32;
            shadow.indices = if sv <= NARROW {
                let mut v = Vec::new();
                v.reserve_exact(shadow_len);
                v.extend(solid.iter().map(|&i| i as u16));
                Indices::U16(v)
            } else {
                let mut v = Vec::new();
                v.reserve_exact(shadow_len);
                v.extend_from_slice(solid);
                Indices::U32(v)
            };
        }
        Some(entry.len() - rest.len())
    }
}
