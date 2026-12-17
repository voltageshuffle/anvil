//! Vorbis I audio, decoded from the specification (<https://xiph.org/vorbis/doc/Vorbis_I_spec.html>): the three header
//! packets build a [`Decoder`], then each audio packet decodes into interleaved `f32` samples in a caller-provided
//! buffer. Nothing allocates per packet: every buffer is sized from the headers.
//!
//! Pipeline per packet: mode / window flags, floor 1 curves per channel, residue (formats 0, 1, 2) per submap into
//! zeroed vectors, inverse square-polar coupling, floor times residue, inverse MDCT ([`mdct`]), window, overlap-add
//! with the previous block's right half, interleave. The first packet only primes the overlap (no frames).
//! Packets are `block / 4` frames long on each side of a window centre, so the frames a packet returns follow from
//! the block sizes alone; granule positions (end-of-stream trimming, a stream starting at a negative position) are
//! the container's business and are left to the caller.
//!
//! Format decisions and deviations:
//! - **Floor type 0 is rejected** (`Error::Unsupported`): libvorbis only writes floor 1. It is the only thing
//!   refused beyond what the spec calls undecodable.
//! - Codebooks must be fully populated trees (as the spec requires) except the single-codeword book; codewords
//!   up to 10 bits decode by one table lookup, longer ones by a binary search over the sorted codes.
//!   Codebooks hold at most 4 Mi entries and 16 Mi VQ values.
//! - **End of packet.** Truncated packets decode like the spec's nominal case: a floor that runs out marks every
//!   channel silent, a residue that runs out leaves the rest of its vectors zero. Only a packet that is not audio,
//!   names a mode that does not exist, or ends before the window flags is an error; on error the decoder's
//!   state is untouched (the stream continues with the next packet). An empty packet is `Error::Empty`.
//! - The comment header is only checked for its type and signature, not parsed.
//! - Output is not clipped: samples are the float values of the spec (nominally within [-1, 1]).
//! - Arithmetic is `f32` throughout (floor curves from the spec's dB table, residue VQ values unpacked in `f32`), so
//!   samples differ from other decoders in the last bits.
//! - **Frames per packet** follow the spec: centre of the previous window to the centre of this one.

mod bits;
mod floor;
mod mdct;
mod residue;
mod setup;

use anvil_platform::math::Float;
use anvil_platform::vec;
use anvil_platform::vec::Vec;
use bits::Bits;
use mdct::Mdct;
use setup::Setup;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// A header packet is malformed (or a packet of the wrong kind was given).
    Header,
    /// The stream uses something this decoder does not read (floor type 0).
    Unsupported,
    /// An audio packet is malformed.
    Packet,
    /// The packet is a header, not audio.
    NotAudio,
    /// A zero-length packet.
    Empty,
}

impl Error {
    pub fn name(self) -> &'static str {
        match self {
            Error::Header => "bad header",
            Error::Unsupported => "unsupported stream",
            Error::Packet => "bad audio packet",
            Error::NotAudio => "not an audio packet",
            Error::Empty => "empty packet",
        }
    }
}

impl anvil_platform::fmt::Fmt for Error {
    fn fmt<S: anvil_platform::fmt::Sink + ?Sized>(&self, out: &mut S) {
        out.put(self.name());
    }
}

/// Whether `packet` is a Vorbis identification header (the first packet of a Vorbis stream).
pub fn is_ident(packet: &[u8]) -> bool {
    packet.starts_with(b"\x01vorbis")
}

/// A Vorbis stream's decoder: built from the identification header, completed by the comment and setup headers
/// ([`Decoder::header`]), then fed audio packets ([`Decoder::decode`]).
pub struct Decoder {
    channels: usize,
    rate: u32,
    /// The two block sizes.
    block: [usize; 2],
    /// Header packets taken so far, 1 (ident) to 3 (setup): the decoder is ready at 3.
    headers: u8,
    setup: Setup,
    st: State,
}

/// Per-stream scratch and overlap state.
struct State {
    mdct: [Mdct; 2],
    /// The window slope of each block size (`block / 2` values).
    slope: [Vec<f32>; 2],
    /// `channels * block1 / 2` each: residue then spectrum; interleaved residue bundle; planar output; the
    /// previous block's windowed right half.
    res: Vec<f32>,
    bundle: Vec<f32>,
    pcm: Vec<f32>,
    prev: Vec<f32>,
    y: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
    class: Vec<u8>,
    /// Floor points per channel.
    pts: Vec<[[u16; 2]; floor::POINTS]>,
    npts: Vec<usize>,
    unused: Vec<bool>,
    skip: Vec<bool>,
    offs: Vec<usize>,
    chans: Vec<u8>,
    /// Blocksize of the previous block, 0 before the first packet.
    prev_n: usize,
    /// Values of each channel's `prev` row that are not zero.
    prev_len: usize,
}

impl Decoder {
    /// A decoder from the identification header (the first packet of the stream).
    pub fn new(ident: &[u8]) -> Result<Decoder, Error> {
        if ident.len() < 30 || !is_ident(ident) || ident[7..11] != [0; 4] || ident[29] & 1 == 0 {
            return Err(Error::Header);
        }
        let channels = ident[11] as usize;
        let rate = u32::from_le_bytes(ident[12..16].try_into().unwrap());
        let (b0, b1) = (ident[28] & 15, ident[28] >> 4);
        if channels == 0
            || rate == 0
            || !(6..=13).contains(&b0)
            || !(6..=13).contains(&b1)
            || b0 > b1
        {
            return Err(Error::Header);
        }
        let block = [1usize << b0, 1usize << b1];
        let slope = [slope(block[0] / 2), slope(block[1] / 2)];
        Ok(Decoder {
            channels,
            rate,
            block,
            headers: 1,
            setup: Setup::empty(),
            st: State {
                mdct: [Mdct::new(block[0]), Mdct::new(block[1])],
                slope,
                res: Vec::new(),
                bundle: Vec::new(),
                pcm: Vec::new(),
                prev: Vec::new(),
                y: Vec::new(),
                re: Vec::new(),
                im: Vec::new(),
                class: Vec::new(),
                pts: Vec::new(),
                npts: Vec::new(),
                unused: Vec::new(),
                skip: Vec::new(),
                offs: Vec::new(),
                chans: Vec::new(),
                prev_n: 0,
                prev_len: 0,
            },
        })
    }

    /// The next header packet after the identification header: the comment header, then the setup header. True
    /// once the decoder is ready for audio.
    pub fn header(&mut self, packet: &[u8]) -> Result<bool, Error> {
        match self.headers {
            1 => {
                if packet.len() < 7 || packet[0] != 3 || &packet[1..7] != b"vorbis" {
                    return Err(Error::Header);
                }
                self.headers = 2;
                Ok(false)
            }
            2 => {
                self.setup = Setup::read(packet, self.channels)?;
                let (ch, m1) = (self.channels, self.block[1] / 2);
                let st = &mut self.st;
                st.res = vec![0.0; ch * m1];
                st.bundle = vec![0.0; ch * m1];
                st.pcm = vec![0.0; ch * m1];
                st.prev = vec![0.0; ch * m1];
                st.y = vec![0.0; 2 * m1];
                st.re = vec![0.0; m1 / 2];
                st.im = vec![0.0; m1 / 2];
                st.pts = vec![[[0; 2]; floor::POINTS]; ch];
                st.npts = vec![0; ch];
                st.unused = vec![false; ch];
                self.headers = 3;
                Ok(true)
            }
            _ => Err(Error::Header),
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// Frames a packet can return at most: the buffer for [`Decoder::decode`] holds `max_frames() * channels()`
    /// samples.
    pub fn max_frames(&self) -> usize {
        self.block[1] / 2
    }

    /// Forgets the overlap: the next packet is a stream's first again (a rewind).
    pub fn reset(&mut self) {
        self.st.prev_n = 0;
        self.st.prev_len = 0;
    }

    /// Decodes one audio packet; `out` (at least [`Decoder::max_frames`] frames) gets the frames it completes,
    /// interleaved, and their count is returned (0 for the first packet).
    pub fn decode(&mut self, packet: &[u8], out: &mut [f32]) -> Result<usize, Error> {
        debug_assert!(self.headers == 3);
        debug_assert!(out.len() >= self.max_frames() * self.channels);
        if packet.is_empty() {
            return Err(Error::Empty);
        }
        let ch = self.channels;
        let setup = &self.setup;
        let st = &mut self.st;
        let mut br = Bits::new(packet);
        if br.bit() {
            return Err(Error::NotAudio);
        }
        let Some(mode) = setup.modes.get(br.read(setup.mode_bits) as usize) else {
            return Err(Error::Packet);
        };
        let n = self.block[mode.long as usize];
        let m = n / 2;
        let (mut left, mut right) = (m, m);
        if mode.long {
            if !br.bit() {
                left = self.block[0] / 2;
            }
            if !br.bit() {
                right = self.block[0] / 2;
            }
        }
        if br.overrun() {
            return Err(Error::Packet);
        }
        let mapping = &setup.mappings[mode.mapping as usize];

        // Floors, in channel order.
        for c in 0..ch {
            let floor = &setup.floors[mapping.floor[mapping.mux[c] as usize] as usize];
            match floor.decode(&mut br, &setup.books, &mut st.pts[c]) {
                Some(k) => {
                    st.npts[c] = k;
                    st.unused[c] = false;
                }
                None if br.overrun() => {
                    // The packet ended in the floors: every channel is silent.
                    st.unused[..ch].fill(true);
                    break;
                }
                None => {
                    st.npts[c] = 0;
                    st.unused[c] = true;
                }
            }
        }
        let silent = br.overrun();
        if !silent {
            for &(mag, ang) in &mapping.coupling {
                if !st.unused[mag as usize] || !st.unused[ang as usize] {
                    st.unused[mag as usize] = false;
                    st.unused[ang as usize] = false;
                }
            }
            st.res[..ch * m].fill(0.0);
            for s in 0..mapping.submaps {
                decode_submap(setup, st, &mapping.mux, mapping.residue[s], s, m, &mut br);
            }
            for &(mag, ang) in mapping.coupling.iter().rev() {
                if !st.unused[mag as usize] {
                    let (a, b) = two_rows(&mut st.res, m, mag as usize, ang as usize);
                    couple(a, b);
                }
            }
        }

        // Spectrum, transform, window, overlap, per channel.
        let (b, rs) = ((m - right) / 2, right);
        let a = (m - left) / 2;
        let prev_n = st.prev_n;
        let frames = if prev_n == 0 { 0 } else { prev_n / 4 + n / 4 };
        let jstart = (n / 4) as isize - (prev_n / 4) as isize;
        let m1 = self.block[1] / 2;
        let slope_l = &st.slope[(left != self.block[0] / 2) as usize];
        let slope_r = &st.slope[(right != self.block[0] / 2) as usize];
        for c in 0..ch {
            let y = &mut st.y[..n];
            // A channel whose floor is unused is silent even when coupling made its residue count.
            if st.npts[c] == 0 || silent {
                y.fill(0.0);
            } else {
                let row = &mut st.res[c * m..(c + 1) * m];
                floor::apply(&st.pts[c][..st.npts[c]], row);
                st.mdct[mode.long as usize].inverse(
                    row,
                    y,
                    &mut st.re[..n / 4],
                    &mut st.im[..n / 4],
                );
            }
            for (v, w) in y[a..a + left].iter_mut().zip(slope_l.iter()) {
                *v *= w;
            }
            for (v, w) in y[m + b..m + b + rs].iter_mut().zip(slope_r.iter().rev()) {
                *v *= w;
            }
            let prev = &mut st.prev[c * m1..c * m1 + m1];
            if frames > 0 {
                let dst = &mut st.pcm[c * m1..c * m1 + frames];
                let i0 = (a as isize - jstart).clamp(0, frames as isize) as usize;
                dst[..i0].fill(0.0);
                let from = (i0 as isize + jstart) as usize;
                dst[i0..].copy_from_slice(&y[from..from + frames - i0]);
                let p = st.prev_len.min(frames);
                for (d, s) in dst[..p].iter_mut().zip(&prev[..p]) {
                    *d += *s;
                }
            }
            prev[..b + rs].copy_from_slice(&y[m..m + b + rs]);
        }
        st.prev_n = n;
        st.prev_len = b + rs;

        interleave(&st.pcm, m1, ch, frames, out);
        Ok(frames)
    }
}

/// Decodes the residue of submap `s` into `st.res`.
fn decode_submap(
    setup: &Setup,
    st: &mut State,
    mux: &[u8],
    residue: u8,
    s: usize,
    m: usize,
    br: &mut Bits,
) {
    let State {
        res,
        bundle,
        class,
        unused,
        skip,
        offs,
        chans,
        ..
    } = st;
    chans.clear();
    skip.clear();
    offs.clear();
    for (c, &sub) in mux.iter().enumerate() {
        if sub as usize == s {
            chans.push(c as u8);
            skip.push(unused[c]);
            offs.push(c * m);
        }
    }
    if chans.is_empty() {
        return;
    }
    let r = &setup.residues[residue as usize];
    if r.kind != 2 {
        r.decode(&setup.books, br, res, m, offs, skip, class);
        return;
    }
    // Format 2: all the submap's channels as one interleaved vector.
    if skip.iter().all(|&u| u) {
        return;
    }
    let cnt = chans.len();
    let len = cnt * m;
    bundle[..len].fill(0.0);
    r.decode(&setup.books, br, bundle, len, &[0], &[false], class);
    match cnt {
        1 => res[chans[0] as usize * m..][..m].copy_from_slice(&bundle[..m]),
        2 => {
            let (c0, c1) = (chans[0] as usize, chans[1] as usize);
            for (i, p) in bundle[..len].as_chunks::<2>().0.iter().enumerate() {
                res[c0 * m + i] = p[0];
                res[c1 * m + i] = p[1];
            }
        }
        _ => {
            for (j, &c) in chans.iter().enumerate() {
                let dst = &mut res[c as usize * m..][..m];
                for (i, d) in dst.iter_mut().enumerate() {
                    *d = bundle[i * cnt + j];
                }
            }
        }
    }
}

/// Rows `i` and `j` (distinct) of `m` values each.
fn two_rows(v: &mut [f32], m: usize, i: usize, j: usize) -> (&mut [f32], &mut [f32]) {
    debug_assert!(i != j);
    if i < j {
        let (lo, hi) = v.split_at_mut(j * m);
        (&mut lo[i * m..(i + 1) * m], &mut hi[..m])
    } else {
        let (lo, hi) = v.split_at_mut(i * m);
        (&mut hi[..m], &mut lo[j * m..(j + 1) * m])
    }
}

/// Inverse square-polar coupling (spec 4.3.5) of a magnitude and an angle vector.
fn couple(mag: &mut [f32], ang: &mut [f32]) {
    for (m, a) in mag.iter_mut().zip(ang.iter_mut()) {
        let (mv, av) = (*m, *a);
        let (nm, na) = if mv > 0.0 {
            if av > 0.0 {
                (mv, mv - av)
            } else {
                (mv + av, mv)
            }
        } else if av > 0.0 {
            (mv, mv + av)
        } else {
            (mv - av, mv)
        };
        *m = nm;
        *a = na;
    }
}

/// Planar rows (`stride` apart) to interleaved frames.
fn interleave(pcm: &[f32], stride: usize, ch: usize, frames: usize, out: &mut [f32]) {
    match ch {
        1 => out[..frames].copy_from_slice(&pcm[..frames]),
        2 => {
            let (l, r) = (&pcm[..frames], &pcm[stride..stride + frames]);
            for ((o, &l), &r) in out.as_chunks_mut::<2>().0.iter_mut().zip(l).zip(r) {
                *o = [l, r];
            }
        }
        _ => {
            for c in 0..ch {
                let row = &pcm[c * stride..c * stride + frames];
                for (i, &v) in row.iter().enumerate() {
                    out[i * ch + c] = v;
                }
            }
        }
    }
}

/// The rising half of a window of `2 * len` samples: `sin(pi / 2 * sin^2((i + 1/2) / len * pi / 2))`.
fn slope(len: usize) -> Vec<f32> {
    let h = core::f64::consts::FRAC_PI_2;
    (0..len)
        .map(|i| {
            let s = Float::sin((i as f64 + 0.5) / len as f64 * h);
            Float::sin(h * s * s) as f32
        })
        .collect()
}
