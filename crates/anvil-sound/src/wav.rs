//! RIFF WAVE headers: the PCM layout of a file ([`parse`] -> [`Wav`]). Integer 8 / 16 / 24 / 32 bit and 32-bit
//! float, plain or `WAVE_FORMAT_EXTENSIBLE`; compressed WAVs are rejected.

use core::ops::Range;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    U8,
    I16,
    I24,
    I32,
    F32,
}

impl Encoding {
    pub const fn width(self) -> usize {
        match self {
            Encoding::U8 => 1,
            Encoding::I16 => 2,
            Encoding::I24 => 3,
            Encoding::I32 | Encoding::F32 => 4,
        }
    }

    #[inline]
    pub fn sample(self, b: &[u8]) -> f32 {
        match self {
            Encoding::U8 => (b[0] as f32 - 128.0) * (1.0 / 128.0),
            Encoding::I16 => i16::from_le_bytes([b[0], b[1]]) as f32 * (1.0 / 32768.0),
            Encoding::I24 => {
                (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 * (1.0 / 8_388_608.0)
            }
            Encoding::I32 => {
                i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 * (1.0 / 2_147_483_648.0)
            }
            Encoding::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        }
    }

    /// `out.len()` samples out of `bytes` (little endian, `bytes.len() >= out.len() * width()`): the same values
    /// as [`Encoding::sample`], as straight-line loops over the slices (the compiler vectorises them).
    pub fn convert(self, bytes: &[u8], out: &mut [f32]) {
        debug_assert!(bytes.len() >= out.len() * self.width());
        match self {
            Encoding::U8 => {
                for (o, &b) in out.iter_mut().zip(bytes) {
                    *o = (b as f32 - 128.0) * (1.0 / 128.0);
                }
            }
            Encoding::I16 => {
                for (o, b) in out.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *o = i16::from_le_bytes(*b) as f32 * (1.0 / 32768.0);
                }
            }
            Encoding::I24 => {
                use anvil_platform::arch::*;
                let n = out.len();
                let mut i = 0;
                // 8 samples per step: two 16-byte loads (bytes 0..12 and 12..24 of the 24 used) shuffled so each
                // sample is the top three bytes of a lane, then an arithmetic shift down sign-extends it.
                // SAFETY: the loads read bytes 3i..3i + 28 and the stores write out[i..i + 8], both checked by the
                // loop condition; AVX2 is the build baseline.
                unsafe {
                    let m = _mm_setr_epi8(-1, 0, 1, 2, -1, 3, 4, 5, -1, 6, 7, 8, -1, 9, 10, 11);
                    let k = _mm256_set1_ps(1.0 / 8_388_608.0);
                    while i + 8 <= n && 3 * i + 28 <= bytes.len() {
                        let p = bytes.as_ptr().add(3 * i);
                        let v = _mm256_set_m128i(
                            _mm_shuffle_epi8(_mm_loadu_si128(p.add(12) as *const __m128i), m),
                            _mm_shuffle_epi8(_mm_loadu_si128(p as *const __m128i), m),
                        );
                        let f = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_srai_epi32::<8>(v)), k);
                        _mm256_storeu_ps(out.as_mut_ptr().add(i), f);
                        i += 8;
                    }
                }
                for (o, b) in out[i..].iter_mut().zip(bytes[3 * i..].as_chunks::<3>().0) {
                    *o = (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32
                        * (1.0 / 8_388_608.0);
                }
            }
            Encoding::I32 => {
                for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *o = i32::from_le_bytes(*b) as f32 * (1.0 / 2_147_483_648.0);
                }
            }
            Encoding::F32 => {
                for (o, b) in out.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *o = f32::from_le_bytes(*b);
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct Wav {
    pub channels: u16,
    pub rate: u32,
    pub encoding: Encoding,
    /// The `data` chunk's byte range, cut to whole frames (and to the file, when the chunk claims more).
    pub data: Range<usize>,
}

/// `KSDATAFORMAT_SUBTYPE_PCM` / `_IEEE_FLOAT`: the tag, then the fixed `0000-0010-8000-00AA00389B71` suffix.
const GUID_TAIL: [u8; 14] = [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xaa, 0, 0x38, 0x9b, 0x71];

/// The PCM layout of a RIFF WAVE (integer 8 / 16 / 24 / 32 bit or 32-bit float, plain or `WAVE_FORMAT_EXTENSIBLE`);
/// `None` for anything else, a file with no samples, or no `data` chunk. Chunks are searched only inside the
/// RIFF form the header declares (an outer size of `u32::MAX`, as streamed files have, means the whole input).
pub fn parse(bytes: &[u8]) -> Option<Wav> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    let form = if size == u32::MAX {
        bytes
    } else {
        bytes.get(..bytes.len().min(8usize.saturating_add(size as usize)))?
    };
    if form.len() < 12 {
        return None;
    }
    let fmt_bytes = fmt_chunk(form)?;
    let fmt = fmt_bytes.get(..16)?;
    let mut tag = u16::from_le_bytes([fmt[0], fmt[1]]);
    let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    let align = u16::from_le_bytes([fmt[12], fmt[13]]);
    let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
    if tag == 0xFFFE {
        // WAVE_FORMAT_EXTENSIBLE: cbSize, valid bits, channel mask, then the sub-format GUID.
        let cb = u16::from_le_bytes(fmt_bytes.get(16..18)?.try_into().ok()?) as usize;
        if cb < 22 {
            return None;
        }
        let ext = fmt_bytes.get(..18 + cb)?;
        let valid = u16::from_le_bytes([ext[18], ext[19]]);
        tag = u16::from_le_bytes([ext[24], ext[25]]);
        if ext[26..40] != GUID_TAIL {
            return None;
        }
        match tag {
            1 if (1..=bits).contains(&valid) => {}
            3 if valid == 32 => {}
            _ => return None,
        }
    }
    let encoding = match (tag, bits) {
        (1, 8) => Encoding::U8,
        (1, 16) => Encoding::I16,
        (1, 24) => Encoding::I24,
        (1, 32) => Encoding::I32,
        (3, 32) => Encoding::F32,
        _ => return None,
    };
    if channels == 0 || rate == 0 {
        return None;
    }
    let frame = encoding.width() * channels as usize;
    if align as usize != frame {
        return None;
    }
    let (start, size) = chunk(form, b"data")?;
    let end = start.saturating_add(size).min(form.len());
    let end = start + end.checked_sub(start)? / frame * frame;
    (end > start).then_some(Wav {
        channels,
        rate,
        encoding,
        data: start..end,
    })
}

fn fmt_chunk(form: &[u8]) -> Option<&[u8]> {
    let (start, size) = chunk(form, b"fmt ")?;
    // Only the chunk's own bytes: a short chunk must not read into the next one.
    form.get(start..start.saturating_add(size).min(form.len()))
}

/// The body offset and declared size of the first chunk `id` of `form` (a validated RIFF/WAVE prefix included).
fn chunk(form: &[u8], id: &[u8; 4]) -> Option<(usize, usize)> {
    let mut i = 12;
    while i + 8 <= form.len() {
        let size = u32::from_le_bytes(form[i + 4..i + 8].try_into().ok()?) as usize;
        if &form[i..i + 4] == id {
            return Some((i + 8, size));
        }
        i = i.checked_add(size.checked_add(8 + (size & 1))?)?;
    }
    None
}

#[cfg(test)]
mod tests;
