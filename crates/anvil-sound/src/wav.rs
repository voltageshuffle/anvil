//! Sound file headers: what the engine needs of a sound before it plays it.
//!
//! `SoundManager::Load` (Engine.dll): a `.ogg` file is a stream
//! (`SoundDescriptor::StartStream`: played at its own rate, no frequency
//! set); anything else is a RIFF WAVE loaded whole into a sound buffer made
//! from the file's own `fmt ` chunk (DS8Sound.dll virtual
//! `DS8SoundSample::LoadWave`: `RIFFGetChunk` 'RIFF' / 'WAVE' / 'fmt ' / 'data',
//! `nSamplesPerSec` copied), whose playback frequency is then set absolute
//! (`DS8SoundSample::SetFrequency` → `IDirectSoundBuffer::SetFrequency`).
//!
//! Stock WAVs run 11.025–96 kHz (mostly 44.1 and 48 kHz) and are all integer PCM (8, 16 or 24 bit, one or two
//! channels); OGGs 44.1 and 48 kHz. [`parse`] reads the PCM layout ([`Wav`]); anything else (compressed WAVs)
//! is rejected.

use core::ops::Range;

pub fn wav_rate(bytes: &[u8]) -> Option<u32> {
    fmt_chunk(bytes)?
        .get(4..8)
        .map(|r| u32::from_le_bytes(r.try_into().unwrap()))
}

/// The channel count of a RIFF WAVE (`fmt ` chunk `nChannels`); `None` for
/// anything else. A multi-channel file cannot be a 3D buffer.
pub fn wav_channels(bytes: &[u8]) -> Option<u16> {
    fmt_chunk(bytes)?
        .get(2..4)
        .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
}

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
}

#[derive(Clone)]
pub struct Wav {
    pub channels: u16,
    pub rate: u32,
    pub encoding: Encoding,
    /// The `data` chunk's byte range, cut to whole frames (and to the file, when the chunk claims more).
    pub data: Range<usize>,
}

/// The PCM layout of a RIFF WAVE (integer 8 / 16 / 24 / 32 bit or 32-bit float, plain or `WAVE_FORMAT_EXTENSIBLE`);
/// `None` for anything else, a file with no samples, or no `data` chunk.
pub fn parse(bytes: &[u8]) -> Option<Wav> {
    let fmt = fmt_chunk(bytes)?.get(..16)?;
    let mut tag = u16::from_le_bytes([fmt[0], fmt[1]]);
    let channels = u16::from_le_bytes([fmt[2], fmt[3]]);
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]);
    let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
    if tag == 0xFFFE {
        // WAVE_FORMAT_EXTENSIBLE: the format tag opens the sub-format GUID at byte 24 of the chunk.
        let sub = fmt_chunk(bytes)?.get(24..26)?;
        tag = u16::from_le_bytes([sub[0], sub[1]]);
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
    let (start, size) = chunk(bytes, b"data")?;
    let end = start.saturating_add(size).min(bytes.len());
    let frame = encoding.width() * channels as usize;
    let end = start + end.checked_sub(start)? / frame * frame;
    (end > start).then_some(Wav {
        channels,
        rate,
        encoding,
        data: start..end,
    })
}

fn fmt_chunk(bytes: &[u8]) -> Option<&[u8]> {
    let (start, _) = chunk(bytes, b"fmt ")?;
    bytes.get(start..)
}

fn chunk(bytes: &[u8], id: &[u8; 4]) -> Option<(usize, usize)> {
    if bytes.len() < 12 || &bytes[..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return None;
    }
    let mut i = 12;
    while i + 8 <= bytes.len() {
        let size = u32::from_le_bytes(bytes[i + 4..i + 8].try_into().ok()?) as usize;
        if &bytes[i..i + 4] == id {
            return Some((i + 8, size));
        }
        i = i.checked_add(size.checked_add(8 + (size & 1))?)?;
    }
    None
}
