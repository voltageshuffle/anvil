use super::*;
use crate::bank::{self, Reader};
use crate::decode::Decoder;
use alloc::vec::Vec;

/// A RIFF file of `chunks`, each padded to even length the way the format asks (the size field stays unpadded).
fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
    let mut f = Vec::new();
    f.extend_from_slice(b"RIFF\0\0\0\0WAVE");
    for (id, body) in chunks {
        f.extend_from_slice(*id);
        f.extend_from_slice(&(body.len() as u32).to_le_bytes());
        f.extend_from_slice(body);
        if body.len() % 2 == 1 {
            f.push(0);
        }
    }
    let len = (f.len() - 8) as u32;
    f[4..8].copy_from_slice(&len.to_le_bytes());
    f
}

fn fmt(tag: u16, channels: u16, bits: u16) -> Vec<u8> {
    let width = bits / 8 * channels;
    let mut f = Vec::new();
    f.extend_from_slice(&tag.to_le_bytes());
    f.extend_from_slice(&channels.to_le_bytes());
    f.extend_from_slice(&44_100u32.to_le_bytes());
    f.extend_from_slice(&(44_100 * width as u32).to_le_bytes());
    f.extend_from_slice(&width.to_le_bytes());
    f.extend_from_slice(&bits.to_le_bytes());
    f
}

fn samples(bytes: &[u8]) -> Vec<f32> {
    let id = bank::insert(bytes.into(), None).expect("bank slot");
    Decoder::new(Reader::new(id)).expect("a WAV").collect()
}

/// The chunk walk: an odd-sized chunk's pad byte is skipped, a `data` size that claims more than the file holds is
/// cut to the file and then to whole frames, an empty `data` or a header cut short is no sound, and no prefix of a
/// good file reads outside it.
#[test]
fn chunk_walk_and_data_bounds() {
    let stereo16 = fmt(1, 2, 16);
    // Frames: (1, -1) (2, -2) (3, -3), then a half frame.
    let pcm: Vec<u8> = [1i16, -1, 2, -2, 3, -3, 4]
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect();
    let odd_list = [0xAA, 0xBB, 0xCC];
    let file = riff(&[(b"LIST", &odd_list), (b"fmt ", &stereo16), (b"data", &pcm)]);
    let w = parse(&file).expect("odd LIST chunk before fmt");
    assert_eq!(
        w.data.end - w.data.start,
        12,
        "whole frames only (the 2-byte half frame is cut)"
    );
    assert_eq!(file[w.data.start..w.data.start + 4], [1, 0, 0xFF, 0xFF]);
    assert_eq!(
        samples(&file),
        [1.0, -1.0, 2.0, -2.0, 3.0, -3.0].map(|s| s / 32768.0)
    );

    // A `data` size of u32::MAX (streamed files) and one just past the end: clipped to the bytes there are.
    for claimed in [u32::MAX, pcm.len() as u32 + 1] {
        let mut f = riff(&[(b"fmt ", &stereo16), (b"data", &pcm)]);
        let at = f.len() - pcm.len() - 4;
        f[at..at + 4].copy_from_slice(&claimed.to_le_bytes());
        let w = parse(&f).expect("oversized data chunk");
        assert_eq!(w.data.end - w.data.start, 12);
        assert!(w.data.end <= f.len());
    }

    // No samples: an empty chunk, or less than one frame.
    assert!(parse(&riff(&[(b"fmt ", &stereo16), (b"data", &[])])).is_none());
    assert!(parse(&riff(&[(b"fmt ", &stereo16), (b"data", &pcm[..3])])).is_none());

    // Every prefix of a good file: nothing, or a range inside the prefix of whole frames.
    for n in 0..=file.len() {
        if let Some(w) = parse(&file[..n]) {
            assert!(w.data.start <= w.data.end && w.data.end <= n, "prefix {n}");
            assert_eq!((w.data.end - w.data.start) % 4, 0, "prefix {n}");
            let all = samples(&file[..n]);
            assert_eq!(all.len(), (w.data.end - w.data.start) / 2);
        }
    }
}

/// The ends of every sample format's range decode to exactly -1.0 and just under +1.0 (24-bit values are
/// sign-extended, 8-bit ones biased), floats pass through.
#[test]
fn sample_format_extremes() {
    let decode =
        |tag, bits, data: &[u8]| samples(&riff(&[(b"fmt ", &fmt(tag, 1, bits)), (b"data", data)]));
    assert_eq!(decode(1, 8, &[0, 128, 255]), [-1.0, 0.0, 127.0 / 128.0]);
    assert_eq!(
        decode(1, 16, &[0x00, 0x80, 0xFF, 0x7F]),
        [-1.0, 32767.0 / 32768.0]
    );
    assert_eq!(
        decode(1, 24, &[0, 0, 0x80, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF]),
        [-1.0, 8_388_607.0 / 8_388_608.0, -1.0 / 8_388_608.0]
    );
    assert_eq!(
        decode(1, 32, &[0, 0, 0, 0x80, 0xFF, 0xFF, 0xFF, 0x7F]),
        [-1.0, 1.0]
    );
    let floats: Vec<u8> = [0.25f32, -4.0, f32::INFINITY]
        .iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    assert_eq!(decode(3, 32, &floats), [0.25, -4.0, f32::INFINITY]);
}
