mod pages;
mod synth;

use super::*;
use crate::bank;
use anvil_platform::vec;
use pages::ogg;
use synth::{Pkt, Shape};

/// Granule positions of a file: zero for the three headers, then the cumulative frames after each audio packet.
fn granules(shape: &Shape, seq: &[Pkt]) -> Vec<i64> {
    let mut at = 0i64;
    [0, 0, 0]
        .into_iter()
        .chain(frames(shape, seq).into_iter().map(|n| {
            at += n as i64;
            at
        }))
        .collect()
}

fn stream(shape: &Shape, seq: &[Pkt], seed: u64, one_per_page: bool) -> (Vec<u8>, Vec<usize>) {
    let mut packets = vec![synth::ident(shape), synth::comment(), synth::setup(shape)];
    packets.extend(synth::audio(shape, seq, seed));
    ogg(&packets, &granules(shape, seq), one_per_page)
}

/// Every sample the file decodes to, after its channel count and rate.
fn decode(bytes: &[u8]) -> Option<(u16, u32, Vec<f32>)> {
    let id = bank::insert(bytes.into(), None).expect("bank slot");
    let mut d = Decoder::new(Reader::new(id))?;
    let (channels, rate) = (d.channels(), d.rate());
    // A damaged or tiny stream must end long before this.
    let samples: Vec<f32> = d.by_ref().take(1 << 24).collect();
    assert!(samples.len() < 1 << 24);
    Some((channels, rate, samples))
}

/// Frames the decoder returns for each packet of `seq`: from the centre of the previous window to the centre of
/// its own (a quarter of each block size); the first packet returns none, it only primes the overlap.
fn frames(shape: &Shape, seq: &[Pkt]) -> Vec<usize> {
    let block = |p: &Pkt| shape.block(p.long);
    (0..seq.len())
        .map(|k| {
            if k == 0 {
                return 0;
            }
            block(&seq[k - 1]) / 4 + block(&seq[k]) / 4
        })
        .collect()
}

/// Seeded long / short pattern: `loud` packets with every floor in use, then `quiet` ones with none, and so on.
fn pattern(shape: &Shape, runs: &[(usize, bool)]) -> Vec<Pkt> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    let all = (1u32 << shape.channels) - 1;
    let mut seq = Vec::new();
    for &(n, loud) in runs {
        for _ in 0..n {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            seq.push(Pkt {
                long: x >> 33 & 1 == 1,
                floors: if loud { all } else { 0 },
            });
        }
    }
    seq
}

/// A hand-built stream (mono / stereo / three channels; residue types 0, 1, 2; long and short blocks; a file of
/// many pages, packets continued across them) decodes to exactly the sample count the
/// block sizes and window shapes dictate, and the packets after a silent one -- whose floors are all unused, so the whole spectrum is
/// zero -- are exactly 0.0: no sample of the earlier, larger, noisy packets survives in the reused buffers.
#[test_case]
fn vorbis_frame_counts_and_no_stale_samples() {
    for (channels, residue) in [(1u8, 0u16), (2, 1), (3, 2)] {
        let shape = Shape {
            channels,
            rate: 44_100,
            bs0: 6,
            bs1: 8,
            residue,
        };
        let seq = pattern(
            &shape,
            &[(160, true), (300, false), (160, true), (40, false)],
        );
        let (file, _) = stream(&shape, &seq, 7, false);
        assert!(file.len() > 32 << 10);
        let (got_channels, rate, samples) = decode(&file).expect("a valid stream");
        assert!((got_channels, rate) == (channels as u16, 44_100));
        let per_packet = frames(&shape, &seq);
        assert!(samples.len() == (per_packet.iter().sum::<usize>() * channels as usize));
        assert!(samples.iter().all(|s| s.is_finite()));

        let mut at = 0;
        let (mut loud_heard, mut quiet_checked) = (0, 0);
        for k in 0..seq.len() {
            let len = per_packet[k] * channels as usize;
            let out = &samples[at..at + len];
            at += len;
            let prev_quiet = k > 0 && seq[k - 1].floors == 0;
            if seq[k].floors == 0 && prev_quiet {
                assert!(out.iter().all(|&s| s == 0.0));
                quiet_checked += len;
            }
            if seq[k].floors != 0 && k > 0 && seq[k - 1].floors != 0 {
                assert!(out.iter().any(|&s| s != 0.0));
                loud_heard += 1;
            }
        }
        assert!(quiet_checked > 10_000 && loud_heard > 200);
    }
}

/// A file cut anywhere decodes to a bit-exact prefix of the whole: nothing before the setup header's page is a
/// sound, and after it exactly the packets of the complete pages come out (a cut page is dropped, never decoded
/// from half its bytes), so a truncated file ends cleanly instead of failing or hanging.
#[test_case]
fn truncated_vorbis_is_a_prefix_of_the_whole() {
    let shape = Shape {
        channels: 2,
        rate: 48_000,
        bs0: 6,
        bs1: 8,
        residue: 1,
    };
    let seq = pattern(&shape, &[(30, true), (10, false), (10, true)]);
    let (file, ends) = stream(&shape, &seq, 3, true);
    let (_, _, whole) = decode(&file).expect("the whole file");
    let per_packet = frames(&shape, &seq);
    let mut cuts: Vec<usize> = vec![0, 1, 27, file.len() - 1, file.len()];
    for &e in &ends {
        cuts.extend([e - 1, e, e + 1]);
    }
    cuts.extend((0..file.len()).step_by(37));
    for cut in cuts {
        let cut = cut.min(file.len());
        let pages = ends.iter().filter(|&&e| e <= cut).count();
        let got = decode(&file[..cut]);
        if pages < 3 {
            assert!(got.is_none());
            continue;
        }
        let (_, _, got) = got.unwrap_or_else(|| panic!());
        let want = per_packet[..pages - 3].iter().sum::<usize>() * 2;
        assert!(got.len() == want);
        assert!(got == whole[..want]);
    }
}

/// The decoded audio itself is right, not just its length: on four hand-built streams (mono / stereo / three
/// channels, residue types 0, 1 and 2, blocks of 256 and 2048 in a seeded order, silent packets between noisy ones)
/// the sum of |x| and of x^2 match what an independent decoder computed on the same packets, to a relative 1e-4
/// (float rounding differs between decoders). A buffer reused wrongly from one packet to the next changes the
/// sums. The streams start with two long blocks, where the reference's per-packet frame split equals the spec's;
/// blocks under 256 are not used, the reference's inverse MDCT is wrong there.
#[test_case]
fn vorbis_output_matches_the_reference_decoder() {
    // (channels, residue type, samples, sum of |x|, sum of x^2) from the reference decoder.
    let reference = [
        (1u8, 0u16, 23616usize, 16930.952493f64, 138524.460712f64),
        (2, 1, 47232, 29784.602770, 175543.589081),
        (2, 2, 47232, 14353.631806, 51494.119389),
        (3, 2, 70848, 10131.626544, 14790.202274),
    ];
    for (channels, residue, len, abs, square) in reference {
        let shape = Shape {
            channels,
            rate: 44_100,
            bs0: 8,
            bs1: 11,
            residue,
        };
        let mut seq = pattern(&shape, &[(24, true), (2, false), (16, true)]);
        seq[0].long = true;
        seq[1].long = true;
        let (file, _) = stream(&shape, &seq, 99, false);
        let (_, _, samples) = decode(&file).expect("a valid stream");
        assert!(samples.len() == len);
        let got_abs: f64 = samples.iter().map(|&s| s.abs() as f64).sum();
        let got_square: f64 = samples.iter().map(|&s| s as f64 * s as f64).sum();
        assert!((got_abs - abs).abs() < abs * 1e-4);
        assert!((got_square - square).abs() < square * 1e-4);
    }
}

/// Damaged setup and audio packets (a bit flipped, a byte replaced, a packet cut short) are an error or a short
/// stream, never a panic or a hang.
#[test_case]
fn damaged_vorbis_packets_end_the_stream_without_panicking() {
    let shape = Shape {
        channels: 2,
        rate: 44_100,
        bs0: 6,
        bs1: 8,
        residue: 2,
    };
    let seq = pattern(&shape, &[(6, true), (2, false), (6, true)]);
    let clean: Vec<Vec<u8>> = [synth::ident(&shape), synth::comment(), synth::setup(&shape)]
        .into_iter()
        .chain(synth::audio(&shape, &seq, 11))
        .collect();
    let mut x = 0xD1B5_4A32_D192_ED03u64;
    let mut rand = move |n: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as usize % n
    };
    let (mut ended_early, mut intact) = (0, 0);
    for round in 0..1500 {
        let mut packets = clean.clone();
        for _ in 0..1 + rand(3) {
            // The identification header fixes the shape and is left alone (more channels or a larger block reach
            // `ident_header_with_many_channels_and_long_blocks`), as is the comment.
            let which = 2 + rand(packets.len() - 2);
            let p = &mut packets[which];
            if p.is_empty() {
                continue;
            }
            match rand(4) {
                0 => {
                    let at = rand(p.len());
                    p[at] ^= 1 << rand(8);
                }
                1 => {
                    let at = rand(p.len());
                    p[at] = [0x00, 0xFF, 0x7F, 0x80][rand(4)];
                }
                2 => p.truncate(rand(p.len())),
                _ => {
                    let at = rand(p.len());
                    p[at] = rand(256) as u8;
                }
            }
        }
        let (file, _) = ogg(&packets, &granules(&shape, &seq), round % 2 == 0);
        match decode(&file) {
            None => ended_early += 1,
            Some(_) => intact += 1,
        }
    }
    assert!(ended_early > 50 && intact > 50);
}

/// An identification header may claim up to 255 channels and 8192-sample blocks, and a residue of type 2 decodes all
/// channels as one vector of `blocksize * channels` values. Eight channels at the largest block size make 65536 of
/// them: a perfectly valid stream that must decode (no index type may be 16 bits wide).
#[test_case]
fn eight_channels_at_the_largest_block_size_decode() {
    let shape = Shape {
        channels: 8,
        rate: 48_000,
        bs0: 6,
        bs1: 13,
        residue: 2,
    };
    let seq = [Pkt {
        long: true,
        floors: 0xFF,
    }; 3];
    let (file, _) = stream(&shape, &seq, 5, true);
    let (channels, _, samples) = decode(&file).expect("a valid 8-channel stream");
    assert!(channels == 8);
    // Two packets of 4096 frames.
    assert!(samples.len() == 2 * 4096 * 8);
}
