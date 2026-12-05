use super::*;
use crate::ring::channel;

/// A bus driven by hand: voices go in through `inbox`, finished ones come back through `grave`.
struct Rig {
    state: Arc<Mutex<BusState>>,
    inbox: Tx<BusVoice>,
    grave: Rx<BusVoice>,
}

impl Rig {
    fn new(cap: usize, inbox: usize, grave: usize) -> Rig {
        let (inbox, rx) = channel(inbox);
        let (tx, grave) = channel(grave);
        Rig {
            state: Arc::new(Mutex::new(BusState::new(rx, tx, cap))),
            inbox,
            grave,
        }
    }

    /// The next mixed block (interleaved stereo).
    fn block(&self) -> Vec<f32> {
        let mut s = self.state.lock();
        s.mix_block();
        s.out.to_vec()
    }

    fn voices(&self) -> usize {
        self.state.lock().voices.len()
    }
}

fn ctl(volume: f32) -> Arc<VoiceCtl> {
    let c = Arc::new(VoiceCtl::default());
    c.set_volume(volume);
    c.set_paused(false);
    c
}

/// `voice` as the mixer takes it, at `speed` (a file at [`OUT_HZ`] advances `speed` frames per output frame).
fn make(voice: Voice3d, volume: f32, speed: f32) -> (BusVoice, Arc<VoiceCtl>, Option<Arc<Spare>>) {
    let c = ctl(volume);
    let (v, spare) = voice.start(c.clone(), speed).expect("voice starts");
    (v, c, spare)
}

fn play(
    rig: &mut Rig,
    voice: Voice3d,
    volume: f32,
    speed: f32,
) -> (Arc<VoiceCtl>, Option<Arc<Spare>>) {
    let (v, c, spare) = make(voice, volume, speed);
    assert!(rig.inbox.push(v).is_ok(), "inbox has room");
    (c, spare)
}

fn pcm(samples: &[f32], channels: u16, looped: bool, ears: Option<EarGains>) -> Voice3d {
    let samples: Arc<[f32]> = samples.into();
    let pcm = Some(Pcm {
        samples,
        channels,
        rate: OUT_HZ,
    });
    Voice3d::new(
        SoundFile {
            bytes: Arc::from([]),
        },
        pcm,
        looped,
        ears,
    )
}

/// Seeded noise in about ±0.9 (a 16-bit sample's range).
fn noise(n: usize) -> Vec<i16> {
    let mut x = 0x2545_F491_4F6C_DD1Du64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 40) as i32 % 30_000) as i16
        })
        .collect()
}

/// A 16-bit PCM WAV at [`OUT_HZ`].
#[cfg(feature = "wav")]
fn wav16(channels: u16, samples: &[i16]) -> Vec<u8> {
    let data: Vec<u8> = samples.iter().flat_map(|s| s.to_le_bytes()).collect();
    let mut f = Vec::new();
    f.extend_from_slice(b"RIFF");
    f.extend_from_slice(&(36 + data.len() as u32).to_le_bytes());
    f.extend_from_slice(b"WAVEfmt ");
    f.extend_from_slice(&16u32.to_le_bytes());
    f.extend_from_slice(&1u16.to_le_bytes());
    f.extend_from_slice(&channels.to_le_bytes());
    f.extend_from_slice(&OUT_HZ.to_le_bytes());
    f.extend_from_slice(&(OUT_HZ * 2 * channels as u32).to_le_bytes());
    f.extend_from_slice(&(2 * channels).to_le_bytes());
    f.extend_from_slice(&16u16.to_le_bytes());
    f.extend_from_slice(b"data");
    f.extend_from_slice(&(data.len() as u32).to_le_bytes());
    f.extend_from_slice(&data);
    f
}

/// The three ways a file reaches the mix (decoded up front, decoded while it plays, pushed live) are one
/// interpolator: same samples, same rate ratio (up, down, exact, whole steps), same output down to the frame the voice
/// ends on, looping included. Catches off-by-one at the last / first frame, the priming of a stream, channel
/// skipping and the loop seam.
#[cfg(feature = "wav")]
#[test]
fn pcm_stream_and_live_voices_sound_alike() {
    use alloc::format;
    const N: usize = 1000;
    const BLOCKS: usize = 14;
    for channels in [1u16, 2, 3] {
        let raw = noise(N * channels as usize);
        let wav = wav16(channels, &raw);
        let floats: Vec<f32> = raw.iter().map(|&s| s as f32 / 32768.0).collect();
        for looped in [false, true] {
            for speed in [1.0f32, 0.5, 0.37, 2.5, 3.0] {
                let render = |kind: u8| {
                    let mut rig = Rig::new(2, 2, 2);
                    let file = SoundFile {
                        bytes: wav.clone().into(),
                    };
                    let voice = match kind {
                        0 => pcm(&floats, channels, looped, None),
                        1 => Voice3d::new(file, None, looped, None),
                        _ => {
                            let live = LiveAudio::new(OUT_HZ);
                            live.push(&floats);
                            live.close();
                            Voice3d::live(live)
                        }
                    };
                    let (ctl, spare) = play(&mut rig, voice, 1.0, speed);
                    let (mut out, mut ended) = (Vec::new(), None);
                    for b in 0..BLOCKS {
                        out.extend(rig.block());
                        if ended.is_none() && ctl.finished() {
                            ended = Some(b);
                        }
                        // The update thread's side: a looped stream needs its next pass built after each seam.
                        if let Some(s) = &spare {
                            s.refill();
                        }
                    }
                    (out, ended)
                };
                let (want, want_end) = render(0);
                let mut kinds = vec![1u8];
                if channels == 2 && !looped {
                    kinds.push(2);
                }
                for kind in kinds {
                    let (got, end) = render(kind);
                    let what =
                        format!("kind {kind} channels {channels} looped {looped} speed {speed}");
                    assert_eq!(end, want_end, "ends in the same block: {what}");
                    assert_eq!(got.len(), want.len());
                    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                        assert!((g - w).abs() < 1e-5, "{what}: sample {i}: {g} != {w}");
                    }
                }
                assert!(want.iter().any(|s| s.abs() > 0.1), "the voice made sound");
                assert_eq!(want_end.is_some(), !looped);
            }
        }
    }
}

/// Bookkeeping of the bus: a voice that finished while the grave was full stays in the list but is not mixed again
/// (a non-looped voice does not keep its position when it ends, so a second `mix` would replay its last block); the
/// list never outgrows `cap`; every voice, stopped or played out or paused, is handed back exactly once.
#[test]
fn finished_voices_wait_for_the_grave_and_come_back_once() {
    // Two voices end in one block, the grave holds one.
    let mut rig = Rig::new(4, 4, 1);
    let (a, _) = play(&mut rig, pcm(&[0.5; 100], 1, false, None), 1.0, 1.0);
    let (b, _) = play(&mut rig, pcm(&[0.5; 100], 1, false, None), 1.0, 1.0);
    let out = rig.block();
    for f in 0..BLOCK {
        let want = if f < 100 { 1.0 } else { 0.0 };
        assert_eq!(out[2 * f..2 * f + 2], [want, want], "frame {f}");
    }
    assert!(a.finished() && b.finished());
    assert_eq!(rig.voices(), 1, "one went to the grave, one waits for room");
    assert!(
        rig.block().iter().all(|&s| s == 0.0),
        "the waiting voice is silent"
    );
    let first = rig.grave.pop().expect("a voice came back");
    rig.block();
    let second = rig
        .grave
        .pop()
        .expect("the other follows once there is room");
    assert!(!Arc::ptr_eq(&first.ctl, &second.ctl));
    assert_eq!(rig.voices(), 0);

    // Nine voices through a bus of three, a grave of one drained one voice per block.
    let mut rig = Rig::new(3, 2, 1);
    let mut waiting = Vec::new();
    let mut ctls = Vec::new();
    for i in 0..9usize {
        let voice = match i % 3 {
            0 => pcm(&[0.25; 64], 1, true, None),
            1 => pcm(&vec![0.25; 100 + 700 * i], 1, false, None),
            _ => pcm(&[0.25; 64], 1, true, None),
        };
        let (v, c, _) = make(voice, 1.0, 1.0);
        c.set_paused(i % 3 == 2);
        ctls.push(c);
        waiting.push(v);
    }
    waiting.reverse();
    let mut back = Vec::new();
    for block in 0..400 {
        while let Some(v) = waiting.pop() {
            if let Err(v) = rig.inbox.push(v) {
                waiting.push(v);
                break;
            }
        }
        rig.block();
        assert!(rig.voices() <= 3, "block {block}");
        if block == 30 {
            // The endless voices (looped, some of them paused) are let go.
            for (i, c) in ctls.iter().enumerate() {
                if i % 3 != 1 {
                    c.stop();
                }
            }
        }
        if let Some(v) = rig.grave.pop() {
            back.push(Arc::as_ptr(&v.ctl));
        }
        if back.len() == 9 {
            break;
        }
    }
    assert_eq!(back.len(), 9, "every voice came back");
    back.sort();
    back.dedup();
    assert_eq!(back.len(), 9, "none came back twice");
}

/// The callback's size does not matter (the stream is cut into [`BLOCK`]s and carried over), and what reaches the
/// device is always inside ±1 and finite, however many voices pile up and whatever a file holds.
#[test]
fn pump_is_chunk_size_independent_and_never_leaves_the_range() {
    let stereo: Vec<f32> = noise(777 * 2).iter().map(|&s| s as f32 / 32768.0).collect();
    let mono: Vec<f32> = noise(500).iter().map(|&s| s as f32 / 32768.0).collect();
    let pump = || {
        let mut rig = Rig::new(8, 8, 8);
        play(&mut rig, pcm(&stereo, 2, true, None), 0.8, 0.73);
        let ears = EarGains::default();
        ears.set([0.9, 0.2]);
        play(&mut rig, pcm(&mono, 1, true, Some(ears)), 0.5, 1.31);
        Pump::new(rig.state.clone())
    };
    let mut whole = vec![0.0; 4096];
    pump().fill(&mut whole);
    assert!(whole.iter().any(|s| s.abs() > 0.1));
    let mut pieces = vec![0.0; 4096];
    let mut p = pump();
    let mut at = 0;
    for n in [2, 510, 514, 6, 1024, 2, 1000, 1038] {
        p.fill(&mut pieces[at..at + n]);
        at += n;
    }
    assert_eq!(at, pieces.len());
    assert!(whole == pieces, "output depends on the callback size");

    let loud = |gain: f32, extra: Option<f32>| {
        let mut rig = Rig::new(65, 128, 128);
        for _ in 0..64 {
            play(&mut rig, pcm(&[gain], 1, true, None), 1.0, 1.0);
        }
        if let Some(x) = extra {
            play(&mut rig, pcm(&[x], 1, true, None), 1.0, 1.0);
        }
        let mut out = vec![0.0; 2 * BLOCK + 6];
        Pump::new(rig.state.clone()).fill(&mut out);
        out
    };
    assert!(
        loud(0.5, None).iter().all(|&s| s == 1.0),
        "32.0 clips to 1.0"
    );
    assert!(
        loud(-0.5, None).iter().all(|&s| s == -1.0),
        "-32.0 clips to -1.0"
    );
    for poison in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let out = loud(0.01, Some(poison));
        assert!(
            out.iter().all(|s| s.is_finite() && s.abs() <= 1.0),
            "{poison} leaked"
        );
    }
}

/// A live voice that runs dry holds its place and resumes when frames arrive: whatever the batch sizes, every
/// pushed frame is heard, in order (a stall may repeat the held frame, never skip one), none is left in the queue
/// and the clock a video follows counts exactly the frames taken.
#[test]
fn live_voice_hears_every_frame_in_order_across_underruns() {
    let live = LiveAudio::new(OUT_HZ);
    let mut rig = Rig::new(2, 2, 2);
    let (ctl, _) = play(&mut rig, Voice3d::live(live.clone()), 1.0, 1.0);
    let frame = |k: usize| 1.0 + k as f32 / 1000.0;
    let (mut sent, mut heard) = (0, Vec::new());
    let mut listen = |rig: &Rig| {
        for f in rig.block().chunks(2) {
            if f[0] != 0.0 {
                heard.push(f[0]);
                assert!((f[0] + f[1]).abs() < 1e-5, "channels stay paired: {f:?}");
            }
        }
    };
    for n in [0, 1, 2, 0, 5, 300, 3, 0, 700, 1, 0] {
        for _ in 0..n {
            live.push(&[frame(sent), -frame(sent)]);
            sent += 1;
        }
        listen(&rig);
    }
    live.close();
    for _ in 0..8 {
        listen(&rig);
    }
    assert!(ctl.finished(), "closed and drained");
    assert_eq!(live.played(), sent as f32 / OUT_HZ as f32);
    heard.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    assert_eq!(heard.len(), sent, "a frame was skipped or invented");
    for (k, h) in heard.iter().enumerate() {
        assert!((h - frame(k)).abs() < 1e-5, "frame {k} heard as {h}");
    }
}
