//! The mixer core: every [`Voice3d`] a game starts is summed in blocks of [`BLOCK`] frames on the audio thread
//! ([`BusState`]), and an output stream (`output`) on the selected device plays that one stereo stream at
//! [`OUT_HZ`] ([`open_output`], through the [`Pump`]). The update thread and the audio thread meet in [`VoiceCtl`]
//! (volume, pause, stop and finished flags), [`EarGains`] (a 3D voice's two ear gains), the voice inbox and grave
//! ([`ring`](crate::ring)) and the looped streams' [`Spare`] decoders.
//!
//! WAVs are played from memory ([`Pcm`]); `.ogg` files and big WAVs are decoded while they play (`Stream`), a
//! looped one's next pass from a decoder built on the update thread ([`Spare`]). Pitch / rate conversion is linear
//! interpolation, one AVX2 kernel (`simd`) for all three kinds of voice: a stream and a live voice stage a few
//! decoded stereo frames ahead and interpolate over them like a file in memory. 2D voices (`ears` None) pass
//! through without ear gains.
use crate::decode::{Decoder, SoundFile};
use crate::output::{self, OUT_HZ};
use crate::ring::{Rx, Tx};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use anvil_platform::sync::Mutex;
use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

mod simd;

/// The two ears' gains of one playing 3D voice (distance gain × pan), shared with the mixing thread; they scale
/// the voice's volume.
#[derive(Clone, Default)]
pub struct EarGains(Arc<[AtomicU32; 2]>);

impl EarGains {
    pub fn set(&self, g: [f32; 2]) {
        self.0[0].store(g[0].to_bits(), Ordering::Relaxed);
        self.0[1].store(g[1].to_bits(), Ordering::Relaxed);
    }

    fn get(&self) -> [f32; 2] {
        [
            f32::from_bits(self.0[0].load(Ordering::Relaxed)),
            f32::from_bits(self.0[1].load(Ordering::Relaxed)),
        ]
    }
}

#[derive(Clone)]
pub struct Pcm {
    pub samples: Arc<[f32]>,
    pub channels: u16,
    pub rate: u32,
}

/// One file to play: a mono one heard in 3D (`ears` Some), or a 2D one (music, ambient loops, stereo files: `ears`
/// None, the samples pass through). `looped` repeats the file inside the voice.
pub struct Voice3d {
    file: SoundFile,
    pcm: Option<Pcm>,
    looped: bool,
    ears: Option<EarGains>,
    /// Samples the game pushes as it makes them ([`LiveAudio`]); the other fields are then unused.
    live: Option<LiveAudio>,
}

impl Voice3d {
    pub fn new(file: SoundFile, pcm: Option<Pcm>, looped: bool, ears: Option<EarGains>) -> Self {
        Voice3d {
            file,
            pcm,
            looped,
            ears,
            live: None,
        }
    }

    /// A voice of pushed samples: no file, never looped, no ear gains.
    pub fn live(live: LiveAudio) -> Self {
        Voice3d {
            file: SoundFile {
                bytes: Arc::from([]),
            },
            pcm: None,
            looped: false,
            ears: None,
            live: Some(live),
        }
    }

    /// The mixer's side of the voice, played at `speed` (the file's rate × `speed`; the mixer divides by its own rate
    /// when it takes the voice, `BusState::mix_block`); a looped stream also gets the decoder of its next pass
    /// ([`Spare`]).
    pub fn start(self, ctl: Arc<VoiceCtl>, speed: f32) -> Option<(BusVoice, Option<Arc<Spare>>)> {
        if let Some(live) = self.live {
            let rate = live.0.rate;
            let voice = BusVoice {
                ctl,
                src: Src::Live(LiveSrc::new(live.0, speed)),
                channels: 2,
                step: rate as f64 * speed as f64,
                looped: false,
                ears: None,
                gain: None,
            };
            return Some((voice, None));
        }
        let mut spare = None;
        let (src, channels, rate) = match self.pcm {
            Some(p) => (
                Src::Pcm {
                    samples: p.samples,
                    at: 0.0,
                },
                p.channels,
                p.rate,
            ),
            None => {
                let dec = self.file.decoder()?;
                let (channels, rate) = (dec.channels(), dec.rate());
                if self.looped {
                    spare = Some(Arc::new(Spare {
                        slot: Mutex::new(Some(self.file.decoder()?)),
                        fresh: AtomicBool::new(true),
                        file: self.file,
                    }));
                }
                (
                    Src::Stream(Box::new(Stream {
                        dec,
                        spare: spare.clone(),
                        buf: Vec::with_capacity(stage_cap(rate, speed)),
                        pos: 0.0,
                        eof: false,
                    })),
                    channels,
                    rate,
                )
            }
        };
        let voice = BusVoice {
            ctl,
            src,
            channels: channels.max(1) as usize,
            step: rate as f64 * speed as f64,
            looped: self.looped,
            ears: self.ears,
            gain: None,
        };
        Some((voice, spare))
    }
}

/// A looped stream's decoder for its next pass: built on the update thread (`Spare::refill`), never on the audio
/// thread, and swapped in by the mixer at the loop's seam. After the swap the slot holds the spent decoder until the
/// refill drops it.
pub struct Spare {
    file: SoundFile,
    slot: Mutex<Option<Decoder>>,
    /// The slot holds an unused decoder.
    fresh: AtomicBool,
}

impl Spare {
    /// Builds a fresh next-pass decoder if the mixer used the last one (off the audio thread; the spent one is
    /// dropped here).
    pub fn refill(&self) {
        if self.fresh.load(Ordering::Acquire) {
            return;
        }
        let Some(dec) = self.file.decoder() else {
            return;
        };
        let mut slot = self.slot.lock();
        *slot = Some(dec);
        self.fresh.store(true, Ordering::Release);
    }
}

/// What the game sets of a playing voice and what the mixer reports back.
pub struct VoiceCtl {
    /// Linear gain (f32 bits).
    volume: AtomicU32,
    paused: AtomicBool,
    /// Set when the game drops the voice handle: the mixer lets it go.
    stopped: AtomicBool,
    done: AtomicBool,
}

impl Default for VoiceCtl {
    /// Paused at zero volume until the game starts it.
    fn default() -> Self {
        VoiceCtl {
            volume: AtomicU32::new(0),
            paused: AtomicBool::new(true),
            stopped: AtomicBool::new(false),
            done: AtomicBool::new(false),
        }
    }
}

impl VoiceCtl {
    /// Linear gain.
    pub fn set_volume(&self, v: f32) {
        self.volume.store(v.to_bits(), Ordering::Relaxed);
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Relaxed);
    }

    /// The mixer is done with the voice (its file ended or it was stopped).
    pub fn finished(&self) -> bool {
        self.done.load(Ordering::Relaxed)
    }

    /// Ends the voice without the mixer having taken it (it could not be queued).
    pub fn finish(&self) {
        self.done.store(true, Ordering::Relaxed);
    }

    /// The game let the voice go: the mixer drops it.
    pub fn stop(&self) {
        self.stopped.store(true, Ordering::Relaxed);
    }
}

/// Frames mixed at a time (5.8 ms at 44.1 kHz); a voice's volume and pan changes ramp across one.
pub const BLOCK: usize = 256;

/// The mixer: every voice summed in blocks of [`BLOCK`] frames into one endless stereo span at the device's
/// rate ([`OUT_HZ`]). Shared behind a mutex so a device switch keeps the voices. The audio thread never allocates or
/// frees: new voices arrive through `inbox`, finished ones leave through `grave` to be dropped by the update thread.
pub struct BusState {
    inbox: Rx<BusVoice>,
    grave: Tx<BusVoice>,
    voices: Vec<BusVoice>,
    /// The most voices mixed at once; the rest waits in the inbox.
    cap: usize,
    /// The current block, interleaved stereo; the [`Pump`] copies it out one block at a time.
    out: Box<[f32]>,
}

impl BusState {
    pub fn new(inbox: Rx<BusVoice>, grave: Tx<BusVoice>, cap: usize) -> BusState {
        BusState {
            inbox,
            grave,
            voices: Vec::with_capacity(cap),
            cap,
            out: vec![0.0; BLOCK * 2].into_boxed_slice(),
        }
    }

    fn mix_block(&mut self) {
        let BusState {
            inbox,
            grave,
            voices,
            cap,
            out,
        } = self;
        // The voice list never grows past its capacity; the rest waits in the inbox.
        while voices.len() < *cap
            && let Some(mut v) = inbox.pop()
        {
            v.step /= OUT_HZ as f64;
            voices.push(v);
        }
        out.fill(0.0);
        // Order does not matter (a sum). A finished voice waits for room in `grave`.
        let mut i = 0;
        while i < voices.len() {
            let v = &mut voices[i];
            if !v.ctl.done.load(Ordering::Relaxed) && !v.mix(out) {
                v.ctl.done.store(true, Ordering::Relaxed);
            }
            if v.ctl.done.load(Ordering::Relaxed) && grave.has_room() {
                let pushed = grave.push(voices.swap_remove(i)).is_ok();
                debug_assert!(pushed);
            } else {
                i += 1;
            }
        }
    }
}

/// The output callback's side of the mixer: one [`BLOCK`]-frame span at a time out of the shared [`BusState`],
/// written to the stereo stream.
pub struct Pump {
    state: Arc<Mutex<BusState>>,
    out: Box<[f32]>,
    at: usize,
}

impl Pump {
    pub fn new(state: Arc<Mutex<BusState>>) -> Pump {
        Pump {
            state,
            out: vec![0.0; BLOCK * 2].into_boxed_slice(),
            at: BLOCK * 2,
        }
    }

    pub fn fill(&mut self, out: &mut [f32]) {
        let mut done = 0;
        while done < out.len() {
            if self.at == self.out.len() {
                let mut s = self.state.lock();
                s.mix_block();
                if out.len() - done >= BLOCK * 2 {
                    // A whole block goes straight to the device's buffer.
                    simd::clamp_into(&s.out, &mut out[done..done + BLOCK * 2]);
                    done += BLOCK * 2;
                    continue;
                }
                simd::clamp_into(&s.out, &mut self.out);
                self.at = 0;
            }
            let n = (out.len() - done).min(self.out.len() - self.at);
            out[done..done + n].copy_from_slice(&self.out[self.at..self.at + n]);
            self.at += n;
            done += n;
        }
    }
}

pub struct BusVoice {
    ctl: Arc<VoiceCtl>,
    src: Src,
    /// The file's channels; a mono file feeds both sides, a wider one its first two.
    channels: usize,
    /// File frames per output frame: the file's rate × speed / the mixer's (file frames per second while the voice
    /// waits in the inbox: [`BusState::mix_block`] divides by [`OUT_HZ`] when it takes the voice).
    step: f64,
    looped: bool,
    ears: Option<EarGains>,
    /// The gains the last block ended at (the ramp's start).
    gain: Option<[f32; 2]>,
}

enum Src {
    /// A decoded WAV; `at` is the position in frames.
    Pcm {
        samples: Arc<[f32]>,
        at: f64,
    },
    Stream(Box<Stream>),
    Live(LiveSrc),
}

impl BusVoice {
    /// Adds this voice's next block to `out` (interleaved stereo), its gains ramping from the last block's to the
    /// current volume × ears; false once the file ended or the game let the voice go.
    fn mix(&mut self, out: &mut [f32]) -> bool {
        if self.ctl.stopped.load(Ordering::Relaxed) {
            return false;
        }
        if self.ctl.paused.load(Ordering::Relaxed) {
            return true;
        }
        let vol = f32::from_bits(self.ctl.volume.load(Ordering::Relaxed));
        let to = match &self.ears {
            Some(e) => {
                let [l, r] = e.get();
                [l * vol, r * vol]
            }
            None => [vol, vol],
        };
        let from = self.gain.replace(to).unwrap_or(to);
        let n = (out.len() / 2) as f32;
        let ramp = Ramp {
            gain: from,
            step: [(to[0] - from[0]) / n, (to[1] - from[1]) / n],
        };
        match &mut self.src {
            Src::Pcm { samples, at } => mix_pcm(
                samples,
                self.channels,
                at,
                self.step,
                self.looped,
                out,
                ramp,
            ),
            Src::Stream(s) => s.mix(self.step, self.looped, out, ramp),
            Src::Live(l) => l.mix(self.step, out, ramp),
        }
    }
}

/// Interleaved stereo samples the game pushes while a voice plays them (e.g. a video's soundtrack, decoded as the
/// file is read): a live voice. The voice ends once [`LiveAudio::close`] was called and the queue ran dry; an
/// empty queue before that is silence that holds the position. [`LiveAudio::played`] is the clock a video follows:
/// it only advances while the voice is mixed, so pausing the voice stops it.
#[derive(Clone)]
pub struct LiveAudio(Arc<Live>);

struct Live {
    queue: Mutex<alloc::collections::VecDeque<f32>>,
    closed: AtomicBool,
    /// Frames taken from the queue.
    pulled: core::sync::atomic::AtomicU64,
    rate: u32,
}

impl LiveAudio {
    pub fn new(rate: u32) -> Self {
        LiveAudio(Arc::new(Live {
            queue: Mutex::new(Default::default()),
            closed: AtomicBool::new(false),
            pulled: Default::default(),
            rate,
        }))
    }

    pub fn push(&self, samples: &[f32]) {
        self.0.queue.lock().extend(samples);
    }

    pub fn close(&self) {
        self.0.closed.store(true, Ordering::Release);
    }

    pub fn played(&self) -> f32 {
        self.0.pulled.load(Ordering::Relaxed) as f32 / self.0.rate as f32
    }
}

/// A [`LiveAudio`] voice: the queue's frames staged in `buf` and interpolated like a file in memory.
pub struct LiveSrc {
    live: Arc<Live>,
    /// Interleaved stereo frames taken from the queue and not yet passed; `pos` is the position in them.
    buf: Vec<f32>,
    pos: f64,
    /// The queue was closed and drained: `buf` is the end of the file.
    eof: bool,
}

impl LiveSrc {
    fn new(live: Arc<Live>, speed: f32) -> Self {
        LiveSrc {
            buf: Vec::with_capacity(stage_cap(live.rate, speed)),
            live,
            pos: 0.0,
            eof: false,
        }
    }

    /// The queue is locked once per block. Frames the queue cannot give yet stall the voice (silence for the rest
    /// of the block, the position held); frames are never skipped.
    fn mix(&mut self, step: f64, out: &mut [f32], ramp: Ramp) -> bool {
        let live = &*self.live;
        let n = out.len() / 2;
        // The block reads frames up to floor(pos + n step) + 1.
        let need = (self.pos + n as f64 * step) as usize + 2;
        if !self.eof {
            // Read before the queue: everything pushed before `close` is then in it.
            let closed = live.closed.load(Ordering::Acquire);
            let mut q = live.queue.lock();
            let have = self.buf.len() / 2;
            let take = (q.len() / 2).min(need.saturating_sub(have)) * 2;
            if take > 0 {
                let (a, b) = q.as_slices();
                let first = take.min(a.len());
                self.buf.extend_from_slice(&a[..first]);
                self.buf.extend_from_slice(&b[..take - first]);
                q.drain(..take);
            }
            // A lone sample (the decoder pushes whole frames) is dropped at the end.
            if closed && q.len() < 2 {
                q.clear();
                self.eof = true;
            }
        }
        let frames = self.buf.len() / 2;
        let alive = if self.eof {
            interp(
                &self.buf,
                2,
                frames,
                &mut self.pos,
                step,
                false,
                true,
                out,
                ramp,
            )
        } else {
            // Output frames whose two taps are both there.
            let ready = (frames.saturating_sub(1) as f64 - self.pos) / step;
            let whole = ready as usize;
            let m = (whole + (ready > whole as f64) as usize).min(n);
            m == 0
                || interp(
                    &self.buf,
                    2,
                    frames,
                    &mut self.pos,
                    step,
                    false,
                    false,
                    &mut out[..2 * m],
                    ramp,
                )
        };
        let passed = if alive {
            (self.pos as usize).min(frames)
        } else {
            frames
        };
        live.pulled.fetch_add(passed as u64, Ordering::Relaxed);
        if alive {
            self.buf.drain(..2 * passed);
            self.pos -= passed as f64;
        }
        alive
    }
}

/// A block's left / right gains: `gain` before the first frame, + `step` each frame.
#[derive(Clone, Copy)]
struct Ramp {
    gain: [f32; 2],
    step: [f32; 2],
}

/// Adds frames of `s` (`frames` of `channels` interleaved samples; a mono file feeds both sides, a wider one its
/// first two) to `out` from frame position `at`, `step` frames per output frame, linearly interpolated, the gains
/// ramping; false once a file that does not loop ended (`ends`; the caller of a file that goes on, and whose
/// frames are all in range, passes false). The unrolled chunks (`simd`) take the stretches where
/// both taps of 8 frames are inside the file; the end and the loop seam go through the scalar frame below.
fn interp(
    s: &[f32],
    channels: usize,
    frames: usize,
    at: &mut f64,
    step: f64,
    looped: bool,
    ends: bool,
    out: &mut [f32],
    ramp: Ramp,
) -> bool {
    if frames == 0 {
        return false;
    }
    debug_assert!(s.len() >= frames * channels);
    let len = frames as f64;
    let [mut gl, mut gr] = ramp.gain;
    let [dl, dr] = ramp.step;
    let mut pos = *at;
    let mut f = 0;
    while f < out.len() {
        let room = (out.len() - f) / 16;
        // Frames k < x have floor(pos + k step) + 1 inside the file.
        let safe = (((frames - 1) as f64 - pos) / step) as usize;
        let chunks = room.min(safe / 8);
        if chunks > 0 {
            simd::interp(
                s,
                channels,
                pos,
                step,
                chunks,
                &mut out[f..],
                gl,
                gr,
                dl,
                dr,
            );
            let n = (chunks * 8) as f32;
            gl += dl * n;
            gr += dr * n;
            pos += step * (chunks * 8) as f64;
            f += 16 * chunks;
        } else {
            let i = pos as usize;
            let t = (pos - i as f64) as f32;
            let j = if i + 1 < frames {
                i + 1
            } else if looped {
                0
            } else {
                i
            };
            let (a, b) = (i * channels, j * channels);
            let (la, lb) = (s[a], s[b]);
            let l = la + (lb - la) * t;
            let r = if channels > 1 {
                let (ra, rb) = (s[a + 1], s[b + 1]);
                ra + (rb - ra) * t
            } else {
                l
            };
            gl += dl;
            gr += dr;
            out[f] += l * gl;
            out[f + 1] += r * gr;
            f += 2;
            pos += step;
        }
        if pos >= len {
            if looped {
                pos -= len;
                if pos >= len {
                    pos %= len;
                }
            } else if ends {
                return false;
            }
        }
    }
    *at = pos;
    true
}

/// Adds decoded samples to `out` from frame position `at`: [`interp`] over a file in memory.
fn mix_pcm(
    s: &[f32],
    channels: usize,
    at: &mut f64,
    step: f64,
    looped: bool,
    out: &mut [f32],
    ramp: Ramp,
) -> bool {
    interp(
        s,
        channels,
        s.len() / channels,
        at,
        step,
        looped,
        true,
        out,
        ramp,
    )
}

/// A file decoded while it plays (`.ogg`, big WAVs): decoded stereo frames staged in `buf` a block ahead and
/// interpolated like a file in memory.
struct Stream {
    dec: Decoder,
    spare: Option<Arc<Spare>>,
    /// Interleaved stereo frames decoded and not yet passed (the file's first two channels; a mono one on both);
    /// `pos` is the position in them.
    buf: Vec<f32>,
    pos: f64,
    /// The decoder ran out and the stream does not loop: `buf` is the end of the file.
    eof: bool,
}

impl Stream {
    /// Decodes until `buf` holds `need` frames. A looped stream at its end swaps in the [`Spare`] decoder and goes
    /// on from the start; silence while the spare is not ready yet. A stream that does not loop ends.
    fn fill(&mut self, looped: bool, need: usize) {
        while self.buf.len() < 2 * need {
            let at = self.buf.len();
            self.buf.resize(2 * need, 0.0);
            let got = self.dec.read_stereo(&mut self.buf[at..]);
            self.buf.truncate(at + 2 * got);
            if at + 2 * got == 2 * need {
                break;
            }
            // The decoder is out of frames.
            if !looped {
                self.eof = true;
                break;
            }
            let swapped = self.spare.as_ref().is_some_and(|sp| {
                if !sp.fresh.load(Ordering::Acquire) {
                    return false;
                }
                let Some(mut slot) = sp.slot.try_lock() else {
                    return false;
                };
                let Some(d) = slot.as_mut() else {
                    return false;
                };
                core::mem::swap(&mut self.dec, d);
                sp.fresh.store(false, Ordering::Release);
                true
            });
            if !swapped {
                self.buf.resize(2 * need, 0.0);
            }
        }
    }

    /// [`mix_pcm`] for a stream.
    fn mix(&mut self, step: f64, looped: bool, out: &mut [f32], ramp: Ramp) -> bool {
        let n = out.len() / 2;
        // The block reads frames up to floor(pos + n step) + 1; the stream only ends at the decoder's end.
        let need = (self.pos + n as f64 * step) as usize + 2;
        if !self.eof {
            self.fill(looped, need);
        }
        let frames = self.buf.len() / 2;
        let alive = interp(
            &self.buf,
            2,
            frames,
            &mut self.pos,
            step,
            false,
            true,
            out,
            ramp,
        );
        if alive {
            let passed = (self.pos as usize).min(frames);
            self.buf.drain(..2 * passed);
            self.pos -= passed as f64;
        }
        alive
    }
}

/// An output on `device` (None = the system default) mixing from `state`.
pub fn open_output(
    app_name: &CStr,
    device: Option<&str>,
    state: &Arc<Mutex<BusState>>,
) -> Option<output::Output> {
    let mut pump = Pump::new(state.clone());
    output::open(app_name, device, Box::new(move |out| pump.fill(out)))
}

#[cfg(test)]
mod tests;

/// The largest staging a block asks for: twice the source frames one [`BLOCK`] consumes at `speed`.
fn stage_cap(rate: u32, speed: f32) -> usize {
    let frames = BLOCK as f64 * rate as f64 * speed as f64 / OUT_HZ as f64;
    2 * (anvil_platform::math::Float::ceil(frames) as usize + 4)
}
