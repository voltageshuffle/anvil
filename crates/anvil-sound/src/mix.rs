//! The mixer core: every [`Voice3d`] a game starts is summed in blocks of [`BLOCK`] frames on the audio thread
//! ([`BusState`]), and an output stream (`output`) on the selected device plays that one stereo stream at
//! [`OUT_HZ`] ([`open_output`], through the [`Pump`]). The game thread and the audio thread meet in [`VoiceCtl`]
//! (volume, pause, stop and finished flags), [`EarGains`] (a 3D voice's two ear gains), the voice inbox and grave
//! ([`ring`](crate::ring)) and the looped streams' [`Spare`] decoders.
//!
//! WAVs are played from memory ([`Pcm`]); `.ogg` files and big WAVs are decoded while they play (`Stream`), a
//! looped one's next pass from a decoder built on the game thread ([`Spare`]). Note: the pitch / rate conversion is
//! linear interpolation. 2D voices (`ears` None) pass through without ear gains.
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

/// The two ears' gains of one playing 3D voice (distance gain × pan, `Listener::gains`), shared with the mixing
/// thread; they scale the voice's clamped volume.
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
                src: Src::Live(LiveSrc::new(live.0)),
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
                        cur: [0.0; 2],
                        next: [0.0; 2],
                        at: 0.0,
                        primed: false,
                        last: false,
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

/// A looped stream's decoder for its next pass: built on the game thread (`Spare::refill`, run by the game), never on the audio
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

/// The game's mixer: every voice summed in blocks of [`BLOCK`] frames into one endless stereo span at the device's
/// rate ([`OUT_HZ`]). Shared behind a mutex so a device switch (a device switch) keeps the voices. The audio thread never
/// allocates or frees: new voices arrive through `inbox`, finished ones leave through `grave` to be dropped by the
/// game thread (the game).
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
                for (d, v) in self.out.iter_mut().zip(s.out.iter()) {
                    // max/min, not clamp: a NaN sample becomes -1.0 instead of reaching the device.
                    #[allow(clippy::manual_clamp)]
                    {
                        *d = v.max(-1.0).min(1.0);
                    }
                }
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
            Src::Stream(s) => s.mix(self.channels, self.step, self.looped, out, ramp),
            Src::Live(l) => l.mix(self.step, out, ramp),
        }
    }
}

/// Interleaved stereo samples the game pushes while a voice plays them (the video's soundtrack, decoded as the
/// file is read): a live voice. The voice ends once [`LiveAudio::close`] was called and the queue ran dry; an
/// empty queue before that is silence that holds the position. [`LiveAudio::played`] is the clock a video follows
/// (`SoundManager::GetExternalStreamTime`): it only advances while the voice is mixed, so the game's pause stops it.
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
        self.0.closed.store(true, Ordering::Relaxed);
    }

    pub fn played(&self) -> f32 {
        self.0.pulled.load(Ordering::Relaxed) as f32 / self.0.rate as f32
    }
}

/// A [`LiveAudio`] voice: `Stream::mix`'s interpolation over the queue.
pub struct LiveSrc {
    live: Arc<Live>,
    cur: [f32; 2],
    next: [f32; 2],
    at: f64,
    /// Frames loaded into `cur` / `next` (0 to 2).
    have: u8,
    last: bool,
}

enum Pulled {
    Frame([f32; 2]),
    Wait,
    End,
}

impl LiveSrc {
    fn new(live: Arc<Live>) -> Self {
        LiveSrc {
            live,
            cur: [0.0; 2],
            next: [0.0; 2],
            at: 0.0,
            have: 0,
            last: false,
        }
    }

    /// The queue's next frame; `q` is the locked [`Live::queue`].
    fn pull(live: &Live, q: &mut alloc::collections::VecDeque<f32>) -> Pulled {
        match (q.pop_front(), q.pop_front()) {
            (Some(l), Some(r)) => {
                live.pulled.fetch_add(1, Ordering::Relaxed);
                Pulled::Frame([l, r])
            }
            _ if live.closed.load(Ordering::Relaxed) => Pulled::End,
            // A lone sample (the decoder pushes whole frames) stays unplayed.
            _ => Pulled::Wait,
        }
    }

    /// The queue is locked for the whole block, not per frame.
    fn mix(&mut self, step: f64, out: &mut [f32], ramp: Ramp) -> bool {
        let live = &*self.live;
        let mut q = live.queue.lock();
        let [mut gl, mut gr] = ramp.gain;
        let [dl, dr] = ramp.step;
        let mut f = 0;
        while f < out.len() {
            if self.have < 2 {
                match Self::pull(live, &mut q) {
                    Pulled::Frame(fr) => {
                        self.cur = self.next;
                        self.next = fr;
                        self.have += 1;
                        continue;
                    }
                    Pulled::Wait => return true,
                    Pulled::End => return false,
                }
            }
            let t = self.at as f32;
            gl += dl;
            gr += dr;
            out[f] += (self.cur[0] + (self.next[0] - self.cur[0]) * t) * gl;
            out[f + 1] += (self.cur[1] + (self.next[1] - self.cur[1]) * t) * gr;
            f += 2;
            self.at += step;
            while self.at >= 1.0 {
                if self.last {
                    return false;
                }
                match Self::pull(live, &mut q) {
                    Pulled::Frame(fr) => {
                        self.cur = self.next;
                        self.next = fr;
                        self.at -= 1.0;
                    }
                    Pulled::Wait => {
                        // Hold the last frame until the decoder catches up.
                        self.at = 1.0;
                        return true;
                    }
                    Pulled::End => {
                        self.cur = self.next;
                        self.last = true;
                        self.at -= 1.0;
                    }
                }
            }
        }
        true
    }
}

/// A block's left / right gains: `gain` before the first frame, + `step` each frame.
#[derive(Clone, Copy)]
struct Ramp {
    gain: [f32; 2],
    step: [f32; 2],
}

/// Adds decoded samples to `out` from frame position `at`, `step` frames per output frame, linearly interpolated;
/// false once a file that does not loop ended.
fn mix_pcm(
    s: &[f32],
    channels: usize,
    at: &mut f64,
    step: f64,
    looped: bool,
    out: &mut [f32],
    ramp: Ramp,
) -> bool {
    let frames = s.len() / channels;
    if frames == 0 {
        return false;
    }
    let len = frames as f64;
    let [mut gl, mut gr] = ramp.gain;
    let [dl, dr] = ramp.step;
    let mut pos = *at;
    let mut f = 0;
    while f < out.len() {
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
        if pos >= len {
            if !looped {
                return false;
            }
            pos %= len;
        }
    }
    *at = pos;
    true
}

/// A file decoded while it plays (`.ogg`, big WAVs): two frames kept for the interpolation, `at` the position between
/// them.
struct Stream {
    dec: Decoder,
    spare: Option<Arc<Spare>>,
    cur: [f32; 2],
    next: [f32; 2],
    at: f64,
    primed: bool,
    /// `next` is past the file's end (a stream that does not loop).
    last: bool,
}

impl Stream {
    /// The file's next frame (its first two channels; a mono one on both). A looped stream at its end swaps in the
    /// [`Spare`] decoder and goes on from the start; silence while the spare is not ready yet.
    fn frame(&mut self, channels: usize, looped: bool) -> Option<[f32; 2]> {
        let mut l = self.dec.next();
        if l.is_none() && looped {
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
                return Some([0.0; 2]);
            }
            l = self.dec.next();
        }
        let l = l?;
        let r = if channels > 1 {
            self.dec.next().unwrap_or(l)
        } else {
            l
        };
        for _ in 2..channels {
            self.dec.next();
        }
        Some([l, r])
    }

    fn advance(&mut self, channels: usize, looped: bool) {
        self.cur = self.next;
        match self.frame(channels, looped) {
            Some(f) => self.next = f,
            None => self.last = true,
        }
    }

    /// [`mix_pcm`] for a stream.
    fn mix(
        &mut self,
        channels: usize,
        step: f64,
        looped: bool,
        out: &mut [f32],
        ramp: Ramp,
    ) -> bool {
        if !self.primed {
            self.primed = true;
            let Some(f) = self.frame(channels, looped) else {
                return false;
            };
            self.next = f;
            self.advance(channels, looped);
        }
        let [mut gl, mut gr] = ramp.gain;
        let [dl, dr] = ramp.step;
        let mut f = 0;
        while f < out.len() {
            let t = self.at as f32;
            gl += dl;
            gr += dr;
            out[f] += (self.cur[0] + (self.next[0] - self.cur[0]) * t) * gl;
            out[f + 1] += (self.cur[1] + (self.next[1] - self.cur[1]) * t) * gr;
            f += 2;
            self.at += step;
            while self.at >= 1.0 {
                self.at -= 1.0;
                if self.last {
                    return false;
                }
                self.advance(channels, looped);
            }
        }
        true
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
