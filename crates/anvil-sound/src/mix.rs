//! The mixer core: every [`Voice3d`] a game starts is summed in blocks of [`BLOCK`] frames on the audio thread
//! ([`BusState`]), and an output stream (`output`) on the selected device plays that one stereo stream at
//! [`OUT_HZ`] ([`Playback`], through the [`Pump`]). The update thread and the audio thread meet in [`VoiceCtl`]
//! (volume, pause, stop and finished flags), [`EarGains`] (a 3D voice's two ear gains) and the voice inbox and
//! grave ([`ring`](crate::ring)).
//!
//! WAVs are played from memory ([`Pcm`]); big WAVs are decoded while they play on the audio thread (`Stream`,
//! rewound in place at a loop seam); `.ogg` files are decoded by one producer thread per bus ([`VoiceStarter`])
//! into a ring the mixer drains. Pitch / rate conversion is linear interpolation, one AVX2 kernel (`simd`) for
//! all kinds of voice: a streamed, queued or live voice stages a few decoded stereo frames ahead and interpolates
//! over them like a file in memory. 2D voices (`ears` None) pass through without ear gains.
use crate::decode::{Decoder, SoundFile};
use crate::output::{self, OUT_HZ};
use crate::ring::{Rx, Tx, channel};
use alloc::boxed::Box;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::ffi::CStr;
use core::ptr::NonNull;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

mod simd;
#[cfg(feature = "vorbis")]
mod vorbis;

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

/// Staged sources (streams, queues) read at most this many source frames per output frame; the staging buffer is
/// sized for it up front.
const MAX_STAGED_STEP: f64 = 16.0;

/// Source frames per output frame for a source of `rate` played at `speed`; `None` for a zero rate, a speed that is
/// not positive and finite, or (`staged`) a step the staging buffer is not sized for.
fn playback_step(rate: u32, speed: f32, staged: bool) -> Option<f64> {
    let step = rate as f64 * speed as f64 / OUT_HZ as f64;
    (step.is_finite() && step > 0.0 && !(staged && step > MAX_STAGED_STEP)).then_some(step)
}

/// The staging capacity in samples: two channels of the frames one block (plus its second tap) reads at `step`,
/// and slack for a cursor that overshot after an underrun.
fn stage_cap(step: f64) -> usize {
    2 * (anvil_platform::math::Float::ceil((BLOCK + 1) as f64 * step) as usize + 4)
}

/// One file to play: a mono one heard in 3D (`ears` Some), or a 2D one (music, ambient loops, stereo files: `ears`
/// None, the samples pass through). `looped` repeats the file inside the voice.
pub struct Voice3d {
    file: SoundFile,
    pcm: Option<Pcm>,
    looped: bool,
    ears: Option<EarGains>,
    /// Samples the game pushes as it makes them ([`LiveAudio`]); the other fields are then unused.
    live: Option<LiveInput>,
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
    pub fn live(input: LiveInput) -> Self {
        Voice3d {
            file: SoundFile {
                bytes: Arc::from([]),
            },
            pcm: None,
            looped: false,
            ears: None,
            live: Some(input),
        }
    }

    /// The mixer's side of the voice, played at `speed` (the file's rate × `speed`, divided by the mixer's rate).
    /// `None` when the voice cannot be admitted: no decoder, a zero rate, a speed that is not positive and finite,
    /// a streamed step above 16 source frames per output frame, or a Vorbis file with no frames or whose decode
    /// thread cannot start.
    ///
    /// A Vorbis file is decoded on the `starter`'s thread: the call parses the headers here, then waits (the
    /// update thread, never the mixer) until the decoder has queued about 0.34 s of audio or the whole clip.
    pub fn start(
        self,
        starter: &mut VoiceStarter,
        ctl: Arc<VoiceCtl>,
        speed: f32,
    ) -> Option<BusVoice> {
        #[cfg(not(feature = "vorbis"))]
        let _ = &starter;
        if let Some(live) = self.live {
            let step = playback_step(live.state.rate, speed, true)?;
            return Some(BusVoice {
                ctl,
                src: Src::Live(LiveSrc {
                    q: QueuedSrc::new(live.rx, step),
                    state: live.state,
                }),
                channels: 2,
                step,
                looped: false,
                ears: None,
                gain: None,
            });
        }
        let (src, channels, step) = match self.pcm {
            Some(p) => {
                let step = playback_step(p.rate, speed, false)?;
                (
                    Src::Pcm {
                        samples: p.samples,
                        at: 0.0,
                    },
                    p.channels,
                    step,
                )
            }
            None => {
                let dec = self.file.decoder()?;
                let (channels, rate) = (dec.channels(), dec.rate());
                let step = playback_step(rate, speed, true)?;
                #[cfg(feature = "vorbis")]
                if !dec.is_wav() {
                    let (rx, state) = starter.start_vorbis(dec, self.looped, step)?;
                    return Some(BusVoice {
                        ctl,
                        src: Src::Vorbis(vorbis::VorbisSrc {
                            q: QueuedSrc::new(rx, step),
                            state,
                        }),
                        channels: 2,
                        step,
                        looped: false,
                        ears: self.ears,
                        gain: None,
                    });
                }
                (
                    Src::Stream(Box::new(Stream {
                        dec,
                        buf: Vec::with_capacity(stage_cap(step)),
                        pos: 0.0,
                        eof: false,
                    })),
                    channels,
                    step,
                )
            }
        };
        Some(BusVoice {
            ctl,
            src,
            channels: channels.max(1) as usize,
            step,
            looped: self.looped,
            ears: self.ears,
            gain: None,
        })
    }
}

/// The control side's handle on a bus's Vorbis decode thread; keep one per bus alive across device switches (the
/// thread starts with the first Vorbis voice and joins when the starter drops). Drop the output ([`Playback`])
/// first: voices already queued then simply play out the frames the thread had decoded. A starter with no Vorbis
/// voice has no thread (and builds without the `vorbis` feature have none at all).
pub struct VoiceStarter {
    #[cfg(feature = "vorbis")]
    worker: Option<vorbis::Worker>,
}

impl VoiceStarter {
    pub const fn new() -> Self {
        VoiceStarter {
            #[cfg(feature = "vorbis")]
            worker: None,
        }
    }

    #[cfg(feature = "vorbis")]
    fn start_vorbis(
        &mut self,
        dec: Decoder,
        looped: bool,
        step: f64,
    ) -> Option<(Rx<[f32; 2]>, Arc<vorbis::StreamState>)> {
        vorbis::start(&mut self.worker, dec, looped, step)
    }
}

impl Default for VoiceStarter {
    fn default() -> Self {
        Self::new()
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
/// rate ([`OUT_HZ`]). Owned by the [`Pump`] of a [`Playback`], so a device switch keeps the voices. The audio thread
/// never allocates or frees: new voices arrive through `inbox`, finished ones leave through `grave` to be dropped by the update thread.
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
            && let Some(v) = inbox.pop()
        {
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

/// The output callback's side of the mixer: one [`BLOCK`]-frame span at a time out of its [`BusState`], written to
/// the stereo stream.
pub struct Pump {
    state: BusState,
    out: Box<[f32]>,
    at: usize,
}

impl Pump {
    pub fn new(state: BusState) -> Pump {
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
                self.state.mix_block();
                if out.len() - done >= BLOCK * 2 {
                    // A whole block goes straight to the device's buffer.
                    simd::clamp_into(&self.state.out, &mut out[done..done + BLOCK * 2]);
                    done += BLOCK * 2;
                    continue;
                }
                simd::clamp_into(&self.state.out, &mut self.out);
                self.at = 0;
            }
            let n = (out.len() - done).min(self.out.len() - self.at);
            out[done..done + n].copy_from_slice(&self.out[self.at..self.at + n]);
            self.at += n;
            done += n;
        }
    }
}

/// A [`Pump`] at a stable address: the active output's callback is its only user.
struct PumpSlot(UnsafeCell<Pump>);

/// The output callback's pointer to the [`PumpSlot`] of its [`Playback`].
struct PumpCallback(NonNull<PumpSlot>);

// SAFETY: the callback is moved to the audio thread, which is the only code that touches the slot while the
// output exists; `Playback` stops (and so quiesces) the output before touching or freeing the slot. Not `Sync`.
unsafe impl Send for PumpCallback {}

impl PumpCallback {
    fn fill(&mut self, out: &mut [f32]) {
        // SAFETY: the slot outlives the output (`Playback::drop` / `stop` drop the output first), and this is the
        // only live callback, so this is the only `&mut Pump`.
        unsafe { (*(*self.0.as_ptr()).0.get()).fill(out) }
    }
}

/// The mixer's output: owns the [`Pump`] (and with it the voices) and at most one running output stream on it. A
/// device switch ([`Playback::set_device`]) stops the old stream first, so two callbacks never overlap, and the
/// voices and any buffered samples carry over. Samples already handed to the hardware (or consumed by a failed
/// device's startup) are not regenerated.
pub struct Playback {
    output: Option<output::Output>,
    pump: Box<PumpSlot>,
}

impl Playback {
    /// Idle: no stream until [`Playback::set_device`].
    pub fn new(state: BusState) -> Playback {
        Playback {
            output: None,
            pump: Box::new(PumpSlot(UnsafeCell::new(Pump::new(state)))),
        }
    }

    /// Plays on `device` (None = the system default), replacing any running stream. False (and idle, voices kept)
    /// when no backend could open the device.
    pub fn set_device(&mut self, app_name: &CStr, device: Option<&str>) -> bool {
        self.stop();
        let mut callback = PumpCallback(NonNull::from(&*self.pump));
        self.output = output::open(app_name, device, Box::new(move |out| callback.fill(out)));
        self.output.is_some()
    }

    /// Stops the stream; the callback is not running afterwards.
    pub fn stop(&mut self) {
        self.output = None;
    }
}

impl Drop for Playback {
    fn drop(&mut self) {
        self.stop();
    }
}

pub struct BusVoice {
    ctl: Arc<VoiceCtl>,
    src: Src,
    /// The file's channels; a mono file feeds both sides, a wider one its first two.
    channels: usize,
    /// File frames per output frame: the file's rate × speed / the mixer's ([`playback_step`]).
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
    #[cfg(feature = "vorbis")]
    Vorbis(vorbis::VorbisSrc),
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
            #[cfg(feature = "vorbis")]
            Src::Vorbis(v) => v.mix(self.step, out, ramp),
        }
    }
}

/// Frames the live queue holds.
const LIVE_FRAMES: usize = 16_384;

/// The producer's end of a live voice: interleaved stereo samples the game pushes while the voice ([`LiveInput`],
/// through [`Voice3d::live`]) plays them (e.g. a video's soundtrack, decoded as the file is read). The voice ends
/// once [`LiveAudio::close`] was called (or this end dropped) and the queue ran dry; an empty queue before that is
/// silence that holds the position. [`LiveAudio::played`] is the clock a video follows: it only advances while the
/// voice is mixed, so pausing the voice stops it.
pub struct LiveAudio {
    tx: Tx<[f32; 2]>,
    state: Arc<LiveState>,
}

/// The mixer's end of a live voice ([`Voice3d::live`]).
pub struct LiveInput {
    rx: Rx<[f32; 2]>,
    state: Arc<LiveState>,
}

struct LiveState {
    closed: AtomicBool,
    /// Frames taken from the queue.
    pulled: AtomicU64,
    rate: u32,
}

impl LiveAudio {
    /// A queue of [`LIVE_FRAMES`] frames for a source at `rate` Hz (a zero rate cannot be played).
    pub fn new(rate: u32) -> (LiveAudio, LiveInput) {
        let (tx, rx) = channel(LIVE_FRAMES);
        let state = Arc::new(LiveState {
            closed: AtomicBool::new(false),
            pulled: AtomicU64::new(0),
            rate,
        });
        (
            LiveAudio {
                tx,
                state: state.clone(),
            },
            LiveInput { rx, state },
        )
    }

    /// Queues as many whole frames of interleaved `samples` as fit and returns how many frames it took (the caller
    /// keeps the suffix from sample `2 * taken` and retries later); nothing once closed.
    pub fn push(&mut self, samples: &[f32]) -> usize {
        if self.state.closed.load(Ordering::Relaxed) {
            return 0;
        }
        self.tx.push_stereo(samples)
    }

    /// No more samples: the voice ends when the queue is drained.
    pub fn close(&mut self) {
        self.state.closed.store(true, Ordering::Release);
    }

    pub fn played(&self) -> f32 {
        if self.state.rate == 0 {
            return 0.0;
        }
        self.state.pulled.load(Ordering::Relaxed) as f32 / self.state.rate as f32
    }
}

impl Drop for LiveAudio {
    fn drop(&mut self) {
        self.close();
    }
}

/// A queue's frames staged in `buf` and interpolated like a file in memory: the mixing half shared by live and
/// Vorbis voices.
struct QueuedSrc {
    rx: Rx<[f32; 2]>,
    /// Interleaved stereo frames taken from the queue and not yet passed; `pos` is the position in them.
    buf: Vec<f32>,
    pos: f64,
    /// The queue was closed and drained: `buf` is the end of the file.
    eof: bool,
}

impl QueuedSrc {
    fn new(rx: Rx<[f32; 2]>, step: f64) -> Self {
        QueuedSrc {
            rx,
            buf: Vec::with_capacity(stage_cap(step)),
            pos: 0.0,
            eof: false,
        }
    }

    /// Mixes one block. `closed` is the producer's end flag, read (Acquire) before this call so that everything
    /// pushed before it is in the queue. Frames the queue cannot give yet stall the voice (silence for the rest of
    /// the block, the position held); frames are never skipped. Returns whether the voice goes on and the source
    /// frames passed (consumed).
    fn mix(&mut self, closed: bool, step: f64, out: &mut [f32], ramp: Ramp) -> (bool, usize) {
        let n = out.len() / 2;
        // The block reads frames up to floor(pos + n step) + 1.
        let need = (self.pos + n as f64 * step) as usize + 2;
        if !self.eof {
            let have = self.buf.len() / 2;
            self.rx
                .append_stereo(&mut self.buf, need.saturating_sub(have));
            if closed && self.rx.is_empty() {
                self.eof = true;
            }
        }
        let frames = self.buf.len() / 2;
        let alive = if self.eof {
            // A cursor left beyond the end by an underrun (large steps) means the voice is over.
            self.pos < frames as f64
                && interp(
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
            let m = span(frames.saturating_sub(1), self.pos, step, n);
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
        if alive {
            self.buf.drain(..2 * passed);
            self.pos -= passed as f64;
        }
        (alive, passed)
    }
}

/// A [`LiveInput`] voice.
struct LiveSrc {
    q: QueuedSrc,
    state: Arc<LiveState>,
}

impl LiveSrc {
    fn mix(&mut self, step: f64, out: &mut [f32], ramp: Ramp) -> bool {
        let closed = self.state.closed.load(Ordering::Acquire);
        let (alive, passed) = self.q.mix(closed, step, out, ramp);
        self.state
            .pulled
            .fetch_add(passed as u64, Ordering::Relaxed);
        alive
    }
}

/// A block's left / right gains: `gain` before the first frame, + `step` each frame.
#[derive(Clone, Copy)]
struct Ramp {
    gain: [f32; 2],
    step: [f32; 2],
}

/// How many output frames, at most `max`, read positions `pos + k * step` (k = 0, 1, ..) below `limit` (a frame
/// count), by the very expression the scalar loops index with, so a span counted here is in range when indexed
/// with `pos + k as f64 * step`. Rounding may only undercount (the next span takes the frame).
#[inline]
fn span(limit: usize, pos: f64, step: f64, max: usize) -> usize {
    let lim = limit as f64;
    if pos >= lim {
        return 0;
    }
    let mut n = (anvil_platform::math::Float::ceil((lim - pos) / step) as usize).min(max);
    while n > 0 && pos + (n - 1) as f64 * step >= lim {
        n -= 1;
    }
    n
}

/// What to do at the end of a span.
enum Seam {
    Go,
    /// A file that does not loop ended.
    End,
    /// The cursor passed the frames of a span the caller said is in range: stop and report it.
    Stop,
}

#[inline]
fn seam(pos: &mut f64, len: f64, looped: bool, ends: bool) -> Seam {
    if *pos < len {
        return Seam::Go;
    }
    if looped {
        *pos -= len;
        if *pos >= len {
            *pos %= len;
        }
        Seam::Go
    } else if ends {
        Seam::End
    } else {
        Seam::Stop
    }
}

/// Adds frames of `s` (`frames` of `channels` interleaved samples; a mono file feeds both sides, a wider one its
/// first two) to `out` from frame position `at`, `step` frames per output frame, linearly interpolated, the gains
/// ramping; false once a file that does not loop ended (`ends`; the caller of a file that goes on, and whose
/// frames are all in range, passes false, and gets the advanced cursor back even if it passed `frames`).
///
/// The output is cut into counted spans ([`span`]) so no frame tests for the end: whole-frame steps read each
/// frame once (the last frame needs no second tap); otherwise the interior (both taps inside, the unrolled
/// kernels (`simd`) for its whole groups of 8 frames, a counted scalar tail) and then the frames of the last
/// source frame, which look at the seam (frame 0 of a loop, else the last frame itself).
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
    let total = out.len() / 2;
    let [mut gl, mut gr] = ramp.gain;
    let [dl, dr] = ramp.step;
    let mut pos = *at;
    let mut f = 0;
    let unit = step == 1.0 && pos == (pos as u64) as f64;
    // One output frame from `a` / `b`: the first two channels, a mono file on both sides.
    let put = |out: &mut [f32], f: usize, a: usize, b: usize, t: f32, gl: f32, gr: f32| {
        let (la, lb) = (s[a], s[b]);
        let l = la + (lb - la) * t;
        let r = if channels > 1 {
            let (ra, rb) = (s[a + 1], s[b + 1]);
            ra + (rb - ra) * t
        } else {
            l
        };
        out[2 * f] += l * gl;
        out[2 * f + 1] += r * gr;
    };
    loop {
        match seam(&mut pos, len, looped, ends) {
            Seam::Go => {}
            Seam::End => return false,
            Seam::Stop => break,
        }
        if f >= total {
            break;
        }
        let rem = total - f;
        if unit {
            // Frames i.. of the file, one per output frame.
            let i = pos as usize;
            let n = rem.min(frames - i);
            let chunks = n / 8;
            if chunks > 0 {
                simd::interp(
                    s,
                    channels,
                    pos,
                    step,
                    chunks,
                    &mut out[2 * f..],
                    gl,
                    gr,
                    dl,
                    dr,
                );
                let k = (8 * chunks) as f32;
                gl += dl * k;
                gr += dr * k;
            }
            for k in 8 * chunks..n {
                let a = (i + k) * channels;
                gl += dl;
                gr += dr;
                out[2 * (f + k)] += s[a] * gl;
                out[2 * (f + k) + 1] += s[a + usize::from(channels > 1)] * gr;
            }
            f += n;
            pos += n as f64;
            continue;
        }
        // Interior: both taps inside the file.
        let n = span(frames - 1, pos, step, rem);
        if n > 0 {
            let mut chunks = span(frames.saturating_sub(2), pos, step, n) / 8;
            if chunks > 0 && simd::last_lane(pos, step, chunks) >= f64::from(i32::MAX) {
                chunks = 0;
            }
            // One frame of margin keeps the kernels' own rounding from reaching the second tap's end.
            while chunks > 0 && simd::last_lane(pos, step, chunks) >= (frames - 2) as f64 {
                chunks -= 1;
            }
            if chunks > 0 {
                simd::interp(
                    s,
                    channels,
                    pos,
                    step,
                    chunks,
                    &mut out[2 * f..],
                    gl,
                    gr,
                    dl,
                    dr,
                );
                let k = (8 * chunks) as f32;
                gl += dl * k;
                gr += dr * k;
            }
            for k in 8 * chunks..n {
                let p = pos + k as f64 * step;
                let i = p as usize;
                let t = (p - i as f64) as f32;
                gl += dl;
                gr += dr;
                put(out, f + k, i * channels, (i + 1) * channels, t, gl, gr);
            }
            f += n;
            pos += n as f64 * step;
            continue;
        }
        // The last source frame: its second tap is the seam.
        let n = span(frames, pos, step, rem);
        debug_assert!(n > 0);
        let j = if looped { 0 } else { frames - 1 };
        for k in 0..n {
            let p = pos + k as f64 * step;
            let i = p as usize;
            let t = (p - i as f64) as f32;
            gl += dl;
            gr += dr;
            let b = if i + 1 < frames { i + 1 } else { j } * channels;
            put(out, f + k, i * channels, b, t, gl, gr);
        }
        f += n;
        pos += n as f64 * step;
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

/// A WAV decoded while it plays (big ones): decoded stereo frames staged in `buf` a block ahead and interpolated
/// like a file in memory.
struct Stream {
    dec: Decoder,
    /// Interleaved stereo frames decoded and not yet passed (the file's first two channels; a mono one on both);
    /// `pos` is the position in them.
    buf: Vec<f32>,
    pos: f64,
    /// The decoder ran out and the stream does not loop: `buf` is the end of the file.
    eof: bool,
}

impl Stream {
    /// Decodes until `buf` holds `need` frames. A looped stream at its end rewinds its WAV and goes on from the
    /// start, as often as the block needs; a stream that does not loop ends.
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
            // A parsed WAV holds at least one whole frame, so every pass makes progress.
            self.dec.rewind_wav();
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

#[cfg(test)]
mod tests;
