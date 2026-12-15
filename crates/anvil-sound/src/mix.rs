//! The mixer core: every [`Voice3d`] a game starts is summed in blocks of [`BLOCK`] frames on the audio thread
//! ([`BusState`]), and an output stream (`output`) on the selected device plays that one stereo stream at
//! [`OUT_HZ`] ([`Playback`], through the [`Pump`]). The update thread and the audio thread meet in a voice's slot
//! of the control table (`ctl`: volume, pause, stop and finished flags, a 3D voice's two ear gains, written
//! through its [`VoiceId`]) and in the voice inbox and grave ([`ring`](crate::ring)).
//!
//! WAVs are played from memory (the [`bank`](crate::bank)'s decoded samples); big WAVs are decoded while they play
//! on the audio thread (`Stream`, rewound in place at a loop seam); `.ogg` files are decoded by one producer
//! thread per bus ([`VoiceStarter`]) into a ring the mixer drains. Pitch / rate conversion is linear
//! interpolation, one AVX2 kernel (`simd`) for all kinds of voice: a streamed, queued or live voice stages a few
//! decoded stereo frames ahead and interpolates over them like a file in memory. 2D voices (`ears` None) pass
//! through without ear gains.
//!
//! The audio thread never allocates or frees: a voice leaves the mixer through the grave, and the game thread drops
//! it (releasing its control slot and its hold on the file's bank slot).
use crate::bank::Reader;
use crate::decode::Decoder;
use crate::output::{self, OUT_HZ};
use crate::ring::{Rx, Tx, channel};
use crate::stream::{self, Consumer, Producer};
use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::ffi::CStr;
use core::sync::atomic::{AtomicBool, Ordering};

mod ctl;
mod simd;
#[cfg(feature = "vorbis")]
mod vorbis;

pub use ctl::VoiceId;

/// Voices a bus's inbox and grave hold at most (the capacity the game's `channel` may ask for).
pub const BUS_RING: usize = 512;
/// The game's end of a bus's voice inbox.
pub type VoiceTx = Tx<BusVoice, BUS_RING>;
/// A bus's end of its voice inbox / the game's end of its grave.
pub type VoiceRx = Rx<BusVoice, BUS_RING>;

/// A bus's voice inbox or grave of `cap` voices (at most [`BUS_RING`]): the producer's and the consumer's end.
pub fn bus_channel(cap: usize) -> (VoiceTx, VoiceRx) {
    channel(cap)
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

/// One file to play: a mono one heard in 3D (`ears` Some: its first gains, kept current through
/// [`VoiceId::set_ears`]), or a 2D one (music, ambient loops, stereo files: `ears`
/// None, the samples pass through). `looped` repeats the file inside the voice.
pub struct Voice3d {
    source: Source,
    looped: bool,
    ears: Option<[f32; 2]>,
}

enum Source {
    /// A file in the bank: played from its decoded samples when it has them, else decoded as it plays.
    Sound(Reader),
    /// Samples the game pushes as it makes them ([`LiveAudio`]).
    Live(LiveInput),
}

impl Voice3d {
    /// A voice of bank file `sound` (see [`crate::bank`]); it holds the file until it is dropped or has ended.
    pub fn new(sound: u32, looped: bool, ears: Option<[f32; 2]>) -> Self {
        Voice3d {
            source: Source::Sound(Reader::new(sound)),
            looped,
            ears,
        }
    }

    /// A voice of pushed samples: no file, never looped, no ear gains.
    pub fn live(input: LiveInput) -> Self {
        Voice3d {
            source: Source::Live(input),
            looped: false,
            ears: None,
        }
    }

    /// The mixer's side of the voice and its control handle, played at `speed` (the file's rate × `speed`, divided
    /// by the mixer's rate). `None` when the voice cannot be admitted: no decoder, a zero rate, a speed that is not
    /// positive and finite, a streamed step above 16 source frames per output frame, a Vorbis file with no frames
    /// or whose decode thread cannot start, or no free control slot.
    ///
    /// A Vorbis file is decoded on the `starter`'s thread: the call parses the headers here, then waits (the
    /// update thread, never the mixer) until the decoder has queued about 0.34 s of audio or the whole clip.
    pub fn start(self, starter: &mut VoiceStarter, speed: f32) -> Option<(BusVoice, VoiceId)> {
        #[cfg(not(feature = "vorbis"))]
        let _ = &starter;
        let Voice3d {
            source,
            looped,
            ears,
        } = self;
        let (src, channels, step, looped) = match source {
            Source::Live(live) => {
                let step = playback_step(live.rx.rate(), speed, true)?;
                (Src::Queued(QueuedSrc::new(live.rx, step)), 2, step, false)
            }
            Source::Sound(file) => {
                if let Some((_, channels, rate)) = file.pcm() {
                    let step = playback_step(rate, speed, false)?;
                    (
                        Src::Pcm { file, at: 0.0 },
                        channels.max(1) as usize,
                        step,
                        looped,
                    )
                } else {
                    let dec = Decoder::new(file)?;
                    let (channels, rate) = (dec.channels(), dec.rate());
                    let step = playback_step(rate, speed, true)?;
                    #[cfg(feature = "vorbis")]
                    if !dec.is_wav() {
                        let rx = starter.start_vorbis(dec, looped, step)?;
                        let src = Src::Queued(QueuedSrc::new(rx, step));
                        return Self::admit(src, 2, step, false, ears);
                    }
                    let src = Src::Stream(Box::new(Stream {
                        dec,
                        buf: Vec::with_capacity(stage_cap(step)),
                        pos: 0.0,
                        eof: false,
                    }));
                    (src, channels.max(1) as usize, step, looped)
                }
            }
        };
        Self::admit(src, channels, step, looped, ears)
    }

    fn admit(
        src: Src,
        channels: usize,
        step: f64,
        looped: bool,
        ears: Option<[f32; 2]>,
    ) -> Option<(BusVoice, VoiceId)> {
        let id = VoiceId::alloc()?;
        if let Some(g) = ears {
            id.set_ears(g);
        }
        let voice = BusVoice {
            id,
            src,
            channels,
            step,
            looped,
            ears: ears.is_some(),
            gain: None,
        };
        Some((voice, id))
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
    fn start_vorbis(&mut self, dec: Decoder, looped: bool, step: f64) -> Option<Consumer> {
        vorbis::start(&mut self.worker, dec, looped, step)
    }
}

impl Default for VoiceStarter {
    fn default() -> Self {
        Self::new()
    }
}

/// Frames mixed at a time (5.8 ms at 44.1 kHz); a voice's volume and pan changes ramp across one.
pub const BLOCK: usize = 256;

/// The mixer: every voice summed in blocks of [`BLOCK`] frames into one endless stereo span at the device's
/// rate ([`OUT_HZ`]). Owned by the [`Pump`] of a [`Playback`], so a device switch keeps the voices. The audio thread
/// never allocates or frees: new voices arrive through `inbox`, finished ones leave through `grave` to be dropped by the update thread.
pub struct BusState {
    inbox: VoiceRx,
    grave: VoiceTx,
    voices: Vec<BusVoice>,
    /// The most voices mixed at once; the rest waits in the inbox.
    cap: usize,
    /// The current block, interleaved stereo; the [`Pump`] copies it out one block at a time.
    out: Box<[f32]>,
}

impl BusState {
    pub fn new(inbox: VoiceRx, grave: VoiceTx, cap: usize) -> BusState {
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
            let c = v.id.ctl();
            // Only the mixer writes `done` of a voice it holds.
            let mut done = c.done.load(Ordering::Relaxed);
            if !done && !v.mix(out) {
                c.done.store(true, Ordering::Relaxed);
                done = true;
            }
            if done && grave.has_room() {
                let pushed = grave.push(voices.swap_remove(i)).is_ok();
                debug_assert!(pushed);
            } else {
                i += 1;
            }
        }
    }
}

impl Drop for BusState {
    /// Voices still queued go with the bus (the mixing list drops by itself).
    fn drop(&mut self) {
        while self.inbox.pop().is_some() {}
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

/// What the active output's callback and its [`Playback`] share, leaked once per [`Playback`]: the [`Pump`] (the
/// callback is its only user) and the output's stop flag.
#[cfg_attr(
    not(any(feature = "pipewire", feature = "alsa", feature = "wasapi")),
    allow(dead_code, reason = "only output backends use the callback")
)]
struct PumpSlot {
    pump: UnsafeCell<Pump>,
    /// Asked of a thread-driven backend (ALSA, WASAPI) to end its loop; cleared when a stream opens.
    stop: AtomicBool,
    /// A WASAPI render thread's start-up result.
    #[cfg(all(windows, feature = "wasapi"))]
    startup: output::Startup,
}

// SAFETY: the pump is touched only by the one live callback (`PumpCallback::fill`, on the audio thread) or, once the
// stream is stopped, by `Playback::drop`; the stop flag and the start-up result are synchronised.
unsafe impl Sync for PumpSlot {}

/// The output callback's handle on the [`PumpSlot`] of its [`Playback`].
#[cfg_attr(
    not(any(feature = "pipewire", feature = "alsa", feature = "wasapi")),
    allow(dead_code, reason = "only output backends use the callback")
)]
pub(crate) struct PumpCallback(&'static PumpSlot);

impl PumpCallback {
    #[cfg_attr(
        not(any(feature = "pipewire", feature = "alsa", feature = "wasapi")),
        allow(dead_code, reason = "only output backends use the callback")
    )]
    pub(crate) fn fill(&mut self, out: &mut [f32]) {
        // SAFETY: the pump outlives the output (`Playback::drop` / `stop` drop the output first), and this is the
        // only live callback, so this is the only `&mut Pump`.
        unsafe { (*self.0.pump.get()).fill(out) }
    }

    /// The flag a thread-driven backend polls: set (by its stream's drop) to end the thread.
    #[cfg(any(
        all(target_os = "linux", feature = "alsa"),
        all(windows, feature = "wasapi")
    ))]
    pub(crate) fn stop_flag(&self) -> &'static AtomicBool {
        &self.0.stop
    }

    #[cfg(all(windows, feature = "wasapi"))]
    pub(crate) fn startup(&self) -> &'static output::Startup {
        &self.0.startup
    }
}

/// The mixer's output: owns the [`Pump`] (and with it the voices) and at most one running output stream on it. A
/// device switch ([`Playback::set_device`]) stops the old stream first, so two callbacks never overlap, and the
/// voices and any buffered samples carry over. Samples already handed to the hardware (or consumed by a failed
/// device's startup) are not regenerated.
pub struct Playback {
    output: Option<output::Output>,
    slot: &'static PumpSlot,
}

// SAFETY: every method takes `&mut self`, so a shared `&Playback` reaches neither the pump nor the stream.
unsafe impl Sync for Playback {}

impl Playback {
    /// Idle: no stream until [`Playback::set_device`].
    pub fn new(state: BusState) -> Playback {
        let slot = Box::leak(Box::new(PumpSlot {
            pump: UnsafeCell::new(Pump::new(state)),
            stop: AtomicBool::new(false),
            #[cfg(all(windows, feature = "wasapi"))]
            startup: output::Startup::new(),
        }));
        Playback { output: None, slot }
    }

    /// Plays on `device` (None = the system default), replacing any running stream. False (and idle, voices kept)
    /// when no backend could open the device.
    pub fn set_device(&mut self, app_name: &CStr, device: Option<&str>) -> bool {
        self.stop();
        self.output = output::open(app_name, device, PumpCallback(self.slot));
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
        // SAFETY: no callback runs or will run (the stream is stopped and `Playback` is its only source), and
        // the leaked slot's pump is never used again: this frees the voices and the mixing buffers it owns.
        unsafe { core::ptr::drop_in_place(self.slot.pump.get()) };
    }
}

pub struct BusVoice {
    id: VoiceId,
    src: Src,
    /// The file's channels; a mono file feeds both sides, a wider one its first two.
    channels: usize,
    /// File frames per output frame: the file's rate × speed / the mixer's ([`playback_step`]).
    step: f64,
    looped: bool,
    /// A 3D voice: its volume is scaled by the control slot's ear gains.
    ears: bool,
    /// The gains the last block ended at (the ramp's start).
    gain: Option<[f32; 2]>,
}

impl Drop for BusVoice {
    fn drop(&mut self) {
        self.id.free();
    }
}

enum Src {
    /// A decoded WAV in the bank; `at` is the position in frames.
    Pcm {
        file: Reader,
        at: f64,
    },
    Stream(Box<Stream>),
    /// A Vorbis voice's decode ring or a live voice's queue.
    Queued(QueuedSrc),
}

impl BusVoice {
    /// Adds this voice's next block to `out` (interleaved stereo), its gains ramping from the last block's to the
    /// current volume × ears; false once the file ended or the game let the voice go.
    fn mix(&mut self, out: &mut [f32]) -> bool {
        let c = self.id.ctl();
        if c.stopped.load(Ordering::Relaxed) {
            return false;
        }
        if c.paused.load(Ordering::Relaxed) {
            return true;
        }
        let vol = f32::from_bits(c.volume.load(Ordering::Relaxed));
        let to = if self.ears {
            [
                f32::from_bits(c.ears[0].load(Ordering::Relaxed)) * vol,
                f32::from_bits(c.ears[1].load(Ordering::Relaxed)) * vol,
            ]
        } else {
            [vol, vol]
        };
        let from = self.gain.replace(to).unwrap_or(to);
        let n = (out.len() / 2) as f32;
        let ramp = Ramp {
            gain: from,
            step: [(to[0] - from[0]) / n, (to[1] - from[1]) / n],
        };
        match &mut self.src {
            Src::Pcm { file, at } => mix_pcm(
                file.pcm().map_or(&[], |p| p.0),
                self.channels,
                at,
                self.step,
                self.looped,
                out,
                ramp,
            ),
            Src::Stream(s) => s.mix(self.step, self.looped, out, ramp),
            Src::Queued(q) => q.mix(self.step, out, ramp),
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
    tx: Producer,
}

/// The mixer's end of a live voice ([`Voice3d::live`]).
pub struct LiveInput {
    rx: Consumer,
}

impl LiveAudio {
    /// A queue of [`LIVE_FRAMES`] frames for a source at `rate` Hz (a zero rate cannot be played); `None` when all
    /// the engine's streams are in use.
    pub fn new(rate: u32) -> Option<(LiveAudio, LiveInput)> {
        let (tx, rx) = stream::open(LIVE_FRAMES, rate)?;
        Some((LiveAudio { tx }, LiveInput { rx }))
    }

    /// Queues as many whole frames of interleaved `samples` as fit and returns how many frames it took (the caller
    /// keeps the suffix from sample `2 * taken` and retries later); nothing once closed.
    pub fn push(&mut self, samples: &[f32]) -> usize {
        if self.tx.closed() {
            return 0;
        }
        self.tx.push_stereo(samples)
    }

    /// No more samples: the voice ends when the queue is drained (also when this end drops).
    pub fn close(&mut self) {
        self.tx.close();
    }

    pub fn played(&self) -> f32 {
        self.tx.played()
    }
}

/// A queue's frames staged in `buf` and interpolated like a file in memory: the mixing half shared by live and
/// Vorbis voices.
struct QueuedSrc {
    rx: Consumer,
    /// Interleaved stereo frames taken from the queue and not yet passed; `pos` is the position in them.
    buf: Vec<f32>,
    pos: f64,
    /// The queue was closed and drained: `buf` is the end of the file.
    eof: bool,
}

impl QueuedSrc {
    fn new(rx: Consumer, step: f64) -> Self {
        QueuedSrc {
            rx,
            buf: Vec::with_capacity(stage_cap(step)),
            pos: 0.0,
            eof: false,
        }
    }

    /// Mixes one block. The producer's end flag is read (Acquire) before the queue so that everything pushed before
    /// it is in the queue. Frames the queue cannot give yet stall the voice (silence for the rest of
    /// the block, the position held); frames are never skipped. Returns whether the voice goes on.
    fn mix(&mut self, step: f64, out: &mut [f32], ramp: Ramp) -> bool {
        let closed = self.rx.closed();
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
        self.rx.pulled(passed);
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
