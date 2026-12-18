//! What the game sets of a playing voice and what the mixer reports back, in a process-lifetime table of control
//! slots: the game thread writes a slot's fields through its [`VoiceId`], the audio thread reads them.
//!
//! A slot belongs to one [`BusVoice`](super::BusVoice) from [`VoiceId::alloc`] until that voice is dropped (always
//! on the game thread: the audio thread hands finished voices back instead of freeing them), which bumps the
//! slot's generation. A handle whose generation is stale (its voice is gone, or the sentinel [`VoiceId::NONE`])
//! reads as finished and ignores every write, so a reused slot is never touched through an old handle.
use anvil_platform::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Voices alive at once (queued, mixing or waiting in the grave).
const VOICES: usize = 2048;

#[repr(align(32))]
pub(super) struct Ctl {
    /// Frees of this slot so far.
    generation: AtomicU32,
    /// Linear gain (f32 bits).
    pub(super) volume: AtomicU32,
    pub(super) paused: AtomicBool,
    /// Set when the game drops the voice handle: the mixer lets it go.
    pub(super) stopped: AtomicBool,
    pub(super) done: AtomicBool,
    /// A 3D voice's two ears' gains (distance gain × pan, f32 bits); they scale `volume`.
    pub(super) ears: [AtomicU32; 2],
}

/// Bit per slot: in use.
static USED: [AtomicU64; VOICES / 64] = [const { AtomicU64::new(0) }; VOICES / 64];
// SAFETY: all-zero bytes are a valid `Ctl` (atomics at 0).
static SLOTS: [Ctl; VOICES] = unsafe { core::mem::zeroed() };

/// A voice's control slot and the generation it was handed out at (the slot's count plus one, so 0 is never live).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct VoiceId {
    slot: u32,
    generation: u32,
}

impl VoiceId {
    /// A handle to no voice: finished, and every write is ignored.
    pub const NONE: VoiceId = VoiceId {
        slot: 0,
        generation: 0,
    };

    /// A free slot, paused at zero volume until the game starts it; `None` when all [`VOICES`] are in use.
    pub(super) fn alloc() -> Option<VoiceId> {
        for (w, word) in USED.iter().enumerate() {
            let mut used = word.load(Ordering::Relaxed);
            while used != u64::MAX {
                let bit = (!used).trailing_zeros();
                match word.compare_exchange_weak(
                    used,
                    used | 1 << bit,
                    Ordering::Acquire,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let slot = w as u32 * 64 + bit;
                        let c = &SLOTS[slot as usize];
                        c.volume.store(0, Ordering::Relaxed);
                        c.paused.store(true, Ordering::Relaxed);
                        c.stopped.store(false, Ordering::Relaxed);
                        c.done.store(false, Ordering::Relaxed);
                        c.ears[0].store(0, Ordering::Relaxed);
                        c.ears[1].store(0, Ordering::Relaxed);
                        return Some(VoiceId {
                            slot,
                            generation: c.generation.load(Ordering::Relaxed).wrapping_add(1),
                        });
                    }
                    Err(now) => used = now,
                }
            }
        }
        None
    }

    /// The slot while this handle's voice lives.
    fn live(self) -> Option<&'static Ctl> {
        let c = &SLOTS[self.slot as usize];
        (c.generation.load(Ordering::Acquire).wrapping_add(1) == self.generation).then_some(c)
    }

    /// The mixer's view of the slot of a voice it holds (so alive).
    pub(super) fn ctl(self) -> &'static Ctl {
        &SLOTS[self.slot as usize]
    }

    /// The slot's index.
    #[cfg(test)]
    pub(super) fn slot(self) -> u32 {
        self.slot
    }

    /// The slot goes back to the table; the voice it belonged to is gone.
    pub(super) fn free(self) {
        let c = self.ctl();
        c.generation.fetch_add(1, Ordering::Release);
        USED[self.slot as usize / 64].fetch_and(!(1 << (self.slot % 64)), Ordering::Release);
    }

    /// Linear gain.
    pub fn set_volume(self, v: f32) {
        if let Some(c) = self.live() {
            c.volume.store(v.to_bits(), Ordering::Relaxed);
        }
    }

    pub fn set_ears(self, g: [f32; 2]) {
        if let Some(c) = self.live() {
            c.ears[0].store(g[0].to_bits(), Ordering::Relaxed);
            c.ears[1].store(g[1].to_bits(), Ordering::Relaxed);
        }
    }

    pub fn set_paused(self, paused: bool) {
        if let Some(c) = self.live() {
            c.paused.store(paused, Ordering::Relaxed);
        }
    }

    /// The mixer is done with the voice (its file ended or it was stopped), or it never reached the mixer.
    pub fn finished(self) -> bool {
        self.live().is_none_or(|c| c.done.load(Ordering::Relaxed))
    }

    /// The game let the voice go: the mixer drops it.
    pub fn stop(self) {
        if let Some(c) = self.live() {
            c.stopped.store(true, Ordering::Relaxed);
        }
    }
}
