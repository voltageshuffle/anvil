//! Stereo-frame queues between a producer thread and a mixer voice, in a process-lifetime table: a Vorbis decode
//! job's ring and the ring of a game's live audio ([`crate::mix::LiveAudio`]).
//!
//! [`open`] claims a free slot (a bit in one word) and returns its two ends; each end counts itself in the slot
//! and the last to drop frees the bit, from whichever thread that is. The slot's flags (producer finished,
//! consumer gone, the clock of a live voice, the start-up handshake of a decode job) sit beside its ring, so the
//! ends share nothing by pointer.
use crate::ring::{Ring, Rx, Tx};
use anvil_platform::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Streams alive at once.
pub(crate) const STREAMS: usize = 32;
/// Frames of a stream's ring at most.
pub(crate) const FRAMES: usize = 32_768;

#[cfg(feature = "vorbis")]
pub(crate) const PREFILL_PENDING: u8 = 0;
#[cfg(feature = "vorbis")]
pub(crate) const PREFILL_READY: u8 = 1;
#[cfg(feature = "vorbis")]
pub(crate) const PREFILL_FAILED: u8 = 2;

struct Slot {
    ring: Ring<[f32; 2], FRAMES>,
    /// The producer wrote its last frame (Release, after that write).
    closed: AtomicBool,
    /// The consumer is gone: the producer's job goes away.
    cancelled: AtomicBool,
    /// Frames the consumer took from the queue.
    pulled: AtomicU64,
    rate: AtomicU32,
    /// Ends still alive (2 once opened).
    ends: AtomicU32,
    /// A decode job's start-up result, published by the job.
    #[cfg(feature = "vorbis")]
    prefill: anvil_platform::sync::atomic::AtomicU8,
    /// Wakes the thread waiting for `prefill`.
    #[cfg(feature = "vorbis")]
    wake: anvil_platform::sync::Parker,
}

/// Bit per slot: in use.
static USED: AtomicU32 = AtomicU32::new(0);
// SAFETY: all-zero bytes are a valid `Slot` (rings, atomics and the parker's empty state), so the table sits in
// `.bss` and costs memory only for the slots used.
static SLOTS: [Slot; STREAMS] = unsafe { core::mem::zeroed() };

/// The producer's end: pushes frames and says when it is done.
pub(crate) struct Producer {
    tx: Tx<[f32; 2], FRAMES>,
    idx: usize,
}

/// The consumer's end: takes frames into a voice's staging buffer.
pub(crate) struct Consumer {
    rx: Rx<[f32; 2], FRAMES>,
    idx: usize,
}

/// A stream whose ring holds `cap` frames at most (up to [`FRAMES`]), for a source at `rate` Hz; `None` when
/// all [`STREAMS`] are in use.
pub(crate) fn open(cap: usize, rate: u32) -> Option<(Producer, Consumer)> {
    let mut used = USED.load(Ordering::Relaxed);
    let idx = loop {
        let free = !used;
        if free == 0 {
            return None;
        }
        let bit = free.trailing_zeros();
        match USED.compare_exchange_weak(
            used,
            used | 1 << bit,
            Ordering::Acquire,
            Ordering::Relaxed,
        ) {
            Ok(_) => break bit as usize,
            Err(now) => used = now,
        }
    };
    let s = &SLOTS[idx];
    s.ring.reset(cap);
    s.closed.store(false, Ordering::Relaxed);
    s.cancelled.store(false, Ordering::Relaxed);
    s.pulled.store(0, Ordering::Relaxed);
    s.rate.store(rate, Ordering::Relaxed);
    #[cfg(feature = "vorbis")]
    s.prefill.store(PREFILL_PENDING, Ordering::Relaxed);
    s.ends.store(2, Ordering::Release);
    let (tx, rx) = s.ring.ends();
    Some((Producer { tx, idx }, Consumer { rx, idx }))
}

/// One end is done: the last frees the slot.
fn release(idx: usize) {
    if SLOTS[idx].ends.fetch_sub(1, Ordering::AcqRel) == 1 {
        USED.fetch_and(!(1 << idx), Ordering::Release);
    }
}

impl Producer {
    #[cfg(feature = "vorbis")]
    pub(crate) fn free_frames(&self) -> usize {
        self.tx.free_frames()
    }

    #[inline]
    pub(crate) fn push_stereo(&mut self, samples: &[f32]) -> usize {
        self.tx.push_stereo(samples)
    }

    /// No more frames: the consumer's voice ends once the queue is drained.
    pub(crate) fn close(&self) {
        SLOTS[self.idx].closed.store(true, Ordering::Release);
    }

    pub(crate) fn closed(&self) -> bool {
        SLOTS[self.idx].closed.load(Ordering::Relaxed)
    }

    /// The consumer was dropped.
    #[cfg(feature = "vorbis")]
    pub(crate) fn cancelled(&self) -> bool {
        SLOTS[self.idx].cancelled.load(Ordering::Acquire)
    }

    /// The decode job tells the waiting thread whether the voice may start.
    #[cfg(feature = "vorbis")]
    pub(crate) fn publish(&self, result: u8) {
        let s = &SLOTS[self.idx];
        s.prefill.store(result, Ordering::Release);
        s.wake.unpark();
    }

    /// Frames the consumer has taken so far, over the source's rate: the seconds a live voice has played.
    pub(crate) fn played(&self) -> f32 {
        let s = &SLOTS[self.idx];
        let rate = s.rate.load(Ordering::Relaxed);
        if rate == 0 {
            return 0.0;
        }
        s.pulled.load(Ordering::Relaxed) as f32 / rate as f32
    }
}

impl Drop for Producer {
    fn drop(&mut self) {
        self.close();
        release(self.idx);
    }
}

impl Consumer {
    pub(crate) fn rate(&self) -> u32 {
        SLOTS[self.idx].rate.load(Ordering::Relaxed)
    }

    /// Whether the producer is done, read (Acquire) before the frames are taken so that everything it pushed
    /// before closing is in the queue.
    pub(crate) fn closed(&self) -> bool {
        SLOTS[self.idx].closed.load(Ordering::Acquire)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.rx.is_empty()
    }

    #[inline]
    pub(crate) fn append_stereo(
        &mut self,
        dst: &mut anvil_platform::vec::Vec<f32>,
        max_frames: usize,
    ) -> usize {
        self.rx.append_stereo(dst, max_frames)
    }

    /// `frames` more were taken from the queue for good (the consumer is the only writer).
    pub(crate) fn pulled(&self, frames: usize) {
        let pulled = &SLOTS[self.idx].pulled;
        pulled.store(
            pulled.load(Ordering::Relaxed) + frames as u64,
            Ordering::Relaxed,
        );
    }

    #[cfg(feature = "vorbis")]
    pub(crate) fn prefill(&self) -> u8 {
        SLOTS[self.idx].prefill.load(Ordering::Acquire)
    }

    /// Blocks until the producer publishes (or a stale wake-up: the caller re-checks [`Consumer::prefill`]).
    #[cfg(feature = "vorbis")]
    pub(crate) fn wait_prefill(&self) {
        SLOTS[self.idx].wake.park();
    }
}

impl Drop for Consumer {
    fn drop(&mut self) {
        SLOTS[self.idx].cancelled.store(true, Ordering::Release);
        release(self.idx);
    }
}
