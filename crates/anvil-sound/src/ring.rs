//! A lock-free single-producer single-consumer ring between the update thread and the audio callback: `N` (a power
//! of two) slots inline, no allocation or lock on either side.
//!
//! A ring lives for the process: [`channel`] leaks one (a bus's voice inbox and grave, made once per bus), and
//! [`crate::stream`] keeps a static table of them for decoder / live-audio queues. [`Tx`] and [`Rx`] are `&'static`
//! ends, so no reference count is shared. Values still queued when the process ends are not dropped.
use anvil_platform::boxed::Box;
use anvil_platform::sync::atomic::{AtomicUsize, Ordering};
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;

/// Keeps the producer's and the consumer's index on separate cache lines.
#[repr(align(64))]
struct Padded(AtomicUsize);

pub struct Ring<T, const N: usize> {
    slots: [UnsafeCell<MaybeUninit<T>>; N],
    /// Values the ring holds at most (1..=N); set by [`Ring::reset`].
    cap: AtomicUsize,
    /// Next slot to pop (free-running; written by the consumer only).
    head: Padded,
    /// Next slot to push (free-running; written by the producer only).
    tail: Padded,
}

// SAFETY: a slot is written only by the one `Tx` while outside head..tail and read only by the one `Rx` while
// inside it; the Release store of an index publishes the slot to the other side's Acquire load.
unsafe impl<T: Send, const N: usize> Sync for Ring<T, N> {}

impl<T, const N: usize> Ring<T, N> {
    const MASK: usize = {
        assert!(N.is_power_of_two());
        N - 1
    };

    /// An empty ring with capacity 0: [`Ring::reset`] before use. Every field is zero, so a static of rings sits in
    /// `.bss`.
    pub(crate) const fn zeroed() -> Self {
        // SAFETY: all-zero bytes are a valid `Ring`: atomics at 0 and slots that are `MaybeUninit`.
        unsafe { core::mem::zeroed() }
    }

    /// Empties the ring and sets its capacity to `cap` (at most `N`). No end of an earlier use may be alive.
    pub(crate) fn reset(&self, cap: usize) {
        debug_assert!((1..=N).contains(&cap));
        self.cap.store(cap, Ordering::Relaxed);
        self.head.0.store(0, Ordering::Relaxed);
        self.tail.0.store(0, Ordering::Relaxed);
    }

    /// The producer's and consumer's ends of this ring: at most one pair may be live.
    pub(crate) fn ends(&'static self) -> (Tx<T, N>, Rx<T, N>) {
        (Tx(self), Rx(self))
    }
}

pub struct Tx<T: 'static, const N: usize>(&'static Ring<T, N>);
pub struct Rx<T: 'static, const N: usize>(&'static Ring<T, N>);

/// A ring of `cap` values (at most `N`), leaked.
pub fn channel<T: 'static, const N: usize>(cap: usize) -> (Tx<T, N>, Rx<T, N>) {
    let ring = Box::leak(Box::new(Ring::zeroed()));
    ring.reset(cap);
    ring.ends()
}

impl<T, const N: usize> Tx<T, N> {
    /// Values queued (the consumer only lowers it).
    #[inline]
    pub(crate) fn queued(&self) -> usize {
        let r = self.0;
        r.tail
            .0
            .load(Ordering::Relaxed)
            .wrapping_sub(r.head.0.load(Ordering::Acquire))
    }

    /// Whether the next [`Tx::push`] succeeds (the consumer only makes room).
    #[inline]
    pub fn has_room(&self) -> bool {
        self.queued() < self.0.cap.load(Ordering::Relaxed)
    }

    /// Gives `v` back when the ring is full.
    #[inline]
    pub fn push(&mut self, v: T) -> Result<(), T> {
        if !self.has_room() {
            return Err(v);
        }
        let r = self.0;
        let tail = r.tail.0.load(Ordering::Relaxed);
        // SAFETY: the slot is outside head..tail, so the consumer does not touch it.
        unsafe { (*r.slots[tail & Ring::<T, N>::MASK].get()).write(v) };
        r.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }
}

impl<T, const N: usize> Rx<T, N> {
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        let r = self.0;
        let head = r.head.0.load(Ordering::Relaxed);
        if head == r.tail.0.load(Ordering::Acquire) {
            return None;
        }
        // SAFETY: head < tail, so the slot was published by the producer and is read once here.
        let v = unsafe { r.slots[head & Ring::<T, N>::MASK].get().cast::<T>().read() };
        r.head.0.store(head.wrapping_add(1), Ordering::Release);
        Some(v)
    }
}

/// Bulk stereo-frame transfers (counts are in frames, one slot each).
impl<const N: usize> Tx<[f32; 2], N> {
    /// Frames the next [`Tx::push_stereo`] can take (the consumer only makes more room).
    #[cfg(feature = "vorbis")]
    #[inline]
    pub(crate) fn free_frames(&self) -> usize {
        self.0.cap.load(Ordering::Relaxed) - self.queued()
    }

    /// Pushes as many whole frames of interleaved `samples` as fit (at most two contiguous copies, one Release
    /// publication); returns the frames taken. `samples.len()` is even.
    #[inline]
    pub(crate) fn push_stereo(&mut self, samples: &[f32]) -> usize {
        debug_assert!(samples.len() % 2 == 0);
        let r = self.0;
        let tail = r.tail.0.load(Ordering::Relaxed);
        let used = tail.wrapping_sub(r.head.0.load(Ordering::Acquire));
        let n = (samples.len() / 2).min(r.cap.load(Ordering::Relaxed) - used);
        let start = tail & Ring::<[f32; 2], N>::MASK;
        let first = n.min(N - start);
        let base = UnsafeCell::raw_get(r.slots.as_ptr()).cast::<[f32; 2]>();
        let src = samples.as_ptr().cast::<[f32; 2]>();
        // SAFETY: slots tail..tail + n are outside head..tail (checked above), so the consumer does not touch
        // them; both spans are inside the slot array; `src` holds `n` whole frames (f32 pairs share alignment).
        unsafe {
            core::ptr::copy_nonoverlapping(src, base.add(start), first);
            core::ptr::copy_nonoverlapping(src.add(first), base, n - first);
        }
        r.tail.0.store(tail.wrapping_add(n), Ordering::Release);
        n
    }
}

impl<const N: usize> Rx<[f32; 2], N> {
    /// Whether no frame is published.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        let r = self.0;
        r.head.0.load(Ordering::Relaxed) == r.tail.0.load(Ordering::Acquire)
    }

    /// Appends up to `max_frames` frames, interleaved, to `dst`, without growing it (at most its spare capacity);
    /// returns the frames moved.
    #[inline]
    pub(crate) fn append_stereo(
        &mut self,
        dst: &mut anvil_platform::vec::Vec<f32>,
        max_frames: usize,
    ) -> usize {
        let r = self.0;
        let head = r.head.0.load(Ordering::Relaxed);
        let avail = r.tail.0.load(Ordering::Acquire).wrapping_sub(head);
        let n = avail.min(max_frames).min((dst.capacity() - dst.len()) / 2);
        let start = head & Ring::<[f32; 2], N>::MASK;
        let first = n.min(N - start);
        let base = UnsafeCell::raw_get(r.slots.as_ptr())
            .cast::<[f32; 2]>()
            .cast_const();
        // SAFETY: slots head..head + n are published (inside head..tail) and read only here; the destination
        // spare capacity holds `n` frames, initialised by the two copies before the length is set.
        unsafe {
            let out = dst.as_mut_ptr().add(dst.len()).cast::<[f32; 2]>();
            core::ptr::copy_nonoverlapping(base.add(start), out, first);
            core::ptr::copy_nonoverlapping(base, out.add(first), n - first);
            dst.set_len(dst.len() + 2 * n);
        }
        r.head.0.store(head.wrapping_add(n), Ordering::Release);
        n
    }
}

#[cfg(test)]
mod tests;
