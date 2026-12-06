//! A lock-free single-producer single-consumer ring between the update thread and the audio callback: a fixed
//! power-of-two capacity, no allocation or lock on either side after [`channel`].
use alloc::boxed::Box;
use alloc::sync::Arc;
use core::cell::UnsafeCell;
use core::mem::MaybeUninit;
use core::sync::atomic::{AtomicUsize, Ordering};

/// Keeps the producer's and the consumer's index on separate cache lines.
#[repr(align(64))]
struct Padded(AtomicUsize);

struct Ring<T> {
    slots: Box<[UnsafeCell<MaybeUninit<T>>]>,
    mask: usize,
    /// Next slot to pop (free-running; written by the consumer only).
    head: Padded,
    /// Next slot to push (free-running; written by the producer only).
    tail: Padded,
}

// SAFETY: a slot is written only by the one `Tx` while outside head..tail and read only by the one `Rx` while
// inside it; the Release store of an index publishes the slot to the other side's Acquire load.
unsafe impl<T: Send> Send for Ring<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Ring<T> {}

impl<T> Drop for Ring<T> {
    fn drop(&mut self) {
        let (head, tail) = (*self.head.0.get_mut(), *self.tail.0.get_mut());
        for k in 0..tail.wrapping_sub(head) {
            // SAFETY: slots head..tail are initialised and unshared (`&mut self`).
            unsafe {
                self.slots[head.wrapping_add(k) & self.mask]
                    .get_mut()
                    .assume_init_drop()
            };
        }
    }
}

pub struct Tx<T>(Arc<Ring<T>>);
pub struct Rx<T>(Arc<Ring<T>>);

/// A ring of `cap` (a power of two) values.
pub fn channel<T>(cap: usize) -> (Tx<T>, Rx<T>) {
    debug_assert!(cap.is_power_of_two());
    let ring = Arc::new(Ring {
        slots: (0..cap)
            .map(|_| UnsafeCell::new(MaybeUninit::uninit()))
            .collect(),
        mask: cap - 1,
        head: Padded(AtomicUsize::new(0)),
        tail: Padded(AtomicUsize::new(0)),
    });
    (Tx(ring.clone()), Rx(ring))
}

impl<T> Tx<T> {
    /// Whether the next [`Tx::push`] succeeds (the consumer only makes room).
    #[inline]
    pub fn has_room(&self) -> bool {
        let r = &*self.0;
        r.tail
            .0
            .load(Ordering::Relaxed)
            .wrapping_sub(r.head.0.load(Ordering::Acquire))
            <= r.mask
    }

    /// Gives `v` back when the ring is full.
    #[inline]
    pub fn push(&mut self, v: T) -> Result<(), T> {
        if !self.has_room() {
            return Err(v);
        }
        let r = &*self.0;
        let tail = r.tail.0.load(Ordering::Relaxed);
        // SAFETY: the slot is outside head..tail, so the consumer does not touch it.
        unsafe { (*r.slots[tail & r.mask].get()).write(v) };
        r.tail.0.store(tail.wrapping_add(1), Ordering::Release);
        Ok(())
    }
}

impl<T> Rx<T> {
    #[inline]
    pub fn pop(&mut self) -> Option<T> {
        let r = &*self.0;
        let head = r.head.0.load(Ordering::Relaxed);
        if head == r.tail.0.load(Ordering::Acquire) {
            return None;
        }
        // SAFETY: head < tail, so the slot was published by the producer and is read once here.
        let v = unsafe { r.slots[head & r.mask].get().cast::<T>().read() };
        r.head.0.store(head.wrapping_add(1), Ordering::Release);
        Some(v)
    }
}

/// Bulk stereo-frame transfers (counts are in frames, one slot each).
impl Tx<[f32; 2]> {
    /// Frames the next [`Tx::push_stereo`] can take (the consumer only makes more room).
    #[cfg(feature = "vorbis")]
    #[inline]
    pub(crate) fn free_frames(&self) -> usize {
        let r = &*self.0;
        let used = r
            .tail
            .0
            .load(Ordering::Relaxed)
            .wrapping_sub(r.head.0.load(Ordering::Acquire));
        r.mask + 1 - used
    }

    /// Pushes as many whole frames of interleaved `samples` as fit (at most two contiguous copies, one Release
    /// publication); returns the frames taken. `samples.len()` is even.
    #[inline]
    pub(crate) fn push_stereo(&mut self, samples: &[f32]) -> usize {
        debug_assert!(samples.len() % 2 == 0);
        let r = &*self.0;
        let tail = r.tail.0.load(Ordering::Relaxed);
        let used = tail.wrapping_sub(r.head.0.load(Ordering::Acquire));
        let n = (samples.len() / 2).min(r.mask + 1 - used);
        let start = tail & r.mask;
        let first = n.min(r.mask + 1 - start);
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

impl Rx<[f32; 2]> {
    /// Whether no frame is published.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        let r = &*self.0;
        r.head.0.load(Ordering::Relaxed) == r.tail.0.load(Ordering::Acquire)
    }

    /// Appends up to `max_frames` frames, interleaved, to `dst`, without growing it (at most its spare capacity);
    /// returns the frames moved.
    #[inline]
    pub(crate) fn append_stereo(
        &mut self,
        dst: &mut alloc::vec::Vec<f32>,
        max_frames: usize,
    ) -> usize {
        let r = &*self.0;
        let head = r.head.0.load(Ordering::Relaxed);
        let avail = r.tail.0.load(Ordering::Acquire).wrapping_sub(head);
        let n = avail.min(max_frames).min((dst.capacity() - dst.len()) / 2);
        let start = head & r.mask;
        let first = n.min(r.mask + 1 - start);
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
