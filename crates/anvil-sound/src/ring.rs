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

#[cfg(test)]
mod tests;
