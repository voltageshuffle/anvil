//! The sound bank: a process-lifetime table of sound files (their bytes, and the decoded samples of the small ones)
//! that the audio and decode threads read by `u32` id, owned and freed by one thread (the game's).
//!
//! The owner [`insert`]s a file and gets an id; whoever plays it takes a [`Reader`] (a count in the slot's own
//! column, so nothing is shared by pointer) and drops it when done, on any thread. The owner [`free`]s the slot
//! when it no longer wants the file; that succeeds only once every reader is gone, so a voice or decode job
//! never reads freed memory, and a `false` just means "ask again later". [`Reader`]s are made only by the owner's
//! thread (the playing voice is built there), so a free cannot race a new reader.
use anvil_platform::sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use anvil_platform::vec::Vec;

/// Files the bank holds at once.
pub const SOUNDS: usize = 1 << 15;

/// What a file's slot holds: its bytes and, for a small WAV, the decoded samples.
struct Slot {
    bytes: AtomicPtr<u8>,
    bytes_len: AtomicUsize,
    pcm: AtomicPtr<f32>,
    pcm_len: AtomicUsize,
    pcm_channels: AtomicU32,
    pcm_rate: AtomicU32,
    readers: AtomicU32,
}

/// Bit per slot: in use.
static USED: [AtomicU64; SOUNDS / 64] = [const { AtomicU64::new(0) }; SOUNDS / 64];
static SLOTS: [Slot; SOUNDS] = [const {
    Slot {
        bytes: AtomicPtr::new(core::ptr::null_mut()),
        bytes_len: AtomicUsize::new(0),
        pcm: AtomicPtr::new(core::ptr::null_mut()),
        pcm_len: AtomicUsize::new(0),
        pcm_channels: AtomicU32::new(0),
        pcm_rate: AtomicU32::new(0),
        readers: AtomicU32::new(0),
    }
}; SOUNDS];

/// A WAV decoded up front: `channels` interleaved samples per frame.
pub struct Pcm {
    pub samples: Vec<f32>,
    pub channels: u16,
    pub rate: u32,
}

/// Stores a file (and its decoded samples) and returns its id; `None` when the bank is full.
pub fn insert(mut bytes: Vec<u8>, pcm: Option<Pcm>) -> Option<u32> {
    let id = claim()?;
    let s = &SLOTS[id as usize];
    // Stored as pointer and length: shrunk first, so the capacity is the length (`free` rebuilds the `Vec`).
    bytes.shrink_to_fit();
    let (ptr, len, _) = bytes.into_raw_parts();
    s.bytes_len.store(len, Ordering::Relaxed);
    s.bytes.store(ptr, Ordering::Relaxed);
    if let Some(mut p) = pcm {
        p.samples.shrink_to_fit();
        let (ptr, len, _) = p.samples.into_raw_parts();
        s.pcm_len.store(len, Ordering::Relaxed);
        s.pcm_channels
            .store(u32::from(p.channels), Ordering::Relaxed);
        s.pcm_rate.store(p.rate, Ordering::Relaxed);
        s.pcm.store(ptr, Ordering::Relaxed);
    }
    Some(id)
}

fn claim() -> Option<u32> {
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
                Ok(_) => return Some((w as u32) * 64 + bit),
                Err(now) => used = now,
            }
        }
    }
    None
}

/// Frees file `id` if no [`Reader`] holds it; false while one does (nothing changed). Call it once the id is no
/// longer used anywhere but by readers, from the thread that owns the file, and not again after a `true`.
pub fn free(id: u32) -> bool {
    let s = &SLOTS[id as usize];
    if s.readers.load(Ordering::Acquire) != 0 {
        return false;
    }
    let bytes = s.bytes.swap(core::ptr::null_mut(), Ordering::Relaxed);
    let len = s.bytes_len.swap(0, Ordering::Relaxed);
    // SAFETY: `insert` stored the pointer and length of a `Vec<u8>`; no reader is left to see it, and the
    // swap hands it out once.
    drop(unsafe { Vec::from_raw_parts(bytes, len, len) });
    let pcm = s.pcm.swap(core::ptr::null_mut(), Ordering::Relaxed);
    if !pcm.is_null() {
        let len = s.pcm_len.swap(0, Ordering::Relaxed);
        // SAFETY: as above, for the `Vec<f32>`.
        drop(unsafe { Vec::from_raw_parts(pcm, len, len) });
    }
    USED[id as usize / 64].fetch_and(!(1 << (id % 64)), Ordering::Release);
    true
}

/// A hold on a file's slot: its bytes and samples stay while it lives. Dropping it (on any thread) lets the owner
/// free the slot.
pub struct Reader {
    id: u32,
}

impl Reader {
    /// A reader of the live file `id`; owner's thread only.
    pub fn new(id: u32) -> Reader {
        SLOTS[id as usize].readers.fetch_add(1, Ordering::Relaxed);
        Reader { id }
    }

    fn slot(&self) -> &'static Slot {
        &SLOTS[self.id as usize]
    }

    pub fn bytes(&self) -> &[u8] {
        let s = self.slot();
        // SAFETY: the slot holds a `Vec<u8>` until the owner frees it, which it cannot while `self` counts.
        unsafe {
            core::slice::from_raw_parts(
                s.bytes.load(Ordering::Relaxed),
                s.bytes_len.load(Ordering::Relaxed),
            )
        }
    }

    /// The decoded samples (interleaved) and their channels and rate, if the file has them.
    pub fn pcm(&self) -> Option<(&[f32], u16, u32)> {
        let s = self.slot();
        let p = s.pcm.load(Ordering::Relaxed);
        // SAFETY: as in `bytes`, for the `Vec<f32>`.
        (!p.is_null()).then(|| unsafe {
            (
                core::slice::from_raw_parts(p, s.pcm_len.load(Ordering::Relaxed)),
                s.pcm_channels.load(Ordering::Relaxed) as u16,
                s.pcm_rate.load(Ordering::Relaxed),
            )
        })
    }
}

impl Drop for Reader {
    fn drop(&mut self) {
        self.slot().readers.fetch_sub(1, Ordering::Release);
    }
}
