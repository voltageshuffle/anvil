//! Schedule labels and system sets are `u32` ids. A label value maps to an id once, through a process-wide table
//! keyed by `(type, variant)`; schedules and graphs then compare and index by the integer. `schedule_labels!` and
//! `system_sets!` accept unit structs and fieldless enums (the variant index is the second key); a type
//! carrying one `u32` can implement the trait by hand with [`register_set`] / [`register_schedule`].
//!
//! Interning (a label's first use, while the app and its schedules are built) takes a mutex; every later lookup of
//! a label and every name read is lock-free.
//!
//! Set ids carry their kind in the top bits: [`SYSTEM_TYPE`] sets (one per system function, made by
//! [`type_set_id`]) and [`ANONYMOUS`] sets (made by a schedule for a shared run condition).

use anvil_platform::boxed::Box;
use anvil_platform::hash::FixedState;
use anvil_platform::sync::{
    Mutex,
    atomic::{
        AtomicPtr, AtomicU32,
        Ordering::{Acquire, Relaxed, Release},
    },
};
use anvil_platform::vec::Vec;
use core::any::TypeId;
use core::hash::BuildHasher;
use core::ptr::null_mut;

pub const SYSTEM_TYPE: u32 = 1 << 30;
pub const ANONYMOUS: u32 = 1 << 31;

#[derive(Clone, Copy)]
struct Entry {
    ty: TypeId,
    variant: u32,
    name: &'static str,
}

/// Entries sit in chunks that never move: chunk `c` holds `FIRST << c` of them, so an id's entry is found without a
/// lock and a chunk is written once.
const FIRST: usize = 64;
const CHUNKS: usize = 26;

/// The open-addressing index: a slot holds an id plus one (0: empty). Linear probing, at most half full.
struct Slots {
    mask: usize,
    ids: Vec<AtomicU32>,
}

/// One id space: ids are handed out in order of first use. Interning takes the mutex; lookups of a known label and
/// names read the append-only entries and the current index without a lock (indexes and chunks are leaked when
/// replaced, a few kilobytes per space).
struct Space {
    chunks: [AtomicPtr<Entry>; CHUNKS],
    len: AtomicU32,
    index: AtomicPtr<Slots>,
    intern: Mutex<()>,
}

/// The chunk of `id` and its position in the chunk.
fn locate(id: u32) -> (usize, usize) {
    let n = id as usize + FIRST;
    let chunk = (n.ilog2() - FIRST.ilog2()) as usize;
    (chunk, n - (FIRST << chunk))
}

fn hash(ty: TypeId, variant: u32) -> usize {
    FixedState.hash_one((ty, variant)) as usize
}

impl Space {
    const fn new() -> Self {
        Self {
            chunks: [const { AtomicPtr::new(null_mut()) }; CHUNKS],
            len: AtomicU32::new(0),
            index: AtomicPtr::new(null_mut()),
            intern: Mutex::new(()),
        }
    }

    /// The entry of an id handed out by [`Self::id`].
    fn entry(&self, id: u32) -> &Entry {
        let (chunk, at) = locate(id);
        let base = self.chunks[chunk].load(Acquire);
        // SAFETY: `id` was published after its entry was written to this chunk, which is never freed or moved.
        unsafe { &*base.add(at) }
    }

    fn find(&self, ty: TypeId, variant: u32) -> Option<u32> {
        let index = self.index.load(Acquire);
        if index.is_null() {
            return None;
        }
        // SAFETY: indexes are leaked, never freed.
        let index = unsafe { &*index };
        let mut i = hash(ty, variant) & index.mask;
        loop {
            let slot = index.ids[i].load(Acquire);
            if slot == 0 {
                return None;
            }
            let e = self.entry(slot - 1);
            if e.ty == ty && e.variant == variant {
                return Some(slot - 1);
            }
            i = (i + 1) & index.mask;
        }
    }

    fn id(&self, ty: TypeId, variant: u32, name: &'static str) -> u32 {
        match self.find(ty, variant) {
            Some(id) => id,
            None => self.insert(ty, variant, name),
        }
    }

    #[cold]
    fn insert(&self, ty: TypeId, variant: u32, name: &'static str) -> u32 {
        let _guard = self.intern.lock();
        if let Some(id) = self.find(ty, variant) {
            return id;
        }
        let id = self.len.load(Relaxed);
        let (chunk, at) = locate(id);
        if at == 0 {
            let mut entries: Vec<Entry> = Vec::with_capacity(FIRST << chunk);
            let base = entries.as_mut_ptr();
            core::mem::forget(entries);
            self.chunks[chunk].store(base, Release);
        }
        // SAFETY: the chunk has room for `at`, and only the interning thread (holding the mutex) writes it, before
        // the id is published below.
        unsafe {
            self.chunks[chunk]
                .load(Relaxed)
                .add(at)
                .write(Entry { ty, variant, name })
        };
        self.len.store(id + 1, Relaxed);
        let old = self.index.load(Relaxed);
        // SAFETY: indexes are leaked, never freed.
        let index = match unsafe { old.as_ref() } {
            Some(index) if (id as usize + 1) * 2 <= index.ids.len() => index,
            _ => {
                let size = ((id as usize + 1) * 4).next_power_of_two().max(FIRST);
                let grown = Box::leak(Box::new(Slots {
                    mask: size - 1,
                    ids: (0..size).map(|_| AtomicU32::new(0)).collect(),
                }));
                for earlier in 0..id {
                    let e = self.entry(earlier);
                    place(grown, hash(e.ty, e.variant), earlier);
                }
                // The new entry goes into the new index before it is shown.
                place(grown, hash(ty, variant), id);
                self.index.store(grown, Release);
                return id;
            }
        };
        place(index, hash(ty, variant), id);
        id
    }

    fn name(&self, id: u32) -> &'static str {
        self.entry(id).name
    }
}

/// Puts `id` at the first free slot of `hash`'s probe sequence.
fn place(index: &Slots, hash: usize, id: u32) {
    let mut i = hash & index.mask;
    while index.ids[i].load(Relaxed) != 0 {
        i = (i + 1) & index.mask;
    }
    index.ids[i].store(id + 1, Release);
}

static SETS: Space = Space::new();
static SCHEDULES: Space = Space::new();
static SYSTEM_TYPES: Space = Space::new();

/// The id of variant `variant` of the set type `ty`; `name` is for diagnostics.
pub fn register_set(ty: TypeId, variant: u32, name: &'static str) -> u32 {
    SETS.id(ty, variant, name)
}

/// The id of variant `variant` of the schedule label type `ty`; `name` is for diagnostics.
pub fn register_schedule(ty: TypeId, variant: u32, name: &'static str) -> u32 {
    SCHEDULES.id(ty, variant, name)
}

/// The id of the system type set of function type `F`.
pub fn type_set_id<F: 'static>() -> u32 {
    SYSTEM_TYPE | SYSTEM_TYPES.id(TypeId::of::<F>(), 0, core::any::type_name::<F>())
}

/// A set's name for diagnostics.
pub fn set_name(id: u32) -> &'static str {
    if id & ANONYMOUS != 0 {
        "<anonymous set>"
    } else if id & SYSTEM_TYPE != 0 {
        SYSTEM_TYPES.name(id & !SYSTEM_TYPE)
    } else {
        SETS.name(id)
    }
}

/// A schedule label's name for diagnostics.
pub fn schedule_name(id: u32) -> &'static str {
    SCHEDULES.name(id)
}
