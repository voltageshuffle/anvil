//! Type erasure by fn pointers: a system, run condition or observer is a state object stored by value in an
//! [`Arena`] plus a record of monomorphized fn pointers ([`Entry`] for systems and conditions). The record's `run`
//! is the only hot field; everything else sits in one `&'static` [`Cold`] table per system type.
//!
//! A system is built as an [`ErasedSystem`] (its own one-object arena) while a schedule configuration is
//! assembled, then moved by value into the schedule's arena ([`Arena::adopt`]); moves are plain byte copies, which
//! system state allows (nothing in it points into itself).

use crate::{
    change_detection::CheckChangeTicks,
    system::{System, SystemAccess, SystemStateFlags},
    world::World,
};
use anvil_platform::vec::Vec;
use anvil_utils::prelude::DebugName;
use core::{
    any::TypeId,
    marker::PhantomData,
    mem::{ManuallyDrop, MaybeUninit, align_of, needs_drop, size_of},
    ptr,
};

#[derive(Clone, Copy)]
#[repr(C, align(16))]
struct Chunk([MaybeUninit<u8>; 16]);

const UNINIT: Chunk = Chunk([MaybeUninit::uninit(); 16]);

/// Owns objects of different types in one aligned byte buffer and drops them with it. Objects are addressed by
/// byte offset, because the buffer moves when it grows.
#[derive(Default)]
pub struct Arena {
    chunks: Vec<Chunk>,
    bytes: u32,
    drops: Vec<(unsafe fn(*mut u8), u32)>,
}

impl Drop for Arena {
    fn drop(&mut self) {
        for i in 0..self.drops.len() {
            let (drop, offset) = self.drops[i];
            // SAFETY: `drops` lists each live object once, with the drop fn of its type.
            unsafe { drop(self.at(offset)) };
        }
    }
}

impl Arena {
    pub const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            bytes: 0,
            drops: Vec::new(),
        }
    }

    /// Reserves `size` bytes aligned to `align` (at most 16) and returns their offset.
    fn alloc(&mut self, size: usize, align: usize) -> u32 {
        debug_assert!(align <= align_of::<Chunk>());
        let offset = self.bytes.next_multiple_of(align as u32);
        self.bytes = offset + size as u32;
        let needed = (self.bytes as usize).div_ceil(size_of::<Chunk>());
        if needed > self.chunks.len() {
            self.chunks.resize(needed, UNINIT);
        }
        offset
    }

    /// The start of the buffer; valid until the arena grows.
    #[inline]
    pub fn base(&mut self) -> *mut u8 {
        self.chunks.as_mut_ptr().cast()
    }

    /// The object at `offset`, for reads.
    #[inline]
    pub fn at_ref(&self, offset: u32) -> *const u8 {
        // SAFETY: as for `at`.
        unsafe { self.chunks.as_ptr().cast::<u8>().add(offset as usize) }
    }

    #[inline]
    pub fn at(&mut self, offset: u32) -> *mut u8 {
        // SAFETY: offsets come from `alloc`, so they lie inside the buffer (or one past an empty one).
        unsafe { self.base().add(offset as usize) }
    }

    /// Moves `value` in and returns its offset.
    pub fn insert<T: 'static>(&mut self, value: T) -> u32 {
        let offset = self.alloc(size_of::<T>(), align_of::<T>());
        // SAFETY: the slot was just reserved with `T`'s size and alignment.
        unsafe { self.at(offset).cast::<T>().write(value) };
        if needs_drop::<T>() {
            self.drops.push((drop_in_place::<T>, offset));
        }
        offset
    }

    /// Moves the system held by `leaf` into this arena.
    pub(crate) fn adopt(&mut self, leaf: ErasedSystem) -> Entry {
        let mut leaf = ManuallyDrop::new(leaf);
        let (run, cold) = (leaf.run, leaf.cold);
        let offset = self.alloc(cold.size, cold.align);
        // SAFETY: the leaf's object sits at offset 0 and is `cold.size` bytes; the destination was just
        // reserved. The bytes are moved, so the leaf must not drop them: its arena is dropped without `drops`.
        unsafe {
            ptr::copy_nonoverlapping(leaf.state.base(), self.at(offset), cold.size);
            leaf.state.drops.clear();
            ManuallyDrop::drop(&mut leaf);
        }
        self.drops.push((cold.drop, offset));
        Entry {
            run,
            cold,
            state: offset,
        }
    }
}

unsafe fn drop_in_place<T>(p: *mut u8) {
    // SAFETY: `p` points at a live `T`.
    unsafe { p.cast::<T>().drop_in_place() };
}

/// Runs a system or condition; the result is a condition's value, `true` for a system.
pub type RunFn = unsafe fn(*mut u8, &mut World) -> bool;

/// The fn pointers a scheduled system needs outside its run, shared by all systems of one type.
pub struct Cold {
    pub(crate) init: unsafe fn(*mut u8, &mut World),
    pub(crate) apply: unsafe fn(*mut u8, &mut World),
    pub(crate) check_tick: unsafe fn(*mut u8, CheckChangeTicks),
    pub(crate) name: unsafe fn(*const u8) -> DebugName,
    pub(crate) flags: unsafe fn(*const u8) -> SystemStateFlags,
    pub(crate) type_id: fn() -> TypeId,
    drop: unsafe fn(*mut u8),
    size: usize,
    align: usize,
}

struct Shims<S>(PhantomData<S>);

impl<S: System> Shims<S> {
    const COLD: Cold = Cold {
        init: Self::init,
        apply: Self::apply,
        check_tick: Self::check_tick,
        name: Self::name,
        flags: Self::flags,
        type_id: TypeId::of::<S>,
        drop: drop_in_place::<S>,
        size: size_of::<S>(),
        align: align_of::<S>(),
    };

    unsafe fn init(p: *mut u8, world: &mut World) {
        // SAFETY: `p` points at a live `S`.
        discard_access(unsafe { &mut *p.cast::<S>() }.initialize(world));
    }

    unsafe fn apply(p: *mut u8, world: &mut World) {
        // SAFETY: `p` points at a live `S`.
        unsafe { &mut *p.cast::<S>() }.apply_deferred(world);
    }

    unsafe fn check_tick(p: *mut u8, check: CheckChangeTicks) {
        // SAFETY: `p` points at a live `S`.
        unsafe { &mut *p.cast::<S>() }.check_change_tick(check);
    }

    unsafe fn name(p: *const u8) -> DebugName {
        // SAFETY: `p` points at a live `S`.
        unsafe { &*p.cast::<S>() }.name()
    }

    unsafe fn flags(p: *const u8) -> SystemStateFlags {
        // SAFETY: `p` points at a live `S`.
        unsafe { &*p.cast::<S>() }.flags()
    }
}

/// Drops a system's initial access (non-generic drop glue).
#[inline(never)]
fn discard_access(_: SystemAccess) {}

unsafe fn run_system<S: System<In = (), Out = ()>>(p: *mut u8, world: &mut World) -> bool {
    // SAFETY: `p` points at a live `S`.
    unsafe { &mut *p.cast::<S>() }.run_without_applying_deferred((), world);
    true
}

unsafe fn run_condition<S: System<In = (), Out = bool>>(p: *mut u8, world: &mut World) -> bool {
    // SAFETY: `p` points at a live `S`.
    unsafe { &mut *p.cast::<S>() }.run((), world)
}

/// A system or condition stored in a schedule's [`Arena`]: `state` is its offset there.
#[derive(Clone, Copy)]
pub struct Entry {
    pub(crate) run: RunFn,
    pub(crate) cold: &'static Cold,
    pub(crate) state: u32,
}

impl Entry {
    #[inline]
    pub(crate) fn is_apply_deferred(&self) -> bool {
        (self.cold.type_id)() == TypeId::of::<crate::schedule::ApplyDeferred>()
    }
}

/// A system or condition waiting in a schedule configuration, alone in its own arena until a schedule adopts it.
pub struct ErasedSystem {
    pub(crate) run: RunFn,
    pub(crate) cold: &'static Cold,
    /// The system's type set (see [`crate::schedule::SystemTypeSet`]).
    pub(crate) set: u32,
    state: Arena,
}

impl ErasedSystem {
    pub fn system<S: System<In = (), Out = ()>>(system: S) -> Self {
        let set = system.type_set();
        Self::new(system, run_system::<S>, &Shims::<S>::COLD, set)
    }

    pub(crate) fn condition<S: System<In = (), Out = bool>>(system: S) -> Self {
        let set = system.type_set();
        Self::new(system, run_condition::<S>, &Shims::<S>::COLD, set)
    }

    fn new<S: System>(system: S, run: RunFn, cold: &'static Cold, set: u32) -> Self {
        let mut state = Arena::new();
        state.insert(system);
        Self {
            run,
            cold,
            set,
            state,
        }
    }
}
