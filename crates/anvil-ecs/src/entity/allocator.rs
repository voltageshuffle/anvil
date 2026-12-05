//! The entity allocator: a free list of reusable [`Entity`] values and a cursor for fresh indices.
//!
//! Allocation through `&self` is concurrent (parallel systems share `&Entities`), `free` needs `&mut` and so never
//! overlaps an allocation. The free list must stay pinned while it grows, so it is split into [`Chunk`]s that are
//! added, never replaced; the length lives in a separate atomic ([`FreeCount`]).

use anvil_base::{
    prelude::{Box, Vec},
    sync::atomic::{AtomicPtr, AtomicU32, AtomicU64, Ordering},
};
use arrayvec::ArrayVec;
use core::mem::ManuallyDrop;
use nonmax::NonMaxU32;

use super::{Entity, EntityIndex};

/// A free-list item: an `Entity` in atomic bits (`Entity::PLACEHOLDER` while unset), so `free` can write through `&self`.
#[repr(C, align(8))]
struct Slot {
    inner_entity: AtomicU64,
}

impl Slot {
    /// Produces a meaningless empty value. This is a valid but incorrect `Entity`.
    /// It's valid because the bits do represent a valid bit pattern of an `Entity`.
    /// It's incorrect because this is in the free buffer even though the entity was never freed.
    /// Importantly, [`FreeCount`] determines which part of the free buffer is the free list.
    /// An empty slot may be in the free buffer, but should not be in the free list.
    /// This can be thought of as the `MaybeUninit` uninit in `Vec`'s excess capacity.
    const fn empty() -> Self {
        let source = Entity::PLACEHOLDER;
        Self {
            inner_entity: AtomicU64::new(source.to_bits()),
        }
    }

    /// Sets the entity at this slot.
    #[inline]
    fn set_entity(&self, entity: Entity) {
        self.inner_entity.store(entity.to_bits(), Ordering::Relaxed);
    }

    /// Gets the stored entity. The result will be [`Entity::PLACEHOLDER`] unless [`set_entity`](Self::set_entity) has been called.
    #[inline]
    fn get_entity(&self) -> Entity {
        let inner = self.inner_entity.load(Ordering::Relaxed);
        // SAFETY: This is always sourced from a proper entity.
        // Even if the low and high bits don't come from the same entity,
        // this still forms a valid entity since both the index and generation are valid.
        unsafe { Entity::try_from_bits(inner).unwrap_unchecked() }
    }
}

/// Each chunk stores a buffer of [`Slot`]s at a fixed capacity.
struct Chunk {
    /// Points to the first slot. If this is null, we need to allocate it.
    first: AtomicPtr<Slot>,
}

impl Chunk {
    /// Constructs a null [`Chunk`].
    const fn new() -> Self {
        Self {
            first: AtomicPtr::new(core::ptr::null_mut()),
        }
    }

    /// Gets the entity at the index within this chunk.
    ///
    /// # Safety
    ///
    /// [`Self::set`] must have been called on this index, and no `set` may be concurrent.
    #[inline]
    unsafe fn get(&self, index: u32) -> Entity {
        let head = self.first.load(Ordering::Relaxed);
        // SAFETY: `set` was called on this index, so the chunk is allocated and the index in bounds.
        let target = unsafe { &*head.add(index as usize) };
        target.get_entity()
    }

    /// Sets this entity at this index.
    ///
    /// # Safety
    ///
    /// Index must be in bounds.
    /// This must not be called on the same chunk concurrently.
    /// There must be a clear, strict order between this call and the previous `set`s of this `index`.
    #[inline]
    unsafe fn set(&self, index: u32, entity: Entity, chunk_capacity: u32) {
        // Relaxed is fine here since the caller ensures memory ordering.
        let ptr = self.first.load(Ordering::Relaxed);
        let head = if ptr.is_null() {
            // SAFETY: Ensured by caller.
            unsafe { self.init(chunk_capacity) }
        } else {
            ptr
        };

        // SAFETY: caller ensures it is in bounds and we are not fighting with other `set` calls or `get` calls.
        // A race condition is therefore impossible.
        // The address can't wrap or pass isize max since this addition is within an allocation.
        // For that to happen, you would first run out of memory in practice.
        let target = unsafe { &*head.add(index as usize) };

        target.set_entity(entity);
    }

    /// Initializes the chunk to be valid, returning the pointer.
    ///
    /// # Safety
    ///
    /// This must not be called concurrently with itself.
    #[cold]
    unsafe fn init(&self, chunk_capacity: u32) -> *mut Slot {
        let mut buff = ManuallyDrop::new(Vec::new());
        buff.reserve_exact(chunk_capacity as usize);
        buff.resize_with(chunk_capacity as usize, Slot::empty);
        let ptr = buff.as_mut_ptr();
        // Relaxed is fine here since this is not called concurrently.
        self.first.store(ptr, Ordering::Relaxed);
        ptr
    }

    /// Frees memory
    ///
    /// # Safety
    ///
    /// `chunk_capacity` must be the same as it was initialized with.
    unsafe fn dealloc(&mut self, chunk_capacity: u32) {
        let to_drop = *self.first.get_mut();
        if !to_drop.is_null() {
            // SAFETY: This was created in [`Self::init`] from a standard Vec.
            unsafe {
                Vec::from_raw_parts(to_drop, chunk_capacity as usize, chunk_capacity as usize);
            }
        }
    }
}

/// This is a buffer that has been split into power-of-two sized chunks, so that each chunk is pinned in memory.
/// Conceptually, each chunk is put end-to-end to form the buffer. This ultimately avoids copying elements on resize,
/// while allowing it to expand in capacity as needed. A separate system must track the length of the list in the buffer.
/// Each chunk is twice as large as the last, except for the first two which have a capacity of 512.
struct FreeBuffer([Chunk; Self::NUM_CHUNKS as usize]);

impl FreeBuffer {
    const NUM_CHUNKS: u32 = 24;
    const NUM_SKIPPED: u32 = u32::BITS - Self::NUM_CHUNKS;

    /// Constructs an empty [`FreeBuffer`].
    const fn new() -> Self {
        Self([const { Chunk::new() }; Self::NUM_CHUNKS as usize])
    }

    /// Computes the capacity of the chunk at this index within [`Self::NUM_CHUNKS`].
    /// The first 2 have length 512 (2^9) and the last has length (2^31)
    #[inline]
    const fn capacity_of_chunk(chunk_index: u32) -> u32 {
        // We do this because we're skipping the first `NUM_SKIPPED` powers, so we need to make up for them by doubling the first index.
        // This is why the first 2 indices both have a capacity of 512.
        let corrected = if chunk_index == 0 { 1 } else { chunk_index };
        // We add NUM_SKIPPED because the total capacity should be as if [`Self::NUM_CHUNKS`] were 32.
        // This skips the first NUM_SKIPPED powers.
        let corrected = corrected + Self::NUM_SKIPPED;
        // This bit shift is just 2^corrected.
        1 << corrected
    }

    /// For this index in the whole buffer, returns the index of the [`Chunk`], the index within that chunk, and the capacity of that chunk.
    #[inline]
    const fn index_info(full_index: u32) -> (u32, u32, u32) {
        // We do a `saturating_sub` because we skip the first `NUM_SKIPPED` powers to make space for the first chunk's entity count.
        // The -1 is because this is the number of chunks, but we want the index in the end.
        // We store chunks in smallest to biggest order, so we need to reverse it.
        let chunk_index = (Self::NUM_CHUNKS - 1).saturating_sub(full_index.leading_zeros());
        let chunk_capacity = Self::capacity_of_chunk(chunk_index);
        // We only need to cut off this particular bit.
        // The capacity is only one bit, and if other bits needed to be dropped, `leading` would have been greater
        let index_in_chunk = full_index & !chunk_capacity;

        (chunk_index, index_in_chunk, chunk_capacity)
    }

    /// For this index in the whole buffer, returns the [`Chunk`], the index within that chunk, and the capacity of that chunk.
    #[inline]
    fn index_in_chunk(&self, full_index: u32) -> (&Chunk, u32, u32) {
        let (chunk_index, index_in_chunk, chunk_capacity) = Self::index_info(full_index);
        // SAFETY: The `index_info` is correct.
        let chunk = unsafe { self.0.get_unchecked(chunk_index as usize) };
        (chunk, index_in_chunk, chunk_capacity)
    }

    /// # Safety
    ///
    /// [`set`](Self::set) must have been called on this index, and no `set` may be concurrent.
    unsafe fn get(&self, full_index: u32) -> Entity {
        let (chunk, index, _) = self.index_in_chunk(full_index);
        // SAFETY: ensured by the caller.
        unsafe { chunk.get(index) }
    }

    /// Sets an entity at an index.
    ///
    /// # Safety
    ///
    /// This must not be called on the same buffer concurrently.
    /// There must be a clear, strict order between this call and the previous `set`s of this `index`.
    /// Otherwise, the compiler will make unsound optimizations.
    #[inline]
    unsafe fn set(&self, full_index: u32, entity: Entity) {
        let (chunk, index, chunk_capacity) = self.index_in_chunk(full_index);
        // SAFETY: Ensured by caller and that the index is correct.
        unsafe { chunk.set(index, entity, chunk_capacity) }
    }
}

impl Drop for FreeBuffer {
    fn drop(&mut self) {
        for index in 0..Self::NUM_CHUNKS {
            let capacity = Self::capacity_of_chunk(index);
            // SAFETY: we have `&mut` and the capacity is correct.
            unsafe { self.0[index as usize].dealloc(capacity) };
        }
    }
}

/// The length of the free list, in the low bits of one atomic.
///
/// `LENGTH_0` is added so that popping an empty list (an allocation that falls through to the fresh cursor)
/// may dip below zero, which [`length`](Self::length) clamps back to 0. Fewer than `u32::MAX` such pops can happen
/// before the fresh cursor overflows, so the value never wraps. `free` (exclusive access) restores the length.
struct FreeCount(AtomicU64);

impl FreeCount {
    const LENGTH_0: u64 = 1 << 32;

    const fn new_zero_len() -> Self {
        Self(AtomicU64::new(Self::LENGTH_0))
    }

    #[inline]
    fn length(&self) -> u32 {
        self.0
            .load(Ordering::Relaxed)
            .saturating_sub(Self::LENGTH_0) as u32
    }

    /// Pops one element off the length, returning the length before.
    #[inline]
    fn pop(&self) -> u32 {
        self.0
            .fetch_sub(1, Ordering::Relaxed)
            .saturating_sub(Self::LENGTH_0) as u32
    }

    #[inline]
    fn set_length(&self, length: u32) {
        self.0
            .store(length as u64 | Self::LENGTH_0, Ordering::Relaxed);
    }
}

/// The free list: conceptually a `Vec<Entity>` of entities pending reuse.
struct FreeList {
    buffer: FreeBuffer,
    len: FreeCount,
}

impl FreeList {
    fn new() -> Self {
        Self {
            buffer: FreeBuffer::new(),
            len: FreeCount::new_zero_len(),
        }
    }

    #[inline]
    fn num_free(&self) -> u32 {
        self.len.length()
    }

    /// Appends `entities` to the free list.
    ///
    /// # Safety
    ///
    /// Must not overlap [`Self::free`] or [`Self::alloc`] calls (guaranteed by `&mut Allocator`).
    #[inline]
    unsafe fn free(&self, entities: &[Entity]) {
        let mut len = self.len.length();
        entities.iter().for_each(|&entity| {
            // SAFETY: the caller rules out concurrent `free` / `alloc`.
            unsafe { self.buffer.set(len, entity) };
            len += 1;
        });
        self.len.set_length(len);
    }

    /// Pops a freed [`Entity`] if one is available.
    ///
    /// # Safety
    ///
    /// Must not overlap [`Self::free`] calls (guaranteed by `&Allocator` vs `&mut Allocator`).
    #[inline]
    unsafe fn alloc(&self) -> Option<Entity> {
        let index = self.len.pop().checked_sub(1)?;
        // SAFETY: `index` is below the length, so `free` has set it, and `free` cannot run now.
        Some(unsafe { self.buffer.get(index) })
    }
}

struct FreshAllocator {
    /// The next never-used [`EntityIndex`].
    next_entity_index: AtomicU32,
}

impl FreshAllocator {
    #[inline]
    fn total_entity_indices(&self) -> u32 {
        self.next_entity_index.load(Ordering::Relaxed)
    }

    #[cold]
    #[inline]
    fn on_overflow() -> ! {
        panic!("too many entities")
    }

    #[inline]
    fn alloc(&self) -> Entity {
        let index = self.next_entity_index.fetch_add(1, Ordering::Relaxed);
        if index == u32::MAX {
            Self::on_overflow();
        }
        // SAFETY: `index` is not `u32::MAX`.
        Entity::from_index(unsafe { EntityIndex::new(NonMaxU32::new_unchecked(index)) })
    }
}

/// Hands out unique [`Entity`] values and reuses freed ones.
///
/// Not `Clone`: it relies on being the only holder of `free` permission.
pub(crate) struct Allocator {
    free: FreeList,
    fresh: FreshAllocator,
    /// Batches frees so the shared free list is touched once per 128 entities.
    local_free: Box<ArrayVec<Entity, 128>>,
}

impl Default for Allocator {
    fn default() -> Self {
        Self::new()
    }
}

impl Allocator {
    pub(super) fn new() -> Self {
        Self {
            free: FreeList::new(),
            fresh: FreshAllocator {
                next_entity_index: AtomicU32::new(0),
            },
            local_free: Box::new(ArrayVec::new()),
        }
    }

    #[inline]
    pub(super) fn alloc(&self) -> Entity {
        // SAFETY: `free` needs `&mut self`, which cannot coexist with this `&self`.
        unsafe { self.free.alloc() }.unwrap_or_else(|| self.fresh.alloc())
    }

    #[inline]
    pub(crate) fn total_entity_indices(&self) -> u32 {
        self.fresh.total_entity_indices()
    }

    #[inline]
    pub(crate) fn flush_freed(&mut self) {
        // SAFETY: `&mut self`.
        unsafe { self.free.free(self.local_free.as_slice()) };
        self.local_free.clear();
    }

    #[inline]
    pub(super) fn free(&mut self, entity: Entity) {
        if self.local_free.is_full() {
            self.flush_freed();
        }
        // SAFETY: the `ArrayVec` is not full or was just cleared.
        unsafe { self.local_free.push_unchecked(entity) };
    }

    #[inline]
    pub(super) fn free_many(&mut self, entities: &[Entity]) {
        if self.local_free.try_extend_from_slice(entities).is_err() {
            // SAFETY: `&mut self`.
            unsafe { self.free.free(entities) };
        }
    }
}

impl core::fmt::Debug for Allocator {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Allocator")
            .field("total_indices", &self.total_entity_indices())
            .field("total_free", &self.free.num_free())
            .finish()
    }
}
