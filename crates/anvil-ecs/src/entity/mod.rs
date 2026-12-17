//! Entity ids, their allocator and the entity-to-storage-location table.

mod allocator;
mod hash;
pub use hash::*;

use crate::nonmax::NonMaxU32;
use crate::{
    archetype::{ArchetypeId, ArchetypeRow},
    storage::{SparseSetIndex, TableId, TableRow},
};
use anvil_platform::error::Cause;
use anvil_platform::fmt::{Fmt, Sink};
use anvil_platform::log::warn;
use anvil_platform::vec::Vec;
use core::{hash::Hash, mem, num::NonZero};

/// This represents the index of an [`Entity`] within the [`Entities`] array.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct EntityIndex(NonMaxU32);

impl Fmt for EntityIndex {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        self.0.fmt(f)
    }
}

impl EntityIndex {
    const PLACEHOLDER: Self = Self(NonMaxU32::MAX);

    pub const fn new(index: NonMaxU32) -> Self {
        Self(index)
    }

    #[inline(always)]
    pub const fn index(self) -> u32 {
        self.0.get()
    }

    #[inline(always)]
    const fn to_bits(self) -> u32 {
        // SAFETY: NonMax is repr transparent.
        unsafe { mem::transmute::<NonMaxU32, u32>(self.0) }
    }

    #[inline(always)]
    const fn try_from_bits(bits: u32) -> Option<Self> {
        match NonZero::<u32>::new(bits) {
            // SAFETY: NonMax and NonZero are repr transparent.
            Some(underlying) => Some(Self(unsafe {
                mem::transmute::<NonZero<u32>, NonMaxU32>(underlying)
            })),
            None => None,
        }
    }
}

impl SparseSetIndex for EntityIndex {
    #[inline]
    fn sparse_set_index(&self) -> usize {
        self.index() as usize
    }
}

/// This tracks different versions or generations of an [`EntityIndex`].
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct EntityGeneration(u32);

impl Fmt for EntityGeneration {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        self.0.fmt(f)
    }
}

impl EntityGeneration {
    pub const FIRST: Self = Self(0);

    #[inline(always)]
    pub const fn to_bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn from_bits(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn after_versions_and_could_alias(self, versions: u32) -> (Self, bool) {
        let raw = self.0.overflowing_add(versions);
        (Self(raw.0), raw.1)
    }
}

/// Unique identifier for an entity in a [`World`](crate::world::World).
#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub struct Entity {
    index: EntityIndex,
    generation: EntityGeneration,
}

/// Raw key: `index | generation << 32` with the real (not bit-inverted) index. The two raw values the id maps
/// reserve need a generation above 1.6 billion on one slot; the maps `debug_assert` them.
impl anvil_platform::collections::IdKey for Entity {
    type Raw = u64;

    #[inline(always)]
    fn to_raw(self) -> u64 {
        u64::from(self.index.index()) | (u64::from(self.generation.to_bits()) << 32)
    }

    #[inline(always)]
    fn from_raw(raw: u64) -> Self {
        // SAFETY: `raw` came from `to_raw`, whose index half is below `u32::MAX`.
        let index = EntityIndex::new(unsafe { NonMaxU32::new_unchecked(raw as u32) });
        Self::from_index_and_generation(index, EntityGeneration::from_bits((raw >> 32) as u32))
    }
}

anvil_platform::small_key!(Entity => u64);

impl PartialEq for Entity {
    #[inline]
    fn eq(&self, other: &Entity) -> bool {
        self.to_bits() == other.to_bits()
    }
}

impl Eq for Entity {}

impl PartialOrd for Entity {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Entity {
    #[inline]
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        self.to_bits().cmp(&other.to_bits())
    }
}

impl Hash for Entity {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.to_bits().hash(state);
    }
}

impl Entity {
    #[inline(always)]
    pub const fn from_index_and_generation(
        index: EntityIndex,
        generation: EntityGeneration,
    ) -> Entity {
        Self { index, generation }
    }

    pub const PLACEHOLDER: Self = Self::from_index(EntityIndex::PLACEHOLDER);

    #[inline(always)]
    pub const fn from_index(index: EntityIndex) -> Entity {
        Self::from_index_and_generation(index, EntityGeneration::FIRST)
    }

    #[inline(always)]
    pub const fn to_bits(self) -> u64 {
        self.index.to_bits() as u64 | ((self.generation.to_bits() as u64) << 32)
    }

    #[inline(always)]
    pub const fn from_bits(bits: u64) -> Self {
        match Self::try_from_bits(bits) {
            Some(entity) => entity,
            None => panic!(),
        }
    }

    #[inline(always)]
    pub const fn try_from_bits(bits: u64) -> Option<Self> {
        let raw_index = bits as u32;
        let raw_gen = (bits >> 32) as u32;

        if let Some(index) = EntityIndex::try_from_bits(raw_index) {
            Some(Self {
                index,
                generation: EntityGeneration::from_bits(raw_gen),
            })
        } else {
            None
        }
    }

    #[inline]
    pub const fn index(self) -> EntityIndex {
        self.index
    }

    #[inline]
    pub const fn index_u32(self) -> u32 {
        self.index.index()
    }

    #[inline]
    pub const fn generation(self) -> EntityGeneration {
        self.generation
    }
}

impl Fmt for Entity {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        if self == &Self::PLACEHOLDER {
            f.put("PLACEHOLDER");
        } else {
            anvil_platform::fmt!(f, self.index(), "v", self.generation());
        }
    }
}

impl SparseSetIndex for Entity {
    #[inline]
    fn sparse_set_index(&self) -> usize {
        self.index().sparse_set_index()
    }
}

/// Allocates [`Entity`] ids uniquely.
#[derive(Default)]
pub struct EntityAllocator {
    pub(crate) inner: allocator::Allocator,
}

impl EntityAllocator {
    pub fn free(&mut self, freed: Entity) {
        self.inner.free(freed);
    }

    pub fn free_many(&mut self, freed: &[Entity]) {
        self.inner.free_many(freed);
    }

    pub fn alloc(&self) -> Entity {
        self.inner.alloc()
    }
}

/// [`Entities`] tracks all known [`EntityIndex`]s and their metadata.
#[derive(Clone)]
pub struct Entities {
    meta: Vec<EntityMeta>,
}

impl Entities {
    pub(crate) const fn new() -> Self {
        Self { meta: Vec::new() }
    }

    // ANVIL-PATCH: preserve generations and the allocator's free list across world reuse.
    pub(crate) fn clear_spawned(&mut self, allocator: &mut EntityAllocator) {
        for (index, meta) in self.meta.iter_mut().enumerate() {
            if meta.location.take().is_some() {
                let (generation, aliased) = meta.generation.after_versions_and_could_alias(1);
                meta.generation = generation;
                if aliased {
                    warn!(
                        "EntityIndex(",
                        index, ") generation wrapped on world clear, aliasing may occur"
                    );
                }
                // SAFETY: `meta` holds fewer than `u32::MAX` entries (indices are allocated below `u32::MAX`).
                let index = EntityIndex::new(unsafe { NonMaxU32::new_unchecked(index as u32) });
                allocator.free(Entity::from_index_and_generation(index, generation));
            }
        }
        allocator.inner.flush_freed();
    }

    #[inline]
    pub fn get_spawned(&self, entity: Entity) -> Result<EntityLocation, EntityNotSpawnedError> {
        let meta = self.meta.get(entity.index_u32() as usize);
        let meta = meta.unwrap_or(&EntityMeta::FRESH);
        if entity.generation() != meta.generation {
            return Err(EntityNotSpawnedError::Invalid(InvalidEntityError {
                entity,
                current_generation: meta.generation,
            }));
        };
        meta.location
            .ok_or(EntityNotSpawnedError::ValidButNotSpawned(
                EntityValidButNotSpawnedError { entity },
            ))
    }

    #[inline]
    pub fn get(&self, entity: Entity) -> Result<Option<EntityLocation>, InvalidEntityError> {
        match self.get_spawned(entity) {
            Ok(location) => Ok(Some(location)),
            Err(EntityNotSpawnedError::ValidButNotSpawned { .. }) => Ok(None),
            Err(EntityNotSpawnedError::Invalid(err)) => Err(err),
        }
    }

    #[inline]
    pub fn resolve_from_index(&self, index: EntityIndex) -> Entity {
        self.meta
            .get(index.index() as usize)
            .map(|meta| Entity::from_index_and_generation(index, meta.generation))
            .unwrap_or(Entity::from_index(index))
    }

    pub fn contains(&self, entity: Entity) -> bool {
        self.resolve_from_index(entity.index()).generation() == entity.generation()
    }

    #[inline]
    pub fn check_can_spawn_at(&self, entity: Entity) -> Result<(), SpawnError> {
        match self.get(entity) {
            Ok(Some(_)) => Err(SpawnError::AlreadySpawned),
            Ok(None) => Ok(()),
            Err(err) => Err(SpawnError::Invalid(err)),
        }
    }

    /// Updates the location of an [`EntityIndex`].
    /// # Safety
    ///  - The current location of the `index` must already be set. If not, use [`set_location`](Self::set_location).
    ///  - `location` must be valid for the entity at `index` or immediately made valid afterwards
    ///    before handing control to unknown code.
    #[inline]
    pub(crate) unsafe fn update_existing_location(
        &mut self,
        index: EntityIndex,
        location: Option<EntityLocation>,
    ) -> Option<EntityLocation> {
        // SAFETY: Caller guarantees that `index` already had a location, so `declare` must have made the index valid already.
        let meta = unsafe { self.meta.get_unchecked_mut(index.index() as usize) };
        mem::replace(&mut meta.location, location)
    }

    /// Declares the location of an [`EntityIndex`].
    /// # Safety
    ///  - `location` must be valid for the entity at `index` or immediately made valid afterwards
    ///    before handing control to unknown code.
    #[inline]
    pub(crate) unsafe fn set_location(
        &mut self,
        index: EntityIndex,
        location: Option<EntityLocation>,
    ) -> Option<EntityLocation> {
        self.ensure_index_index_is_valid(index);
        // SAFETY: We just did `ensure_index`
        unsafe { self.update_existing_location(index, location) }
    }

    #[inline]
    fn ensure_index_index_is_valid(&mut self, index: EntityIndex) {
        #[cold] // to help with branch prediction
        fn expand(meta: &mut Vec<EntityMeta>, len: usize) {
            meta.resize(len, EntityMeta::FRESH);
            meta.resize(meta.capacity(), EntityMeta::FRESH);
        }

        let index = index.index() as usize;
        if self.meta.len() <= index {
            expand(&mut self.meta, index + 1);
        }
    }

    /// Marks the `index` as free, returning the [`Entity`] to reuse that [`EntityIndex`].
    /// # Safety
    ///
    /// - `index` must be despawned (have no location) already.
    pub(crate) unsafe fn mark_free(&mut self, index: EntityIndex, generations: u32) -> Entity {
        self.ensure_index_index_is_valid(index);
        // SAFETY: We just did `ensure_index`
        let meta = unsafe { self.meta.get_unchecked_mut(index.index() as usize) };

        let (new_generation, aliased) = meta.generation.after_versions_and_could_alias(generations);
        meta.generation = new_generation;
        if aliased {
            warn!(
                "EntityIndex(",
                index, ") generation wrapped on Entities::free, aliasing may occur"
            );
        }

        Entity::from_index_and_generation(index, meta.generation)
    }

    #[inline]
    pub fn len(&self) -> u32 {
        self.meta.len() as u32
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn count_spawned(&self) -> u32 {
        self.meta
            .iter()
            .filter(|meta| meta.location.is_some())
            .count() as u32
    }
}

/// An error that occurs when a specified [`Entity`] can not be spawned.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SpawnError {
    Invalid(InvalidEntityError),
    AlreadySpawned,
}

impl Fmt for SpawnError {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        match self {
            Self::Invalid(e) => anvil_platform::fmt!(f, "Invalid id: ", e),
            Self::AlreadySpawned => {
                f.put("The entity can not be spawned as it already has a location.")
            }
        }
    }
}

impl Cause for SpawnError {}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct InvalidEntityError {
    pub entity: Entity,
    pub current_generation: EntityGeneration,
}

impl Fmt for InvalidEntityError {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        anvil_platform::fmt!(
            f,
            "The entity with ID ",
            self.entity,
            " is invalid; its index now has generation ",
            self.current_generation,
            "."
        )
    }
}

impl Cause for InvalidEntityError {}

/// An error that occurs when a specified [`Entity`] is certain to be valid and is expected to be spawned but is not spawned yet.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct EntityValidButNotSpawnedError {
    pub entity: Entity,
}

impl Fmt for EntityValidButNotSpawnedError {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        anvil_platform::fmt!(f, "The entity with ID ", self.entity, " is not spawned.")
    }
}

impl Cause for EntityValidButNotSpawnedError {}

/// An error that occurs when a specified [`Entity`] is expected to be valid and spawned but is not.
#[derive(Copy, Clone, Eq, PartialEq)]
pub enum EntityNotSpawnedError {
    Invalid(InvalidEntityError),
    ValidButNotSpawned(EntityValidButNotSpawnedError),
}

impl Fmt for EntityNotSpawnedError {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        match self {
            Self::Invalid(e) => anvil_platform::fmt!(
                f,
                "Entity despawned: ",
                e,
                "\nNote that interacting with a despawned entity is the most common cause of this error but there are others"
            ),
            Self::ValidButNotSpawned(e) => anvil_platform::fmt!(
                f,
                "Entity not yet spawned: ",
                e,
                "\nNote that interacting with a not-yet-spawned entity is the most common cause of this error but there are others"
            ),
        }
    }
}

impl Cause for EntityNotSpawnedError {}

impl From<InvalidEntityError> for EntityNotSpawnedError {
    fn from(e: InvalidEntityError) -> Self {
        Self::Invalid(e)
    }
}

impl From<EntityValidButNotSpawnedError> for EntityNotSpawnedError {
    fn from(e: EntityValidButNotSpawnedError) -> Self {
        Self::ValidButNotSpawned(e)
    }
}

#[derive(Copy, Clone)]
struct EntityMeta {
    generation: EntityGeneration,
    location: Option<EntityLocation>,
}

impl EntityMeta {
    const FRESH: EntityMeta = EntityMeta {
        generation: EntityGeneration::FIRST,
        location: None,
    };
}

/// A location of an entity in an archetype.
#[derive(Copy, Clone, PartialEq)]
#[repr(align(8))]
pub struct EntityLocation {
    pub archetype_id: ArchetypeId,

    pub archetype_row: ArchetypeRow,

    pub table_id: TableId,

    pub table_row: TableRow,
}
