//! Asset containers: [`Assets<T>`] owns the values, [`Handle<T>`] keeps one alive, [`AssetId<T>`] names it.
//!
//! There is no loader, server or path handle: code builds a value and [`Assets::add`]s it. An asset lives
//! while a strong [`Handle`] to it does. Dropping the last one queues the id; [`AssetFlushSystems`]
//! (`PostUpdate`) then frees the slot, so the value outlives its last handle until the next flush. An id carries
//! the slot's generation, so one that outlived its asset never names a later asset in the same slot.
//!
//! A [`Handle`] is the id plus the address of its slot's atomic cell (generation and strong count) in the leaked
//! column the [`Assets`] owns; clone and drop are one atomic op, no per-asset heap block. A [`WeakHandle`] is the
//! same pair and [`WeakHandle::upgrade`] succeeds while the cell still has that generation and a nonzero count.
//!
//! Change events are opt-in per type ([`Tracking`], [`AssetApp::init_assets_tracked`]). A tracked type collects
//! [`AssetEvent`]s as the frame goes ([`Assets::add`] → `Added`, [`Assets::get_mut`] → `Modified`, the
//! flush → `Removed`; a value raises at most one `Added` / `Modified` per flush interval) and the flush publishes
//! them as [`Assets::events`]. That slice holds the batch of the latest flush until the next one, so a system
//! that runs once a frame after the flush (`Last`, the next frame's `First` / `Update`) sees every event exactly
//! once, and several systems may read the same batch. One flush system serves every type: [`AssetApp`] files
//! each type's flush in [`AssetFlushers`].

use alloc::boxed::Box;
use alloc::vec::Vec;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::mem;

use core::ptr;
use core::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use anvil_appcore::{App, PostUpdate};
use anvil_ecs::prelude::*;
use anvil_platform::sync::Mutex;

pub trait Asset: Send + Sync + 'static {}

impl<T: Send + Sync + 'static> Asset for T {}

/// The name of an asset: its slot and the slot's generation. Valid ids are never reused.
pub struct AssetId<T> {
    index: u32,
    generation: u32,
    marker: PhantomData<fn() -> T>,
}

impl<T> AssetId<T> {
    /// Names no asset: what [`Handle::default`] holds.
    pub const INVALID: Self = Self::new(u32::MAX, 0);

    const fn new(index: u32, generation: u32) -> Self {
        Self {
            index,
            generation,
            marker: PhantomData,
        }
    }

    const fn bits(self) -> u64 {
        (self.generation as u64) << 32 | self.index as u64
    }

    const fn from_bits(bits: u64) -> Self {
        Self::new(bits as u32, (bits >> 32) as u32)
    }
}

impl<T> Clone for AssetId<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for AssetId<T> {}

impl<T> Default for AssetId<T> {
    fn default() -> Self {
        Self::INVALID
    }
}

impl<T> PartialEq for AssetId<T> {
    fn eq(&self, other: &Self) -> bool {
        self.bits() == other.bits()
    }
}

impl<T> Eq for AssetId<T> {}

impl<T> PartialOrd for AssetId<T> {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl<T> Ord for AssetId<T> {
    fn cmp(&self, other: &Self) -> core::cmp::Ordering {
        (self.index, self.generation).cmp(&(other.index, other.generation))
    }
}

impl<T> Hash for AssetId<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.bits());
    }
}

impl<T> fmt::Debug for AssetId<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "AssetId({}v{})", self.index, self.generation)
    }
}

impl<T> From<&Handle<T>> for AssetId<T> {
    fn from(handle: &Handle<T>) -> Self {
        handle.id()
    }
}

/// Cells per [`Chunk`]: a chunk is one 4 KiB page, a `Control` pointer and the cells.
const CHUNK_CELLS: usize = 510;
const CHUNKS: usize = 1 << 12;
const CHUNK_BYTES: usize = 4096;
const COUNT_MASK: u64 = u32::MAX as u64;

/// One page of the cell column, aligned to its size so a cell's address names its page ([`queue_last`]).
#[repr(C, align(4096))]
struct Chunk {
    control: *const Control,
    cells: [AtomicU64; CHUNK_CELLS],
}

/// The part of one [`Assets`] its handles reach without it: the cell column and the drop queue. Leaked, so it lives
/// as long as the app and a handle that outlives its [`Assets`] stays sound.
///
/// A slot's cell packs its generation (high half) and strong count (low half), so a [`WeakHandle`] upgrades without
/// the [`Assets`]. The column is append-only chunks (a handle holds the address of its cell while the owner grows
/// the column, so it cannot be a `Vec`): each chunk is leaked and published once. A handle keeps the cell's address,
/// so clone and drop are one atomic op, as with a heap-block refcount; only the last drop finds the queue from the chunk.
struct Control {
    chunks: [AtomicPtr<Chunk>; CHUNKS],
    /// The ids (as [`AssetId::bits`]) whose last handle dropped since the last [`Assets::flush`].
    drops: Mutex<Vec<u64>>,
}

impl Control {
    /// Makes the cell of slot `index` exist; only the owning [`Assets`] calls it, before it hands out the slot.
    fn reserve(&self, index: u32) {
        let chunk = index as usize / CHUNK_CELLS;
        assert!(
            chunk < CHUNKS,
            "more than {} assets of one type",
            CHUNKS * CHUNK_CELLS
        );
        if self.chunks[chunk].load(Ordering::Relaxed).is_null() {
            // SAFETY: a null pointer and zero cells are valid `Chunk` bytes.
            let mut page: Box<Chunk> = unsafe { Box::<Chunk>::new_zeroed().assume_init() };
            page.control = self;
            self.chunks[chunk].store(Box::leak(page), Ordering::Release);
        }
    }

    /// The cell of slot `index`, which [`Control::reserve`] has made exist.
    #[inline]
    fn cell(&self, index: u32) -> &'static AtomicU64 {
        let page = self.chunks[index as usize / CHUNK_CELLS].load(Ordering::Acquire);
        debug_assert!(!page.is_null());
        // SAFETY: the chunk was published (leaked, never freed) before any handle to `index` existed.
        unsafe { &(*page).cells[index as usize % CHUNK_CELLS] }
    }
}

/// Queues `bits` on the drop queue of the [`Control`] owning the chunk `cell` lies in: a handle's last drop.
#[cold]
fn queue_last(cell: &'static AtomicU64, bits: u64) {
    let page = (ptr::from_ref(cell).addr() & !(CHUNK_BYTES - 1)) as *const Chunk;
    // SAFETY: `cell` lies in a leaked, `CHUNK_BYTES`-aligned `Chunk` whose `control` is the leaked owner.
    unsafe { (*(*page).control).drops.lock().push(bits) }
}

/// A strong reference to an asset: the asset stays while one exists. [`Handle::default`] refers to nothing.
/// The id is inline so reading it never leaves the component. Cloning and dropping adjust the slot's count in the
/// owner's [`Control`] column; the last drop queues the id for the next flush.
pub struct Handle<T> {
    id: AssetId<T>,
    cell: Option<&'static AtomicU64>,
}

impl<T> Handle<T> {
    #[inline]
    pub fn id(&self) -> AssetId<T> {
        self.id
    }

    /// A reference that does not keep the asset alive, for caches that must not be what holds it.
    pub fn downgrade(&self) -> WeakHandle<T> {
        WeakHandle {
            id: self.id,
            cell: self.cell,
        }
    }
}

/// A [`Handle`] that does not keep its asset alive ([`Handle::downgrade`]): the id and the slot's cell, whose
/// generation and strong count say whether the asset still lives.
pub struct WeakHandle<T> {
    id: AssetId<T>,
    cell: Option<&'static AtomicU64>,
}

impl<T> WeakHandle<T> {
    /// A strong handle again, `None` once the last strong one dropped (or the asset was freed).
    pub fn upgrade(&self) -> Option<Handle<T>> {
        let cell = self.cell?;
        let generation = u64::from(self.id.generation);
        let mut now = cell.load(Ordering::Relaxed);
        loop {
            if now >> 32 != generation || now & COUNT_MASK == 0 {
                return None;
            }
            match cell.compare_exchange_weak(now, now + 1, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => {
                    return Some(Handle {
                        id: self.id,
                        cell: Some(cell),
                    });
                }
                Err(seen) => now = seen,
            }
        }
    }

    /// Whether a strong handle still exists.
    pub fn is_alive(&self) -> bool {
        self.cell.is_some_and(|cell| {
            let now = cell.load(Ordering::Relaxed);
            now >> 32 == u64::from(self.id.generation) && now & COUNT_MASK != 0
        })
    }
}

impl<T> Clone for WeakHandle<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for WeakHandle<T> {}

impl<T> Clone for Handle<T> {
    #[inline]
    fn clone(&self) -> Self {
        if let Some(cell) = self.cell {
            cell.fetch_add(1, Ordering::Relaxed);
        }
        Self {
            id: self.id,
            cell: self.cell,
        }
    }
}

impl<T> Drop for Handle<T> {
    #[inline]
    fn drop(&mut self) {
        if let Some(cell) = self.cell
            && cell.fetch_sub(1, Ordering::AcqRel) & COUNT_MASK == 1
        {
            queue_last(cell, self.id.bits());
        }
    }
}

impl<T> Default for Handle<T> {
    fn default() -> Self {
        Self {
            id: AssetId::INVALID,
            cell: None,
        }
    }
}

impl<T> PartialEq for Handle<T> {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl<T> Eq for Handle<T> {}

impl<T> Hash for Handle<T> {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id().hash(state);
    }
}

impl<T> fmt::Debug for Handle<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Handle").field(&self.id()).finish()
    }
}

pub enum AssetEvent<T> {
    Added { id: AssetId<T> },
    Modified { id: AssetId<T> },
    Removed { id: AssetId<T> },
}

impl<T> AssetEvent<T> {
    pub fn id(&self) -> AssetId<T> {
        match *self {
            Self::Added { id } | Self::Modified { id } | Self::Removed { id } => id,
        }
    }
}

impl<T> Clone for AssetEvent<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T> Copy for AssetEvent<T> {}

impl<T> PartialEq for AssetEvent<T> {
    fn eq(&self, other: &Self) -> bool {
        mem::discriminant(self) == mem::discriminant(other) && self.id() == other.id()
    }
}

impl<T> Eq for AssetEvent<T> {}

impl<T> fmt::Debug for AssetEvent<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (name, id) = match self {
            Self::Added { id } => ("Added", id),
            Self::Modified { id } => ("Modified", id),
            Self::Removed { id } => ("Removed", id),
        };
        f.debug_struct(name).field("id", id).finish()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Tracking {
    #[default]
    Off,
    Removed,
    All,
}

struct Slot<T> {
    generation: u32,
    value: Option<T>,
    /// `Added` / `Modified` raised since the last flush.
    raised: bool,
}

#[derive(Resource)]
pub struct Assets<T: Asset> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    live: usize,
    control: &'static Control,
    /// The drop queue's contents while the flush works through them.
    scratch: Vec<u64>,
    tracking: Tracking,
    pending: Vec<AssetEvent<T>>,
    events: Vec<AssetEvent<T>>,
}

impl<T: Asset> Default for Assets<T> {
    fn default() -> Self {
        Self::new(Tracking::Off)
    }
}

impl<T: Asset> Assets<T> {
    pub fn new(tracking: Tracking) -> Self {
        Self {
            slots: Vec::new(),
            free: Vec::new(),
            live: 0,
            control: Box::leak(Box::new(Control {
                chunks: [const { AtomicPtr::new(ptr::null_mut()) }; CHUNKS],
                drops: Mutex::new(Vec::new()),
            })),
            scratch: Vec::new(),
            tracking,
            pending: Vec::new(),
            events: Vec::new(),
        }
    }

    /// Stores `asset`; it lives while the returned handle (or a clone) does.
    pub fn add(&mut self, asset: impl Into<T>) -> Handle<T> {
        let index = match self.free.pop() {
            Some(index) => index,
            None => {
                self.slots.push(Slot {
                    generation: 0,
                    value: None,
                    raised: false,
                });
                let index = (self.slots.len() - 1) as u32;
                self.control.reserve(index);
                index
            }
        };
        let slot = &mut self.slots[index as usize];
        let id = AssetId::new(index, slot.generation);
        slot.value = Some(asset.into());
        let cell = self.control.cell(index);
        cell.store(u64::from(slot.generation) << 32 | 1, Ordering::Relaxed);
        self.live += 1;
        if self.tracking == Tracking::All {
            slot.raised = true;
            self.pending.push(AssetEvent::Added { id });
        }
        Handle {
            id,
            cell: Some(cell),
        }
    }

    pub fn get(&self, id: impl Into<AssetId<T>>) -> Option<&T> {
        let id = id.into();
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.value.as_ref()
    }

    /// The asset for editing; a [`Tracking::All`] type records `Modified`.
    pub fn get_mut(&mut self, id: impl Into<AssetId<T>>) -> Option<&mut T> {
        let id = id.into();
        let slot = self.slots.get_mut(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        let value = slot.value.as_mut()?;
        if self.tracking == Tracking::All && !slot.raised {
            slot.raised = true;
            self.pending.push(AssetEvent::Modified { id });
        }
        Some(value)
    }

    pub fn contains(&self, id: impl Into<AssetId<T>>) -> bool {
        self.get(id).is_some()
    }

    pub fn iter(&self) -> impl Iterator<Item = (AssetId<T>, &T)> {
        self.slots.iter().enumerate().filter_map(|(index, slot)| {
            let value = slot.value.as_ref()?;
            Some((AssetId::new(index as u32, slot.generation), value))
        })
    }

    pub fn len(&self) -> usize {
        self.live
    }

    pub fn is_empty(&self) -> bool {
        self.live == 0
    }

    /// The events of the latest [`Assets::flush`]; empty for a [`Tracking::Off`] type.
    pub fn events(&self) -> &[AssetEvent<T>] {
        &self.events
    }

    /// Frees the assets whose last handle dropped and publishes the collected events.
    pub fn flush(&mut self) {
        mem::swap(&mut *self.control.drops.lock(), &mut self.scratch);
        let mut dropped = mem::take(&mut self.scratch);
        for bits in dropped.drain(..) {
            self.release(AssetId::from_bits(bits));
        }
        self.scratch = dropped;
        if self.tracking == Tracking::Off {
            return;
        }
        if self.tracking == Tracking::All {
            for event in &self.pending {
                if let AssetEvent::Added { id } | AssetEvent::Modified { id } = *event
                    && let Some(slot) = self.slots.get_mut(id.index as usize)
                    && slot.generation == id.generation
                {
                    slot.raised = false;
                }
            }
        }
        self.events.clear();
        mem::swap(&mut self.events, &mut self.pending);
    }

    fn release(&mut self, id: AssetId<T>) {
        let Some(slot) = self.slots.get_mut(id.index as usize) else {
            return;
        };
        if slot.generation != id.generation {
            return;
        }
        slot.raised = false;
        slot.generation = slot.generation.wrapping_add(1);
        self.control
            .cell(id.index)
            .store(u64::from(slot.generation) << 32, Ordering::Relaxed);
        let value = slot.value.take();
        self.free.push(id.index);
        self.live -= 1;
        if self.tracking != Tracking::Off {
            self.pending.push(AssetEvent::Removed { id });
        }
        drop(value);
    }
}

/// Runs every registered type's [`Assets::flush`] in `PostUpdate`; order against it with this set.
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AssetFlushSystems;

/// The per-type flush functions `flush_assets` runs, in registration order.
#[derive(Resource, Default)]
pub struct AssetFlushers(Vec<fn(&mut World)>);

fn flush<T: Asset>(world: &mut World) {
    if let Some(mut assets) = world.get_resource_mut::<Assets<T>>() {
        assets.bypass_change_detection().flush();
    }
}

fn flush_assets(world: &mut World) {
    for i in 0..world.resource::<AssetFlushers>().0.len() {
        let flush = world.resource::<AssetFlushers>().0[i];
        flush(world);
    }
}

/// Registers asset types with the app.
pub trait AssetApp {
    /// An [`Assets<T>`] without events; a type already registered keeps its [`Tracking`].
    fn init_assets<T: Asset>(&mut self) -> &mut Self {
        self.init_assets_tracked::<T>(Tracking::Off)
    }

    /// An [`Assets<T>`] collecting the events `tracking` names, flushed in [`AssetFlushSystems`].
    fn init_assets_tracked<T: Asset>(&mut self, tracking: Tracking) -> &mut Self;
}

impl AssetApp for App {
    fn init_assets_tracked<T: Asset>(&mut self, tracking: Tracking) -> &mut Self {
        if self.world().contains_resource::<Assets<T>>() {
            return self;
        }
        if !self.world().contains_resource::<AssetFlushers>() {
            self.init_resource::<AssetFlushers>()
                .add_systems(PostUpdate, flush_assets.in_set(AssetFlushSystems));
        }
        self.insert_resource(Assets::<T>::new(tracking));
        self.world_mut()
            .resource_mut::<AssetFlushers>()
            .0
            .push(flush::<T>);
        self
    }
}

/// A side table keyed by [`AssetId`]: one dense slot per [`Assets`] slot, the id's generation guarding against a
/// stale id. Caches of per-asset derived data use it instead of a hash map.
pub struct AssetTable<T, V> {
    slots: Vec<Option<(u32, V)>>,
    marker: PhantomData<fn() -> T>,
}

impl<T, V> Default for AssetTable<T, V> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            marker: PhantomData,
        }
    }
}

impl<T, V> AssetTable<T, V> {
    #[inline]
    pub fn get(&self, id: AssetId<T>) -> Option<&V> {
        match self.slots.get(id.index as usize) {
            Some(Some((generation, value))) if *generation == id.generation => Some(value),
            _ => None,
        }
    }

    #[inline]
    pub fn get_mut(&mut self, id: AssetId<T>) -> Option<&mut V> {
        match self.slots.get_mut(id.index as usize) {
            Some(Some((generation, value))) if *generation == id.generation => Some(value),
            _ => None,
        }
    }

    /// Stores `value` for `id`, replacing whatever the slot held (any generation).
    pub fn insert(&mut self, id: AssetId<T>, value: V) {
        let index = id.index as usize;
        if index >= self.slots.len() {
            self.slots.resize_with(index + 1, || None);
        }
        self.slots[index] = Some((id.generation, value));
    }

    pub fn remove(&mut self, id: AssetId<T>) -> Option<V> {
        match self.slots.get_mut(id.index as usize) {
            Some(slot) if slot.as_ref().is_some_and(|(g, _)| *g == id.generation) => {
                slot.take().map(|(_, value)| value)
            }
            _ => None,
        }
    }

    pub fn clear(&mut self) {
        self.slots.fill_with(|| None);
    }
}
