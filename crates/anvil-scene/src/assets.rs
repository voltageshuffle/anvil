//! Asset containers: [`Assets<T>`] owns the values, [`Handle<T>`] keeps one alive, [`AssetId<T>`] names it.
//!
//! There is no loader, server or path handle: code builds a value and [`Assets::add`]s it. An asset lives
//! while a strong [`Handle`] to it does. Dropping the last one queues the id; [`AssetFlushSystems`]
//! (`PostUpdate`) then frees the slot, so the value outlives its last handle until the next flush. An id carries
//! the slot's generation, so one that outlived its asset never names a later asset in the same slot.
//!
//! Change events are opt-in per type ([`Tracking`], [`AssetApp::init_assets_tracked`]). A tracked type collects
//! [`AssetEvent`]s as the frame goes ([`Assets::add`] → `Added`, [`Assets::get_mut`] → `Modified`, the
//! flush → `Removed`; a value raises at most one `Added` / `Modified` per flush interval) and the flush publishes
//! them as [`Assets::events`]. That slice holds the batch of the latest flush until the next one, so a system
//! that runs once a frame after the flush (`Last`, the next frame's `First` / `Update`) sees every event exactly
//! once, and several systems may read the same batch. One flush system serves every type: [`AssetApp`] files
//! each type's flush in [`AssetFlushers`].

use alloc::vec::Vec;
use core::any::TypeId;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::marker::PhantomData;
use core::mem;

use anvil_appcore::{App, PostUpdate};
use anvil_base::sync::{Arc, Weak};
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

    /// This id without its type, for maps that mix asset types.
    pub fn untyped(self) -> UntypedAssetId
    where
        T: 'static,
    {
        UntypedAssetId {
            type_id: TypeId::of::<T>(),
            bits: self.bits(),
        }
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

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct UntypedAssetId {
    type_id: TypeId,
    bits: u64,
}

/// The shared core of every clone of one handle: the id, and the queue the id goes to when the last clone drops.
struct Control<T> {
    id: AssetId<T>,
    drops: Arc<Drops<T>>,
}

impl<T> Drop for Control<T> {
    fn drop(&mut self) {
        self.drops.0.lock().push(self.id);
    }
}

/// The ids whose last handle dropped since the last [`Assets::flush`].
struct Drops<T>(Mutex<Vec<AssetId<T>>>);

/// A strong reference to an asset: the asset stays while one exists. [`Handle::default`] refers to nothing.
pub struct Handle<T>(Option<Arc<Control<T>>>);

impl<T> Handle<T> {
    pub fn id(&self) -> AssetId<T> {
        self.0.as_ref().map_or(AssetId::INVALID, |c| c.id)
    }
}

impl<T> Clone for Handle<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> Default for Handle<T> {
    fn default() -> Self {
        Self(None)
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
    /// The handles of the live value; dead once the last drops (the id is then queued for the flush).
    owner: Weak<Control<T>>,
    /// `Added` / `Modified` raised since the last flush.
    raised: bool,
}

#[derive(Resource)]
pub struct Assets<T: Asset> {
    slots: Vec<Slot<T>>,
    free: Vec<u32>,
    live: usize,
    drops: Arc<Drops<T>>,
    /// The drop queue's contents while the flush works through them.
    scratch: Vec<AssetId<T>>,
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
            drops: Arc::new(Drops(Mutex::new(Vec::new()))),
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
                    owner: Weak::new(),
                    raised: false,
                });
                (self.slots.len() - 1) as u32
            }
        };
        let slot = &mut self.slots[index as usize];
        let id = AssetId::new(index, slot.generation);
        let control = Arc::new(Control {
            id,
            drops: self.drops.clone(),
        });
        slot.owner = Arc::downgrade(&control);
        slot.value = Some(asset.into());
        self.live += 1;
        if self.tracking == Tracking::All {
            slot.raised = true;
            self.pending.push(AssetEvent::Added { id });
        }
        Handle(Some(control))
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

    /// A new strong handle to the asset `id`, `None` once its last handle dropped (or it was removed).
    pub fn get_strong_handle(&self, id: AssetId<T>) -> Option<Handle<T>> {
        let slot = self.slots.get(id.index as usize)?;
        if slot.generation != id.generation {
            return None;
        }
        slot.owner.upgrade().map(|c| Handle(Some(c)))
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
        mem::swap(&mut *self.drops.0.lock(), &mut self.scratch);
        let mut dropped = mem::take(&mut self.scratch);
        for id in dropped.drain(..) {
            self.release(id);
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
        slot.owner = Weak::new();
        slot.raised = false;
        slot.generation = slot.generation.wrapping_add(1);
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
