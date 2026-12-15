//! Component lifecycle: hooks (`on_insert`, `on_discard`, `on_remove`, `on_despawn`; fixed per component type) and the
//! removal queues read by [`RemovedComponents`].
use crate::{
    change_detection::Tick,
    component::{Component, ComponentId},
    entity::Entity,
    message::{Message, MessageCursor, MessageIterator, Messages},
    storage::SparseSet,
    system::{Local, ReadOnlySystemParam, SystemAccess, SystemMeta, SystemParam},
    world::{DeferredWorld, FromWorld, World, unsafe_world_cell::UnsafeWorldCell},
};

use core::{
    fmt::Debug,
    iter,
    marker::PhantomData,
    ops::{Deref, DerefMut},
};

/// The type used for [`Component`] lifecycle hooks such as `on_insert` or `on_remove`.
pub type ComponentHook = for<'w> fn(DeferredWorld<'w>, HookContext);

/// Context provided to a [`ComponentHook`].
#[derive(Clone, Copy, Debug)]
pub struct HookContext {
    pub entity: Entity,
    pub component_id: ComponentId,
}

/// The hooks of a [`Component`], copied from its trait impl when it is registered.
#[derive(Debug, Clone, Default)]
pub struct ComponentHooks {
    pub(crate) on_insert: Option<ComponentHook>,
    pub(crate) on_discard: Option<ComponentHook>,
    pub(crate) on_remove: Option<ComponentHook>,
    pub(crate) on_despawn: Option<ComponentHook>,
}

impl ComponentHooks {
    pub(crate) fn update_from_component<C: Component + ?Sized>(&mut self) -> &mut Self {
        self.on_insert = C::on_insert();
        self.on_discard = C::on_discard();
        self.on_remove = C::on_remove();
        self.on_despawn = C::on_despawn();
        self
    }
}

/// Wrapper around [`Entity`] for [`RemovedComponents`].
#[derive(Message, Debug, Clone)]
pub struct RemovedComponentEntity(Entity);

impl From<RemovedComponentEntity> for Entity {
    #[inline]
    fn from(value: RemovedComponentEntity) -> Self {
        value.0
    }
}

#[derive(Debug)]
pub struct RemovedComponentReader<T>
where
    T: Component,
{
    reader: MessageCursor<RemovedComponentEntity>,
    marker: PhantomData<T>,
}

impl<T: Component> Default for RemovedComponentReader<T> {
    fn default() -> Self {
        Self {
            reader: Default::default(),
            marker: PhantomData,
        }
    }
}

impl<T: Component> Deref for RemovedComponentReader<T> {
    type Target = MessageCursor<RemovedComponentEntity>;
    fn deref(&self) -> &Self::Target {
        &self.reader
    }
}

impl<T: Component> DerefMut for RemovedComponentReader<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.reader
    }
}

/// Stores the [`RemovedComponents`] event buffers for all types of component in a given [`World`].
#[derive(Default, Debug)]
pub struct RemovedComponentMessages {
    event_sets: SparseSet<ComponentId, Messages<RemovedComponentEntity>>,
}

impl RemovedComponentMessages {
    pub(crate) fn clear(&mut self) {
        for (_, messages) in self.event_sets.iter_mut() {
            messages.clear();
        }
    }

    pub fn update(&mut self) {
        for (_component_id, messages) in self.event_sets.iter_mut() {
            messages.update();
        }
    }

    pub fn get(
        &self,
        component_id: impl Into<ComponentId>,
    ) -> Option<&Messages<RemovedComponentEntity>> {
        self.event_sets.get(component_id.into())
    }

    /// # Safety
    /// `component_id` must have been passed to [`Self::watch`].
    #[inline]
    pub(crate) unsafe fn get_unchecked(
        &self,
        component_id: ComponentId,
    ) -> &Messages<RemovedComponentEntity> {
        // SAFETY: forwarded; queues are never removed once watched.
        unsafe { self.event_sets.get_unchecked(component_id) }
    }

    /// Starts recording removals of `component_id`; called when a [`RemovedComponents`] param is initialised.
    pub(crate) fn watch(&mut self, component_id: ComponentId) {
        self.event_sets
            .get_or_insert_with(component_id, Default::default);
    }

    /// Records a removal; component types no [`RemovedComponents`] reads have no queue and are skipped.
    #[inline]
    pub fn write(&mut self, component_id: impl Into<ComponentId>, entity: Entity) {
        if let Some(messages) = self.event_sets.get_mut(component_id.into()) {
            messages.write(RemovedComponentEntity(entity));
        }
    }
}

/// A [`SystemParam`] that yields entities that had their `T` [`Component`] removed.
#[derive(SystemParam)]
pub struct RemovedComponents<'w, 's, T: Component> {
    component_id: Local<'s, WatchedId<T>>,
    reader: Local<'s, RemovedComponentReader<T>>,
    message_sets: &'w RemovedComponentMessages,
}

/// The id of `T`, registered and watched for removals at param init.
struct WatchedId<T: Component> {
    id: ComponentId,
    marker: PhantomData<T>,
}

impl<T: Component> FromWorld for WatchedId<T> {
    fn from_world(world: &mut World) -> Self {
        let id = world.register_component::<T>();
        world.removed_components.watch(id);
        Self {
            id,
            marker: PhantomData,
        }
    }
}

/// Iterator over entities that had a specific component removed.
pub type RemovedIter<'a> = iter::Map<
    iter::Cloned<MessageIterator<'a, RemovedComponentEntity>>,
    fn(RemovedComponentEntity) -> Entity,
>;

impl<'w, 's, T: Component> RemovedComponents<'w, 's, T> {
    /// Invariant: `WatchedId::from_world` created this queue at param init and queues are never removed.
    #[inline]
    fn queue(&self) -> &'w Messages<RemovedComponentEntity> {
        debug_assert!(self.message_sets.get(self.component_id.id).is_some());
        // SAFETY: the invariant above.
        unsafe { self.message_sets.get_unchecked(self.component_id.id) }
    }

    pub fn read(&mut self) -> RemovedIter<'_> {
        let messages = self.queue();
        self.reader
            .read(messages)
            .cloned()
            .map(RemovedComponentEntity::into)
    }

    pub fn is_empty(&self) -> bool {
        self.reader.is_empty(self.queue())
    }

    pub fn clear(&mut self) {
        let messages = self.queue();
        self.reader.clear(messages);
    }
}

// SAFETY: Only reads World removed component messages
unsafe impl<'a> ReadOnlySystemParam for &'a RemovedComponentMessages {}

// SAFETY: no component value access.
unsafe impl<'a> SystemParam for &'a RemovedComponentMessages {
    type State = ();
    type Item<'w, 's> = &'w RemovedComponentMessages;

    fn init_state(_world: &mut World) -> Self::State {}

    fn init_access(
        _state: &Self::State,
        system_meta: &mut SystemMeta,
        system_access: &mut SystemAccess,
        _world: &mut World,
    ) {
        system_access.require_shared_access::<Self>(system_meta);
    }

    #[inline]
    unsafe fn get_param<'w, 's>(
        _state: &'s mut Self::State,
        _system_meta: &SystemMeta,
        world: UnsafeWorldCell<'w>,
        _change_tick: Tick,
    ) -> Self::Item<'w, 's> {
        world.removed_components()
    }
}
