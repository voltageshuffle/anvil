//! [`Event`] functionality.
mod trigger;

pub use anvil_ecs_macros::{EntityEvent, Event};
pub use trigger::*;

use crate::{
    bundle::Bundle,
    component::{Component, ComponentId},
    entity::Entity,
    world::World,
};
use core::marker::PhantomData;

/// An [`Event`] is something that "happens" at a given moment.
///
/// To make an [`Event`] "happen", you "trigger" it on a [`World`] using [`World::trigger`] or via a [`Command`](crate::system::Command)
/// using [`Commands::trigger`](crate::system::Commands::trigger). This causes any [`Observer`](crate::observer::Observer) watching for that
/// [`Event`] to run _immediately_, as part of the [`World::trigger`] call.
///
/// First, we create an [`Event`] type, typically by deriving the trait.
///
/// Then, we add an [`Observer`](crate::observer::Observer) to watch for this event type:
///
/// Finally, we trigger the event by calling [`World::trigger`](World::trigger).
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an `Event`",
    label = "invalid `Event`",
    note = "consider annotating `{Self}` with `#[derive(Event)]`"
)]
pub trait Event: Send + Sync + Sized + 'static {
    /// Defines which observers will run, what data will be passed to them, and the order they will be run in. See [`Trigger`] for more info.
    type Trigger<'a>: Trigger<Self>;
}

/// Trait for types that can be 'matched' on by [`Observer`]s to register additional
/// metadata for an [`Event`] trigger. All [`Event`]s are also implicitly
/// [`EventPattern`]s, but this trait can be manually implemented.
///
/// The following are lifecycle [`EventPattern`]s that register components
/// to watch for via their generic [`Bundle`] type parameter:
///
/// - [`Add`]
/// - [`Insert`]
/// - [`Discard`]
/// - [`Remove`]
/// - [`Despawn`]
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not an `Event` or `EventPattern`",
    label = "invalid `EventPattern`",
    note = "consider annotating `{Self}` with `#[derive(Event)]` or implementing `EventPattern` manually"
)]
pub trait EventPattern: Send + Sync + 'static {
    /// The event type being observed.
    type Event: Event;

    /// Components to watch for this event. This is used by [`EntityComponentsTrigger`]
    /// to determine which entities to run observers for.
    ///
    /// See [`EntityComponentsTrigger`] for more info.
    type Components: Bundle;
}

// All events are implicitly EventPatterns, with no additional components.
impl<E: Event> EventPattern for E {
    type Event = Self;
    type Components = ();
}

/// An [`EntityEvent`] is an [`Event`] that is triggered for a specific [`EntityEvent::event_target`] entity:
///
/// [`EntityEvent`] will set [`EntityEvent::event_target`] automatically for named structs with an `entity` field name (as seen above). It also works for tuple structs
/// whose only field is [`Entity`]:
///
/// The [`EntityEvent::event_target`] can also be manually set using the `#[event_target]` field attribute:
///
/// You may also use any type which implements [`ContainsEntity`](crate::entity::ContainsEntity) as the event target.
pub trait EntityEvent: Event {
    /// The [`Entity`] "target" of this [`EntityEvent`]. When triggered, this will run observers that watch for this specific entity.
    fn event_target(&self) -> Entity;
}

impl World {
    /// Generates the [`EventKey`] for this event type.
    ///
    /// If this type has already been registered,
    /// this will return the existing [`EventKey`].
    ///
    /// This is used by various dynamically typed observer APIs,
    /// such as [`DeferredWorld::trigger_raw`](crate::world::DeferredWorld::trigger_raw).
    pub fn register_event_key<E: Event>(&mut self) -> EventKey {
        EventKey(self.register_component::<EventWrapperComponent<E>>())
    }
}

/// An internal type that implements [`Component`] for a given [`Event`] type.
///
/// This exists so we can easily get access to a unique [`ComponentId`] for each [`Event`] type,
/// without requiring that [`Event`] types implement [`Component`] directly.
/// [`ComponentId`] is used internally as a unique identifier for events because they are:
///
/// - Unique to each event type.
/// - Can be quickly generated and looked up.
/// - Are compatible with dynamic event types, which aren't backed by a Rust type.
///
/// This type is an implementation detail and should never be made public.
#[derive(Component)]
struct EventWrapperComponent<E: Event>(PhantomData<E>);

/// A unique identifier for an [`Event`], used by [observers].
///
/// For dynamic events not backed by a Rust type, create an `EventKey` from
/// a [`ComponentId`] using [`EventKey::new`].
#[derive(Debug, Copy, Clone, Hash, Ord, PartialOrd, Eq, PartialEq)]
pub struct EventKey(pub(crate) ComponentId);
