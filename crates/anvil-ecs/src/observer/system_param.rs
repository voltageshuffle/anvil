//! System parameters for working with observers.

use crate::{
    change_detection::MaybeLocation,
    event::{Event, EventKey, EventPattern, EventPatternTrigger},
    prelude::*,
};
use core::{
    fmt::Debug,
    ops::{Deref, DerefMut},
};

/// A [system parameter] used by an observer to process events. See [`Observer`] and [`Event`] for examples.
///
/// `On` contains the triggered [`Event`] data for a given run of an `Observer`. It also provides access to the
/// [`Trigger`](crate::event::Trigger).
///
/// [system parameter]: crate::system::SystemParam
// SAFETY WARNING!
// this type must _never_ expose anything with the 'w lifetime
// See the safety discussion on `Trigger` for more details.
pub struct On<'w, 't, E: EventPattern> {
    observer: Entity,
    // SAFETY WARNING: never expose this 'w lifetime
    event: &'w mut E::Event,
    // SAFETY WARNING: never expose this 'w lifetime
    trigger: &'w mut EventPatternTrigger<'t, E>,
    // SAFETY WARNING: never expose this 'w lifetime
    trigger_context: &'w TriggerContext,
}

impl<'w, 't, E: EventPattern> On<'w, 't, E> {
    /// Creates a new instance of [`On`] for the given triggered event.
    pub fn new(
        event: &'w mut E::Event,
        observer: Entity,
        trigger: &'w mut EventPatternTrigger<'t, E>,
        trigger_context: &'w TriggerContext,
    ) -> Self {
        Self {
            event,
            observer,
            trigger,
            trigger_context,
        }
    }

    /// Returns a reference to the triggered event.
    pub fn event(&self) -> &E::Event {
        self.event
    }

    /// Returns the [`Trigger`](crate::event::Trigger) context for this event.
    pub fn trigger(&self) -> &EventPatternTrigger<'t, E> {
        self.trigger
    }

    /// Returns the [`Entity`] of the [`Observer`] of the triggered event.
    /// This allows you to despawn the observer, ceasing observation.
    pub fn observer(&self) -> Entity {
        self.observer
    }

    /// Returns the source code location that triggered this observer.
    pub fn caller(&self) -> MaybeLocation {
        self.trigger_context.caller
    }
}

impl<'w, 't, E> Debug for On<'w, 't, E>
where
    E: EventPattern,
    E::Event: Event<Trigger<'t>: Debug> + Debug,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("On")
            .field("event", &self.event)
            .field("trigger", &self.trigger)
            .finish()
    }
}

impl<'w, 't, E: EventPattern> Deref for On<'w, 't, E> {
    type Target = E::Event;

    fn deref(&self) -> &Self::Target {
        self.event
    }
}

impl<'w, 't, E: EventPattern> DerefMut for On<'w, 't, E> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.event
    }
}

/// Metadata about a specific [`Event`] that triggered an observer.
///
/// This information is exposed via methods on [`On`].
pub struct TriggerContext {
    /// The [`EventKey`] the trigger targeted.
    pub event_key: EventKey,
    /// The location of the source code that triggered the observer.
    pub caller: MaybeLocation,
}
