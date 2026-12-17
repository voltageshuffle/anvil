//! Error types of [`World`](crate::world::World) operations.

use crate::entity::EntityNotSpawnedError;
use anvil_platform::error::Cause;
use anvil_platform::fmt::{Fmt, Sink};

/// The error type returned by [`World::try_run_schedule`](crate::world::World::try_run_schedule) if the provided schedule does not exist; holds the
/// label id.
pub struct TryRunScheduleError(pub u32);

impl Fmt for TryRunScheduleError {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        anvil_platform::fmt!(
            f,
            "The schedule `",
            crate::label::schedule_name(self.0),
            "` was not found."
        )
    }
}

/// An error that occurs when a specified [`Entity`](crate::entity::Entity) could not be despawned.
#[derive(Clone, Copy)]
pub struct EntityDespawnError(pub EntityNotSpawnedError);

impl Fmt for EntityDespawnError {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        anvil_platform::fmt!(f, "Could not despawn entity: ", self.0)
    }
}

impl Cause for EntityDespawnError {}

impl From<EntityNotSpawnedError> for EntityDespawnError {
    fn from(e: EntityNotSpawnedError) -> Self {
        Self(e)
    }
}
