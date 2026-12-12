//! Error types of [`World`](crate::world::World) operations.

use crate::entity::EntityNotSpawnedError;
use core::fmt;

/// The error type returned by [`World::try_run_schedule`] if the provided schedule does not exist; holds the
/// label id.
#[derive(Debug)]
pub struct TryRunScheduleError(pub u32);

impl fmt::Display for TryRunScheduleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "The schedule `{}` was not found.",
            crate::label::schedule_name(self.0)
        )
    }
}

/// An error that occurs when a specified [`Entity`] could not be despawned.
#[derive(thiserror::Error, Debug, Clone, Copy)]
#[error("Could not despawn entity: {0}")]
pub struct EntityDespawnError(#[from] pub EntityNotSpawnedError);
