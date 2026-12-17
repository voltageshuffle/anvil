use anvil_platform::error::Cause;
use anvil_platform::fmt::{Fmt, Sink};

use crate::{
    archetype::ArchetypeId,
    entity::{Entity, EntityNotSpawnedError},
};

/// An error that occurs when retrieving a specific [`Entity`]'s query result from [`Query`](crate::system::Query) or [`QueryState`](crate::query::QueryState).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum QueryEntityError {
    QueryDoesNotMatch(Entity, ArchetypeId),
    NotSpawned(EntityNotSpawnedError),
}

impl Fmt for QueryEntityError {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        match self {
            Self::QueryDoesNotMatch(e, _) => {
                anvil_platform::fmt!(f, "The query does not match entity ", e)
            }
            Self::NotSpawned(e) => e.fmt(f),
        }
    }
}

impl Cause for QueryEntityError {}

impl From<EntityNotSpawnedError> for QueryEntityError {
    fn from(e: EntityNotSpawnedError) -> Self {
        Self::NotSpawned(e)
    }
}
