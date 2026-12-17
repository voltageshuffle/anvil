//! Links entities through a [`Relationship`] component (on the source, one target entity) mirrored by a
//! [`RelationshipTarget`] component (on the target, listing its sources).

mod relationship_query;

use anvil_utils::prelude::DebugName;

use crate::{
    component::{Component, Mutable},
    entity::Entity,
    lifecycle::HookContext,
    system::{EntityCommand, Missing},
    world::{DeferredWorld, EntityWorldMut},
};
use anvil_platform::log::warn;
use anvil_platform::vec::Vec;

pub trait Relationship: Component + Sized {
    type RelationshipTarget: RelationshipTarget<Relationship = Self>;

    fn get(&self) -> Entity;

    fn on_insert(mut world: DeferredWorld, HookContext { entity, .. }: HookContext) {
        let target_entity = world.entity(entity).get::<Self>().unwrap().get();
        if let Ok(mut entity_commands) = world.commands().get_entity(target_entity) {
            entity_commands.queue(move |mut target: EntityWorldMut| {
                if let Some(mut relationship_target) = target.get_mut::<Self::RelationshipTarget>()
                {
                    relationship_target.collection_mut_risky().push(entity);
                } else {
                    target.insert(Self::RelationshipTarget::from_collection_risky(
                        anvil_platform::vec![entity],
                    ));
                }
            });
        } else {
            warn!(
                "The ",
                DebugName::type_name::<Self>(),
                "(",
                target_entity,
                ") relationship on entity ",
                entity,
                " relates to an entity that does not exist. The invalid ",
                DebugName::type_name::<Self>()
            );
            world.commands().entity(entity).remove::<Self>();
        }
    }

    fn on_discard(mut world: DeferredWorld, HookContext { entity, .. }: HookContext) {
        let target_entity = world.entity(entity).get::<Self>().unwrap().get();
        if let Ok(mut target_entity_mut) = world.get_entity_mut(target_entity)
            && let Some(mut relationship_target) =
                target_entity_mut.get_mut::<Self::RelationshipTarget>()
        {
            let sources = relationship_target.collection_mut_risky();
            if let Some(index) = sources.iter().rposition(|e| *e == entity) {
                sources.remove(index);
            }
            if relationship_target.collection().is_empty() {
                let command = |mut entity: EntityWorldMut| {
                    if entity
                        .get::<Self::RelationshipTarget>()
                        .is_some_and(|t| t.collection().is_empty())
                    {
                        entity.remove::<Self::RelationshipTarget>();
                    }
                };

                world
                    .commands()
                    .queue(command.with_entity(target_entity, Missing::Ignore));
            }
        }
    }
}

/// A [`Component`] on the target entity listing the entities that relate to it through the [`Relationship`].
pub trait RelationshipTarget: Component<Mutability = Mutable> + Sized {
    const LINKED_SPAWN: bool;
    type Relationship: Relationship<RelationshipTarget = Self>;

    fn collection(&self) -> &Vec<Entity>;
    fn collection_mut_risky(&mut self) -> &mut Vec<Entity>;

    fn from_collection_risky(collection: Vec<Entity>) -> Self;

    #[inline]
    fn iter(&self) -> core::iter::Copied<core::slice::Iter<'_, Entity>> {
        self.collection().iter().copied()
    }

    fn on_discard(mut world: DeferredWorld, HookContext { entity, .. }: HookContext) {
        let (entities, mut commands) = world.entities_and_commands();
        // SAFETY: the hook runs on a live entity that still holds `Self`.
        let relationship_target = unsafe {
            entities
                .get(entity)
                .unwrap_unchecked()
                .get::<Self>()
                .unwrap_unchecked()
        };
        for &source_entity in relationship_target.collection() {
            commands
                .entity(source_entity)
                .try_remove::<Self::Relationship>();
        }
    }

    fn on_despawn(mut world: DeferredWorld, HookContext { entity, .. }: HookContext) {
        let (entities, mut commands) = world.entities_and_commands();
        // SAFETY: as in `on_discard`.
        let relationship_target = unsafe {
            entities
                .get(entity)
                .unwrap_unchecked()
                .get::<Self>()
                .unwrap_unchecked()
        };
        for &source_entity in relationship_target.collection() {
            commands.entity(source_entity).try_despawn();
        }
    }
}
