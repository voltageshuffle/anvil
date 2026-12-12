//! The canonical "parent-child" [`Relationship`] for entities, driven by

use crate::{
    component::Component,
    entity::Entity,
    system::EntityCommands,
    world::{EntityWorldMut, FromWorld, World},
};
use alloc::vec::Vec;
use core::ops::Deref;
use core::slice;

/// Stores the parent entity of this child entity with this component.
#[derive(Component, Clone, PartialEq, Eq, Debug)]
#[relationship(relationship_target = Children)]
pub struct ChildOf(pub Entity);

impl ChildOf {
    #[inline]
    pub fn parent(&self) -> Entity {
        self.0
    }
}

impl FromWorld for ChildOf {
    #[inline(always)]
    fn from_world(_world: &mut World) -> Self {
        ChildOf(Entity::PLACEHOLDER)
    }
}

/// Tracks which entities are children of this parent entity.
#[derive(Component, Default, Debug, PartialEq, Eq)]
#[relationship_target(relationship = ChildOf, linked_spawn)]
pub struct Children(Vec<Entity>);

impl<'a> IntoIterator for &'a Children {
    type Item = <Self::IntoIter as Iterator>::Item;

    type IntoIter = slice::Iter<'a, Entity>;

    #[inline(always)]
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl Deref for Children {
    type Target = [Entity];

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl EntityCommands<'_> {
    pub fn add_child(&mut self, child: Entity) -> &mut Self {
        self.queue(move |mut parent: EntityWorldMut| {
            let id = parent.id();
            parent.world_scope(|world| {
                world.entity_mut(child).insert(ChildOf(id));
            });
        })
    }
}
