//! The canonical "parent-child" [`Relationship`](crate::relationship::Relationship) for entities.

use crate::{entity::Entity, system::EntityCommands, world::EntityWorldMut};
use anvil_platform::vec::Vec;
use core::ops::Deref;
use core::slice;

/// Stores the parent entity of this child entity with this component.
#[derive(Clone, PartialEq, Eq)]
pub struct ChildOf(pub Entity);

impl ChildOf {
    #[inline]
    pub fn parent(&self) -> Entity {
        self.0
    }
}

/// Tracks which entities are children of this parent entity.
#[derive(Default, PartialEq, Eq)]
pub struct Children(Vec<Entity>);
crate::relationship!(ChildOf.0 => Children.0, linked_spawn; summary_tick);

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
