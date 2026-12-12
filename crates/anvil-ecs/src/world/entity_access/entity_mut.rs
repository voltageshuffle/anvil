use crate::{
    archetype::Archetype,
    component::{Component, Mutable},
    entity::{Entity, EntityLocation},
    world::{EntityRef, Mut, unsafe_world_cell::UnsafeEntityCell},
};

use core::any::TypeId;

/// Provides mutable access to a single entity and all of its components.
pub struct EntityMut<'w> {
    cell: UnsafeEntityCell<'w>,
}

impl<'w> EntityMut<'w> {
    /// # Safety
    /// - `cell` must have permission to mutate every component of the entity.
    /// - No accesses to any of the entity's components may exist
    ///   at the same time as the returned [`EntityMut`].
    #[inline]
    pub(crate) unsafe fn new(cell: UnsafeEntityCell<'w>) -> Self {
        Self { cell }
    }

    #[inline]
    pub fn reborrow(&mut self) -> EntityMut<'_> {
        // SAFETY: We have exclusive access to the entire entity and its components; `&mut self` ensures there are no other accesses.
        unsafe { Self::new(self.cell) }
    }

    #[inline]
    pub fn into_readonly(self) -> EntityRef<'w> {
        // SAFETY: We have exclusive access to the entire entity and its components; Consuming `self` ensures there are no other accesses.
        unsafe { EntityRef::new(self.cell) }
    }

    #[inline]
    pub fn as_readonly(&self) -> EntityRef<'_> {
        // SAFETY: We have exclusive access to the entire entity and its components; `&self` ensures there are no mutable accesses.
        unsafe { EntityRef::new(self.cell) }
    }

    #[inline]
    #[must_use = "Omit the .id() call if you do not need to store the `Entity` identifier."]
    pub fn id(&self) -> Entity {
        self.cell.id()
    }

    #[inline]
    pub fn location(&self) -> EntityLocation {
        self.cell.location()
    }

    #[inline]
    pub fn archetype(&self) -> &Archetype {
        self.cell.archetype()
    }

    #[inline]
    pub fn contains<T: Component>(&self) -> bool {
        self.contains_type_id(TypeId::of::<T>())
    }

    #[inline]
    pub fn contains_type_id(&self, type_id: TypeId) -> bool {
        self.cell.contains_type_id(type_id)
    }

    #[inline]
    pub fn get<T: Component>(&self) -> Option<&'_ T> {
        self.as_readonly().get()
    }

    #[inline]
    pub fn get_mut<T: Component<Mutability = Mutable>>(&mut self) -> Option<Mut<'_, T>> {
        // SAFETY: &mut self implies exclusive access for duration of returned value
        unsafe { self.cell.get_mut() }
    }

    #[inline]
    pub fn into_mut<T: Component<Mutability = Mutable>>(self) -> Option<Mut<'w, T>> {
        // SAFETY: consuming `self` implies exclusive access
        unsafe { self.cell.get_mut() }
    }
}

impl<'w> From<EntityMut<'w>> for EntityRef<'w> {
    #[inline]
    fn from(entity: EntityMut<'w>) -> Self {
        entity.into_readonly()
    }
}

impl<'a> From<&'a EntityMut<'_>> for EntityRef<'a> {
    #[inline]
    fn from(entity: &'a EntityMut<'_>) -> Self {
        entity.as_readonly()
    }
}

impl<'w> From<&'w mut EntityMut<'_>> for EntityMut<'w> {
    #[inline]
    fn from(entity: &'w mut EntityMut<'_>) -> Self {
        entity.reborrow()
    }
}
