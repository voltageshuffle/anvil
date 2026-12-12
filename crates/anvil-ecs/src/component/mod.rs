//! Types for declaring and storing [`Component`]s.

mod info;
mod register;
mod required;

pub use info::*;
pub use register::*;
pub use required::*;

use crate::{
    lifecycle::ComponentHook,
    system::{Local, SystemParam},
    world::{FromWorld, World},
};
pub use anvil_ecs_macros::Component;
use core::{fmt::Debug, marker::PhantomData, ops::Deref};

#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a `Component`",
    label = "invalid `Component`",
    note = "consider annotating `{Self}` with `#[derive(Component)]`"
)]
pub trait Component: Send + Sync + 'static {
    const STORAGE_TYPE: StorageType;

    type Mutability: ComponentMutability;

    fn on_insert() -> Option<ComponentHook> {
        None
    }

    fn on_discard() -> Option<ComponentHook> {
        None
    }

    fn on_remove() -> Option<ComponentHook> {
        None
    }

    fn on_despawn() -> Option<ComponentHook> {
        None
    }

    /// Registers required components.
    /// # Safety
    ///
    /// - `_required_components` must only contain components valid in `_components`.
    fn register_required_components(
        _component_id: ComponentId,
        _required_components: &mut RequiredComponentsRegistrator,
    ) {
    }

    const HAS_SUMMARY_TICK: bool = false;
}

mod private {
    pub trait Seal {}
}

/// The mutability option for a [`Component`]. This can either be:
pub trait ComponentMutability: private::Seal + 'static {
    const MUTABLE: bool;
}

/// Parameter indicating a [`Component`] is immutable.
pub struct Immutable;

impl private::Seal for Immutable {}

impl ComponentMutability for Immutable {
    const MUTABLE: bool = false;
}

/// Parameter indicating a [`Component`] is mutable.
pub struct Mutable;

impl private::Seal for Mutable {}

impl ComponentMutability for Mutable {
    const MUTABLE: bool = true;
}

/// The storage used for a specific component type.
#[derive(Debug, Copy, Clone, Default, Eq, PartialEq)]
pub enum StorageType {
    #[default]
    Table,
    SparseSet,
}

/// A [`SystemParam`] that provides access to the [`ComponentId`] for a specific component type.
#[derive(SystemParam)]
pub struct ComponentIdFor<'s, T: Component>(Local<'s, InitComponentId<T>>);

impl<T: Component> ComponentIdFor<'_, T> {
    #[inline]
    pub fn get(&self) -> ComponentId {
        **self
    }
}

impl<T: Component> Deref for ComponentIdFor<'_, T> {
    type Target = ComponentId;
    fn deref(&self) -> &Self::Target {
        &self.0.component_id
    }
}

impl<T: Component> From<ComponentIdFor<'_, T>> for ComponentId {
    #[inline]
    fn from(to_component_id: ComponentIdFor<T>) -> ComponentId {
        *to_component_id
    }
}

struct InitComponentId<T: Component> {
    component_id: ComponentId,
    marker: PhantomData<T>,
}

impl<T: Component> FromWorld for InitComponentId<T> {
    fn from_world(world: &mut World) -> Self {
        Self {
            component_id: world.register_component::<T>(),
            marker: PhantomData,
        }
    }
}
