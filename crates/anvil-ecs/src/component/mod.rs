//! Types for declaring and storing [`Component`]s.

mod info;
mod register;
mod required;

pub use info::*;
pub use register::*;
pub use required::*;

use crate::lifecycle::ComponentHook;
pub use anvil_ecs_macros::Component;
use core::fmt::Debug;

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

    /// Whether writes through a query's `Mut<Self>` keep the column's summary tick, which lets
    /// [`Added<Self>`](crate::query::Added) and [`Changed<Self>`](crate::query::Changed) skip unchanged tables
    /// (see [`change_detection`](crate::change_detection)). Costs one load and compare per write, so it is off
    /// unless a change filter over many unchanged rows pays for it; without it those filters test every row.
    /// Derive: `#[component(summary_tick)]`.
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
