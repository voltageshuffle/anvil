//! Resources are unique, singleton-like data types that can be accessed from systems and stored in the [`World`](crate::world::World).
//!
//! A resource type is registered as a component only for its id, layout and drop glue; its value and change ticks
//! live in one slot of the world's dense [`Resources`](crate::storage::Resources) store, found by a `u32` index
//! that `Res` / `ResMut` cache in their param state. A resource is never an entity or a component value.

pub use anvil_ecs_macros::Resource;

use crate::component::Component;

#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a `Resource`",
    label = "invalid `Resource`",
    note = "consider annotating `{Self}` with `#[derive(Resource)]`"
)]
pub trait Resource: Component {}
