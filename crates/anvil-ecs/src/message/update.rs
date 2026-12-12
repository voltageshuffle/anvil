use crate::{change_detection::Tick, message::MessageRegistry, system::Local, world::World};
use anvil_ecs_macros::SystemSet;

#[doc(hidden)]
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MessageUpdateSystems;

/// Steps every registered queue once per frame (see [`MessageRegistry`]); `[simulation, frame]` last-step ticks.
pub fn message_update_system(world: &mut World, mut last_change_ticks: Local<[Tick; 2]>) {
    let cell = world.as_unsafe_world_cell();
    // SAFETY: `world` is exclusively borrowed; the registry is borrowed alone and the update entries only touch
    // `Messages<T>` resources, never the registry itself.
    if let Some(mut registry) = unsafe { cell.get_resource_mut::<MessageRegistry>() } {
        // SAFETY: as above.
        unsafe { registry.run_updates_in_place(cell, &mut last_change_ticks) };
    }
}
