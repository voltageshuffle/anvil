use crate::{
    change_detection::Tick,
    message::{MessageRegistry, ShouldUpdateMessages},
    system::{Local, Res},
    world::World,
};
use anvil_ecs_macros::SystemSet;

#[doc(hidden)]
#[derive(SystemSet, Clone, Debug, PartialEq, Eq, Hash)]
pub struct MessageUpdateSystems;

/// A system that calls [`Messages::update`](super::Messages::update) on all registered [`Messages`][super::Messages] in the world.
pub fn message_update_system(world: &mut World, mut last_change_tick: Local<Tick>) {
    let cell = world.as_unsafe_world_cell();
    // SAFETY: `world` is exclusively borrowed; the registry is borrowed alone and the update entries only touch
    // `Messages<T>` resources, never the registry itself.
    if let Some(mut registry) = unsafe { cell.get_resource_mut::<MessageRegistry>() } {
        // SAFETY: as above.
        unsafe { registry.run_updates_in_place(cell, *last_change_tick) };

        registry.should_update = match registry.should_update {
            // If we're always updating, keep doing so.
            ShouldUpdateMessages::Always => ShouldUpdateMessages::Always,
            // Disable the system until signal_message_update_system runs again.
            ShouldUpdateMessages::Waiting | ShouldUpdateMessages::Ready => {
                ShouldUpdateMessages::Waiting
            }
        };
    }
    *last_change_tick = world.change_tick();
}

/// A run condition for [`message_update_system`].
///
/// If `signal_message_update_system` has been run at least once,
/// we will wait for it to be run again before updating the messages.
///
/// Otherwise, we will always update the messages.
pub fn message_update_condition(maybe_signal: Option<Res<MessageRegistry>>) -> bool {
    match maybe_signal {
        Some(signal) => match signal.should_update {
            ShouldUpdateMessages::Always | ShouldUpdateMessages::Ready => true,
            ShouldUpdateMessages::Waiting => false,
        },
        None => true,
    }
}
