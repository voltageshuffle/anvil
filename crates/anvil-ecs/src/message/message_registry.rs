use crate::{
    change_detection::{DetectChangesMut, MutUntyped, Tick},
    component::ComponentId,
    message::{Message, Messages},
    resource::Resource,
    world::{World, WorldId, unsafe_world_cell::UnsafeWorldCell},
};
use alloc::vec::Vec;

#[doc(hidden)]
struct RegisteredMessage {
    messages_component: ComponentId,
    // Required to flush the secondary buffer and drop messages even if left unchanged.
    previously_updated: bool,
    // SAFETY: The message's component ID and the function must be used to fetch the Messages<T> resource
    // of the same type initialized in `register_message`, or improper type casts will occur.
    update: unsafe fn(MutUntyped),
}

/// A registry of all of the [`Messages`] in the [`World`], used by [`message_update_system`](crate::message::message_update_system)
/// to update all of the messages.
#[derive(Resource, Default)]
pub struct MessageRegistry {
    /// Should the messages be updated?
    ///
    /// This field is generally automatically updated by the `signal_message_update_system`.
    pub should_update: ShouldUpdateMessages,
    /// The world whose component ids `message_updates` names; the registry can be moved between worlds.
    world_id: Option<WorldId>,
    message_updates: Vec<RegisteredMessage>,
}

/// Controls whether or not the messages in an [`MessageRegistry`] should be updated.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShouldUpdateMessages {
    /// Without any fixed timestep, messages should always be updated each frame.
    #[default]
    Always,
    /// We need to wait until at least one pass of the fixed update schedules to update the messages.
    Waiting,
    /// At least one pass of the fixed update schedules has occurred, and the messages are ready to be updated.
    Ready,
}

impl MessageRegistry {
    /// Registers a message type to be updated in a given [`World`]
    ///
    /// If no instance of the [`MessageRegistry`] exists in the world, this will add one - otherwise it will use
    /// the existing instance.
    pub fn register_message<T: Message>(world: &mut World) {
        // By initializing the resource here, we can be sure that it is present,
        // and receive the correct, up-to-date `ComponentId` even if it was previously removed.
        let component_id = world.init_resource::<Messages<T>>();
        let id = world.id();
        let mut registry = world.get_resource_or_init::<Self>();
        if registry.world_id != Some(id) {
            registry.message_updates.clear();
            registry.world_id = Some(id);
        }
        registry.message_updates.push(RegisteredMessage {
            messages_component: component_id,
            previously_updated: false,
            update: |ptr| {
                // SAFETY: The resource was initialized with the type Messages<T>.
                unsafe { ptr.with_type::<Messages<T>>() }
                    .bypass_change_detection()
                    .update();
            },
        });
    }

    /// Updates all of the registered messages in the world.
    ///
    /// # Safety
    /// `world` must allow mutable access to every `Messages<T>` resource registered here, and no other access to
    /// them may be live. The registry itself is not among them.
    pub(super) unsafe fn run_updates_in_place(
        &mut self,
        world: UnsafeWorldCell<'_>,
        last_change_tick: Tick,
    ) {
        // Cached component ids are world-local.
        if self.world_id != Some(world.id()) {
            return;
        }
        for registered_message in &mut self.message_updates {
            // Bypass the type ID -> Component ID lookup with the cached component ID.
            // SAFETY: the caller grants access to the message resources.
            if let Some(messages) =
                unsafe { world.get_resource_mut_by_id(registered_message.messages_component) }
            {
                let has_changed = messages.has_changed_since(last_change_tick);
                if registered_message.previously_updated || has_changed {
                    // SAFETY: The update function pointer is called with the resource
                    // fetched from the same component ID.
                    unsafe { (registered_message.update)(messages) };
                    // Always set to true if the messages have changed, otherwise disable running on the second invocation
                    // to wait for more changes.
                    registered_message.previously_updated =
                        has_changed || !registered_message.previously_updated;
                }
            }
        }
    }
}
