use crate::{
    change_detection::{DetectChangesMut, MutUntyped, Tick},
    component::ComponentId,
    message::{Message, Messages},
    ptr::OwningPtr,
    resource::Resource,
    world::{World, unsafe_world_cell::UnsafeWorldCell},
};
use alloc::vec::Vec;
use core::any::TypeId;

struct RegisteredMessage {
    /// The dense resource slot of the `Messages<T>`.
    slot: u32,
    previously_updated: bool,
    // SAFETY: `update` and `slot` must belong to the same `Messages<T>`.
    update: unsafe fn(MutUntyped),
}

/// Every [`Messages`] queue made through [`register_message`](Self::register_message), in two lists that
/// [`message_update_system`](crate::message::message_update_system) steps once per frame: `frame` queues every
/// frame, `simulation` queues only when `should_update` allows it. ANVIL-PATCH: the frame list and the single
/// system stepping both replace the app crate's second registry.
#[derive(Resource, Default)]
pub struct MessageRegistry {
    pub should_update: ShouldUpdateMessages,
    simulation: Vec<RegisteredMessage>,
    frame: Vec<RegisteredMessage>,
}

/// Controls whether or not the simulation queues in a [`MessageRegistry`] should be updated.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShouldUpdateMessages {
    #[default]
    Always,
    Waiting,
    Ready,
}

/// # Safety
/// `queue` must point at a `Messages<T>`.
unsafe fn swap_buffers<T: Message>(queue: MutUntyped<'_>) {
    // SAFETY: the caller passes the `Messages<T>` resource registered with this function.
    unsafe { queue.with_type::<Messages<T>>() }
        .bypass_change_detection()
        .update();
}

#[inline(never)]
fn has_resource(world: &World, type_id: TypeId) -> bool {
    world
        .components()
        .get_valid_id(type_id)
        .is_some_and(|id| world.contains_resource_by_id(id))
}

/// `ptr` points at a value of the resource type `id` was registered for; returns the resource's slot.
#[inline(never)]
fn insert_resource_ptr(world: &mut World, id: ComponentId, ptr: OwningPtr<'_>) -> u32 {
    // SAFETY: the caller hands over a value of the resource type `id` was registered for.
    unsafe { world.insert_resource_by_id(id, ptr) }
}

#[inline(never)]
fn push(world: &mut World, slot: u32, update: unsafe fn(MutUntyped<'_>), frame: bool) {
    let mut registry = world.get_resource_or_init::<MessageRegistry>();
    let list = if frame {
        &mut registry.frame
    } else {
        &mut registry.simulation
    };
    list.push(RegisteredMessage {
        slot,
        previously_updated: false,
        update,
    });
}

/// Steps the queues of `list` written since `last_change_tick`, or still holding messages from the swap before.
///
/// # Safety
/// `world` must allow mutable access to every `Messages<T>` resource in `list`, and no other access to them may
/// be live. The registry itself is not among them.
unsafe fn step(list: &mut [RegisteredMessage], world: UnsafeWorldCell<'_>, last_change_tick: Tick) {
    for entry in list {
        // SAFETY: the caller grants access to the message resources; `slot` is a `Messages<T>` slot (`Mutable`).
        if let Some(queue) = unsafe { world.get_resource_mut_at_mutable(entry.slot) } {
            let changed = queue.has_changed_since(last_change_tick);
            if entry.previously_updated || changed {
                // SAFETY: `update` was registered for the queue stored in `slot`.
                unsafe { (entry.update)(queue) };
                entry.previously_updated = changed || !entry.previously_updated;
            }
        }
    }
}

impl MessageRegistry {
    /// Inserts `Messages<T>` and files its buffer swap in the `frame` or `simulation` list; a queue that already
    /// exists is kept and left to whoever registered it. Only the registration and the value's move are per type.
    #[inline(never)]
    pub fn register_message<T: Message>(world: &mut World, frame: bool) {
        if !has_resource(world, TypeId::of::<Messages<T>>()) {
            let id = world.register_component::<Messages<T>>();
            let slot = OwningPtr::make(Messages::<T>::default(), |ptr| {
                insert_resource_ptr(world, id, ptr)
            });
            push(world, slot, swap_buffers::<T>, frame);
        }
    }

    /// Steps the frame queues, and the simulation queues when `should_update` allows it (then it falls back to
    /// `Waiting` unless `Always`); each list has its own last-step tick.
    ///
    /// # Safety
    /// `world` must allow mutable access to every registered `Messages<T>` resource, and no other access to them
    /// may be live. The registry itself is not among them.
    pub(super) unsafe fn run_updates_in_place(
        &mut self,
        world: UnsafeWorldCell<'_>,
        last_change_ticks: &mut [Tick; 2],
    ) {
        let now = world.change_tick();
        // SAFETY: forwarded from the caller.
        unsafe { step(&mut self.frame, world, last_change_ticks[1]) };
        last_change_ticks[1] = now;
        if self.should_update != ShouldUpdateMessages::Waiting {
            // SAFETY: forwarded from the caller.
            unsafe { step(&mut self.simulation, world, last_change_ticks[0]) };
            last_change_ticks[0] = now;
            if self.should_update == ShouldUpdateMessages::Ready {
                self.should_update = ShouldUpdateMessages::Waiting;
            }
        }
    }
}
