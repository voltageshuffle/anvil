//! The engine's app basics over the engine's ECS and app crates: the message and single-component helpers
//! ([`AddMsg`], [`EntityPut`], [`InitDefault`]), the frame counter and clock ([`frame`], [`time`]), states
//! ([`state`]), keyboard / mouse input messages ([`input`]), the raw window handles handed to the renderer
//! ([`window_handles`]) and the window shell ([`shell`]).
//!
//! Features (none on by default): `shell` (the window shell over `anvil-window`), `logger` (the dev stderr logger, with
//! `shell`), and the window backends `wayland` / `x11` (Linux; forwarded to `anvil-window`).
//!
//! A single component goes onto an entity with [`EntityPut`] (`put` / `try_put` / `try_strip`), not `insert::<C>`: the ECS
//! instantiates the whole archetype move for every bundle type. `add_msg` checks and inserts through shared
//! type-erased helpers (`has_resource`, `insert_resource_ptr`); only the registration and the value's move are per type.
// System parameters are long by nature.
#![no_std]
extern crate alloc;
#[cfg(test)]
extern crate std;

pub mod frame;
pub mod input;
#[cfg(feature = "shell")]
pub mod shell;
pub mod state;
pub mod time;
pub mod window_handles;

pub mod prelude {
    pub use super::{AddMsg, EntityPut, InitDefault};
    pub use anvil_appcore::prelude::*;
    pub use anvil_base::prelude::*;
    pub use anvil_ecs::prelude::*;
    pub use anvil_platform::math::Float as _;
    pub use anvil_scene::math::prelude::*;
    pub use anvil_scene::prelude::*;
    pub use anvil_scene::transform::prelude::*;
    pub use anvil_scene::window::Window;
    pub use anvil_utils::prelude::*;
    pub use log::{debug, error, info, warn};
}

/// `init_resource` for a `Default` resource, without the per-type `FromWorld` plumbing `init_resource::<T>`
/// instantiates: a resource already present (a test harness, an earlier plugin) is kept.
pub trait InitDefault {
    fn init_default<T: anvil_ecs::resource::Resource + Default>(&mut self) -> &mut Self;
}

impl InitDefault for anvil_ecs::world::World {
    #[inline(never)]
    fn init_default<T: anvil_ecs::resource::Resource + Default>(&mut self) -> &mut Self {
        if !self.contains_resource::<T>() {
            self.insert_resource(T::default());
        }
        self
    }
}

impl InitDefault for anvil_appcore::App {
    #[inline(never)]
    fn init_default<T: anvil_ecs::resource::Resource + Default>(&mut self) -> &mut Self {
        if !self.world().contains_resource::<T>() {
            self.insert_resource(T::default());
        }
        self
    }
}

/// `add_message` without the per-type plumbing the ECS's `register_message::<T>` instantiates (two `FromWorld`
/// initialisations, a registry entry per type): inserts `Messages<T>` and files its buffer swap in `MsgRegistry`,
/// which one system in `First` (next to the ECS's own message update, same run condition) steps once per frame.
/// A queue that already exists (a test harness, the ECS's own plugins) is kept and left to whoever registered it.
///
/// Queues added here age with the simulation (the run condition follows `Time`, so a paused game keeps them);
/// the native input and window messages are frame-aged instead (`add_frame_msg`): they swap every app frame.
pub trait AddMsg {
    fn add_msg<T: anvil_ecs::message::Message>(&mut self) -> &mut Self;
}

impl AddMsg for anvil_appcore::App {
    #[inline(never)]
    fn add_msg<T: anvil_ecs::message::Message>(&mut self) -> &mut Self {
        register_msg::<T>(self, false);
        self
    }
}

/// `add_msg` for messages the native window layer writes (input, focus, close): aged once per app frame whatever
/// `Time` says, so a paused game neither piles them up nor drops them early.
pub(crate) fn add_frame_msg<T: anvil_ecs::message::Message>(
    app: &mut anvil_appcore::App,
) -> &mut anvil_appcore::App {
    register_msg::<T>(app, true);
    app
}

#[inline(never)]
fn register_msg<T: anvil_ecs::message::Message>(app: &mut anvil_appcore::App, frame: bool) {
    use anvil_ecs::message::Messages;
    if !has_resource(app.world(), core::any::TypeId::of::<Messages<T>>()) {
        let id = insert_value(app.world_mut(), Messages::<T>::default());
        push_msg_entry(app, id, swap_buffers::<T>, frame);
    }
}

/// Single-component inserts and removals on an entity through one type-erased path. `EntityCommands::insert::<B>`
/// instantiates the whole archetype move per bundle type; `put` / `try_put` / `try_strip` of one component go
/// through `insert_by_id` / `remove_by_id`, which every component type shares, so a component type costs a few
/// lines instead of a copy. The effect is that of `insert` / `try_insert` / `try_remove` of that component
/// (required components and hooks included); several components stay one `insert` of a tuple (one move).
pub trait EntityPut {
    /// `insert`: a missing entity at apply time panics.
    fn put<C: anvil_ecs::component::Component>(&mut self, component: C) -> &mut Self;
    /// `try_insert`: a missing entity at apply time is ignored.
    fn try_put<C: anvil_ecs::component::Component>(&mut self, component: C) -> &mut Self;
    /// `try_remove`.
    fn try_strip<C: anvil_ecs::component::Component>(&mut self) -> &mut Self;
}

impl EntityPut for anvil_ecs::system::EntityCommands<'_> {
    fn put<C: anvil_ecs::component::Component>(&mut self, component: C) -> &mut Self {
        let entity = self.id();
        self.commands_mut().queue_silenced(Put {
            entity,
            value: component,
            strict: true,
        });
        self
    }

    fn try_put<C: anvil_ecs::component::Component>(&mut self, component: C) -> &mut Self {
        let entity = self.id();
        self.commands_mut().queue_silenced(Put {
            entity,
            value: component,
            strict: false,
        });
        self
    }

    fn try_strip<C: anvil_ecs::component::Component>(&mut self) -> &mut Self {
        let entity = self.id();
        self.commands_mut()
            .queue_silenced(Strip::<C>(entity, core::marker::PhantomData));
        self
    }
}

struct Put<C> {
    entity: anvil_ecs::entity::Entity,
    value: C,
    strict: bool,
}

impl<C: anvil_ecs::component::Component> anvil_ecs::system::Command for Put<C> {
    type Out = ();

    fn apply(self, world: &mut anvil_ecs::world::World) {
        if !alive(world, self.entity) {
            if self.strict {
                missing(self.entity);
            }
            return;
        }
        let id = world.register_component::<C>();
        let entity = self.entity;
        anvil_ecs::ptr::OwningPtr::make(self.value, |ptr| put_by_id(world, entity, id, ptr));
    }
}

struct Strip<C>(
    anvil_ecs::entity::Entity,
    core::marker::PhantomData<fn() -> C>,
);

impl<C: anvil_ecs::component::Component> anvil_ecs::system::Command for Strip<C> {
    type Out = ();

    fn apply(self, world: &mut anvil_ecs::world::World) {
        if let Some(id) = world.component_id::<C>() {
            strip_by_id(world, self.0, id);
        }
    }
}

/// Whether a resource of type `type_id` exists (`contains_resource` without a copy per type).
#[inline(never)]
fn has_resource(world: &anvil_ecs::world::World, type_id: core::any::TypeId) -> bool {
    world
        .components()
        .get_valid_id(type_id)
        .is_some_and(|id| world.contains_resource_by_id(id))
}

/// `insert_resource` with only the registration and the move per type; returns the resource's id.
#[inline(always)]
fn insert_value<T: anvil_ecs::resource::Resource>(
    world: &mut anvil_ecs::world::World,
    value: T,
) -> anvil_ecs::component::ComponentId {
    let id = world.register_component::<T>();
    anvil_ecs::ptr::OwningPtr::make(value, |ptr| insert_resource_ptr(world, id, ptr));
    id
}

/// `ptr` points at a value of the resource type `id` was registered for.
#[inline(never)]
fn insert_resource_ptr(
    world: &mut anvil_ecs::world::World,
    id: anvil_ecs::component::ComponentId,
    ptr: anvil_ecs::ptr::OwningPtr<'_>,
) {
    // SAFETY: `ptr` is a value of the resource type `id` was registered for, handed over by `insert_value`.
    unsafe { world.insert_resource_by_id(id, ptr) };
}

#[inline(never)]
fn alive(world: &anvil_ecs::world::World, entity: anvil_ecs::entity::Entity) -> bool {
    world.get_entity(entity).is_ok()
}

#[inline(never)]
fn missing(entity: anvil_ecs::entity::Entity) {
    panic!("cannot insert a component: {entity} does not exist");
}

/// `entity` is alive and `ptr` points at the component `id` was registered for.
#[inline(never)]
fn put_by_id(
    world: &mut anvil_ecs::world::World,
    entity: anvil_ecs::entity::Entity,
    id: anvil_ecs::component::ComponentId,
    ptr: anvil_ecs::ptr::OwningPtr<'_>,
) {
    // SAFETY: `ptr` is the value of the component type `id` was registered for, handed over by `Put::apply`.
    unsafe { world.entity_mut(entity).insert_by_id(id, ptr) };
}

#[inline(never)]
fn strip_by_id(
    world: &mut anvil_ecs::world::World,
    entity: anvil_ecs::entity::Entity,
    id: anvil_ecs::component::ComponentId,
) {
    if let Ok(mut e) = world.get_entity_mut(entity) {
        e.remove_by_id(id);
    }
}

struct MsgEntry {
    id: anvil_ecs::component::ComponentId,
    previously_updated: bool,
    update: unsafe fn(anvil_ecs::change_detection::MutUntyped<'_>),
}

#[derive(anvil_ecs::resource::Resource, Default)]
struct MsgRegistry {
    simulation: alloc::vec::Vec<MsgEntry>,
    frame: alloc::vec::Vec<MsgEntry>,
}

/// # Safety
/// `queue` must point at a `Messages<T>`.
unsafe fn swap_buffers<T: anvil_ecs::message::Message>(
    queue: anvil_ecs::change_detection::MutUntyped<'_>,
) {
    use anvil_ecs::change_detection::DetectChangesMut;
    // SAFETY: the caller passes the `Messages<T>` resource registered with this function.
    unsafe { queue.with_type::<anvil_ecs::message::Messages<T>>() }
        .bypass_change_detection()
        .update();
}

#[inline(never)]
fn push_msg_entry(
    app: &mut anvil_appcore::App,
    id: anvil_ecs::component::ComponentId,
    update: unsafe fn(anvil_ecs::change_detection::MutUntyped<'_>),
    frame: bool,
) {
    let mut registry = msg_registry(app);
    let list = if frame {
        &mut registry.frame
    } else {
        &mut registry.simulation
    };
    list.push(MsgEntry {
        id,
        previously_updated: false,
        update,
    });
}

#[inline(never)]
fn msg_registry(app: &mut anvil_appcore::App) -> anvil_ecs::change_detection::Mut<'_, MsgRegistry> {
    use anvil_ecs::message::{
        MessageUpdateSystems, message_update_condition, message_update_system,
    };
    use anvil_ecs::schedule::IntoScheduleConfigs;
    if !app.world().contains_resource::<MsgRegistry>() {
        app.insert_resource(MsgRegistry::default());
        app.add_systems(
            anvil_appcore::First,
            (
                step_messages::<false>.run_if(message_update_condition),
                step_messages::<true>,
            )
                .in_set(MessageUpdateSystems)
                .before(message_update_system),
        );
    }
    app.world_mut().resource_mut::<MsgRegistry>()
}

/// Swaps the buffers of every registered queue that was written since this system last ran, or that still holds
/// messages from the swap before; `FRAME` picks the frame-aged list. Runs ahead of the ECS's update system so both see the same `ShouldUpdateMessages`.
fn step_messages<const FRAME: bool>(
    world: &mut anvil_ecs::world::World,
    mut last_run: anvil_ecs::system::Local<anvil_ecs::change_detection::Tick>,
) {
    world.try_resource_scope(
        |world, mut registry: anvil_ecs::change_detection::Mut<MsgRegistry>| {
            let registry = &mut *registry;
            let list = if FRAME {
                &mut registry.frame
            } else {
                &mut registry.simulation
            };
            for entry in list {
                if let Some(queue) = world.get_resource_mut_by_id(entry.id) {
                    let changed = queue.has_changed_since(*last_run);
                    if entry.previously_updated || changed {
                        // SAFETY: `entry.update` was registered for the queue stored under `entry.id`.
                        unsafe { (entry.update)(queue) };
                        entry.previously_updated = changed || !entry.previously_updated;
                    }
                }
            }
        },
    );
    *last_run = world.change_tick();
}
