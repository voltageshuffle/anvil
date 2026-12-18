//! The engine's app basics over the engine's ECS and app crates: the single-component helpers
//! ([`EntityPut`], [`InitDefault`]), the frame counter and clock ([`frame`], [`time`]), states
//! ([`state`]), keyboard / mouse input messages ([`input`]), the raw window handles handed to the renderer
//! ([`window_handles`]) and the window shell ([`shell`]).
//!
//! Features (none on by default): `shell` (the window shell over `anvil-window`) and the window
//! backends `wayland` / `x11` (Linux; forwarded to `anvil-window`).
//!
//! A single component goes onto an entity with [`EntityPut`] (`put` / `try_put` / `try_strip`), not `insert::<C>`: the ECS
//! instantiates the whole archetype move for every bundle type.
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

pub mod frame;
pub mod input;
#[cfg(feature = "shell")]
pub mod shell;
pub mod state;
pub mod time;
pub mod window_handles;

pub mod prelude {
    pub use super::{EntityPut, InitDefault};
    pub use anvil_appcore::prelude::*;
    pub use anvil_ecs::prelude::*;
    pub use anvil_platform::log::{debug, error, info, warn};
    pub use anvil_platform::math::Float as _;
    pub use anvil_platform::prelude::*;
    pub use anvil_scene::math::prelude::*;
    pub use anvil_scene::prelude::*;
    pub use anvil_scene::transform::prelude::*;
    pub use anvil_scene::window::Window;
    pub use anvil_utils::prelude::*;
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
        self.commands_mut().queue(Put {
            entity,
            value: component,
            strict: true,
        });
        self
    }

    fn try_put<C: anvil_ecs::component::Component>(&mut self, component: C) -> &mut Self {
        let entity = self.id();
        self.commands_mut().queue(Put {
            entity,
            value: component,
            strict: false,
        });
        self
    }

    fn try_strip<C: anvil_ecs::component::Component>(&mut self) -> &mut Self {
        let entity = self.id();
        self.commands_mut()
            .queue(Strip::<C>(entity, core::marker::PhantomData));
        self
    }
}

struct Put<C> {
    entity: anvil_ecs::entity::Entity,
    value: C,
    strict: bool,
}

impl<C: anvil_ecs::component::Component> anvil_ecs::system::Command for Put<C> {
    fn apply(self, world: &mut anvil_ecs::world::World) {
        if !alive(world, self.entity) {
            if self.strict {
                missing();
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
    fn apply(self, world: &mut anvil_ecs::world::World) {
        if let Some(id) = world.component_id::<C>() {
            strip_by_id(world, self.0, id);
        }
    }
}

#[inline(never)]
fn alive(world: &anvil_ecs::world::World, entity: anvil_ecs::entity::Entity) -> bool {
    world.get_entity(entity).is_ok()
}

#[inline(never)]
fn missing() {
    panic!();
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

#[cfg(test)]
anvil_platform::test_entry!();
