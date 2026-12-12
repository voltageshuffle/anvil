//! The [`Command`] trait (implemented for closures) and the built-in commands used by [`Commands`](crate::system::Commands).

use crate::{
    message::{Message, Messages},
    resource::Resource,
    world::{FromWorld, World},
};

/// A [`World`] mutation, queued with [`Commands::queue`](crate::system::Commands::queue).
pub trait Command: Send + 'static {
    fn apply(self, world: &mut World);
}

impl<F> Command for F
where
    F: FnOnce(&mut World) + Send + 'static,
{
    #[inline]
    fn apply(self, world: &mut World) {
        self(world)
    }
}

pub fn init_resource<R: Resource + FromWorld>() -> impl Command {
    move |world: &mut World| {
        world.init_resource::<R>();
    }
}

pub fn insert_resource<R: Resource>(resource: R) -> impl Command {
    move |world: &mut World| {
        world.insert_resource(resource);
    }
}

pub fn write_message<M: Message>(message: M) -> impl Command {
    move |world: &mut World| {
        world.resource_mut::<Messages<M>>().write(message);
    }
}

pub fn remove_resource<R: Resource>() -> impl Command {
    move |world: &mut World| {
        world.remove_resource::<R>();
    }
}
