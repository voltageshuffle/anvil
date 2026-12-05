//! The [`Command`] trait (implemented for closures) and the built-in commands used by [`Commands`](crate::system::Commands).

use alloc::boxed::Box;
use anvil_platform::collections::HashMap;
use anvil_utils::prelude::DebugName;
use core::any::{Any, TypeId};

use crate::{
    error::{CommandOutput, EngineError, ErrorContext, Result},
    event::Event,
    message::{Message, Messages},
    resource::Resource,
    schedule::ScheduleLabel,
    system::{IntoSystem, System, SystemInput},
    world::{FromWorld, World},
};

// ANVIL-PATCH: the failure tail of `Command::handle_error`, one copy instead of one per command type (binary size).
#[cold]
#[inline(never)]
fn report_command_error(world: &mut World, error: EngineError, name: DebugName) {
    world.fallback_error_handler()(error, ErrorContext::Command { name });
}

/// A [`World`] mutation, queued with [`Commands::queue`](crate::system::Commands::queue).
pub trait Command: Send + 'static {
    /// The return type of [`apply`](Command::apply).
    type Out: CommandOutput;

    /// Applies this command to the `world`.
    fn apply(self, world: &mut World) -> Self::Out;

    /// Wraps this command so an error result is passed to `error_handler`.
    #[inline]
    fn handle_error_with(
        self,
        error_handler: impl FnOnce(EngineError, ErrorContext) + Send + 'static,
    ) -> impl Command<Out = ()>
    where
        Self: Sized,
    {
        move |world: &mut World| {
            if let Some(error) = self.apply(world).to_err() {
                error_handler(
                    error,
                    ErrorContext::Command {
                        name: DebugName::type_name::<Self>(),
                    },
                );
            }
        }
    }

    /// Wraps this command so an error result is passed to the fallback error handler.
    #[inline]
    fn handle_error(self) -> impl Command<Out = ()>
    where
        Self: Sized,
    {
        move |world: &mut World| {
            if let Some(error) = self.apply(world).to_err() {
                report_command_error(world, error, DebugName::type_name::<Self>());
            }
        }
    }

    /// Wraps this command so any error result is ignored.
    #[inline]
    fn ignore_error(self) -> impl Command<Out = ()>
    where
        Self: Sized,
    {
        move |world: &mut World| {
            let _ = self.apply(world);
        }
    }
}

impl<F, Out> Command for F
where
    F: FnOnce(&mut World) -> Out + Send + 'static,
    Out: CommandOutput,
{
    type Out = Out;

    fn apply(self, world: &mut World) -> Out {
        self(world)
    }
}

/// Inserts a [`Resource`] created with [`FromWorld`].
pub fn init_resource<R: Resource + FromWorld>() -> impl Command {
    move |world: &mut World| {
        world.init_resource::<R>();
    }
}

/// Inserts a [`Resource`].
pub fn insert_resource<R: Resource>(resource: R) -> impl Command {
    move |world: &mut World| {
        world.insert_resource(resource);
    }
}

/// Runs the schedule for the given [`ScheduleLabel`].
pub fn run_schedule(label: impl ScheduleLabel) -> impl Command {
    move |world: &mut World| -> Result {
        world.try_run_schedule(label)?;
        Ok(())
    }
}

/// Triggers the given [`Event`], running any observers watching for it.
pub fn trigger<'a, E: Event<Trigger<'a>: Default>>(mut event: E) -> impl Command {
    move |world: &mut World| {
        world.trigger_ref(&mut event, &mut <E::Trigger<'_> as Default>::default());
    }
}

/// Writes a [`Message`].
pub fn write_message<M: Message>(message: M) -> impl Command {
    move |world: &mut World| {
        world.resource_mut::<Messages<M>>().write(message);
    }
}

/// Systems run through [`run_system_cached_with`], initialized once and keyed by their function type.
#[derive(anvil_ecs_macros::Resource, Default)]
struct CachedSystems(HashMap<TypeId, Box<dyn Any + Send + Sync>>);

/// Runs `system` once with `input` (applying its deferred buffers), initializing it on first use and reusing its
/// state (`Local`s, change ticks) on later runs.
pub fn run_system_cached_with<I, M, S>(
    system: S,
    input: I::Inner<'static>,
) -> impl Command<Out = Result>
where
    I: SystemInput + Send + 'static,
    I::Inner<'static>: Send,
    M: 'static,
    S: IntoSystem<I, (), M> + Send + 'static,
{
    move |world: &mut World| -> Result {
        let key = TypeId::of::<S>();
        let cached = world.get_resource_or_init::<CachedSystems>().0.remove(&key);
        let mut system: Box<S::System> = match cached {
            Some(system) => system
                .downcast()
                .unwrap_or_else(|_| unreachable!("cache entries are keyed by their system type")),
            None => {
                let mut system = S::into_system(system);
                system.initialize(world);
                Box::new(system)
            }
        };
        let result = system.run(input, world);
        world
            .get_resource_or_init::<CachedSystems>()
            .0
            .insert(key, system);
        result.map_err(|e| e.0)?;
        Ok(())
    }
}

/// Removes the resource `R` if it exists.
pub fn remove_resource<R: Resource>() -> impl Command {
    move |world: &mut World| {
        world.remove_resource::<R>();
    }
}
