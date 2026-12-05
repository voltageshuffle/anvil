#![expect(
    clippy::module_inception,
    reason = "This instance of module inception is being discussed; see #17353."
)]
use anvil_utils::prelude::DebugName;
use bitflags::bitflags;
use core::fmt::{Debug, Display};
use log::warn;

use crate::{
    change_detection::{CheckChangeTicks, Tick},
    error::EngineError,
    schedule::InternedSystemSet,
    system::{SystemAccess, SystemIn, input::SystemInput},
    world::{DeferredWorld, World, unsafe_world_cell::UnsafeWorldCell},
};

use alloc::{boxed::Box, vec::Vec};
use core::any::TypeId;

bitflags! {
    /// Bitflags representing system states and requirements.
    #[derive(Clone, Copy, PartialEq, Eq, Hash)]
    pub struct SystemStateFlags: u8 {
        /// Set if system cannot be sent across threads
        const NON_SEND       = 1 << 0;
        /// Set if system has deferred buffers.
        const DEFERRED       = 1 << 2;
    }
}
/// An ECS system that can be added to a [`Schedule`](crate::schedule::Schedule): usually a function whose arguments
/// are all [`SystemParam`](crate::system::SystemParam)s. Data access is managed automatically.
#[diagnostic::on_unimplemented(message = "`{Self}` is not a system", label = "invalid system")]
pub trait System: Send + Sync + 'static {
    /// The system's input.
    type In: SystemInput;
    /// The system's output.
    type Out;

    /// Returns the system's name.
    fn name(&self) -> DebugName;
    /// Returns the [`TypeId`] of the underlying system type.
    #[inline]
    fn system_type(&self) -> TypeId {
        TypeId::of::<Self>()
    }

    /// Returns the [`SystemStateFlags`] of the system.
    fn flags(&self) -> SystemStateFlags;

    /// Returns true if the system is [`Send`].
    #[inline]
    fn is_send(&self) -> bool {
        !self.flags().intersects(SystemStateFlags::NON_SEND)
    }

    /// Returns true if system has deferred buffers.
    #[inline]
    fn has_deferred(&self) -> bool {
        self.flags().intersects(SystemStateFlags::DEFERRED)
    }

    /// Runs the system with the given input in the world; unlike [`System::run`] it may run in parallel with other
    /// systems and does not apply deferred parameters (call [`System::apply_deferred`] later).
    ///
    /// # Safety
    ///
    /// - [`world`](UnsafeWorldCell) must have permission to access the data registered in the access returned from
    ///   [`System::initialize`], with no conflicting simultaneous accesses while the system runs.
    /// - If that access is [`SystemAccess::Exclusive`], [`UnsafeWorldCell::world_mut`] must be valid on `world`.
    unsafe fn run_unsafe(
        &mut self,
        input: SystemIn<'_, Self>,
        world: UnsafeWorldCell,
    ) -> Result<Self::Out, RunSystemError>;

    /// Runs the system with the given input in the world, applying deferred parameters immediately
    /// (see [`ReadOnlySystem::run_readonly`] for read-only systems).
    fn run(
        &mut self,
        input: SystemIn<'_, Self>,
        world: &mut World,
    ) -> Result<Self::Out, RunSystemError> {
        let ret = self.run_without_applying_deferred(input, world)?;
        self.apply_deferred(world);
        Ok(ret)
    }

    /// Like [`System::run`], without applying deferred parameters.
    fn run_without_applying_deferred(
        &mut self,
        input: SystemIn<'_, Self>,
        world: &mut World,
    ) -> Result<Self::Out, RunSystemError> {
        let world_cell = world.as_unsafe_world_cell();
        // SAFETY:
        // - We have exclusive access to the entire world.
        unsafe { self.run_unsafe(input, world_cell) }
    }

    /// Applies the system's [`Deferred`](crate::system::Deferred) buffers (e.g. [`Commands`](crate::system::Commands)) to the world.
    fn apply_deferred(&mut self, world: &mut World);

    /// Enqueues the system's [`Deferred`](crate::system::Deferred) buffers into the world's command buffer.
    fn queue_deferred(&mut self, world: DeferredWorld);

    /// Initializes the system and returns the [`SystemAccess`] it requires.
    fn initialize(&mut self, _world: &mut World) -> SystemAccess;

    /// Wraps any stored [`Tick`]s that got too old; called periodically by the engine.
    fn check_change_tick(&mut self, check: CheckChangeTicks);

    /// Returns the system's default [system sets](crate::schedule::SystemSet).
    fn default_system_sets(&self) -> Vec<InternedSystemSet> {
        Vec::new()
    }

    /// Gets the tick indicating the last time this system ran.
    fn get_last_run(&self) -> Tick;

    /// Overwrites the tick indicating the last time this system ran.
    fn set_last_run(&mut self, last_run: Tick);
}

/// [`System`]s that do not modify the [`World`] when run (all parameters are [`ReadOnlySystemParam`](crate::system::ReadOnlySystemParam));
/// they may still queue deferred mutations such as [`Commands`](crate::system::Commands).
///
/// # Safety
///
/// This must only be implemented for system types which do not mutate the `World` when [`System::run_unsafe`] is called.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a read-only system",
    label = "invalid read-only system"
)]
pub unsafe trait ReadOnlySystem: System {
    /// Like [`System::run`], but takes a shared reference to the world.
    fn run_readonly(
        &mut self,
        input: SystemIn<'_, Self>,
        world: &World,
    ) -> Result<Self::Out, RunSystemError> {
        let world = world.as_unsafe_world_cell_readonly();
        // SAFETY:
        // - We have read-only access to the entire world.
        unsafe { self.run_unsafe(input, world) }
    }
}

/// A convenience type alias for a boxed [`System`] trait object.
pub type BoxedSystem<In = (), Out = ()> = Box<dyn System<In = In, Out = Out>>;

pub(crate) fn check_system_change_tick(
    last_run: &mut Tick,
    check: CheckChangeTicks,
    system_name: DebugName,
) {
    if last_run.check_tick(check) {
        let age = check.present_tick().relative_to(*last_run).get();
        warn!(
            "System '{system_name}' has not run for {age} ticks. \
            Changes older than {} ticks will not be detected.",
            Tick::MAX.get() - 1,
        );
    }
}

impl<In, Out> Debug for dyn System<In = In, Out = Out>
where
    In: SystemInput + 'static,
    Out: 'static,
{
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("System")
            .field("name", &self.name())
            .field("is_send", &self.is_send())
            .finish_non_exhaustive()
    }
}

/// Running system failed.
#[derive(Debug)]
pub struct RunSystemError(pub EngineError);

impl Display for RunSystemError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl<E> From<E> for RunSystemError
where
    EngineError: From<E>,
{
    fn from(value: E) -> Self {
        Self(From::from(value))
    }
}
