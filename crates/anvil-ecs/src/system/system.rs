#![expect(
    clippy::module_inception,
    reason = "This instance of module inception is being discussed; see #17353."
)]
use anvil_platform::log::warn;
use anvil_utils::prelude::DebugName;

use crate::{
    change_detection::{CheckChangeTicks, Tick},
    system::{SystemAccess, SystemIn, input::SystemInput},
    world::{DeferredWorld, World, unsafe_world_cell::UnsafeWorldCell},
};

/// What a system requires of the executor.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SystemStateFlags(u8);

impl SystemStateFlags {
    /// Must run on the main thread.
    pub const NON_SEND: Self = Self(1 << 0);
    /// Has deferred parameters: its buffers are applied after it ran.
    pub const DEFERRED: Self = Self(1 << 1);

    #[inline(always)]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline(always)]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl core::ops::BitOrAssign for SystemStateFlags {
    #[inline(always)]
    fn bitor_assign(&mut self, other: Self) {
        self.0 |= other.0;
    }
}
#[diagnostic::on_unimplemented(message = "`{Self}` is not a system", label = "invalid system")]
pub trait System: Send + Sync + 'static {
    type In: SystemInput;
    type Out;

    fn name(&self) -> DebugName;

    fn flags(&self) -> SystemStateFlags;

    /// Runs the system with the given input in the world; unlike [`System::run`] it does not apply deferred buffers.
    /// # Safety
    ///
    /// - [`world`](UnsafeWorldCell) must have permission to access the data registered in the access returned from
    ///   [`System::initialize`], with no conflicting simultaneous accesses while the system runs.
    /// - If that access is [`SystemAccess::Exclusive`], [`UnsafeWorldCell::world_mut`] must be valid on `world`.
    unsafe fn run_unsafe(&mut self, input: SystemIn<'_, Self>, world: UnsafeWorldCell)
    -> Self::Out;

    fn run(&mut self, input: SystemIn<'_, Self>, world: &mut World) -> Self::Out {
        let ret = self.run_without_applying_deferred(input, world);
        self.apply_deferred(world);
        ret
    }

    fn run_without_applying_deferred(
        &mut self,
        input: SystemIn<'_, Self>,
        world: &mut World,
    ) -> Self::Out {
        let world_cell = world.as_unsafe_world_cell();
        // SAFETY: We have exclusive access to the entire world.
        unsafe { self.run_unsafe(input, world_cell) }
    }

    fn apply_deferred(&mut self, world: &mut World);

    fn queue_deferred(&mut self, world: DeferredWorld);

    fn initialize(&mut self, _world: &mut World) -> SystemAccess;

    fn check_change_tick(&mut self, check: CheckChangeTicks);

    /// The system's own type set (see [`crate::schedule::SystemTypeSet`]).
    fn type_set(&self) -> u32;
}

/// [`System`]s that do not modify the [`World`] when run (all parameters are [`ReadOnlySystemParam`](crate::system::ReadOnlySystemParam)).
///
/// # Safety
///
/// This must only be implemented for system types which do not mutate the `World` when [`System::run_unsafe`] is called.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a read-only system",
    label = "invalid read-only system"
)]
pub unsafe trait ReadOnlySystem: System {}

pub(crate) fn check_system_change_tick(
    last_run: &mut Tick,
    check: CheckChangeTicks,
    system_name: &DebugName,
) {
    if last_run.check_tick(check) {
        let age = check.present_tick().relative_to(*last_run).get();
        warn!(
            "System '",
            system_name,
            "' has not run for ",
            age,
            " ticks. \
            Changes older than ",
            Tick::MAX.get() - 1,
            " ticks will not be detected."
        );
    }
}
