mod multi_threaded;
mod single_threaded;

use alloc::{vec, vec::Vec};
use anvil_utils::prelude::DebugName;
use core::any::TypeId;
use fixedbitset::FixedBitSet;

pub use self::single_threaded::SingleThreadedExecutor;

use self::multi_threaded::MultiThreadedExecutor;
use crate::{
    change_detection::{CheckChangeTicks, Tick},
    error::{ErrorHandler, Result},
    prelude::{IntoSystemSet, SystemSet},
    schedule::{
        ConditionWithAccess, InternedSystemSet, SystemKey, SystemSetKey, SystemTypeSet,
        SystemWithAccess,
    },
    system::{RunSystemError, System, SystemAccess, SystemIn, SystemStateFlags},
    world::{DeferredWorld, World, unsafe_world_cell::UnsafeWorldCell},
};

/// Runs a [`SystemSchedule`] on a [`World`]. Schedules use the multi-threaded executor unless
/// switched with [`Schedule::set_executor`](super::Schedule::set_executor).
#[expect(
    clippy::large_enum_variant,
    reason = "one executor per schedule; boxing would only add an indirection"
)]
pub(super) enum Executor {
    Single(SingleThreadedExecutor),
    Multi(MultiThreadedExecutor),
}

impl Executor {
    pub(super) fn new() -> Self {
        Self::Multi(MultiThreadedExecutor::new())
    }

    /// Called once after the schedule is built or rebuilt.
    pub(super) fn init(&mut self, schedule: &SystemSchedule) {
        match self {
            Self::Single(e) => e.init(schedule),
            Self::Multi(e) => e.init(schedule),
        }
    }

    pub(super) fn run(
        &mut self,
        schedule: &mut SystemSchedule,
        world: &mut World,
        error_handler: ErrorHandler,
    ) {
        match self {
            Self::Single(e) => e.run(schedule, world, error_handler),
            Self::Multi(e) => e.run(schedule, world, error_handler),
        }
    }
}

/// Systems and conditions of a [`Schedule`](super::Schedule) in topological order, with the
/// dependency information the multi-threaded executor needs. All arrays share one order and are
/// indexed by system (or set) position.
#[derive(Default)]
pub(super) struct SystemSchedule {
    /// List of system node ids.
    pub(super) system_ids: Vec<SystemKey>,
    /// Indexed by system node id.
    pub(super) systems: Vec<SystemWithAccess>,
    /// Indexed by system node id.
    pub(super) system_conditions: Vec<Vec<ConditionWithAccess>>,
    /// Indexed by system node id.
    /// Number of systems that the system immediately depends on.
    pub(super) system_dependencies: Vec<usize>,
    /// Indexed by system node id.
    /// List of systems that immediately depend on the system.
    pub(super) system_dependents: Vec<Vec<usize>>,
    /// Indexed by system node id.
    /// List of sets containing the system that have conditions
    pub(super) sets_with_conditions_of_systems: Vec<FixedBitSet>,
    /// List of system set node ids.
    pub(super) set_ids: Vec<SystemSetKey>,
    /// Indexed by system set node id.
    pub(super) set_conditions: Vec<Vec<ConditionWithAccess>>,
    /// Indexed by system set node id.
    /// List of systems that are in sets that have conditions.
    ///
    /// If a set doesn't run because of its conditions, this is used to skip all systems in it.
    pub(super) systems_in_sets_with_conditions: Vec<FixedBitSet>,
}

/// A special [`System`] that makes the executor call [`System::apply_deferred`] on the systems that
/// have run but not yet applied their deferred buffers (like [`Commands`](crate::prelude::Commands)).
///
/// The schedule build inserts these automatically between ordered systems when the earlier one has
/// deferred buffers, and one runs at the end of every schedule run.
pub struct ApplyDeferred;

/// Returns `true` if the [`System`] is an instance of [`ApplyDeferred`].
pub(super) fn is_apply_deferred(system: &dyn System<In = (), Out = ()>) -> bool {
    system.system_type() == TypeId::of::<ApplyDeferred>()
}

impl System for ApplyDeferred {
    type In = ();
    type Out = ();

    fn name(&self) -> DebugName {
        DebugName::borrowed("anvil_ecs::apply_deferred")
    }

    fn flags(&self) -> SystemStateFlags {
        // non-send , no deferred
        SystemStateFlags::NON_SEND
    }

    unsafe fn run_unsafe(
        &mut self,
        _input: SystemIn<'_, Self>,
        _world: UnsafeWorldCell,
    ) -> Result<Self::Out, RunSystemError> {
        // This system does nothing on its own. The executor will apply deferred
        // commands from other systems instead of running this system.
        Ok(())
    }

    fn run(
        &mut self,
        _input: SystemIn<'_, Self>,
        _world: &mut World,
    ) -> Result<Self::Out, RunSystemError> {
        // This system does nothing on its own. The executor will apply deferred
        // commands from other systems instead of running this system.
        Ok(())
    }

    fn apply_deferred(&mut self, _world: &mut World) {}

    fn queue_deferred(&mut self, _world: DeferredWorld) {}

    fn initialize(&mut self, _world: &mut World) -> SystemAccess {
        // The executor will apply deferred commands from other systems instead
        // of running this system, which cannot happen in parallel with other systems.
        SystemAccess::Exclusive
    }

    fn check_change_tick(&mut self, _check: CheckChangeTicks) {}

    fn default_system_sets(&self) -> Vec<InternedSystemSet> {
        vec![SystemTypeSet::<Self>::new().intern()]
    }

    fn get_last_run(&self) -> Tick {
        // This system is never run, so it has no last run tick.
        Tick::MAX
    }

    fn set_last_run(&mut self, _last_run: Tick) {}
}

impl IntoSystemSet<()> for ApplyDeferred {
    type Set = SystemTypeSet<Self>;

    fn into_system_set(self) -> Self::Set {
        SystemTypeSet::<Self>::new()
    }
}
