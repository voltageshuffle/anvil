mod single_threaded;

use alloc::vec::Vec;
use anvil_utils::prelude::DebugName;
use core::ops::Range;
use fixedbitset::FixedBitSet;

pub(super) use self::single_threaded::Executor;

use crate::{
    change_detection::CheckChangeTicks,
    label,
    prelude::IntoSystemSet,
    schedule::{SystemKey, SystemSetKey, SystemTypeSet},
    system::{Entry, System, SystemAccess, SystemIn, SystemStateFlags},
    world::{DeferredWorld, World, unsafe_world_cell::UnsafeWorldCell},
};

/// A schedule in run order: parallel tables indexed by system position, with every run condition (systems' and
/// sets') in one flat list that `system_conditions` / `set_conditions` slice. State lives in the schedule
/// graph's arena; the entries address it by offset.
#[derive(Default)]
pub(super) struct SystemSchedule {
    pub(super) system_ids: Vec<SystemKey>,
    pub(super) systems: Vec<Entry>,
    pub(super) system_conditions: Vec<Range<usize>>,
    pub(super) sync_points: FixedBitSet,
    /// Systems with deferred parameters; only those can have anything to apply.
    pub(super) deferred: FixedBitSet,
    /// CSR: system `i`'s conditioned ancestor sets (indices into `set_ids`) are
    /// `system_set_ids[system_set_offsets[i]..system_set_offsets[i + 1]]`, ascending.
    pub(super) system_set_offsets: Vec<u32>,
    pub(super) system_set_ids: Vec<u32>,
    pub(super) set_ids: Vec<SystemSetKey>,
    pub(super) set_conditions: Vec<Range<usize>>,
    /// Per conditioned set, a bitmask row of its member systems, `systems_in_sets_words` words each.
    pub(super) systems_in_sets_with_conditions: Vec<usize>,
    pub(super) systems_in_sets_words: usize,
    pub(super) condition_entries: Vec<Entry>,
}

pub struct ApplyDeferred;

impl System for ApplyDeferred {
    type In = ();
    type Out = ();

    fn name(&self) -> DebugName {
        DebugName::borrowed("anvil_ecs::apply_deferred")
    }

    fn flags(&self) -> SystemStateFlags {
        SystemStateFlags::NON_SEND
    }

    unsafe fn run_unsafe(
        &mut self,
        _input: SystemIn<'_, Self>,
        _world: UnsafeWorldCell,
    ) -> Self::Out {
    }

    fn run(&mut self, _input: SystemIn<'_, Self>, _world: &mut World) -> Self::Out {}

    fn apply_deferred(&mut self, _world: &mut World) {}

    fn queue_deferred(&mut self, _world: DeferredWorld) {}

    fn initialize(&mut self, _world: &mut World) -> SystemAccess {
        SystemAccess::Exclusive
    }

    fn check_change_tick(&mut self, _check: CheckChangeTicks) {}

    fn type_set(&self) -> u32 {
        label::type_set_id::<Self>()
    }
}

impl IntoSystemSet<()> for ApplyDeferred {
    type Set = SystemTypeSet<Self>;

    fn into_system_set(self) -> Self::Set {
        SystemTypeSet::<Self>::new()
    }
}
