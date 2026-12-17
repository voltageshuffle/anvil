//! ANVIL-PATCH (forked from the upstream ECS 0.20.1, trimmed to what the engine uses): `no_std`, no reflection,
//! serialization, tracing or hot-patching; one single-threaded executor (systems parallelise their own work); observers
//! are a flat per-component table of `Insert` / `Remove` systems instead of an event framework; errors always panic;
//! no trait objects: systems, run conditions and observers are fn-pointer records over a byte arena of their state
//! (`system::erased`), schedule labels and system sets are `u32` ids (`label`) and schedules a `Vec` indexed by label
//! id; resources are slots of a dense `Vec` indexed by a `u32` cached in `Res` / `ResMut` (`storage::resources`),
//! not entities; non-send thread checks and the entity allocator run on `anvil_platform` (futex mutex, thread ids, yield) and
//! `anvil_base`'s mutex; there are no `catch_unwind` / `resume_unwind` paths (every profile aborts on panic); cold
//! registration paths (system-param init, command flush, required components, query access setup,
//! the bundle insert / spawn / remove set-up and the insert pre- / postlude) are shared `#[inline(never)]` functions
//! instead of copies per type (binary size).
#![doc = include_str!("../README.md")]
#![no_std]
#![feature(associated_type_defaults)]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

pub mod archetype;
pub mod batching;
mod bitset;
pub mod bundle;
pub mod change_detection;
pub mod component;
mod dense;
pub mod entity;
pub mod hierarchy;
mod inline_stack;
pub mod label;
pub mod lifecycle;
mod macros;
pub mod message;
pub mod nonmax;
pub mod observer;
pub mod query;
pub mod relationship;
pub mod resource;
pub mod schedule;
pub mod storage;
pub mod system;
pub mod world;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod invariants;

pub use anvil_ptr as ptr;
pub use anvil_utils as utils;

/// The ECS prelude.
///
/// This includes the most common types in this crate, re-exported for your convenience.
pub mod prelude {
    #[doc(hidden)]
    pub use crate::{
        bundle::Bundle,
        change_detection::{DetectChanges, DetectChangesMut, Mut, Ref},
        component::Component,
        entity::Entity,
        hierarchy::{ChildOf, Children},
        lifecycle::RemovedComponents,
        message::{Message, MessageReader, MessageWriter, Messages},
        observer::{Insert, On, Remove},
        query::{Added, AnyOf, Changed, Has, Or, QueryState, With, Without},
        relationship::RelationshipTarget,
        resource::Resource,
        schedule::{
            ApplyDeferred, IntoScheduleConfigs, IntoSystemSet, Schedule, Schedules,
            SystemCondition, SystemSet, common_conditions::*,
        },
        system::{
            Command, Commands, Deferred, EntityCommand, EntityCommands, In, IntoSystem, Local,
            NonSend, NonSendMut, ParamSet, Query, ReadOnlySystem, Res, ResMut, System, SystemIn,
            SystemInput, SystemParamFunction,
        },
        world::{EntityMut, EntityRef, EntityWorldMut, FromWorld, World},
    };
}

/// Exports used by macros.
///
/// These are not meant to be used directly and are subject to breaking changes.
#[doc(hidden)]
pub mod __macro_exports {
    // The declarative macros name these through `$crate`, so a crate using them needs no direct
    // `anvil_platform` dependency.
    pub use crate::query::DebugCheckedUnwrap;
    pub use anvil_platform::format;
    pub use anvil_platform::vec::Vec;
}

#[cfg(test)]
anvil_platform::test_entry!();
