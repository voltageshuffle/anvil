//! ANVIL-PATCH (forked from the upstream ECS 0.20.1, trimmed to what the engine uses): `no_std` + alloc, no reflection,
//! serialization, tracing or hot-patching; the multi-threaded executor, non-send thread checks and the entity
//! allocator run on `anvil_platform` (futex mutex, thread ids, yield) and `anvil_base`'s mutex; there are no `catch_unwind` /
//! `resume_unwind` paths (every profile aborts on panic); cold registration paths (system-param init,
//! command flush and error report, required components, query access setup, the bundle insert / spawn / remove
//! set-up and the insert pre- / postlude) are shared `#[inline(never)]` functions instead of copies per type
//! (binary size).
#![doc = include_str!("../README.md")]
#![expect(unsafe_code, reason = "Unsafe code is used to improve performance.")]
#![allow(
    unfulfilled_lint_expectations,
    clippy::disallowed_types,
    unused_braces,
    clippy::empty_line_after_outer_attr,
    clippy::needless_return,
    clippy::needless_ifs,
    clippy::redundant_else,
    clippy::let_and_return,
    reason = "forked upstream code: some expectations cover lints that only fire in the trimmed-out upstream code; std collections come from the fork"
)]
#![no_std]

#[cfg(target_pointer_width = "16")]
compile_error!("anvil_ecs cannot safely compile for a 16-bit platform.");

extern crate alloc;

// Required to make proc macros work in this crate itself.
extern crate self as anvil_ecs;

pub mod archetype;
pub mod batching;
pub mod bundle;
pub mod change_detection;
pub mod component;
pub mod entity;
pub mod error;
pub mod event;
pub mod hierarchy;
pub mod intern;
pub mod label;
pub mod lifecycle;
pub mod message;
pub mod name;
pub mod never;
pub mod observer;
pub mod query;
pub mod relationship;
pub mod resource;
pub mod schedule;
pub mod storage;
pub mod system;
pub mod world;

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
        entity::{ContainsEntity, Entity, EntityMapper},
        error::{EngineError, Result, Severity},
        event::{EntityEvent, Event, EventPattern},
        hierarchy::{ChildOf, Children},
        lifecycle::{Add, Despawn, Discard, Insert, Remove, RemovedComponents},
        message::{Message, MessageReader, MessageWriter, Messages},
        name::Name,
        observer::{Observer, On},
        query::{Added, AnyOf, Changed, Has, Or, QueryState, With, Without},
        relationship::RelationshipTarget,
        resource::Resource,
        schedule::{
            ApplyDeferred, IntoScheduleConfigs, IntoSystemSet, Schedule, Schedules,
            SystemCondition, SystemSet, common_conditions::*,
        },
        system::{
            Command, Commands, Deferred, EntityCommand, EntityCommands, If, In, IntoSystem, Local,
            NonSend, NonSendMut, ParamSet, Populated, Query, ReadOnlySystem, Res, ResMut, Single,
            System, SystemIn, SystemInput, SystemParamFunction,
        },
        world::{EntityMut, EntityRef, EntityWorldMut, FromWorld, World},
    };
}

/// Exports used by macros.
///
/// These are not meant to be used directly and are subject to breaking changes.
#[doc(hidden)]
pub mod __macro_exports {
    // Cannot directly use `alloc::vec::Vec` in macros, as a crate may not have
    // included `extern crate alloc;`. This re-export ensures we have access
    // to `Vec`.
    pub use crate::query::DebugCheckedUnwrap;
    pub use alloc::format;
    pub use alloc::vec::Vec;
}
