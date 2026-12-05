#![forbid(unsafe_code)]
#![no_std]

//! The application layer: [`App`], plugins, the main schedule and the task-pool plugin.

extern crate alloc;

mod app;
mod main_schedule;
mod plugin;
mod schedule_runner;
mod task_pool_plugin;

pub use app::*;
pub use main_schedule::*;
pub use plugin::*;
pub use schedule_runner::*;
pub use task_pool_plugin::*;

/// The app prelude.
///
/// This includes the most common types in this crate, re-exported for your convenience.
pub mod prelude {
    #[doc(hidden)]
    pub use crate::{
        Plugin, TaskPoolOptions, TaskPoolPlugin,
        app::{App, AppExit},
        main_schedule::{
            First, FixedFirst, FixedLast, FixedPostUpdate, FixedPreUpdate, FixedUpdate, Last, Main,
            PostStartup, PostUpdate, PreStartup, PreUpdate, RunFixedMainLoop,
            RunFixedMainLoopSystems, Startup, Update,
        },
    };
}
