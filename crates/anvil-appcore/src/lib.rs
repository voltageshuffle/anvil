#![forbid(unsafe_code)]
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

//! The application layer: [`App`], plugins, the main schedule and the task-pool plugin.

mod app;
mod main_schedule;
mod plugin;
mod task_pool_plugin;

pub use app::*;
pub use main_schedule::*;
pub use plugin::*;
pub use task_pool_plugin::*;

/// The app prelude.
///
/// This includes the most common types in this crate, re-exported for your convenience.
pub mod prelude {
    #[doc(hidden)]
    pub use crate::{
        Plugin,
        app::{App, AppExit},
        main_schedule::{
            BeforeUpdate, First, Last, Main, PostStartup, PostUpdate, PreStartup, PreUpdate,
            Startup, Update,
        },
    };
}

#[cfg(test)]
anvil_platform::test_entry!();
