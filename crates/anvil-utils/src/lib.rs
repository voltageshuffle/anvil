//! Small shared utilities: `TypeId` hash maps, `DebugName`, `default()` and `OnDrop`.
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

#[cfg(test)]
anvil_platform::test_entry!();

mod debug_info;
mod default;
mod map;

pub use debug_info::DebugName;
pub use default::default;
pub use map::*;

/// The utilities prelude.
pub mod prelude {
    pub use crate::debug_info::DebugName;
    pub use crate::default;
}

use core::mem::ManuallyDrop;

/// Calls a function when dropped.
pub struct OnDrop<F: FnOnce()> {
    callback: ManuallyDrop<F>,
}

impl<F: FnOnce()> OnDrop<F> {
    /// Returns an object that will invoke the specified callback when dropped.
    pub fn new(callback: F) -> Self {
        Self {
            callback: ManuallyDrop::new(callback),
        }
    }
}

impl<F: FnOnce()> Drop for OnDrop<F> {
    fn drop(&mut self) {
        // SAFETY: We may move out of `self`, since this instance can never be observed after it's dropped.
        let callback = unsafe { ManuallyDrop::take(&mut self.callback) };
        callback();
    }
}
