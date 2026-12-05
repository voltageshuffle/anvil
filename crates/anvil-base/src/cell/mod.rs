//! `SyncCell` and `SyncUnsafeCell`, stand-ins for the unstable std types.

mod sync_cell;
mod sync_unsafe_cell;

pub use sync_cell::SyncCell;
pub use sync_unsafe_cell::SyncUnsafeCell;
