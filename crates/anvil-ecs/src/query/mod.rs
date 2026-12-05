#![expect(
    unsafe_op_in_unsafe_fn,
    reason = "unsafe fn bodies are one unsafe region; SAFETY comments sit where an invariant is not obvious."
)]

//! Contains APIs for retrieving component data from the world.

mod access;
mod error;
mod fetch;
mod filter;
mod iter;
mod par_iter;
mod state;
mod world_query;

pub use access::*;
pub use error::*;
pub use fetch::*;
pub use filter::*;
pub use iter::*;
pub use par_iter::*;
pub use state::*;
pub use world_query::*;

/// [`Option::unwrap_unchecked`] that panics in debug builds (`unreachable_unchecked` checks its precondition there).
#[doc(hidden)]
pub trait DebugCheckedUnwrap {
    type Item;
    /// # Safety
    /// Must only be called on `Some` / `Ok`.
    unsafe fn debug_checked_unwrap(self) -> Self::Item;
}

impl<T> DebugCheckedUnwrap for Option<T> {
    type Item = T;

    #[inline(always)]
    unsafe fn debug_checked_unwrap(self) -> Self::Item {
        if let Some(inner) = self {
            inner
        } else {
            core::hint::unreachable_unchecked()
        }
    }
}

impl<T, U> DebugCheckedUnwrap for Result<T, U> {
    type Item = T;

    #[inline(always)]
    unsafe fn debug_checked_unwrap(self) -> Self::Item {
        if let Ok(inner) = self {
            inner
        } else {
            core::hint::unreachable_unchecked()
        }
    }
}
