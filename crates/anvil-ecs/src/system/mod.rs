//! Systems: functions whose [`SystemParam`] arguments fetch data from the [`World`](crate::world::World).
//!
//! Systems are added to a [`Schedule`](crate::schedule::Schedule) and may return `()` or a
//! [`Result`](crate::error::Result). Systems that are not ordered explicitly (`.before` / `.after`,
//! [`SystemSet`](crate::schedule::SystemSet)s, `.chain()`) run in parallel in no fixed order unless their
//! data access conflicts.

mod access;
mod commands;
mod function_system;
mod input;
mod observer_system;
mod query;
mod system;
mod system_param;

pub use access::*;
pub use commands::*;
pub use function_system::*;
pub use input::*;
pub use observer_system::*;
pub use query::*;
pub use system::*;
pub use system_param::*;

/// Conversion trait to turn something into a [`System`]; every system implements it, and so do functions
/// whose parameters are all [`SystemParam`]s.
///
/// Use it as a bound or argument; to return or store a system use [`System`].
// This trait has to be generic because we have potentially overlapping impls, in particular
// because Rust thinks a type could impl multiple different `FnMut` combinations
// even though none can currently
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a valid system with input `{In}` and output `{Out}`",
    label = "invalid system"
)]
pub trait IntoSystem<In: SystemInput, Out, Marker>: Sized {
    /// The type of [`System`] that this instance converts into.
    type System: System<In = In, Out = Out>;

    /// Turns this value into its corresponding [`System`].
    fn into_system(this: Self) -> Self::System;
}

// All systems implicitly implement IntoSystem.
impl<T: System> IntoSystem<T::In, T::Out, ()> for T {
    type System = T;
    fn into_system(this: Self) -> Self {
        this
    }
}
