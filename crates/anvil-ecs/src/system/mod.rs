//! Systems: functions whose [`SystemParam`] arguments fetch data from the [`World`](crate::world::World).

mod access;
mod commands;
mod erased;
mod function_system;
mod input;
mod query;
mod system;
mod system_param;

pub use access::*;
pub use commands::*;
pub use erased::ErasedSystem;
pub(crate) use erased::{Arena, Entry};
pub use function_system::*;
pub use input::*;
pub use query::*;
pub use system::*;
pub use system_param::*;

#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a valid system with input `{In}` and output `{Out}`",
    label = "invalid system"
)]
pub trait IntoSystem<In: SystemInput, Out, Marker>: Sized {
    type System: System<In = In, Out = Out>;

    fn into_system(this: Self) -> Self::System;
}

impl<T: System> IntoSystem<T::In, T::Out, ()> for T {
    type System = T;
    fn into_system(this: Self) -> Self {
        this
    }
}
