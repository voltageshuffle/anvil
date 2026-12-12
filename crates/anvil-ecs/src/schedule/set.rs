use core::marker::PhantomData;

pub use anvil_ecs_macros::{ScheduleLabel, SystemSet};

use crate::{
    label::{self, ANONYMOUS, SYSTEM_TYPE},
    system::{FromInput, IsFunctionSystem, SystemParamFunction},
};

/// A schedule's identity: values map to a `u32` id (see [`crate::label`]), which indexes
/// [`Schedules`](crate::schedule::Schedules).
#[diagnostic::on_unimplemented(
    note = "consider annotating `{Self}` with `#[derive(ScheduleLabel)]`"
)]
pub trait ScheduleLabel: 'static {
    fn schedule_id(&self) -> u32;
}

/// A group of systems to order or gate together; values map to a `u32` id (see [`crate::label`]).
#[diagnostic::on_unimplemented(note = "consider annotating `{Self}` with `#[derive(SystemSet)]`")]
pub trait SystemSet: 'static {
    fn set_id(&self) -> u32;
}

/// Whether `set` is the implicit set of one system function.
#[inline]
pub fn is_system_type_set(set: u32) -> bool {
    set & SYSTEM_TYPE != 0
}

/// Whether `set` was made by a schedule for a shared run condition.
#[inline]
pub fn is_anonymous_set(set: u32) -> bool {
    set & ANONYMOUS != 0
}

/// The set every system function is implicitly in, so it can be ordered by naming the function.
pub struct SystemTypeSet<T: 'static>(PhantomData<fn() -> T>);

impl<T: 'static> SystemTypeSet<T> {
    pub(crate) fn new() -> Self {
        Self(PhantomData)
    }
}

impl<T: 'static> SystemSet for SystemTypeSet<T> {
    fn set_id(&self) -> u32 {
        label::type_set_id::<T>()
    }
}

/// A [`SystemSet`] implicitly created for a tuple of systems that shares run conditions.
pub struct AnonymousSet(u32);

impl AnonymousSet {
    pub(crate) fn new(n: u32) -> Self {
        Self(ANONYMOUS | n)
    }
}

impl SystemSet for AnonymousSet {
    fn set_id(&self) -> u32 {
        self.0
    }
}

#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a system set",
    label = "invalid system set"
)]
pub trait IntoSystemSet<Marker>: Sized {
    type Set: SystemSet;

    fn into_system_set(self) -> Self::Set;
}

impl<S: SystemSet> IntoSystemSet<()> for S {
    type Set = Self;

    #[inline]
    fn into_system_set(self) -> Self::Set {
        self
    }
}

impl<Marker, F> IntoSystemSet<(IsFunctionSystem, Marker)> for F
where
    Marker: 'static,
    F: SystemParamFunction<Marker, In: FromInput<()>, Out = ()>,
{
    type Set = SystemTypeSet<F>;

    #[inline]
    fn into_system_set(self) -> Self::Set {
        SystemTypeSet::<F>::new()
    }
}
