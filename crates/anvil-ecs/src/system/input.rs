use crate::{event::EventPattern, prelude::On, system::System};

/// Trait for types that can be used as input to [`System`]s: `()` (no input) and [`On`] for observer systems.
pub trait SystemInput: Sized {
    /// The wrapper input type that is the first argument of a [`FunctionSystem`](crate::system::FunctionSystem).
    type Param<'i>: SystemInput;
    /// The inner input type passed to [`System::run`].
    type Inner<'i>;

    /// Converts the [`Inner`](SystemInput::Inner) input into the [`Param`](SystemInput::Param).
    fn wrap(this: Self::Inner<'_>) -> Self::Param<'_>;
}

/// A [`SystemInput`] marking the first parameter of a function system as the value its caller passes in.
#[derive(Debug)]
pub struct In<T>(pub T);

impl<T: 'static> SystemInput for In<T> {
    type Param<'i> = In<T>;
    type Inner<'i> = T;

    fn wrap(this: Self::Inner<'_>) -> Self::Param<'_> {
        In(this)
    }
}

impl<T> core::ops::Deref for In<T> {
    type Target = T;

    fn deref(&self) -> &T {
        &self.0
    }
}

impl<T> core::ops::DerefMut for In<T> {
    fn deref_mut(&mut self) -> &mut T {
        &mut self.0
    }
}

/// Shorthand way to get the [`System::In`] for a [`System`] as a [`SystemInput::Inner`].
pub type SystemIn<'a, S> = <<S as System>::In as SystemInput>::Inner<'a>;

/// A [`SystemInput`] constructible from the input of a [`System`].
pub trait FromInput<In: SystemInput>: SystemInput {
    /// Converts the inner representation of `In` into this type's.
    fn from_inner<'i>(inner: In::Inner<'i>) -> Self::Inner<'i>;
}

impl<In: SystemInput> FromInput<In> for In {
    #[inline]
    fn from_inner<'i>(inner: In::Inner<'i>) -> Self::Inner<'i> {
        inner
    }
}

impl<E: EventPattern> SystemInput for On<'_, '_, E> {
    // The shared lifetime is part of the safety story of the `&mut E::Trigger<'_>` cast in `observer_system_runner`.
    type Param<'i> = On<'i, 'i, E>;
    type Inner<'i> = On<'i, 'i, E>;

    fn wrap(this: Self::Inner<'_>) -> Self::Param<'_> {
        this
    }
}

impl SystemInput for () {
    type Param<'i> = ();
    type Inner<'i> = ();

    fn wrap((): Self::Inner<'_>) -> Self::Param<'_> {}
}
