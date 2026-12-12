use crate::{
    observer::{ObserverEvent, On},
    system::System,
};

/// Trait for types that can be used as input to [`System`]s: `()` (no input) and [`On`] for observer systems.
pub trait SystemInput: Sized {
    type Param<'i>: SystemInput;
    type Inner<'i>;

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
    fn from_inner<'i>(inner: In::Inner<'i>) -> Self::Inner<'i>;
}

impl<In: SystemInput> FromInput<In> for In {
    #[inline]
    fn from_inner<'i>(inner: In::Inner<'i>) -> Self::Inner<'i> {
        inner
    }
}

impl<E: ObserverEvent> SystemInput for On<E> {
    type Param<'i> = On<E>;
    type Inner<'i> = On<E>;

    fn wrap(this: Self::Inner<'_>) -> Self::Param<'_> {
        this
    }
}

impl SystemInput for () {
    type Param<'i> = ();
    type Inner<'i> = ();

    fn wrap((): Self::Inner<'_>) -> Self::Param<'_> {}
}
