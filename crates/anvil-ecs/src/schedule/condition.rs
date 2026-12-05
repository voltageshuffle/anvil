use alloc::boxed::Box;

use crate::system::{IntoSystem, ReadOnlySystem, SystemInput};

/// A type-erased run condition stored in a [`Box`].
pub type BoxedCondition<In = ()> = Box<dyn ReadOnlySystem<In = In, Out = bool>>;

/// A system that determines if one or more scheduled systems should run.
///
/// Implemented for functions and closures that convert into [`System<Out=bool>`](crate::system::System)
/// with [read-only](crate::system::ReadOnlySystemParam) parameters. `Marker` only disambiguates
/// the blanket impls.
pub trait SystemCondition<Marker, In: SystemInput = ()>:
    IntoSystem<In, bool, Marker, System: ReadOnlySystem>
{
}

impl<Marker, In: SystemInput, F> SystemCondition<Marker, In> for F where
    F: IntoSystem<In, bool, Marker, System: ReadOnlySystem>
{
}

/// A collection of [run conditions](SystemCondition) that may be useful in any app.
pub mod common_conditions {
    use crate::{
        change_detection::DetectChanges,
        component::Component,
        message::{Message, MessageReader},
        query::With,
        resource::Resource,
        system::{Local, Query, Res},
    };

    /// `true` the first time it runs, `false` every time after.
    pub fn run_once(mut has_run: Local<bool>) -> bool {
        !core::mem::replace(&mut *has_run, true)
    }

    /// `true` if the resource exists.
    #[inline]
    pub fn resource_exists<T: Resource>(res: Option<Res<T>>) -> bool {
        res.is_some()
    }

    /// `true` if the resource does not exist.
    #[inline]
    pub fn resource_missing<T: Resource>(res: Option<Res<T>>) -> bool {
        res.is_none()
    }

    /// `true` if the resource was added since the condition last ran; `false` if it does not exist.
    #[inline]
    pub fn resource_added<T: Resource>(res: Option<Res<T>>) -> bool {
        res.is_some_and(|res| res.is_added())
    }

    /// `true` if the resource exists and was added or mutably dereferenced since the condition last ran (a
    /// `DerefMut` counts, values are not compared).
    #[inline]
    pub fn resource_exists_and_changed<T: Resource>(res: Option<Res<T>>) -> bool {
        res.is_some_and(|res| res.is_changed())
    }

    /// `true` if there are new messages of the type since the condition last ran.
    #[inline]
    pub fn on_message<M: Message>(mut reader: MessageReader<M>) -> bool {
        // The messages must be consumed so the next run sees only newer ones: `is_empty` would not advance the cursor.
        reader.read().count() > 0
    }

    /// `true` if any entity has the component.
    #[inline]
    pub fn any_with_component<T: Component>(query: Query<(), With<T>>) -> bool {
        !query.is_empty()
    }
}
