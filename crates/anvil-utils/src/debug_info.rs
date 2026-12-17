use anvil_platform::fmt::{Fmt, Sink};
#[cfg(feature = "debug")]
use core::any::type_name;
use core::ops::Deref;

#[cfg(not(feature = "debug"))]
const FEATURE_DISABLED: &str = "<Enable the debug feature to see the name>";

/// The name of a system, component, ... for diagnostics. Without the `debug` feature it holds nothing and reads as
/// a fixed placeholder string.
#[derive(Clone, PartialEq, Eq)]
pub struct DebugName {
    #[cfg(feature = "debug")]
    name: &'static str,
}

impl Fmt for DebugName {
    fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
        out.put(self);
    }
}

impl DebugName {
    #[cfg_attr(
        not(feature = "debug"),
        expect(unused_variables, reason = "ignored without the `debug` feature")
    )]
    pub const fn borrowed(value: &'static str) -> Self {
        DebugName {
            #[cfg(feature = "debug")]
            name: value,
        }
    }

    /// The type's [`core::any::type_name`].
    pub fn type_name<T>() -> Self {
        DebugName {
            #[cfg(feature = "debug")]
            name: type_name::<T>(),
        }
    }
}

impl Deref for DebugName {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        #[cfg(feature = "debug")]
        return self.name;
        #[cfg(not(feature = "debug"))]
        return FEATURE_DISABLED;
    }
}
