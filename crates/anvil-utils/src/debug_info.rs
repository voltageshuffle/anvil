#[cfg(feature = "debug")]
use alloc::borrow::Cow;
use alloc::fmt;
#[cfg(feature = "debug")]
use core::any::type_name;
use core::ops::Deref;
use disqualified::ShortName;

#[cfg(not(feature = "debug"))]
const FEATURE_DISABLED: &str = "<Enable the debug feature to see the name>";

/// The name of a system, component, ... for diagnostics. Without the `debug` feature it holds nothing and reads as
/// a fixed placeholder string.
#[derive(Clone, PartialEq, Eq)]
pub struct DebugName {
    #[cfg(feature = "debug")]
    name: Cow<'static, str>,
}

impl fmt::Display for DebugName {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}", &**self)
    }
}

impl fmt::Debug for DebugName {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:?}", &**self)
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
            name: Cow::Borrowed(value),
        }
    }

    /// The type's [`core::any::type_name`].
    pub fn type_name<T>() -> Self {
        DebugName {
            #[cfg(feature = "debug")]
            name: Cow::Borrowed(type_name::<T>()),
        }
    }

    pub fn shortname(&self) -> ShortName<'_> {
        #[cfg(feature = "debug")]
        return ShortName(self.name.as_ref());
        #[cfg(not(feature = "debug"))]
        return ShortName(FEATURE_DISABLED);
    }
}

impl Deref for DebugName {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        #[cfg(feature = "debug")]
        return &self.name;
        #[cfg(not(feature = "debug"))]
        return FEATURE_DISABLED;
    }
}
