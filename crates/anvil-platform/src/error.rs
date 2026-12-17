//! Errors for load and file paths. Callers only ever branch on `Ok`/`Err` or log the error (log macros compile
//! out of release), so the text exists only where someone reads it:
//!
//! - Without the `error-text` feature (a shipped build), [`Error`] is a zero-sized value, so a `Result` is no
//!   larger than its `Ok` payload plus a tag, and building an error is a no-op. Messages and [`Context`] are never
//!   formatted.
//! - With `error-text` (dev builds, tests, the tools), [`Error`] is one thin pointer to a message; [`Context`]
//!   prefixes it (`outer: inner`), so the text reads outermost first. Every constructor is `#[cold]`.
//!
//! Build errors with [`err!`](crate::err!), return early with [`bail!`](crate::bail!) /
//! [`ensure!`](crate::ensure!); all three take [`fmt`](crate::fmt) pieces, type-checked in both modes and free
//! at run time when the text is off. A [`Cause`] (an error type with text) converts with `?`.

use crate::fmt::Fmt;

pub type Result<T, E = Error> = core::result::Result<T, E>;

/// An error type `?` turns into [`Error`] (its text becomes the message).
pub trait Cause: Fmt {}

#[cfg(feature = "error-text")]
mod repr {
    use crate::boxed::Box;
    use crate::fmt::{Fmt, Sink};
    use crate::string::String;

    /// One pointer, so a `Result` stays small on the paths that do not fail.
    pub struct Error(Box<String>);

    impl Error {
        #[cold]
        #[inline(never)]
        pub fn msg(message: impl Fmt) -> Self {
            let mut text = String::new();
            message.fmt(&mut text);
            Self(Box::new(text))
        }

        #[cold]
        #[inline(never)]
        pub fn wrap(context: impl Fmt, inner: impl Fmt) -> Self {
            let mut text = String::new();
            crate::fmt!(text, context, ": ", inner);
            Self(Box::new(text))
        }

        /// The message `f` writes (`err!`).
        #[doc(hidden)]
        #[cold]
        #[inline(never)]
        pub fn build(f: impl FnOnce(&mut String)) -> Self {
            let mut text = String::new();
            f(&mut text);
            Self(Box::new(text))
        }

        pub fn as_str(&self) -> &str {
            &self.0
        }
    }

    impl Clone for Error {
        #[cold]
        fn clone(&self) -> Self {
            Self(self.0.clone())
        }
    }

    impl Fmt for Error {
        fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
            out.put(&self.0);
        }
    }
}

#[cfg(not(feature = "error-text"))]
mod repr {
    use crate::fmt::{Fmt, Sink};
    use crate::string::String;

    #[derive(Clone)]
    pub struct Error;

    impl Error {
        #[inline(always)]
        pub fn msg(_message: impl Fmt) -> Self {
            core::hint::cold_path();
            Self
        }

        #[inline(always)]
        pub fn wrap(_context: impl Fmt, _inner: impl Fmt) -> Self {
            core::hint::cold_path();
            Self
        }

        /// `err!` without text: the pieces are type-checked, never run.
        #[doc(hidden)]
        #[inline(always)]
        pub fn build(_f: impl FnOnce(&mut String)) -> Self {
            core::hint::cold_path();
            Self
        }
    }

    impl Fmt for Error {
        fn fmt<S: Sink + ?Sized>(&self, out: &mut S) {
            out.put("error (this build keeps no error text)");
        }
    }
}

pub use repr::Error;

impl<E: Cause> From<E> for Error {
    #[inline(always)]
    fn from(e: E) -> Self {
        Self::msg(e)
    }
}

pub trait Context<T> {
    fn context(self, context: impl Fmt) -> Result<T>;
    fn with_context<C: Fmt>(self, context: impl FnOnce() -> C) -> Result<T>;
}

impl<T, E: Fmt> Context<T> for core::result::Result<T, E> {
    #[inline(always)]
    fn context(self, context: impl Fmt) -> Result<T> {
        match self {
            Ok(v) => Ok(v),
            Err(e) => Err(Error::wrap(context, e)),
        }
    }

    #[inline(always)]
    fn with_context<C: Fmt>(self, context: impl FnOnce() -> C) -> Result<T> {
        match self {
            Ok(v) => Ok(v),
            Err(e) => Err(Error::wrap(context(), e)),
        }
    }
}

impl<T> Context<T> for Option<T> {
    #[inline(always)]
    fn context(self, context: impl Fmt) -> Result<T> {
        match self {
            Some(v) => Ok(v),
            None => Err(Error::msg(context)),
        }
    }

    #[inline(always)]
    fn with_context<C: Fmt>(self, context: impl FnOnce() -> C) -> Result<T> {
        match self {
            Some(v) => Ok(v),
            None => Err(Error::msg(context())),
        }
    }
}

/// An [`Error`] from [`fmt`](crate::fmt) pieces.
#[macro_export]
macro_rules! err {
    ($($a:tt)+) => {
        $crate::error::Error::build(|__o: &mut $crate::string::String| { $crate::__fmt!(__o; $($a)+); })
    };
}

/// Returns `Err(err!(..))`.
#[macro_export]
macro_rules! bail {
    ($($a:tt)+) => {
        return ::core::result::Result::Err($crate::err!($($a)+))
    };
}

/// Returns `Err(err!(..))` unless the condition holds; without a message, the error names the condition.
#[macro_export]
macro_rules! ensure {
    ($cond:expr $(,)?) => {
        if !$cond {
            $crate::bail!(::core::concat!("condition failed: ", ::core::stringify!($cond)));
        }
    };
    ($cond:expr, $($a:tt)+) => {
        if !$cond {
            $crate::bail!($($a)+);
        }
    };
}
