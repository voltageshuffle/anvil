use alloc::boxed::Box;
use core::{
    error::Error,
    fmt::{Debug, Display},
};

/// The built in "universal" engine error type. This has a blanket [`From`] impl for any type that implements Rust's [`Error`],
/// meaning it can be used as a "catch all" error.
pub struct EngineError {
    inner: Box<InnerEngineError>,
}

/// This type exists (rather than having a `EngineError(Box<dyn InnerEngineError)`) to make [`EngineError`] use a "thin pointer" instead of
/// a "fat pointer", which reduces the size of our `Result` by a `usize`. This does introduce an extra indirection, but error handling is a "cold path".
/// We don't need to optimize it to that degree.
/// PERF: We could probably have the best of both worlds with a "custom vtable" impl, but that's not a huge priority right now and the code simplicity
/// of the current impl is nice.
struct InnerEngineError {
    error: Box<dyn Error + Send + Sync + 'static>,
    severity: Severity,
}

/// Indicates how severe a [`EngineError`] is.
///
/// These levels correspond to traditional logging levels,
/// but the severity is advisory metadata used by error handlers to decide how to react (for example: ignore, log, or panic).
///
/// To change the behavior of unhandled errors returned from systems,
/// you can modify the [fallback error handler], and read the [`Severity`] stored inside of each [`EngineError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Ord, PartialOrd)]
pub enum Severity {
    /// The error can be safely ignored, and can be completely discarded.
    Ignore,
    /// The error can be ignored, unless verbose debugging is required.
    Trace,
    /// The error can be safely ignored, but may need to be surfaced during debugging.
    Debug,
    /// Nothing has gone wrong, but the error is useful to the user and should be reported.
    Info,
    /// Something unexpected but recoverable happened.
    ///
    /// Something has probably gone wrong.
    Warning,
    /// A real error occurred, but the program may continue.
    Error,
    /// A fatal error; the program cannot continue.
    Panic,
}

impl EngineError {
    /// Creates a new [`EngineError`] with the given `severity`.
    #[cold]
    pub fn new<E>(severity: Severity, error: E) -> Self
    where
        Box<dyn Error + Send + Sync + 'static>: From<E>,
    {
        Self {
            inner: Box::new(InnerEngineError {
                error: error.into(),
                severity,
            }),
        }
    }

    /// Returns the severity of this error.
    pub fn severity(&self) -> Severity {
        self.inner.severity
    }
}

// NOTE: writing the impl this way gives us From<&str> ... nice!
impl<E> From<E> for EngineError
where
    Box<dyn Error + Send + Sync + 'static>: From<E>,
{
    #[cold]
    fn from(error: E) -> Self {
        Self::new(Severity::Panic, error)
    }
}

impl Display for EngineError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(f, "{}", self.inner.error)?;
        Ok(())
    }
}

impl Debug for EngineError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(f, "{:?}", self.inner.error)?;
        Ok(())
    }
}

/// Creates a new [`EngineError`] from a string.
///
/// Strings can be formatted like the `format!` macro. Severity
/// can optionally be provided to change it from the default [`Severity::Panic`].
/// This can be done by adding the severity as the fist argument.
#[macro_export]
macro_rules! engine_error {
    ($fmt:literal) => {
        $crate::error::EngineError::new($crate::error::Severity::Panic, $fmt)
    };
    ($fmt:literal, $($arg:tt)*) => {
        $crate::error::EngineError::new($crate::error::Severity::Panic, $crate::__macro_exports::format!($fmt, $($arg)*))
    };
    ($severity:expr, $fmt:literal) => {
        $crate::error::EngineError::new($severity, $fmt)
    };
    ($severity:expr, $fmt:literal, $($arg:tt)*) => {
        $crate::error::EngineError::new($severity, $crate::__macro_exports::format!($fmt, $($arg)*))
    };
    ($severity:expr) => {
        compile_error!("missing error message")
    };
}

/// Returns early with an error.
///
/// Equivalent to <code>return Err([engine_error!(\...)](engine_error!))</code>
/// As a result the returned error defaults to [`Severity::Panic`]. As with
/// `engine_error!` the severity can be changed by providing a severity as the
/// first argument. To return early only when a condition is false, use
/// [`ensure!`](crate::ensure!).
#[macro_export]
macro_rules! bail {
    ($($args:tt)+) => {
        return core::result::Result::Err($crate::engine_error!($($args)*))
    };
}

/// Returns early with an error if a condition is false.
///
/// Equivalent to <code>if !condition { [bail!](bail!)(\...) }</code>. As with
/// [`bail!`], the returned error defaults to [`Severity::Panic`], and the
/// severity can be changed by providing it after the condition.
#[macro_export]
macro_rules! ensure {
    ($condition:expr, $($args:tt)+) => {
        if !$condition {
            $crate::bail!($($args)*);
        }
    };
}
