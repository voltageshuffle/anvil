use alloc::boxed::Box;
use core::{
    error::Error,
    fmt::{Debug, Display},
};

/// The built in "universal" engine error type. This has a blanket [`From`] impl for any type that implements Rust's [`Error`],
/// meaning it can be used as a "catch all" error.
///
/// # Severity
///
/// Each [`EngineError`] carries a [`Severity`] value that indicates how serious the error is.
/// While the levels within [`Severity`] correspond to traditional logging levels,
/// these levels are fundamentally advisory metadata.
/// The fallback error handler ultimately has discretion to respond to each of these errors
/// according to its configuration.
/// The error handler ultimately has discretion to respond to each of these errors according to its configuration.
/// You can change the behavior of the fallback handler by modifying the [`FallbackErrorHandler`] resource.
///
/// By default, errors without an assigned severity use [`Severity::Panic`], and will cause your application to panic.
/// You can change the severity of an error by using [`EngineError::with_severity`].
///
/// [`FallbackErrorHandler`]: crate::error::handler::FallbackErrorHandler
pub struct EngineError {
    inner: Box<InnerEngineError>,
}

impl EngineError {
    /// Constructs a new [`EngineError`] with the given [`Severity`].
    ///
    /// The error will be stored as a `Box<dyn Error + Send + Sync>`.
    ///
    /// The easiest way to use this is to pass in a string.
    /// This works because any type that can be converted into a `Box<dyn Error + Send + Sync>` can be used,
    /// and [`str`] is one such type.
    pub fn new<E>(severity: Severity, error: E) -> Self
    where
        Box<dyn Error + Sync + Send>: From<E>,
    {
        Self::from(error).with_severity(severity)
    }

    /// Creates a new [`EngineError`] with the [`Severity::Ignore`] severity.
    ///
    /// This is a shorthand for <code>[EngineError::new(Severity::Ignore, error)](EngineError::new)</code>.
    pub fn ignore<E>(error: E) -> Self
    where
        Box<dyn Error + Send + Sync>: From<E>,
    {
        Self::new(Severity::Ignore, error)
    }

    /// Creates a new [`EngineError`] with the [`Severity::Trace`] severity.
    ///
    /// This is a shorthand for <code>[EngineError::new(Severity::Trace, error)](EngineError::new)</code>.
    pub fn trace<E>(error: E) -> Self
    where
        Box<dyn Error + Send + Sync>: From<E>,
    {
        Self::new(Severity::Trace, error)
    }

    /// Creates a new [`EngineError`] with the [`Severity::Debug`] severity.
    ///
    /// This is a shorthand for <code>[EngineError::new(Severity::Debug, error)](EngineError::new)</code>.
    pub fn debug<E>(error: E) -> Self
    where
        Box<dyn Error + Send + Sync>: From<E>,
    {
        Self::new(Severity::Debug, error)
    }

    /// Creates a new [`EngineError`] with the [`Severity::Info`] severity.
    ///
    /// This is a shorthand for <code>[EngineError::new(Severity::Info, error)](EngineError::new)</code>.
    pub fn info<E>(error: E) -> Self
    where
        Box<dyn Error + Send + Sync>: From<E>,
    {
        Self::new(Severity::Info, error)
    }

    /// Creates a new [`EngineError`] with the [`Severity::Warning`] severity.
    ///
    /// This is a shorthand for <code>[EngineError::new(Severity::Warning, error)](EngineError::new)</code>.
    pub fn warning<E>(error: E) -> Self
    where
        Box<dyn Error + Send + Sync>: From<E>,
    {
        Self::new(Severity::Warning, error)
    }

    /// Creates a new [`EngineError`] with the [`Severity::Error`] severity.
    ///
    /// This is a shorthand for <code>[EngineError::new(Severity::Error, error)](EngineError::new)</code>.
    pub fn error<E>(error: E) -> Self
    where
        Box<dyn Error + Send + Sync>: From<E>,
    {
        Self::new(Severity::Error, error)
    }

    /// Checks if the internal error is of the given type.
    pub fn is<E: Error + 'static>(&self) -> bool {
        self.inner.error.is::<E>()
    }

    /// Attempts to downcast the internal error to the given type.
    pub fn downcast_ref<E: Error + 'static>(&self) -> Option<&E> {
        self.inner.error.downcast_ref::<E>()
    }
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
///
/// [fallback error handler]: crate::error::handler::FallbackErrorHandler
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
    /// Returns the severity of this error.
    pub fn severity(&self) -> Severity {
        self.inner.severity
    }

    /// Returns this error with its severity overridden.
    ///
    /// Note that this doesn't change the underlying error value;
    /// only the [`Severity`] metadata used by the error handler.
    pub fn with_severity(mut self, severity: Severity) -> Self {
        self.inner.severity = severity;
        self
    }
}

// NOTE: writing the impl this way gives us From<&str> ... nice!
impl<E> From<E> for EngineError
where
    Box<dyn Error + Send + Sync + 'static>: From<E>,
{
    #[cold]
    fn from(error: E) -> Self {
        EngineError {
            inner: Box::new(InnerEngineError {
                error: error.into(),
                severity: Severity::Panic,
            }),
        }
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
