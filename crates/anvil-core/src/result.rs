//! `Result`: a value or an error. Unwrapping the wrong variant traps (`ud2`); messages are never stored.

use crate::convert::Infallible;
use crate::ops::{ControlFlow, FromResidual, Try};
use crate::panicking::panic_explicit;

/// A value (`Ok`) or an error (`Err`).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[rustc_diagnostic_item = "Result"]
pub enum Result<T, E> {
    #[lang = "Ok"]
    Ok(T),
    #[lang = "Err"]
    Err(E),
}
pub use Result::{Err, Ok};

impl<T, E> Result<T, E> {
    #[inline(always)]
    pub const fn is_ok(&self) -> bool {
        matches!(*self, Ok(_))
    }
    #[inline(always)]
    pub const fn is_err(&self) -> bool {
        matches!(*self, Err(_))
    }
    #[inline(always)]
    pub fn is_ok_and(self, f: impl FnOnce(T) -> bool) -> bool {
        match self {
            Ok(x) => f(x),
            Err(_) => false,
        }
    }
    #[inline(always)]
    pub fn ok(self) -> Option<T> {
        match self {
            Ok(x) => Some(x),
            Err(_) => None,
        }
    }
    #[inline(always)]
    pub fn err(self) -> Option<E> {
        match self {
            Ok(_) => None,
            Err(e) => Some(e),
        }
    }
    #[inline(always)]
    pub const fn as_ref(&self) -> Result<&T, &E> {
        match self {
            Ok(x) => Ok(x),
            Err(e) => Err(e),
        }
    }
    #[inline(always)]
    pub const fn as_mut(&mut self) -> Result<&mut T, &mut E> {
        match self {
            Ok(x) => Ok(x),
            Err(e) => Err(e),
        }
    }
    #[inline(always)]
    pub fn map<U>(self, op: impl FnOnce(T) -> U) -> Result<U, E> {
        match self {
            Ok(t) => Ok(op(t)),
            Err(e) => Err(e),
        }
    }
    #[inline(always)]
    pub fn map_or<U>(self, default: U, f: impl FnOnce(T) -> U) -> U {
        match self {
            Ok(t) => f(t),
            Err(_) => default,
        }
    }
    #[inline(always)]
    pub fn map_or_else<U>(self, default: impl FnOnce(E) -> U, f: impl FnOnce(T) -> U) -> U {
        match self {
            Ok(t) => f(t),
            Err(e) => default(e),
        }
    }
    #[inline(always)]
    pub fn map_err<F>(self, op: impl FnOnce(E) -> F) -> Result<T, F> {
        match self {
            Ok(t) => Ok(t),
            Err(e) => Err(op(e)),
        }
    }
    #[inline(always)]
    pub fn inspect_err(self, f: impl FnOnce(&E)) -> Self {
        if let Err(e) = &self {
            f(e);
        }
        self
    }
    #[inline(always)]
    pub fn and<U>(self, res: Result<U, E>) -> Result<U, E> {
        match self {
            Ok(_) => res,
            Err(e) => Err(e),
        }
    }
    #[inline(always)]
    pub fn and_then<U>(self, op: impl FnOnce(T) -> Result<U, E>) -> Result<U, E> {
        match self {
            Ok(t) => op(t),
            Err(e) => Err(e),
        }
    }
    #[inline(always)]
    pub fn or<F>(self, res: Result<T, F>) -> Result<T, F> {
        match self {
            Ok(v) => Ok(v),
            Err(_) => res,
        }
    }
    #[inline(always)]
    pub fn or_else<F>(self, op: impl FnOnce(E) -> Result<T, F>) -> Result<T, F> {
        match self {
            Ok(t) => Ok(t),
            Err(e) => op(e),
        }
    }
    /// The value; on `Err` the process ends (a trap) in every build. For an error a correct program can meet (I/O,
    /// the GPU, untrusted data); `unwrap` is for invariants, which shipped builds assume (`panicking`).
    #[inline(always)]
    pub fn or_abort(self) -> T {
        match self {
            Ok(t) => t,
            Err(_) => crate::intrinsics::abort_immediate(),
        }
    }
    /// The value; `Err` is a failed check (`panicking`).
    #[inline(always)]
    #[track_caller]
    pub fn unwrap(self) -> T {
        match self {
            Ok(t) => t,
            Err(_) => panic_explicit(),
        }
    }
    /// The value; traps on `Err` (the message is not kept).
    #[inline(always)]
    #[track_caller]
    pub fn expect(self, _msg: &str) -> T {
        match self {
            Ok(t) => t,
            Err(_) => panic_explicit(),
        }
    }
    /// The error; traps on `Ok`.
    #[inline(always)]
    #[track_caller]
    pub fn unwrap_err(self) -> E {
        match self {
            Ok(_) => panic_explicit(),
            Err(e) => e,
        }
    }
    #[inline(always)]
    pub fn unwrap_or(self, default: T) -> T {
        match self {
            Ok(t) => t,
            Err(_) => default,
        }
    }
    #[inline(always)]
    pub fn unwrap_or_else(self, op: impl FnOnce(E) -> T) -> T {
        match self {
            Ok(t) => t,
            Err(e) => op(e),
        }
    }
    #[inline(always)]
    pub fn unwrap_or_default(self) -> T
    where
        T: Default,
    {
        match self {
            Ok(x) => x,
            Err(_) => Default::default(),
        }
    }
    /// # Safety
    /// `self` is `Ok`.
    #[inline(always)]
    pub unsafe fn unwrap_unchecked(self) -> T {
        match self {
            Ok(t) => t,
            // SAFETY: caller.
            Err(_) => unsafe { crate::hint::unreachable_unchecked() },
        }
    }
    #[inline(always)]
    pub fn iter(&self) -> crate::option::IntoIter<&T> {
        self.as_ref().ok().into_iter()
    }
}
impl<T, E> Result<&T, E> {
    #[inline(always)]
    pub fn copied(self) -> Result<T, E>
    where
        T: Copy,
    {
        self.map(|&t| t)
    }
    #[inline(always)]
    pub fn cloned(self) -> Result<T, E>
    where
        T: Clone,
    {
        self.map(|t| t.clone())
    }
}
impl<T, E> Result<Option<T>, E> {
    #[inline(always)]
    pub fn transpose(self) -> Option<Result<T, E>> {
        match self {
            Ok(Some(x)) => Some(Ok(x)),
            Ok(None) => None,
            Err(e) => Some(Err(e)),
        }
    }
}
impl<T, E> Try for Result<T, E> {
    type Output = T;
    type Residual = Result<Infallible, E>;
    #[inline(always)]
    fn from_output(output: T) -> Self {
        Ok(output)
    }
    #[inline(always)]
    fn branch(self) -> ControlFlow<Self::Residual, T> {
        match self {
            Ok(v) => ControlFlow::Continue(v),
            Err(e) => ControlFlow::Break(Err(e)),
        }
    }
}
/// `?` converts the error with `From`.
impl<T, E, F: From<E>> FromResidual<Result<Infallible, E>> for Result<T, F> {
    #[inline(always)]
    fn from_residual(residual: Result<Infallible, E>) -> Self {
        match residual {
            Err(e) => Err(From::from(e)),
        }
    }
}

impl<T, E> IntoIterator for Result<T, E> {
    type Item = T;
    type IntoIter = crate::option::IntoIter<T>;
    #[inline(always)]
    fn into_iter(self) -> crate::option::IntoIter<T> {
        self.ok().into_iter()
    }
}
