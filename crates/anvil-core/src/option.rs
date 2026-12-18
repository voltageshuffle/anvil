//! `Option`: a value or nothing. Unwrapping `None` traps (`ud2`); the `expect` message is never stored.

use crate::ops::{ControlFlow, Deref, DerefMut, FromResidual, Try};
use crate::panicking::panic_explicit;

/// A value or nothing.
#[lang = "Option"]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Option<T> {
    #[lang = "None"]
    None,
    #[lang = "Some"]
    Some(T),
}
pub use Option::{None, Some};

impl<T> Default for Option<T> {
    #[inline(always)]
    fn default() -> Option<T> {
        None
    }
}

impl<T> Option<T> {
    #[inline(always)]
    pub const fn is_some(&self) -> bool {
        matches!(*self, Some(_))
    }
    #[inline(always)]
    pub const fn is_none(&self) -> bool {
        matches!(*self, None)
    }
    #[inline(always)]
    pub fn is_some_and(self, f: impl FnOnce(T) -> bool) -> bool {
        match self {
            None => false,
            Some(x) => f(x),
        }
    }
    #[inline(always)]
    pub fn is_none_or(self, f: impl FnOnce(T) -> bool) -> bool {
        match self {
            None => true,
            Some(x) => f(x),
        }
    }
    #[inline(always)]
    pub const fn as_ref(&self) -> Option<&T> {
        match self {
            Some(x) => Some(x),
            None => None,
        }
    }
    #[inline(always)]
    pub const fn as_mut(&mut self) -> Option<&mut T> {
        match self {
            Some(x) => Some(x),
            None => None,
        }
    }
    /// The value; on `None` the process ends (a trap) in every build. For a `None` a correct program can meet (I/O,
    /// the GPU, untrusted data); `unwrap` is for invariants, which shipped builds assume (`panicking`).
    #[inline(always)]
    pub fn or_abort(self) -> T {
        match self {
            Some(x) => x,
            None => crate::intrinsics::abort_immediate(),
        }
    }
    /// The value; `None` is a failed check (`panicking`).
    #[inline(always)]
    #[track_caller]
    pub fn unwrap(self) -> T {
        match self {
            Some(x) => x,
            None => panic_explicit(),
        }
    }
    /// The value; traps on `None` (the message is not kept).
    #[inline(always)]
    #[track_caller]
    pub fn expect(self, _msg: &str) -> T {
        match self {
            Some(x) => x,
            None => panic_explicit(),
        }
    }
    /// # Safety
    /// `self` is `Some`.
    #[inline(always)]
    pub unsafe fn unwrap_unchecked(self) -> T {
        match self {
            Some(x) => x,
            // SAFETY: caller.
            None => unsafe { crate::hint::unreachable_unchecked() },
        }
    }
    #[inline(always)]
    pub fn unwrap_or(self, default: T) -> T {
        match self {
            Some(x) => x,
            None => default,
        }
    }
    #[inline(always)]
    pub fn unwrap_or_else(self, f: impl FnOnce() -> T) -> T {
        match self {
            Some(x) => x,
            None => f(),
        }
    }
    #[inline(always)]
    pub fn unwrap_or_default(self) -> T
    where
        T: Default,
    {
        match self {
            Some(x) => x,
            None => T::default(),
        }
    }
    #[inline(always)]
    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Option<U> {
        match self {
            Some(x) => Some(f(x)),
            None => None,
        }
    }
    #[inline(always)]
    pub fn map_or<U>(self, default: U, f: impl FnOnce(T) -> U) -> U {
        match self {
            Some(x) => f(x),
            None => default,
        }
    }
    #[inline(always)]
    pub fn map_or_else<U>(self, default: impl FnOnce() -> U, f: impl FnOnce(T) -> U) -> U {
        match self {
            Some(x) => f(x),
            None => default(),
        }
    }
    #[inline(always)]
    pub fn ok_or<E>(self, err: E) -> Result<T, E> {
        match self {
            Some(x) => Ok(x),
            None => Err(err),
        }
    }
    #[inline(always)]
    pub fn ok_or_else<E>(self, err: impl FnOnce() -> E) -> Result<T, E> {
        match self {
            Some(x) => Ok(x),
            None => Err(err()),
        }
    }
    #[inline(always)]
    pub fn as_deref(&self) -> Option<&T::Target>
    where
        T: Deref,
    {
        match self.as_ref() {
            Some(t) => Some(t.deref()),
            None => None,
        }
    }
    #[inline(always)]
    pub fn as_deref_mut(&mut self) -> Option<&mut T::Target>
    where
        T: DerefMut,
    {
        match self.as_mut() {
            Some(t) => Some(t.deref_mut()),
            None => None,
        }
    }
    /// The value as a 0- or 1-element slice.
    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Some(x) => crate::slice::from_ref(x),
            None => &[],
        }
    }
    /// The value as a 0- or 1-element slice.
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Some(x) => crate::slice::from_mut(x),
            None => &mut [],
        }
    }
    #[inline(always)]
    pub fn iter(&self) -> Iter<'_, T> {
        Iter {
            inner: self.as_ref(),
        }
    }
    #[inline(always)]
    pub fn iter_mut(&mut self) -> IterMut<'_, T> {
        IterMut {
            inner: self.as_mut(),
        }
    }
    #[inline(always)]
    pub fn and<U>(self, optb: Option<U>) -> Option<U> {
        match self {
            Some(_) => optb,
            None => None,
        }
    }
    #[inline(always)]
    pub fn and_then<U>(self, f: impl FnOnce(T) -> Option<U>) -> Option<U> {
        match self {
            Some(x) => f(x),
            None => None,
        }
    }
    #[inline(always)]
    pub fn filter(self, predicate: impl FnOnce(&T) -> bool) -> Self {
        if let Some(x) = self
            && predicate(&x)
        {
            return Some(x);
        }
        None
    }
    #[inline(always)]
    pub fn or(self, optb: Option<T>) -> Option<T> {
        match self {
            x @ Some(_) => x,
            None => optb,
        }
    }
    #[inline(always)]
    pub fn or_else(self, f: impl FnOnce() -> Option<T>) -> Option<T> {
        match self {
            x @ Some(_) => x,
            None => f(),
        }
    }
    #[inline(always)]
    pub fn insert(&mut self, value: T) -> &mut T {
        *self = Some(value);
        // SAFETY: just set.
        unsafe { self.as_mut().unwrap_unchecked() }
    }
    #[inline(always)]
    pub fn get_or_insert(&mut self, value: T) -> &mut T {
        if self.is_none() {
            *self = Some(value);
        }
        // SAFETY: `Some` now.
        unsafe { self.as_mut().unwrap_unchecked() }
    }
    #[inline(always)]
    pub fn get_or_insert_with(&mut self, f: impl FnOnce() -> T) -> &mut T {
        if self.is_none() {
            *self = Some(f());
        }
        // SAFETY: `Some` now.
        unsafe { self.as_mut().unwrap_unchecked() }
    }
    #[inline(always)]
    pub const fn take(&mut self) -> Option<T> {
        crate::mem::replace(self, None)
    }
    #[inline(always)]
    pub fn take_if(&mut self, predicate: impl FnOnce(&mut T) -> bool) -> Option<T> {
        if self.as_mut().is_some_and(predicate) {
            self.take()
        } else {
            None
        }
    }
    #[inline(always)]
    pub const fn replace(&mut self, value: T) -> Option<T> {
        crate::mem::replace(self, Some(value))
    }
    #[inline(always)]
    pub fn zip<U>(self, other: Option<U>) -> Option<(T, U)> {
        match (self, other) {
            (Some(a), Some(b)) => Some((a, b)),
            _ => None,
        }
    }
}

impl<T> Option<&T> {
    #[inline(always)]
    pub const fn copied(self) -> Option<T>
    where
        T: Copy,
    {
        match self {
            Some(&v) => Some(v),
            None => None,
        }
    }
    #[inline(always)]
    pub fn cloned(self) -> Option<T>
    where
        T: Clone,
    {
        match self {
            Some(t) => Some(t.clone()),
            None => None,
        }
    }
}
impl<T> Option<&mut T> {
    #[inline(always)]
    pub fn copied(self) -> Option<T>
    where
        T: Copy,
    {
        match self {
            Some(&mut t) => Some(t),
            None => None,
        }
    }
    #[inline(always)]
    pub fn cloned(self) -> Option<T>
    where
        T: Clone,
    {
        match self {
            Some(t) => Some(t.clone()),
            None => None,
        }
    }
}
impl<T> Option<Option<T>> {
    #[inline(always)]
    pub fn flatten(self) -> Option<T> {
        match self {
            Some(inner) => inner,
            None => None,
        }
    }
}
impl<T, E> Option<Result<T, E>> {
    #[inline(always)]
    pub fn transpose(self) -> Result<Option<T>, E> {
        match self {
            Some(Ok(x)) => Ok(Some(x)),
            Some(Err(e)) => Err(e),
            None => Ok(None),
        }
    }
}

impl<T> From<T> for Option<T> {
    #[inline(always)]
    fn from(val: T) -> Option<T> {
        Some(val)
    }
}
impl<'a, T> From<&'a Option<T>> for Option<&'a T> {
    #[inline(always)]
    fn from(o: &'a Option<T>) -> Option<&'a T> {
        o.as_ref()
    }
}

impl<T> Try for Option<T> {
    type Output = T;
    type Residual = Option<crate::convert::Infallible>;
    #[inline(always)]
    fn from_output(output: T) -> Self {
        Some(output)
    }
    #[inline(always)]
    fn branch(self) -> ControlFlow<Self::Residual, T> {
        match self {
            Some(v) => ControlFlow::Continue(v),
            None => ControlFlow::Break(None),
        }
    }
}
impl<T> FromResidual<Option<crate::convert::Infallible>> for Option<T> {
    #[inline(always)]
    fn from_residual(_: Option<crate::convert::Infallible>) -> Self {
        None
    }
}

/// Iterates the value, if any, by reference.
pub struct Iter<'a, T> {
    inner: Option<&'a T>,
}
impl<'a, T> Iterator for Iter<'a, T> {
    type Item = &'a T;
    #[inline(always)]
    fn next(&mut self) -> Option<&'a T> {
        self.inner.take()
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.inner.is_some() as usize;
        (n, Some(n))
    }
}
impl<'a, T> DoubleEndedIterator for Iter<'a, T> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<&'a T> {
        self.inner.take()
    }
}
impl<T> ExactSizeIterator for Iter<'_, T> {}
/// Iterates the value, if any, by unique reference.
pub struct IterMut<'a, T> {
    inner: Option<&'a mut T>,
}
impl<'a, T> Iterator for IterMut<'a, T> {
    type Item = &'a mut T;
    #[inline(always)]
    fn next(&mut self) -> Option<&'a mut T> {
        self.inner.take()
    }
}
/// Iterates the value, if any, by value.
pub struct IntoIter<T> {
    inner: Option<T>,
}
impl<T> Iterator for IntoIter<T> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        self.inner.take()
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.inner.is_some() as usize;
        (n, Some(n))
    }
}
impl<T> DoubleEndedIterator for IntoIter<T> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<T> {
        self.inner.take()
    }
}
impl<T> ExactSizeIterator for IntoIter<T> {}
impl<T> IntoIterator for Option<T> {
    type Item = T;
    type IntoIter = IntoIter<T>;
    #[inline(always)]
    fn into_iter(self) -> IntoIter<T> {
        IntoIter { inner: self }
    }
}
impl<'a, T> IntoIterator for &'a Option<T> {
    type Item = &'a T;
    type IntoIter = Iter<'a, T>;
    #[inline(always)]
    fn into_iter(self) -> Iter<'a, T> {
        self.iter()
    }
}
impl<'a, T> IntoIterator for &'a mut Option<T> {
    type Item = &'a mut T;
    type IntoIter = IterMut<'a, T>;
    #[inline(always)]
    fn into_iter(self) -> IterMut<'a, T> {
        self.iter_mut()
    }
}
