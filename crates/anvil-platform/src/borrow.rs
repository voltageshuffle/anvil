//! [`ToOwned`] and [`Cow`], in place of `alloc::borrow`'s: a borrowed value or its owned form. `str` owns as
//! [`String`], `[T]` as [`Vec<T>`], any `Clone` value as itself.

use crate::string::String;
use crate::vec::{CloneIntoRaw, Vec};
use core::borrow::Borrow;
use core::cmp;
use core::hash::{Hash, Hasher};
use core::ops::Deref;

/// A borrowed value's owned form.
pub trait ToOwned {
    type Owned: Borrow<Self>;
    fn to_owned(&self) -> Self::Owned;
}

impl<T: Clone> ToOwned for T {
    type Owned = T;
    #[inline]
    fn to_owned(&self) -> T {
        self.clone()
    }
}

impl ToOwned for str {
    type Owned = String;
    #[inline]
    fn to_owned(&self) -> String {
        String::from(self)
    }
}

impl<T: Clone> ToOwned for [T] {
    type Owned = Vec<T>;
    #[inline]
    fn to_owned(&self) -> Vec<T> {
        let mut v = Vec::with_capacity(self.len());
        // SAFETY: room for `len` elements, written before the length covers them.
        unsafe {
            T::clone_into_raw(self, v.as_mut_ptr());
            v.set_len(self.len());
        }
        v
    }
}

/// A borrowed `B` or its owned form.
pub enum Cow<'a, B: ?Sized + ToOwned + 'a> {
    Borrowed(&'a B),
    Owned(<B as ToOwned>::Owned),
}

impl<B: ?Sized + ToOwned> Cow<'_, B> {
    /// The owned form, cloning a borrowed value.
    #[inline]
    pub fn into_owned(self) -> B::Owned {
        match self {
            Cow::Borrowed(b) => b.to_owned(),
            Cow::Owned(o) => o,
        }
    }

    /// The owned form, mutably; clones a borrowed value first.
    #[inline]
    pub fn to_mut(&mut self) -> &mut B::Owned {
        if let Cow::Borrowed(b) = *self {
            *self = Cow::Owned(b.to_owned());
        }
        match self {
            Cow::Owned(o) => o,
            Cow::Borrowed(_) => unreachable!(),
        }
    }
}

impl<B: ?Sized + ToOwned> Deref for Cow<'_, B> {
    type Target = B;
    #[inline]
    fn deref(&self) -> &B {
        match self {
            Cow::Borrowed(b) => b,
            Cow::Owned(o) => o.borrow(),
        }
    }
}

impl<B: ?Sized + ToOwned> Clone for Cow<'_, B> {
    #[inline]
    fn clone(&self) -> Self {
        match self {
            Cow::Borrowed(b) => Cow::Borrowed(b),
            Cow::Owned(o) => Cow::Owned(o.borrow().to_owned()),
        }
    }
}

impl<B: ?Sized + ToOwned> AsRef<B> for Cow<'_, B> {
    #[inline]
    fn as_ref(&self) -> &B {
        self
    }
}

impl<B: ?Sized + ToOwned + Hash> Hash for Cow<'_, B> {
    #[inline]
    fn hash<H: Hasher>(&self, h: &mut H) {
        (**self).hash(h);
    }
}

impl<'b, B: ?Sized + ToOwned + PartialEq> PartialEq<Cow<'b, B>> for Cow<'_, B> {
    #[inline]
    fn eq(&self, o: &Cow<'b, B>) -> bool {
        **self == **o
    }
}

impl<B: ?Sized + ToOwned + Eq> Eq for Cow<'_, B> {}

impl<B: ?Sized + ToOwned + PartialOrd> PartialOrd for Cow<'_, B> {
    #[inline]
    fn partial_cmp(&self, o: &Self) -> Option<cmp::Ordering> {
        (**self).partial_cmp(&**o)
    }
}

impl<B: ?Sized + ToOwned + Ord> Ord for Cow<'_, B> {
    #[inline]
    fn cmp(&self, o: &Self) -> cmp::Ordering {
        (**self).cmp(&**o)
    }
}

impl<B: ?Sized + ToOwned<Owned: Default>> Default for Cow<'_, B> {
    #[inline]
    fn default() -> Self {
        Cow::Owned(B::Owned::default())
    }
}

impl<'a> From<&'a str> for Cow<'a, str> {
    #[inline]
    fn from(s: &'a str) -> Self {
        Cow::Borrowed(s)
    }
}

impl<'a> From<&'a String> for Cow<'a, str> {
    #[inline]
    fn from(s: &'a String) -> Self {
        Cow::Borrowed(s)
    }
}

impl From<String> for Cow<'_, str> {
    #[inline]
    fn from(s: String) -> Self {
        Cow::Owned(s)
    }
}

impl<'a, T: Clone> From<&'a [T]> for Cow<'a, [T]> {
    #[inline]
    fn from(s: &'a [T]) -> Self {
        Cow::Borrowed(s)
    }
}

impl<T: Clone> From<Vec<T>> for Cow<'_, [T]> {
    #[inline]
    fn from(v: Vec<T>) -> Self {
        Cow::Owned(v)
    }
}

impl core::ops::AddAssign<&str> for Cow<'_, str> {
    #[inline]
    fn add_assign(&mut self, s: &str) {
        self.to_mut().push_str(s);
    }
}
