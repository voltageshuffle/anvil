//! `Clone` and what `derive(Clone)` expands to.

use crate::marker::Sized;

/// Explicit duplication.
#[lang = "clone"]
pub trait Clone: Sized {
    /// The compiler finds this by lang item to build clone shims (closures, tuples).
    #[lang = "clone_fn"]
    fn clone(&self) -> Self;
    /// `*self = source.clone()`, reusing `self`'s storage where a type can.
    #[inline(always)]
    #[lang = "clone_from_fn"]
    fn clone_from(&mut self, source: &Self) {
        *self = source.clone()
    }
}

/// Types whose `clone` is a bit copy (the compiler uses it to elide clone calls; containers specialise on it to
/// copy in bulk).
#[lang = "trivial_clone"]
#[unsafe(rustc_allow_lifetime_dependent_specialization)]
#[marker]
pub unsafe trait TrivialClone: Clone {}

/// `derive(Clone)`.
#[rustc_builtin_macro]
pub macro Clone($item:item) {
    /* compiler built-in */
}

/// Used by `derive(Clone)` to assert a field is `Clone`.
#[doc(hidden)]
pub struct AssertParamIsClone<T: Clone + ?Sized> {
    _field: *const T,
}

/// Used by `derive(Clone)` on `Copy` types to assert a field is `Copy`.
#[doc(hidden)]
pub struct AssertParamIsCopy<T: crate::marker::Copy + ?Sized> {
    _field: *const T,
}

macro_rules! clone_prim {
    ($($t:ty),*) => {$(
        impl Clone for $t {
            #[inline(always)]
            fn clone(&self) -> Self {
                *self
            }
        }
        unsafe impl TrivialClone for $t {}
    )*};
}
clone_prim!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64, bool, char
);

/// Element by element (a bit copy when `T: Copy`, which the compiler sees through `TrivialClone`).
impl<T: Clone, const N: usize> Clone for [T; N] {
    #[inline(always)]
    fn clone(&self) -> Self {
        crate::array::from_fn(|i| self[i].clone())
    }
}
unsafe impl<T: TrivialClone, const N: usize> TrivialClone for [T; N] {}
unsafe impl<T: ?Sized> TrivialClone for &T {}
impl<T: ?Sized> Clone for &T {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ?Sized> Clone for *const T {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ?Sized> Clone for *mut T {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl Clone for ! {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
