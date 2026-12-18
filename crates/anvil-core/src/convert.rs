//! Conversions: `From` / `Into`, `TryFrom` / `TryInto`, `AsRef` / `AsMut`, `Infallible`, and the integer and
//! float conversions between primitives.

/// A type with no values (the error of conversions that cannot fail).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Infallible {}

/// Value-to-value conversion.
#[rustc_diagnostic_item = "From"]
pub trait From<T>: Sized {
    fn from(value: T) -> Self;
}
/// The other direction of `From` (implemented for every `From`).
pub trait Into<T>: Sized {
    fn into(self) -> T;
}
impl<T, U: From<T>> Into<U> for T {
    #[inline(always)]
    fn into(self) -> U {
        U::from(self)
    }
}
impl<T> From<T> for T {
    #[inline(always)]
    fn from(t: T) -> T {
        t
    }
}

/// Fallible conversion.
pub trait TryFrom<T>: Sized {
    type Error;
    fn try_from(value: T) -> Result<Self, Self::Error>;
}
/// The other direction of `TryFrom`.
pub trait TryInto<T>: Sized {
    type Error;
    fn try_into(self) -> Result<T, Self::Error>;
}
impl<T, U: TryFrom<T>> TryInto<U> for T {
    type Error = U::Error;
    #[inline(always)]
    fn try_into(self) -> Result<U, U::Error> {
        U::try_from(self)
    }
}
/// Every `Into` is an infallible `TryFrom` (this is what makes `u32::try_from(x)` work for widening too).
impl<T, U: Into<T>> TryFrom<U> for T {
    type Error = Infallible;
    #[inline(always)]
    fn try_from(value: U) -> Result<Self, Infallible> {
        Ok(U::into(value))
    }
}

/// Cheap reference-to-reference conversion.
pub trait AsRef<T: ?Sized> {
    fn as_ref(&self) -> &T;
}
/// Cheap unique-reference conversion.
pub trait AsMut<T: ?Sized> {
    fn as_mut(&mut self) -> &mut T;
}
impl<T: ?Sized, U: ?Sized> AsRef<U> for &T
where
    T: AsRef<U>,
{
    #[inline(always)]
    fn as_ref(&self) -> &U {
        <T as AsRef<U>>::as_ref(*self)
    }
}
impl<T: ?Sized, U: ?Sized> AsRef<U> for &mut T
where
    T: AsRef<U>,
{
    #[inline(always)]
    fn as_ref(&self) -> &U {
        <T as AsRef<U>>::as_ref(*self)
    }
}
impl<T: ?Sized, U: ?Sized> AsMut<U> for &mut T
where
    T: AsMut<U>,
{
    #[inline(always)]
    fn as_mut(&mut self) -> &mut U {
        (*self).as_mut()
    }
}
impl<T> AsRef<[T]> for [T] {
    #[inline(always)]
    fn as_ref(&self) -> &[T] {
        self
    }
}
impl<T> AsMut<[T]> for [T] {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [T] {
        self
    }
}
impl<T, const N: usize> AsRef<[T]> for [T; N] {
    #[inline(always)]
    fn as_ref(&self) -> &[T] {
        self
    }
}
impl<T, const N: usize> AsMut<[T]> for [T; N] {
    #[inline(always)]
    fn as_mut(&mut self) -> &mut [T] {
        self
    }
}
impl AsRef<str> for str {
    #[inline(always)]
    fn as_ref(&self) -> &str {
        self
    }
}
impl AsRef<[u8]> for str {
    #[inline(always)]
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

/// A narrowing integer conversion that did not fit.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TryFromIntError(());

// Lossless conversions (`From`): every widening that keeps every value.
macro_rules! from_lossless {
    ($($src:ty => $($dst:ty),+;)*) => {$($(
        impl From<$src> for $dst {
            #[inline(always)]
            fn from(v: $src) -> $dst { v as $dst }
        }
    )+)*};
}
from_lossless! {
    u8 => u16, u32, u64, u128, usize, i16, i32, i64, i128, isize, f32, f64;
    u16 => u32, u64, u128, usize, i32, i64, i128, f32, f64;
    u32 => u64, u128, i64, i128, f64;
    u64 => u128, i128;
    i8 => i16, i32, i64, i128, isize, f32, f64;
    i16 => i32, i64, i128, isize, f32, f64;
    i32 => i64, i128, f64;
    i64 => i128;
    f32 => f64;
}
/// `false` is 0, `true` is 1.
macro_rules! from_bool {
    ($($t:ty),*) => {$(
        impl From<bool> for $t {
            #[inline(always)]
            fn from(b: bool) -> $t { b as $t }
        }
    )*};
}
from_bool!(
    u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize
);
impl From<u8> for char {
    #[inline(always)]
    fn from(b: u8) -> char {
        b as char
    }
}
impl From<char> for u32 {
    #[inline(always)]
    fn from(c: char) -> u32 {
        c as u32
    }
}
impl From<char> for u64 {
    #[inline(always)]
    fn from(c: char) -> u64 {
        c as u64
    }
}

// Narrowing (`TryFrom`): fails when the value does not survive the round trip. One compare, no division.
macro_rules! try_from_int {
    ($($src:ty => $($dst:ty),+;)*) => {$($(
        impl TryFrom<$src> for $dst {
            type Error = TryFromIntError;
            #[inline(always)]
            fn try_from(v: $src) -> Result<$dst, TryFromIntError> {
                let d = v as $dst;
                if d as $src == v && (d < (0 as $dst)) == (v < (0 as $src)) { Ok(d) } else { Err(TryFromIntError(())) }
            }
        }
    )+)*};
}
try_from_int! {
    u16 => u8, i8, i16;
    u32 => u8, u16, i8, i16, i32;
    u64 => u8, u16, u32, usize, i8, i16, i32, i64, isize;
    u128 => u8, u16, u32, u64, usize, i8, i16, i32, i64, i128, isize;
    usize => u8, u16, u32, u64, i8, i16, i32, i64, isize;
    i8 => u8, u16, u32, u64, u128, usize;
    i16 => u8, u16, u32, u64, u128, usize, i8;
    i32 => u8, u16, u32, u64, u128, usize, i8, i16;
    i64 => u8, u16, u32, u64, u128, usize, i8, i16, i32, isize;
    i128 => u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, isize;
    isize => u8, u16, u32, u64, usize, i8, i16, i32, i64;
}
// x86-64: `usize`/`isize` are 64 bits, so these widen.
from_lossless! {
    u32 => usize;
    i32 => isize;
    usize => u128;
    isize => i128;
}
impl TryFrom<u32> for char {
    type Error = crate::char::CharTryFromError;
    #[inline(always)]
    fn try_from(i: u32) -> Result<char, Self::Error> {
        match crate::char::from_u32(i) {
            Some(c) => Ok(c),
            None => Err(crate::char::CharTryFromError(())),
        }
    }
}
