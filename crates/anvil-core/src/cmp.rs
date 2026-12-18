//! Comparison: `PartialEq` / `Eq` / `PartialOrd` / `Ord`, `Ordering`, `Reverse`, `max`.

use crate::intrinsics::three_way_compare;

/// `==` and `!=`.
#[lang = "partial_eq"]
pub trait PartialEq<Rhs: ?Sized = Self> {
    fn eq(&self, other: &Rhs) -> bool;
    #[inline(always)]
    fn ne(&self, other: &Rhs) -> bool {
        !self.eq(other)
    }
}

/// `==` is an equivalence relation.
#[lang = "eq"]
pub trait Eq: PartialEq<Self> {
    /// Used by `derive(Eq)` to assert every field is `Eq`.
    #[doc(hidden)]
    #[coverage(off)]
    #[inline(always)]
    fn assert_fields_are_eq(&self) {}
}

/// Used by `derive(Eq)`.
#[doc(hidden)]
pub struct AssertParamIsEq<T: Eq + ?Sized> {
    _field: crate::marker::PhantomData<T>,
}

/// `derive(PartialEq)`.
#[rustc_builtin_macro]
pub macro PartialEq($item:item) {
    /* compiler built-in */
}
/// `derive(Eq)`.
#[rustc_builtin_macro]
pub macro Eq($item:item) {
    /* compiler built-in */
}
/// `derive(PartialOrd)`.
#[rustc_builtin_macro]
pub macro PartialOrd($item:item) {
    /* compiler built-in */
}
/// `derive(Ord)`.
#[rustc_builtin_macro]
pub macro Ord($item:item) {
    /* compiler built-in */
}

/// The result of a comparison; `as i8` is -1, 0, 1.
#[lang = "Ordering"]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum Ordering {
    Less = -1,
    Equal = 0,
    Greater = 1,
}

impl Ordering {
    #[inline(always)]
    pub const fn is_lt(self) -> bool {
        (self as i8) < 0
    }
    #[inline(always)]
    pub const fn is_gt(self) -> bool {
        (self as i8) > 0
    }
    #[inline(always)]
    pub const fn is_le(self) -> bool {
        (self as i8) <= 0
    }
    #[inline(always)]
    pub const fn is_ge(self) -> bool {
        (self as i8) >= 0
    }
    /// `self`, or `other` when `self` is `Equal`.
    #[inline(always)]
    pub const fn then(self, other: Ordering) -> Ordering {
        match self {
            Ordering::Equal => other,
            _ => self,
        }
    }
    /// `self`, or `f()` when `self` is `Equal`.
    #[inline(always)]
    pub fn then_with<F: FnOnce() -> Ordering>(self, f: F) -> Ordering {
        match self {
            Ordering::Equal => f(),
            _ => self,
        }
    }
}
impl PartialOrd for Ordering {
    #[inline(always)]
    fn partial_cmp(&self, other: &Ordering) -> Option<Ordering> {
        (*self as i8).partial_cmp(&(*other as i8))
    }
}
impl Ord for Ordering {
    #[inline(always)]
    fn cmp(&self, other: &Ordering) -> Ordering {
        (*self as i8).cmp(&(*other as i8))
    }
}

/// `<`, `<=`, `>`, `>=`.
#[lang = "partial_ord"]
pub trait PartialOrd<Rhs: ?Sized = Self>: PartialEq<Rhs> {
    fn partial_cmp(&self, other: &Rhs) -> Option<Ordering>;
    #[inline(always)]
    fn lt(&self, other: &Rhs) -> bool {
        matches!(self.partial_cmp(other), Some(Ordering::Less))
    }
    #[inline(always)]
    fn le(&self, other: &Rhs) -> bool {
        matches!(
            self.partial_cmp(other),
            Some(Ordering::Less | Ordering::Equal)
        )
    }
    #[inline(always)]
    fn gt(&self, other: &Rhs) -> bool {
        matches!(self.partial_cmp(other), Some(Ordering::Greater))
    }
    #[inline(always)]
    fn ge(&self, other: &Rhs) -> bool {
        matches!(
            self.partial_cmp(other),
            Some(Ordering::Greater | Ordering::Equal)
        )
    }
}

/// A total order.
pub trait Ord: Eq + PartialOrd {
    fn cmp(&self, other: &Self) -> Ordering;
    #[inline(always)]
    fn max(self, other: Self) -> Self
    where
        Self: Sized,
    {
        if other < self { self } else { other }
    }
    #[inline(always)]
    fn min(self, other: Self) -> Self
    where
        Self: Sized,
    {
        if other < self { other } else { self }
    }
    /// `self` limited to `min..=max` (`min <= max` assumed, not checked).
    #[inline(always)]
    fn clamp(self, min: Self, max: Self) -> Self
    where
        Self: Sized,
    {
        if self < min {
            min
        } else if self > max {
            max
        } else {
            self
        }
    }
}

/// The larger of two values (`v2` on a tie).
#[inline(always)]
pub fn max<T: Ord>(v1: T, v2: T) -> T {
    v1.max(v2)
}

/// Reverses the order of the wrapped value.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct Reverse<T>(pub T);
impl<T: PartialOrd> PartialOrd for Reverse<T> {
    #[inline(always)]
    fn partial_cmp(&self, other: &Reverse<T>) -> Option<Ordering> {
        other.0.partial_cmp(&self.0)
    }
}
impl<T: Ord> Ord for Reverse<T> {
    #[inline(always)]
    fn cmp(&self, other: &Reverse<T>) -> Ordering {
        other.0.cmp(&self.0)
    }
}

// ---------------------------------------------------------------- primitives

macro_rules! eq_prim {
    ($($t:ty)*) => {$(
        impl PartialEq for $t {
            #[inline(always)]
            fn eq(&self, other: &$t) -> bool { *self == *other }
            #[inline(always)]
            fn ne(&self, other: &$t) -> bool { *self != *other }
        }
    )*};
}
eq_prim!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize f32 f64 bool char);
impl PartialEq for () {
    #[inline(always)]
    fn eq(&self, _: &()) -> bool {
        true
    }
}
macro_rules! total_prim {
    ($($t:ty)*) => {$(
        impl Eq for $t {}
        impl PartialOrd for $t {
            #[inline(always)]
            fn partial_cmp(&self, other: &$t) -> Option<Ordering> { Some(three_way_compare(*self, *other)) }
            #[inline(always)]
            fn lt(&self, other: &$t) -> bool { *self < *other }
            #[inline(always)]
            fn le(&self, other: &$t) -> bool { *self <= *other }
            #[inline(always)]
            fn gt(&self, other: &$t) -> bool { *self > *other }
            #[inline(always)]
            fn ge(&self, other: &$t) -> bool { *self >= *other }
        }
        impl Ord for $t {
            #[inline(always)]
            fn cmp(&self, other: &$t) -> Ordering { three_way_compare(*self, *other) }
            #[inline(always)]
            fn max(self, other: $t) -> $t { crate::intrinsics::select_unpredictable(other < self, self, other) }
            #[inline(always)]
            fn min(self, other: $t) -> $t { crate::intrinsics::select_unpredictable(other < self, other, self) }
        }
    )*};
}
total_prim!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize);
/// `bool` and `char` order as their integer values (the three-way intrinsic takes integers only).
macro_rules! total_as {
    ($($t:ty => $i:ty),*) => {$(
        impl Eq for $t {}
        impl PartialOrd for $t {
            #[inline(always)]
            fn partial_cmp(&self, other: &$t) -> Option<Ordering> { Some(self.cmp(other)) }
            #[inline(always)]
            fn lt(&self, other: &$t) -> bool { (*self as $i) < (*other as $i) }
            #[inline(always)]
            fn le(&self, other: &$t) -> bool { (*self as $i) <= (*other as $i) }
            #[inline(always)]
            fn gt(&self, other: &$t) -> bool { (*self as $i) > (*other as $i) }
            #[inline(always)]
            fn ge(&self, other: &$t) -> bool { (*self as $i) >= (*other as $i) }
        }
        impl Ord for $t {
            #[inline(always)]
            fn cmp(&self, other: &$t) -> Ordering { three_way_compare(*self as $i, *other as $i) }
        }
    )*};
}
total_as!(bool => u8, char => u32);
macro_rules! partial_float {
    ($($t:ty)*) => {$(
        impl PartialOrd for $t {
            /// `None` if either is NaN.
            #[inline(always)]
            fn partial_cmp(&self, other: &$t) -> Option<Ordering> {
                let (a, b) = (*self, *other);
                if a < b { Some(Ordering::Less) } else if a > b { Some(Ordering::Greater) }
                else if a == b { Some(Ordering::Equal) } else { None }
            }
            #[inline(always)]
            fn lt(&self, other: &$t) -> bool { *self < *other }
            #[inline(always)]
            fn le(&self, other: &$t) -> bool { *self <= *other }
            #[inline(always)]
            fn gt(&self, other: &$t) -> bool { *self > *other }
            #[inline(always)]
            fn ge(&self, other: &$t) -> bool { *self >= *other }
        }
    )*};
}
partial_float!(f32 f64);
impl Eq for () {}
impl PartialOrd for () {
    #[inline(always)]
    fn partial_cmp(&self, _: &()) -> Option<Ordering> {
        Some(Ordering::Equal)
    }
}
impl Ord for () {
    #[inline(always)]
    fn cmp(&self, _: &()) -> Ordering {
        Ordering::Equal
    }
}
impl PartialEq for ! {
    #[inline(always)]
    fn eq(&self, _: &!) -> bool {
        *self
    }
}
impl Eq for ! {}
impl PartialOrd for ! {
    #[inline(always)]
    fn partial_cmp(&self, _: &!) -> Option<Ordering> {
        *self
    }
}
impl Ord for ! {
    #[inline(always)]
    fn cmp(&self, _: &!) -> Ordering {
        *self
    }
}

// ---------------------------------------------------------------- references, pointers

impl<A: ?Sized + PartialEq<B>, B: ?Sized> PartialEq<&B> for &A {
    #[inline(always)]
    fn eq(&self, other: &&B) -> bool {
        PartialEq::eq(*self, *other)
    }
}
impl<A: ?Sized + PartialEq<B>, B: ?Sized> PartialEq<&mut B> for &mut A {
    #[inline(always)]
    fn eq(&self, other: &&mut B) -> bool {
        PartialEq::eq(*self, *other)
    }
}
impl<A: ?Sized + PartialEq<B>, B: ?Sized> PartialEq<&mut B> for &A {
    #[inline(always)]
    fn eq(&self, other: &&mut B) -> bool {
        PartialEq::eq(*self, *other)
    }
}
impl<A: ?Sized + PartialEq<B>, B: ?Sized> PartialEq<&B> for &mut A {
    #[inline(always)]
    fn eq(&self, other: &&B) -> bool {
        PartialEq::eq(*self, *other)
    }
}
impl<A: ?Sized + Eq> Eq for &A {}
impl<A: ?Sized + Eq> Eq for &mut A {}
impl<A: ?Sized + PartialOrd<B>, B: ?Sized> PartialOrd<&B> for &A {
    #[inline(always)]
    fn partial_cmp(&self, other: &&B) -> Option<Ordering> {
        PartialOrd::partial_cmp(*self, *other)
    }
    #[inline(always)]
    fn lt(&self, other: &&B) -> bool {
        PartialOrd::lt(*self, *other)
    }
    #[inline(always)]
    fn le(&self, other: &&B) -> bool {
        PartialOrd::le(*self, *other)
    }
    #[inline(always)]
    fn gt(&self, other: &&B) -> bool {
        PartialOrd::gt(*self, *other)
    }
    #[inline(always)]
    fn ge(&self, other: &&B) -> bool {
        PartialOrd::ge(*self, *other)
    }
}
impl<A: ?Sized + Ord> Ord for &A {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        Ord::cmp(*self, *other)
    }
}
impl<A: ?Sized + PartialOrd<B>, B: ?Sized> PartialOrd<&mut B> for &mut A {
    #[inline(always)]
    fn partial_cmp(&self, other: &&mut B) -> Option<Ordering> {
        PartialOrd::partial_cmp(*self, *other)
    }
}
impl<A: ?Sized + Ord> Ord for &mut A {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> Ordering {
        Ord::cmp(*self, *other)
    }
}
/// Address (and metadata) equality.
impl<T: ?Sized> PartialEq for *const T {
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn eq(&self, other: &*const T) -> bool {
        *self == *other
    }
}
impl<T: ?Sized> Eq for *const T {}
impl<T: ?Sized> PartialEq for *mut T {
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn eq(&self, other: &*mut T) -> bool {
        *self == *other
    }
}
impl<T: ?Sized> Eq for *mut T {}
/// Address order (then metadata), as the built-in pointer compare.
impl<T: ?Sized> PartialOrd for *const T {
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn partial_cmp(&self, other: &*const T) -> Option<Ordering> {
        Some(self.cmp(other))
    }
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn lt(&self, other: &*const T) -> bool {
        *self < *other
    }
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn le(&self, other: &*const T) -> bool {
        *self <= *other
    }
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn gt(&self, other: &*const T) -> bool {
        *self > *other
    }
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn ge(&self, other: &*const T) -> bool {
        *self >= *other
    }
}
impl<T: ?Sized> Ord for *const T {
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn cmp(&self, other: &*const T) -> Ordering {
        if *self < *other {
            Ordering::Less
        } else if *self == *other {
            Ordering::Equal
        } else {
            Ordering::Greater
        }
    }
}
impl<T: ?Sized> PartialOrd for *mut T {
    #[inline(always)]
    fn partial_cmp(&self, other: &*mut T) -> Option<Ordering> {
        (*self as *const T).partial_cmp(&(*other as *const T))
    }
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn lt(&self, other: &*mut T) -> bool {
        *self < *other
    }
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn le(&self, other: &*mut T) -> bool {
        *self <= *other
    }
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn gt(&self, other: &*mut T) -> bool {
        *self > *other
    }
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn ge(&self, other: &*mut T) -> bool {
        *self >= *other
    }
}
impl<T: ?Sized> Ord for *mut T {
    #[inline(always)]
    fn cmp(&self, other: &*mut T) -> Ordering {
        (*self as *const T).cmp(&(*other as *const T))
    }
}

// ---------------------------------------------------------------- slices, arrays, str

/// Element types whose `==` is equality of their bytes (no padding, no floats): slices of them compare with one
/// `bcmp`, faster than the element loop from a few bytes up.
#[rustc_specialization_trait]
unsafe trait BytewiseEq<Rhs = Self>: PartialEq<Rhs> + Sized {}
macro_rules! bytewise_eq {
    ($($t:ty)*) => {$(
        unsafe impl BytewiseEq for $t {}
    )*};
}
bytewise_eq!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize bool char);

/// `[A] == [B]`, specialised by [`BytewiseEq`].
trait SliceEq<B> {
    fn equal(&self, other: &[B]) -> bool;
}
impl<A: PartialEq<B>, B> SliceEq<B> for [A] {
    #[inline]
    default fn equal(&self, other: &[B]) -> bool {
        if self.len() != other.len() {
            return false;
        }
        let mut i = 0;
        while i < self.len() {
            // SAFETY: `i < len` for both.
            if unsafe { self.get_unchecked(i) != other.get_unchecked(i) } {
                return false;
            }
            i += 1;
        }
        true
    }
}
impl<A: BytewiseEq<B>, B> SliceEq<B> for [A] {
    #[inline(always)]
    fn equal(&self, other: &[B]) -> bool {
        // SAFETY: both hold `len` elements of `A`'s size (`BytewiseEq` is only implemented for `Rhs = Self`).
        self.len() == other.len()
            && unsafe {
                crate::intrinsics::compare_bytes(
                    self.as_ptr() as *const u8,
                    other.as_ptr() as *const u8,
                    crate::mem::size_of_val(self),
                ) == 0
            }
    }
}
impl<A: PartialEq<B>, B> PartialEq<[B]> for [A] {
    #[inline(always)]
    fn eq(&self, other: &[B]) -> bool {
        SliceEq::equal(self, other)
    }
}
impl<T: Eq> Eq for [T] {}
impl<T: PartialOrd> PartialOrd for [T] {
    #[inline]
    fn partial_cmp(&self, other: &[T]) -> Option<Ordering> {
        let n = if self.len() < other.len() {
            self.len()
        } else {
            other.len()
        };
        let mut i = 0;
        while i < n {
            // SAFETY: `i < n <= len` for both.
            match unsafe { self.get_unchecked(i).partial_cmp(other.get_unchecked(i)) } {
                Some(Ordering::Equal) => {}
                c => return c,
            }
            i += 1;
        }
        self.len().partial_cmp(&other.len())
    }
}
/// `Ord for [T]`, specialised for `[u8]` (and so `str`): one `memcmp`.
trait SliceOrd {
    fn compare(&self, other: &Self) -> Ordering;
}
impl<T: Ord> SliceOrd for [T] {
    #[inline]
    default fn compare(&self, other: &[T]) -> Ordering {
        let n = if self.len() < other.len() {
            self.len()
        } else {
            other.len()
        };
        let mut i = 0;
        while i < n {
            // SAFETY: `i < n <= len` for both.
            match unsafe { self.get_unchecked(i).cmp(other.get_unchecked(i)) } {
                Ordering::Equal => {}
                c => return c,
            }
            i += 1;
        }
        self.len().cmp(&other.len())
    }
}
impl SliceOrd for [u8] {
    #[inline(always)]
    fn compare(&self, other: &[u8]) -> Ordering {
        let n = if self.len() < other.len() {
            self.len()
        } else {
            other.len()
        };
        // SAFETY: both hold at least `n` bytes.
        match unsafe { crate::intrinsics::compare_bytes(self.as_ptr(), other.as_ptr(), n) } {
            0 => self.len().cmp(&other.len()),
            c if c < 0 => Ordering::Less,
            _ => Ordering::Greater,
        }
    }
}
impl<T: Ord> Ord for [T] {
    #[inline(always)]
    fn cmp(&self, other: &[T]) -> Ordering {
        SliceOrd::compare(self, other)
    }
}
impl<A: PartialEq<B>, B, const N: usize> PartialEq<[B; N]> for [A; N] {
    #[inline(always)]
    fn eq(&self, other: &[B; N]) -> bool {
        self[..] == other[..]
    }
}
impl<A: PartialEq<B>, B, const N: usize> PartialEq<[B]> for [A; N] {
    #[inline(always)]
    fn eq(&self, other: &[B]) -> bool {
        self[..] == other[..]
    }
}
impl<A: PartialEq<B>, B, const N: usize> PartialEq<[B; N]> for [A] {
    #[inline(always)]
    fn eq(&self, other: &[B; N]) -> bool {
        self[..] == other[..]
    }
}
impl<A: PartialEq<B>, B, const N: usize> PartialEq<&[B]> for [A; N] {
    #[inline(always)]
    fn eq(&self, other: &&[B]) -> bool {
        self[..] == other[..]
    }
}
impl<A: PartialEq<B>, B, const N: usize> PartialEq<[B; N]> for &[A] {
    #[inline(always)]
    fn eq(&self, other: &[B; N]) -> bool {
        self[..] == other[..]
    }
}
impl<T: Eq, const N: usize> Eq for [T; N] {}
impl<T: PartialOrd, const N: usize> PartialOrd for [T; N] {
    #[inline(always)]
    fn partial_cmp(&self, other: &[T; N]) -> Option<Ordering> {
        PartialOrd::partial_cmp(&self[..], &other[..])
    }
}
impl<T: Ord, const N: usize> Ord for [T; N] {
    #[inline(always)]
    fn cmp(&self, other: &[T; N]) -> Ordering {
        Ord::cmp(&self[..], &other[..])
    }
}
impl PartialEq for str {
    #[inline(always)]
    fn eq(&self, other: &str) -> bool {
        self.as_bytes() == other.as_bytes()
    }
}
impl Eq for str {}
impl PartialOrd for str {
    #[inline(always)]
    fn partial_cmp(&self, other: &str) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for str {
    #[inline(always)]
    fn cmp(&self, other: &str) -> Ordering {
        self.as_bytes().cmp(other.as_bytes())
    }
}

// ---------------------------------------------------------------- tuples

macro_rules! tuple_cmp {
    ($(($($T:ident $i:tt),+))*) => {$(
        impl<$($T: PartialEq),+> PartialEq for ($($T,)+) {
            #[inline(always)]
            fn eq(&self, other: &Self) -> bool { $(self.$i == other.$i)&&+ }
        }
        impl<$($T: Eq),+> Eq for ($($T,)+) {}
        impl<$($T: PartialOrd),+> PartialOrd for ($($T,)+) {
            #[inline(always)]
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                $(match self.$i.partial_cmp(&other.$i) {
                    Some(Ordering::Equal) => {}
                    c => return c,
                })+
                Some(Ordering::Equal)
            }
        }
        impl<$($T: Ord),+> Ord for ($($T,)+) {
            #[inline(always)]
            fn cmp(&self, other: &Self) -> Ordering {
                $(match self.$i.cmp(&other.$i) {
                    Ordering::Equal => {}
                    c => return c,
                })+
                Ordering::Equal
            }
        }
    )*};
}
tuple_cmp! {
    (A 0)
    (A 0, B 1)
    (A 0, B 1, C 2)
    (A 0, B 1, C 2, D 3)
    (A 0, B 1, C 2, D 3, E 4)
    (A 0, B 1, C 2, D 3, E 4, F 5)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10)
    (A 0, B 1, C 2, D 3, E 4, F 5, G 6, H 7, I 8, J 9, K 10, L 11)
}
