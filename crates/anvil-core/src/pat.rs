//! Pattern types (`u32 is 1..`, `*const T is !null`): a base type restricted to a pattern, which gives
//! `Option<NonZero<u32>>` and `Option<NonNull<T>>` their niche.

/// `pattern_type!(T is pat)`.
#[allow_internal_unstable(forced_keywords, internal_syntax)]
pub macro pattern_type($($arg:tt)*) {
    k#pattern_type($($arg)*)
}

/// Non-null pointers coerce like the pointers they restrict (`NonNull<[T; N]>` to `NonNull<[T]>`).
impl<T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<pattern_type!(*const U is !null)> for pattern_type!(*const T is !null) {}
impl<T: DispatchFromDyn<U>, U> DispatchFromDyn<pattern_type!(U is !null)> for pattern_type!(T is !null) {}

use crate::marker::Unsize;
use crate::ops::{CoerceUnsized, DispatchFromDyn};

/// Base types of range patterns.
pub const trait RangePattern {
    #[lang = "RangeMin"]
    const MIN: Self;
    #[lang = "RangeMax"]
    const MAX: Self;
    #[lang = "RangeSub"]
    fn sub_one(self) -> Self;
}
macro_rules! range_pat {
    ($($t:ty),*) => {$(
        const impl RangePattern for $t {
            const MIN: $t = <$t>::MIN;
            const MAX: $t = <$t>::MAX;
            #[inline(always)]
            fn sub_one(self) -> Self {
                self - 1
            }
        }
    )*};
}
range_pat!(
    i8, i16, i32, i64, i128, isize, u8, u16, u32, u64, u128, usize
);
const impl RangePattern for char {
    const MIN: char = '\0';
    const MAX: char = char::MAX;
    #[inline(always)]
    fn sub_one(self) -> char {
        // SAFETY: used only on range ends above the minimum that are not just past the surrogates.
        unsafe { char::from_u32_unchecked(self as u32 - 1) }
    }
}
