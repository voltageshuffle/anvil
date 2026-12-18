//! `Default`.

/// A type's default value.
#[rustc_diagnostic_item = "Default"]
pub trait Default: Sized {
    fn default() -> Self;
}

/// `derive(Default)`.
#[rustc_builtin_macro(Default, attributes(default))]
pub macro Default($item:item) {
    /* compiler built-in */
}

macro_rules! default_prim {
    ($($t:ty => $v:expr),*) => {$(
        impl Default for $t {
            #[inline(always)]
            fn default() -> $t { $v }
        }
    )*};
}
default_prim! {
    u8 => 0, u16 => 0, u32 => 0, u64 => 0, u128 => 0, usize => 0,
    i8 => 0, i16 => 0, i32 => 0, i64 => 0, i128 => 0, isize => 0,
    f32 => 0.0, f64 => 0.0, bool => false, char => '\0', () => ()
}
impl<T> Default for &[T] {
    #[inline(always)]
    fn default() -> Self {
        &[]
    }
}
impl<T> Default for &mut [T] {
    #[inline(always)]
    fn default() -> Self {
        &mut []
    }
}
impl Default for &str {
    #[inline(always)]
    fn default() -> Self {
        ""
    }
}
/// Every element defaulted.
impl<T: Default, const N: usize> Default for [T; N] {
    #[inline(always)]
    fn default() -> [T; N] {
        crate::array::from_fn(|_| T::default())
    }
}

macro_rules! tuple_default {
    ($(($($T:ident),+))*) => {$(
        impl<$($T: Default),+> Default for ($($T,)+) {
            #[inline(always)]
            fn default() -> Self { ($($T::default(),)+) }
        }
    )*};
}
tuple_default! {
    (A) (A, B) (A, B, C) (A, B, C, D) (A, B, C, D, E) (A, B, C, D, E, F) (A, B, C, D, E, F, G) (A, B, C, D, E, F, G, H)
    (A, B, C, D, E, F, G, H, I) (A, B, C, D, E, F, G, H, I, J) (A, B, C, D, E, F, G, H, I, J, K)
    (A, B, C, D, E, F, G, H, I, J, K, L)
}
