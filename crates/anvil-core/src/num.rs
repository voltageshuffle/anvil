//! Integer and float methods, the float constants, and `NonZero`. Each method is one intrinsic or a few
//! instructions; `checked_*` keep their contract (they report overflow), nothing else checks.

pub mod fmod;

use crate::intrinsics;

macro_rules! int_common {
    ($t:ty, $u:ty, $bits:literal) => {
        pub const BITS: u32 = $bits;
        #[inline(always)]
        pub const fn count_ones(self) -> u32 {
            intrinsics::ctpop(self)
        }
        #[inline(always)]
        pub const fn leading_zeros(self) -> u32 {
            intrinsics::ctlz(self as $u)
        }
        #[inline(always)]
        pub const fn trailing_zeros(self) -> u32 {
            intrinsics::cttz(self)
        }
        #[inline(always)]
        pub const fn leading_ones(self) -> u32 {
            intrinsics::ctlz(!(self as $u))
        }
        #[inline(always)]
        pub const fn rotate_left(self, n: u32) -> Self {
            // Both shifts masked to the width: LLVM selects one `rol`.
            let n = n & (Self::BITS - 1);
            let x = self as $u;
            ((x << n) | (x >> (Self::BITS.wrapping_sub(n) & (Self::BITS - 1)))) as Self
        }
        #[inline(always)]
        pub const fn rotate_right(self, n: u32) -> Self {
            // As `rotate_left`: one `ror`.
            let n = n & (Self::BITS - 1);
            let x = self as $u;
            ((x >> n) | (x << (Self::BITS.wrapping_sub(n) & (Self::BITS - 1)))) as Self
        }
        #[inline(always)]
        pub const fn swap_bytes(self) -> Self {
            intrinsics::bswap(self)
        }
        #[inline(always)]
        pub const fn reverse_bits(self) -> Self {
            intrinsics::bitreverse(self)
        }
        #[inline(always)]
        pub const fn to_be(self) -> Self {
            self.swap_bytes()
        }
        #[inline(always)]
        pub const fn to_le(self) -> Self {
            self
        }
        #[inline(always)]
        pub const fn from_be(x: Self) -> Self {
            x.swap_bytes()
        }
        #[inline(always)]
        pub const fn from_le(x: Self) -> Self {
            x
        }
        #[inline(always)]
        pub const fn to_le_bytes(self) -> [u8; $bits / 8] {
            // SAFETY: plain bytes; x86-64 is little-endian.
            unsafe { intrinsics::transmute(self) }
        }
        #[inline(always)]
        pub const fn to_be_bytes(self) -> [u8; $bits / 8] {
            // SAFETY: as above.
            unsafe { intrinsics::transmute(self.swap_bytes()) }
        }
        #[inline(always)]
        pub const fn to_ne_bytes(self) -> [u8; $bits / 8] {
            // SAFETY: as above.
            unsafe { intrinsics::transmute(self) }
        }
        #[inline(always)]
        pub const fn from_le_bytes(bytes: [u8; $bits / 8]) -> Self {
            // SAFETY: as above.
            unsafe { intrinsics::transmute(bytes) }
        }
        #[inline(always)]
        pub const fn from_be_bytes(bytes: [u8; $bits / 8]) -> Self {
            // SAFETY: as above.
            unsafe { intrinsics::transmute::<_, Self>(bytes) }.swap_bytes()
        }
        #[inline(always)]
        pub const fn from_ne_bytes(bytes: [u8; $bits / 8]) -> Self {
            // SAFETY: as above.
            unsafe { intrinsics::transmute(bytes) }
        }
        #[inline(always)]
        pub const fn wrapping_add(self, rhs: Self) -> Self {
            intrinsics::wrapping_add(self, rhs)
        }
        #[inline(always)]
        pub const fn wrapping_sub(self, rhs: Self) -> Self {
            intrinsics::wrapping_sub(self, rhs)
        }
        #[inline(always)]
        pub const fn wrapping_mul(self, rhs: Self) -> Self {
            intrinsics::wrapping_mul(self, rhs)
        }
        #[inline(always)]
        pub const fn wrapping_neg(self) -> Self {
            intrinsics::wrapping_sub(0, self)
        }
        #[inline(always)]
        pub const fn saturating_add(self, rhs: Self) -> Self {
            intrinsics::saturating_add(self, rhs)
        }
        #[inline(always)]
        pub const fn saturating_sub(self, rhs: Self) -> Self {
            intrinsics::saturating_sub(self, rhs)
        }
        #[inline(always)]
        pub const fn overflowing_add(self, rhs: Self) -> (Self, bool) {
            intrinsics::add_with_overflow(self, rhs)
        }
        #[inline(always)]
        pub const fn checked_add(self, rhs: Self) -> Option<Self> {
            let (r, o) = intrinsics::add_with_overflow(self, rhs);
            if o { None } else { Some(r) }
        }
        #[inline(always)]
        pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
            let (r, o) = intrinsics::sub_with_overflow(self, rhs);
            if o { None } else { Some(r) }
        }
        #[inline(always)]
        pub const fn checked_mul(self, rhs: Self) -> Option<Self> {
            let (r, o) = intrinsics::mul_with_overflow(self, rhs);
            if o { None } else { Some(r) }
        }
        /// `self` to the power `exp` (square-and-multiply; wraps in release).
        #[inline]
        #[rustc_inherit_overflow_checks]
        pub const fn pow(self, mut exp: u32) -> Self {
            let mut base = self;
            let mut acc: Self = 1;
            while exp > 1 {
                if exp & 1 == 1 {
                    acc = acc * base;
                }
                exp >>= 1;
                base = base * base;
            }
            if exp == 1 {
                acc = acc * base;
            }
            acc
        }
        #[inline]
        pub const fn checked_pow(self, mut exp: u32) -> Option<Self> {
            let mut base = self;
            let mut acc: Self = 1;
            while exp > 0 {
                if exp & 1 == 1 {
                    acc = match acc.checked_mul(base) {
                        Some(v) => v,
                        None => return None,
                    };
                }
                exp >>= 1;
                if exp > 0 {
                    base = match base.checked_mul(base) {
                        Some(v) => v,
                        None => return None,
                    };
                }
            }
            Some(acc)
        }
        #[inline(always)]
        pub const fn min(self, other: Self) -> Self {
            if other < self { other } else { self }
        }
        #[inline(always)]
        pub const fn max(self, other: Self) -> Self {
            if other < self { self } else { other }
        }
        /// `self` limited to `lo..=hi` (`lo <= hi` assumed).
        #[inline(always)]
        pub const fn clamp(self, lo: Self, hi: Self) -> Self {
            if self < lo {
                lo
            } else if self > hi {
                hi
            } else {
                self
            }
        }
    };
}

macro_rules! uint_impl {
    ($($t:ty, $bits:literal;)*) => {$(
        impl $t {
            pub const MIN: $t = 0;
            pub const MAX: $t = !0;
            int_common!($t, $t, $bits);
            #[inline(always)]
            pub const fn is_power_of_two(self) -> bool {
                self.count_ones() == 1
            }
            /// Whether `self` is `rhs` times something (`rhs == 0`: only for `self == 0`).
            #[inline(always)]
            pub const fn is_multiple_of(self, rhs: $t) -> bool {
                if rhs == 0 { self == 0 } else { self % rhs == 0 }
            }
            /// The smallest power of two `>= self` (`self <= MAX / 2 + 1` assumed; 0 gives 1).
            #[inline(always)]
            pub const fn next_power_of_two(self) -> $t {
                if self <= 1 { 1 } else { (<$t>::MAX >> (self - 1).leading_zeros()) + 1 }
            }
            /// `floor(log2(self))`; `self > 0` assumed.
            #[inline(always)]
            pub const fn ilog2(self) -> u32 {
                $bits - 1 - self.leading_zeros()
            }
            #[inline(always)]
            pub const fn div_ceil(self, rhs: $t) -> $t {
                let d = self / rhs;
                if self % rhs != 0 { d + 1 } else { d }
            }
            /// The smallest multiple of `rhs` `>= self`.
            #[inline(always)]
            pub const fn next_multiple_of(self, rhs: $t) -> $t {
                match self % rhs {
                    0 => self,
                    r => self + (rhs - r),
                }
            }
            #[inline(always)]
            pub const fn checked_div(self, rhs: $t) -> Option<$t> {
                if rhs == 0 { None } else { Some(self / rhs) }
            }
            #[inline(always)]
            pub const fn saturating_mul(self, rhs: $t) -> $t {
                match self.checked_mul(rhs) {
                    Some(v) => v,
                    None => <$t>::MAX,
                }
            }
            #[inline(always)]
            pub const fn saturating_pow(self, exp: u32) -> $t {
                match self.checked_pow(exp) {
                    Some(v) => v,
                    None => <$t>::MAX,
                }
            }
            #[inline(always)]
            pub const fn abs_diff(self, other: $t) -> $t {
                if self < other { other - self } else { self - other }
            }
            #[inline(always)]
            pub const fn rem_euclid(self, rhs: $t) -> $t {
                self % rhs
            }
            #[inline(always)]
            pub const fn div_euclid(self, rhs: $t) -> $t {
                self / rhs
            }
            #[inline(always)]
            pub const fn unsigned_abs(self) -> $t {
                self
            }
        }
    )*};
}
uint_impl! {
    u8, 8;
    u16, 16;
    u32, 32;
    u64, 64;
    u128, 128;
    usize, 64;
}

macro_rules! sint_impl {
    ($($t:ty, $u:ty, $bits:literal;)*) => {$(
        impl $t {
            pub const MIN: $t = !0 ^ ((!0 as $u) >> 1) as $t;
            pub const MAX: $t = ((!0 as $u) >> 1) as $t;
            int_common!($t, $u, $bits);
            /// `|self|` (`MIN` stays `MIN` in release).
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            pub const fn abs(self) -> $t {
                if self < 0 { -self } else { self }
            }
            #[inline(always)]
            pub const fn wrapping_abs(self) -> $t {
                if self < 0 { self.wrapping_neg() } else { self }
            }
            #[inline(always)]
            pub const fn unsigned_abs(self) -> $u {
                self.wrapping_abs() as $u
            }
            #[inline(always)]
            pub const fn saturating_neg(self) -> $t {
                if self == <$t>::MIN { <$t>::MAX } else { -self }
            }
            #[inline(always)]
            pub const fn saturating_mul(self, rhs: $t) -> $t {
                match self.checked_mul(rhs) {
                    Some(v) => v,
                    None => if (self < 0) == (rhs < 0) { <$t>::MAX } else { <$t>::MIN },
                }
            }
            #[inline(always)]
            pub const fn signum(self) -> $t {
                (self > 0) as $t - (self < 0) as $t
            }
            #[inline(always)]
            pub const fn wrapping_rem(self, rhs: $t) -> $t {
                if rhs == -1 { 0 } else { self % rhs }
            }
            /// The non-negative remainder (`rhs != 0`).
            #[inline(always)]
            pub const fn rem_euclid(self, rhs: $t) -> $t {
                let r = self % rhs;
                if r < 0 { r + rhs.wrapping_abs() } else { r }
            }
            /// Division rounding toward negative infinity for positive `rhs` (Euclidean).
            #[inline(always)]
            pub const fn div_euclid(self, rhs: $t) -> $t {
                let q = self / rhs;
                if self % rhs < 0 { if rhs > 0 { q - 1 } else { q + 1 } } else { q }
            }
            #[inline(always)]
            pub const fn div_ceil(self, rhs: $t) -> $t {
                let d = self / rhs;
                let r = self % rhs;
                if (r > 0 && rhs > 0) || (r < 0 && rhs < 0) { d + 1 } else { d }
            }
        }
    )*};
}
sint_impl! {
    i8, u8, 8;
    i16, u16, 16;
    i32, u32, 32;
    i64, u64, 64;
    i128, u128, 128;
    isize, usize, 64;
}

impl u8 {
    #[inline(always)]
    pub const fn is_ascii(&self) -> bool {
        *self < 0x80
    }
    #[inline(always)]
    pub const fn is_ascii_digit(&self) -> bool {
        self.wrapping_sub(b'0') < 10
    }
    #[inline(always)]
    pub const fn is_ascii_hexdigit(&self) -> bool {
        self.is_ascii_digit() || (*self | 0x20).wrapping_sub(b'a') < 6
    }
    #[inline(always)]
    pub const fn is_ascii_alphabetic(&self) -> bool {
        (*self | 0x20).wrapping_sub(b'a') < 26
    }
    #[inline(always)]
    pub const fn is_ascii_uppercase(&self) -> bool {
        self.wrapping_sub(b'A') < 26
    }
    #[inline(always)]
    pub const fn is_ascii_lowercase(&self) -> bool {
        self.wrapping_sub(b'a') < 26
    }
    #[inline(always)]
    pub const fn is_ascii_alphanumeric(&self) -> bool {
        self.is_ascii_alphabetic() || self.is_ascii_digit()
    }
    /// Space, tab, LF, FF, CR.
    #[inline(always)]
    pub const fn is_ascii_whitespace(&self) -> bool {
        matches!(*self, b' ' | b'\t' | b'\n' | b'\x0c' | b'\r')
    }
    #[inline(always)]
    pub const fn is_ascii_punctuation(&self) -> bool {
        matches!(*self, b'!'..=b'/' | b':'..=b'@' | b'['..=b'`' | b'{'..=b'~')
    }
    #[inline(always)]
    pub const fn is_ascii_graphic(&self) -> bool {
        matches!(*self, b'!'..=b'~')
    }
    #[inline(always)]
    pub const fn is_ascii_control(&self) -> bool {
        matches!(*self, 0..=0x1f | 0x7f)
    }
    #[inline(always)]
    pub const fn to_ascii_lowercase(&self) -> u8 {
        *self | ((self.is_ascii_uppercase() as u8) << 5)
    }
    #[inline(always)]
    pub const fn to_ascii_uppercase(&self) -> u8 {
        *self & !((self.is_ascii_lowercase() as u8) << 5)
    }
    #[inline(always)]
    pub const fn make_ascii_lowercase(&mut self) {
        *self = self.to_ascii_lowercase();
    }
    #[inline(always)]
    pub const fn make_ascii_uppercase(&mut self) {
        *self = self.to_ascii_uppercase();
    }
    #[inline(always)]
    pub const fn eq_ignore_ascii_case(&self, other: &u8) -> bool {
        self.to_ascii_lowercase() == other.to_ascii_lowercase()
    }
}

/// Integers with a non-zero pattern type (`u32 is 1..`).
pub unsafe trait ZeroablePrimitive: Copy {
    /// `Self` restricted to non-zero values.
    type NonZeroInner: Copy;
}

/// An integer known not to be zero (`Option<NonZero<T>>` is `T`-sized: zero is the niche).
#[repr(transparent)]
#[rustc_nonnull_optimization_guaranteed]
pub struct NonZero<T: ZeroablePrimitive>(T::NonZeroInner);
impl<T: ZeroablePrimitive> Clone for NonZero<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ZeroablePrimitive> Copy for NonZero<T> {}
/// Generic over the integer, so `NonZero::new(x)` resolves before inference fixes `x`'s type.
impl<T: ZeroablePrimitive> NonZero<T> {
    /// `None` for zero: a transmute into the niche (`Option<NonZero<T>>` is `T` with 0 as `None`), no branch.
    #[inline(always)]
    pub const fn new(n: T) -> Option<Self> {
        // SAFETY: `Option<NonZero<T>>` has `T`'s layout with zero meaning `None`.
        unsafe { intrinsics::transmute_unchecked(n) }
    }
    /// # Safety
    /// `n != 0`.
    #[inline(always)]
    pub const unsafe fn new_unchecked(n: T) -> Self {
        // SAFETY: caller; a pattern type has its base type's layout.
        NonZero(unsafe { intrinsics::transmute_unchecked(n) })
    }
    #[inline(always)]
    pub const fn get(self) -> T {
        // SAFETY: same layout.
        unsafe { intrinsics::transmute_unchecked(self.0) }
    }
}
macro_rules! nonzero {
    ($($t:ident => $pat:pat),*) => {$(
        unsafe impl ZeroablePrimitive for $t {
            type NonZeroInner = crate::pat::pattern_type!($t is $pat);
        }
        impl PartialEq for NonZero<$t> {
            #[inline(always)]
            fn eq(&self, other: &Self) -> bool { self.get() == other.get() }
        }
        impl Eq for NonZero<$t> {}
        impl PartialOrd for NonZero<$t> {
            #[inline(always)]
            fn partial_cmp(&self, other: &Self) -> Option<crate::cmp::Ordering> { Some(self.get().cmp(&other.get())) }
        }
        impl Ord for NonZero<$t> {
            #[inline(always)]
            fn cmp(&self, other: &Self) -> crate::cmp::Ordering { self.get().cmp(&other.get()) }
        }
        impl crate::hash::Hash for NonZero<$t> {
            #[inline(always)]
            fn hash<H: crate::hash::Hasher>(&self, state: &mut H) { self.get().hash(state) }
        }
        impl NonZero<$t> {
            /// The smallest non-zero value (1 for unsigned, `MIN` for signed).
            pub const MIN: Self = {
                let m = if <$t>::MIN == 0 { 1 } else { <$t>::MIN };
                // SAFETY: non-zero.
                unsafe { NonZero(intrinsics::transmute_unchecked(m)) }
            };
            #[inline(always)]
            pub const fn trailing_zeros(self) -> u32 {
                // SAFETY: non-zero.
                unsafe { intrinsics::cttz_nonzero(self.get()) }
            }
            #[inline(always)]
            pub const fn leading_zeros(self) -> u32 {
                // SAFETY: non-zero.
                unsafe { intrinsics::ctlz_nonzero(self.get()) }
            }
        }
        impl From<NonZero<$t>> for $t {
            #[inline(always)]
            fn from(n: NonZero<$t>) -> $t { n.get() }
        }
    )*};
}
nonzero!(u8 => 1.., u16 => 1.., u32 => 1.., u64 => 1.., u128 => 1.., usize => 1..,
    i8 => ..0 | 1.., i16 => ..0 | 1.., i32 => ..0 | 1.., i64 => ..0 | 1.., i128 => ..0 | 1.., isize => ..0 | 1..);
pub type NonZeroU32 = NonZero<u32>;
pub type NonZeroU64 = NonZero<u64>;
pub type NonZeroUsize = NonZero<usize>;

pub mod float {
    //! Float methods (inherent: they shadow `anvil_platform::math::Float`'s only where both agree) and constants.
    //! The transcendentals live in `anvil_platform::math`; here only what is one instruction or bit manipulation.

    use crate::intrinsics;

    macro_rules! float_impl {
        ($t:ident, $bits:ty, $consts:ident, $exp_mask:literal) => {
            pub mod $consts {
                pub const NAN: $t = 0.0 / 0.0;
                pub const INFINITY: $t = 1.0 / 0.0;
                pub const NEG_INFINITY: $t = -1.0 / 0.0;
                pub const MAX: $t = <$t>::MAX;
                pub const MIN: $t = <$t>::MIN;
                pub const MIN_POSITIVE: $t = <$t>::MIN_POSITIVE;
                pub const EPSILON: $t = <$t>::EPSILON;
                pub mod consts {
                    pub const PI: $t = 3.14159265358979323846264338327950288;
                    pub const TAU: $t = 6.28318530717958647692528676655900577;
                    pub const FRAC_PI_2: $t = 1.57079632679489661923132169163975144;
                    pub const FRAC_PI_4: $t = 0.785398163397448309615660845819875721;
                    pub const FRAC_PI_6: $t = 0.52359877559829887307710723054658381;
                    pub const FRAC_1_PI: $t = 0.318309886183790671537767526745028724;
                    pub const FRAC_2_PI: $t = 0.636619772367581343075535053490057448;
                    pub const SQRT_2: $t = 1.41421356237309504880168872420969808;
                    pub const FRAC_1_SQRT_2: $t = 0.707106781186547524400844362104849039;
                    pub const E: $t = 2.71828182845904523536028747135266250;
                    pub const LOG2_E: $t = 1.44269504088896340735992468100189214;
                    pub const LN_2: $t = 0.693147180559945309417232121458176568;
                }
            }

            impl $t {
                pub const NAN: $t = 0.0 / 0.0;
                pub const INFINITY: $t = 1.0 / 0.0;
                pub const NEG_INFINITY: $t = -1.0 / 0.0;

                #[inline(always)]
                pub const fn to_bits(self) -> $bits {
                    // SAFETY: plain bits.
                    unsafe { intrinsics::transmute(self) }
                }
                #[inline(always)]
                pub const fn from_bits(v: $bits) -> $t {
                    // SAFETY: every bit pattern is a float.
                    unsafe { intrinsics::transmute(v) }
                }
                #[inline(always)]
                pub const fn to_le_bytes(self) -> [u8; core::mem::size_of::<$t>()] {
                    self.to_bits().to_le_bytes()
                }
                #[inline(always)]
                pub const fn from_le_bytes(b: [u8; core::mem::size_of::<$t>()]) -> $t {
                    <$t>::from_bits(<$bits>::from_le_bytes(b))
                }
                #[inline(always)]
                pub const fn to_ne_bytes(self) -> [u8; core::mem::size_of::<$t>()] {
                    self.to_bits().to_ne_bytes()
                }
                #[inline(always)]
                pub const fn from_ne_bytes(b: [u8; core::mem::size_of::<$t>()]) -> $t {
                    <$t>::from_bits(<$bits>::from_ne_bytes(b))
                }
                #[inline(always)]
                pub const fn from_be_bytes(b: [u8; core::mem::size_of::<$t>()]) -> $t {
                    <$t>::from_bits(<$bits>::from_be_bytes(b))
                }
                #[inline(always)]
                pub const fn is_nan(self) -> bool {
                    self != self
                }
                #[inline(always)]
                pub const fn is_infinite(self) -> bool {
                    self.abs().to_bits() == $exp_mask
                }
                #[inline(always)]
                pub const fn is_finite(self) -> bool {
                    (self.to_bits() & $exp_mask) != $exp_mask
                }
                #[inline(always)]
                pub const fn is_sign_negative(self) -> bool {
                    (self.to_bits() >> (<$bits>::BITS - 1)) != 0
                }
                #[inline(always)]
                pub const fn abs(self) -> $t {
                    // One `andps` with the mask.
                    <$t>::from_bits(self.to_bits() & !(1 << (<$bits>::BITS - 1)))
                }
                #[inline(always)]
                pub const fn copysign(self, sign: $t) -> $t {
                    let s: $bits = 1 << (<$bits>::BITS - 1);
                    <$t>::from_bits((self.to_bits() & !s) | (sign.to_bits() & s))
                }
                /// 1.0 with `self`'s sign; NaN for NaN.
                #[inline(always)]
                pub const fn signum(self) -> $t {
                    if self.is_nan() {
                        <$t>::NAN
                    } else {
                        (1.0 as $t).copysign(self)
                    }
                }
                /// The smaller; the other one when one is NaN.
                #[inline(always)]
                pub const fn min(self, other: $t) -> $t {
                    if other < self || self.is_nan() {
                        other
                    } else {
                        self
                    }
                }
                /// The larger; the other one when one is NaN.
                #[inline(always)]
                pub const fn max(self, other: $t) -> $t {
                    if other > self || self.is_nan() {
                        other
                    } else {
                        self
                    }
                }
                /// `self` limited to `min..=max` (NaN stays NaN; `min <= max` assumed).
                #[inline(always)]
                pub const fn clamp(self, min: $t, max: $t) -> $t {
                    let mut x = self;
                    if x < min {
                        x = min;
                    }
                    if x > max {
                        x = max;
                    }
                    x
                }
                #[inline(always)]
                pub fn to_degrees(self) -> $t {
                    self * (180.0 / $consts::consts::PI)
                }
                #[inline(always)]
                pub fn to_radians(self) -> $t {
                    self * ($consts::consts::PI / 180.0)
                }
                // No inherent `sqrt` / `floor` / `ceil` / `trunc` / `round` / `fract` / `mul_add`: those calls
                // resolve to `anvil_platform::math::Float` (its documented kernels). The one-instruction forms are
                // `f32::math` / `f64::math`.
                /// IEEE total order: -NaN < -inf < ... < -0 < +0 < ... < inf < NaN.
                #[inline(always)]
                pub fn total_cmp(&self, other: &$t) -> crate::cmp::Ordering {
                    let mut l = self.to_bits() as <$bits as super::Signed>::S;
                    let mut r = other.to_bits() as <$bits as super::Signed>::S;
                    l ^=
                        (((l >> (<$bits>::BITS - 1)) as $bits) >> 1) as <$bits as super::Signed>::S;
                    r ^=
                        (((r >> (<$bits>::BITS - 1)) as $bits) >> 1) as <$bits as super::Signed>::S;
                    l.cmp(&r)
                }
            }
        };
    }
    float_impl!(f32, u32, f32_consts, 0x7f80_0000);
    float_impl!(f64, u64, f64_consts, 0x7ff0_0000_0000_0000);

    impl f32 {
        pub const MAX: f32 = 3.40282347e+38;
        pub const MIN: f32 = -3.40282347e+38;
        pub const MIN_POSITIVE: f32 = 1.17549435e-38;
        pub const EPSILON: f32 = 1.19209290e-07;
    }
    impl f64 {
        pub const MAX: f64 = 1.7976931348623157e+308;
        pub const MIN: f64 = -1.7976931348623157e+308;
        pub const MIN_POSITIVE: f64 = 2.2250738585072014e-308;
        pub const EPSILON: f64 = 2.2204460492503131e-16;
    }
}

/// The signed integer of the same width (for `total_cmp`).
#[doc(hidden)]
pub trait Signed {
    type S: Ord + Copy;
}
impl Signed for u32 {
    type S = i32;
}
impl Signed for u64 {
    type S = i64;
}
