//! Vectors: `f32` [`Vec2`] / [`Vec3`] (plain packed structs), the SSE [`Vec3A`] / [`Vec4`] (one `__m128`, 16-byte
//! aligned), a [`Mat2`] for the quad UI, and the small `f64` / integer vectors the window code needs.
//!
//! Invariant: the build targets x86-64-v3 (SSE4.1, AVX2, FMA), which `.cargo/config.toml` sets, so the intrinsics
//! are called without detection; another architecture does not compile. Layouts match the shader side: `Vec3` is
//! 12 bytes, `Vec3A` / `Vec4` are 16 aligned (`Vec3A`'s fourth lane is padding and never compared), so
//! [`bytemuck`] casts (feature `bytemuck`) upload them as they are.
//!
//! Precision: every operation is IEEE `f32` arithmetic (`sqrt` is `sqrtss` / `sqrtps`, `mul_add` is fused).

use core::arch::x86_64::*;
use core::fmt;
use core::iter::Sum;
use core::ops::{
    Add, AddAssign, Deref, DerefMut, Div, DivAssign, Index, Mul, MulAssign, Neg, Sub, SubAssign,
};

#[cfg_attr(test, allow(unused_imports))]
use anvil_platform::math::Float as _;

/// The sum of all four lanes in every lane.
#[inline(always)]
unsafe fn sum_splat(p: __m128) -> __m128 {
    unsafe {
        let t = _mm_add_ps(p, _mm_shuffle_ps::<0b10_11_00_01>(p, p));
        _mm_add_ps(t, _mm_shuffle_ps::<0b01_00_11_10>(t, t))
    }
}

const _: () = assert!(
    cfg!(all(target_feature = "avx2", target_feature = "fma")),
    "the engine's baseline is x86-64-v3 (AVX2 + FMA): build with -Ctarget-cpu=x86-64-v3"
);

/// `[a, b, c]` as glam prints it (the precision applies to every lane).
fn fmt_lanes(f: &mut fmt::Formatter<'_>, lanes: &[f32]) -> fmt::Result {
    f.write_str("[")?;
    for (i, v) in lanes.iter().enumerate() {
        if i > 0 {
            f.write_str(", ")?;
        }
        match f.precision() {
            Some(p) => write!(f, "{v:.p$}")?,
            None => write!(f, "{v}")?,
        }
    }
    f.write_str("]")
}

/// A constant `__m128` from its lanes.
#[inline(always)]
const fn m(lanes: [f32; 4]) -> __m128 {
    // SAFETY: `[f32; 4]` and `__m128` have the same size and every bit pattern is valid.
    unsafe { core::mem::transmute(lanes) }
}

/// Binary operators of a vector with itself and with `f32` (the scalar is the right operand, and the left one for
/// `*`), negation, the assignment forms and the lane-wise `min` / `max` / `abs`, over `Self { fields }`.
macro_rules! scalar_vec {
    ($T:ident, $B:ident, $n:literal, { $($f:ident),+ }) => {
        impl $T {
            pub const ZERO: Self = Self::splat(0.0);
            pub const ONE: Self = Self::splat(1.0);
            pub const NAN: Self = Self::splat(f32::NAN);
            pub const INFINITY: Self = Self::splat(f32::INFINITY);
            pub const NEG_INFINITY: Self = Self::splat(f32::NEG_INFINITY);

            #[inline]
            pub const fn new($($f: f32),+) -> Self {
                Self { $($f),+ }
            }

            #[inline]
            pub const fn splat(v: f32) -> Self {
                Self { $($f: v),+ }
            }

            #[inline]
            pub const fn from_array(a: [f32; $n]) -> Self {
                // SAFETY: `repr(C)` of `$n` `f32`s.
                unsafe { core::mem::transmute(a) }
            }

            #[inline]
            pub const fn to_array(self) -> [f32; $n] {
                // SAFETY: as in `from_array`.
                unsafe { core::mem::transmute(self) }
            }

            #[inline]
            pub fn min(self, r: Self) -> Self {
                Self { $($f: self.$f.min(r.$f)),+ }
            }

            #[inline]
            pub fn max(self, r: Self) -> Self {
                Self { $($f: self.$f.max(r.$f)),+ }
            }

            #[inline]
            pub fn abs(self) -> Self {
                Self { $($f: self.$f.abs()),+ }
            }

            #[cfg(test)]
            /// Whether every lane differs from `rhs`'s by at most `max_abs_diff`.
            #[inline]
            pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: f32) -> bool {
                $(((self.$f - rhs.$f).abs() <= max_abs_diff))&+
            }

            #[inline]
            pub fn is_nan(self) -> bool {
                $((self.$f.is_nan()))|+
            }

            #[inline]
            pub fn length_squared(self) -> f32 {
                self.dot(self)
            }

            #[inline]
            pub fn length(self) -> f32 {
                self.length_squared().sqrt()
            }

            #[inline]
            pub fn length_recip(self) -> f32 {
                1.0 / self.length()
            }

            #[inline]
            pub fn normalize(self) -> Self {
                self * self.length_recip()
            }

            /// `None` when the length is zero, infinite or NaN.
            #[inline]
            pub fn try_normalize(self) -> Option<Self> {
                let rcp = self.length_recip();
                (rcp.is_finite() && rcp > 0.0).then(|| self * rcp)
            }

            /// Unit length, or `fallback` when the length is zero, infinite or NaN.
            #[inline]
            pub fn normalize_or(self, fallback: Self) -> Self {
                self.try_normalize().unwrap_or(fallback)
            }

            /// Unit length, or zero when the length is zero, infinite or NaN.
            #[inline]
            pub fn normalize_or_zero(self) -> Self {
                self.normalize_or(Self::ZERO)
            }

            #[inline]
            pub fn distance_squared(self, r: Self) -> f32 {
                (self - r).length_squared()
            }

            #[inline]
            pub fn distance(self, r: Self) -> f32 {
                (self - r).length()
            }

            /// `self + (r - self) * s` (`s` = 0 gives `self`, 1 gives `r`; not clamped).
            #[inline]
            pub fn lerp(self, r: Self, s: f32) -> Self {
                self + (r - self) * s
            }

            /// Per lane: `min` then `max` (`lo` wins over `hi` when `lo > hi`, as in glam).
            #[inline]
            pub fn clamp(self, lo: Self, hi: Self) -> Self {
                self.max(lo).min(hi)
            }

            #[inline]
            pub fn min_element(self) -> f32 {
                [$(self.$f),+].into_iter().fold(f32::INFINITY, f32::min)
            }

            #[inline]
            pub fn max_element(self) -> f32 {
                [$(self.$f),+].into_iter().fold(f32::NEG_INFINITY, f32::max)
            }


            #[inline]
            pub fn element_product(self) -> f32 {
                1.0 $(* self.$f)+
            }

            /// Per lane `1.0` / `-1.0` by sign bit (NaN stays NaN).
            #[inline]
            pub fn signum(self) -> Self {
                Self { $($f: self.$f.signum()),+ }
            }

            #[inline]
            pub fn floor(self) -> Self {
                Self { $($f: self.$f.floor()),+ }
            }

            #[inline]
            pub fn ceil(self) -> Self {
                Self { $($f: self.$f.ceil()),+ }
            }

            /// Halfway cases away from zero, as `f32::round`.
            #[inline]
            pub fn round(self) -> Self {
                Self { $($f: self.$f.round()),+ }
            }



            /// Whether every lane is finite.
            #[inline]
            pub fn is_finite(self) -> bool {
                $(self.$f.is_finite())&&+
            }




            #[inline]
            pub fn cmplt(self, r: Self) -> $B {
                $B { $($f: self.$f < r.$f),+ }
            }

            #[inline]
            pub fn cmple(self, r: Self) -> $B {
                $B { $($f: self.$f <= r.$f),+ }
            }

            #[inline]
            pub fn cmpgt(self, r: Self) -> $B {
                $B { $($f: self.$f > r.$f),+ }
            }

            #[inline]
            pub fn cmpge(self, r: Self) -> $B {
                $B { $($f: self.$f >= r.$f),+ }
            }

            /// Per lane `if mask { a } else { b }`.
            #[inline]
            pub fn select(mask: $B, a: Self, b: Self) -> Self {
                Self { $($f: if mask.$f { a.$f } else { b.$f }),+ }
            }

            /// `self` with its length limited to `max` (`max >= 0`).
            #[inline]
            pub fn clamp_length_max(self, max: f32) -> Self {
                let l2 = self.length_squared();
                if l2 > max * max { self * (max / l2.sqrt()) } else { self }
            }
        }

        impl Index<usize> for $T {
            type Output = f32;
            #[inline]
            fn index(&self, i: usize) -> &f32 {
                debug_assert!(i < $n);
                // SAFETY: `repr(C)` of `$n` `f32`s; the caller keeps `i < $n`.
                unsafe { &*(self as *const Self).cast::<f32>().add(i) }
            }
        }


        impl fmt::Display for $T {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt_lanes(f, &[$(self.$f),+])
            }
        }

        impl Sum for $T {
            #[inline]
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Self::ZERO, |a, b| a + b)
            }
        }


        impl From<[f32; $n]> for $T {
            #[inline]
            fn from(a: [f32; $n]) -> Self {
                Self::from_array(a)
            }
        }

        impl From<$T> for [f32; $n] {
            #[inline]
            fn from(v: $T) -> Self {
                v.to_array()
            }
        }

        impl Neg for $T {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                Self { $($f: -self.$f),+ }
            }
        }

        scalar_vec!(@op $T, Add, add, AddAssign, add_assign, +, { $($f),+ });
        scalar_vec!(@op $T, Sub, sub, SubAssign, sub_assign, -, { $($f),+ });
        scalar_vec!(@op $T, Mul, mul, MulAssign, mul_assign, *, { $($f),+ });
        scalar_vec!(@op $T, Div, div, DivAssign, div_assign, /, { $($f),+ });

        impl Mul<$T> for f32 {
            type Output = $T;
            #[inline]
            fn mul(self, r: $T) -> $T {
                $T { $($f: self * r.$f),+ }
            }
        }
    };
    (@op $T:ident, $Op:ident, $op:ident, $OpA:ident, $opa:ident, $sym:tt, { $($f:ident),+ }) => {
        impl $Op for $T {
            type Output = Self;
            #[inline]
            fn $op(self, r: Self) -> Self {
                Self { $($f: self.$f $sym r.$f),+ }
            }
        }
        impl $Op<f32> for $T {
            type Output = Self;
            #[inline]
            fn $op(self, r: f32) -> Self {
                Self { $($f: self.$f $sym r),+ }
            }
        }
        impl $OpA for $T {
            #[inline]
            fn $opa(&mut self, r: Self) {
                $(self.$f = self.$f $sym r.$f;)+
            }
        }
        impl $OpA<f32> for $T {
            #[inline]
            fn $opa(&mut self, r: f32) {
                $(self.$f = self.$f $sym r;)+
            }
        }
    };
}

/// Two `f32`s.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

scalar_vec!(Vec2, BVec2, 2, { x, y });

impl Vec2 {
    pub const X: Self = Self::new(1.0, 0.0);
    pub const NEG_Y: Self = Self::new(0.0, -1.0);

    #[inline]
    pub fn dot(self, r: Self) -> f32 {
        self.x * r.x + self.y * r.y
    }

    #[inline]
    pub const fn extend(self, z: f32) -> Vec3 {
        Vec3::new(self.x, self.y, z)
    }

    /// `x * r.y - y * r.x`: the z of the 3D cross product.
    #[inline]
    pub fn perp_dot(self, r: Self) -> f32 {
        self.x * r.y - self.y * r.x
    }

    /// The angle from +X to `self` in radians (`atan2(y, x)`, the fast `Float::atan2`).
    #[inline]
    pub fn to_angle(self) -> f32 {
        self.y.atan2(self.x)
    }

    /// Each lane truncated toward zero (saturating, NaN is 0), as `as`.
    #[inline]
    pub const fn as_uvec2(self) -> UVec2 {
        UVec2::new(self.x as u32, self.y as u32)
    }

    #[inline]
    pub const fn as_dvec2(self) -> DVec2 {
        DVec2::new(self.x as f64, self.y as f64)
    }
}

/// Three packed `f32`s (12 bytes).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

scalar_vec!(Vec3, BVec3, 3, { x, y, z });

impl Vec3 {
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);
    pub const NEG_X: Self = Self::new(-1.0, 0.0, 0.0);
    pub const NEG_Y: Self = Self::new(0.0, -1.0, 0.0);
    pub const NEG_Z: Self = Self::new(0.0, 0.0, -1.0);

    #[inline]
    pub fn dot(self, r: Self) -> f32 {
        self.x * r.x + self.y * r.y + self.z * r.z
    }

    #[inline]
    pub fn cross(self, r: Self) -> Self {
        Self::new(
            self.y * r.z - r.y * self.z,
            self.z * r.x - r.z * self.x,
            self.x * r.y - r.x * self.y,
        )
    }

    #[inline]
    pub const fn extend(self, w: f32) -> Vec4 {
        Vec4::new(self.x, self.y, self.z, w)
    }

    #[inline]
    pub const fn truncate(self) -> Vec2 {
        Vec2::new(self.x, self.y)
    }

    #[inline]
    pub const fn xz(self) -> Vec2 {
        Vec2::new(self.x, self.z)
    }

    #[inline]
    pub const fn xzy(self) -> Self {
        Self::new(self.x, self.z, self.y)
    }

    #[inline]
    pub const fn with_y(self, y: f32) -> Self {
        Self::new(self.x, y, self.z)
    }

    /// Whether the length is 1 within `2e-4` (of the squared length).
    #[inline]
    pub fn is_normalized(self) -> bool {
        (self.length_squared() - 1.0).abs() <= 2e-4
    }

    /// Some unit vector perpendicular to `self` (a unit vector; Duff et al.'s branch-light construction).
    #[inline]
    pub fn any_orthonormal_vector(self) -> Self {
        let sign = 1.0f32.copysign(self.z);
        let a = -1.0 / (sign + self.z);
        let b = self.x * self.y * a;
        Self::new(b, sign + self.y * self.y * a, -self.y)
    }
}

/// `x`, `y`, `z` as fields of [`Vec3A`].
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Xyz {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

/// `x`, `y`, `z`, `w` as fields of [`Vec4`].
#[derive(Clone, Copy)]
#[repr(C)]
pub struct Xyzw {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

/// `x * sign_mask` flips signs; `andnot(sign, x)` is `abs`.
const SIGN: f32 = -0.0;

/// The lane-wise operators of the two SSE vectors; `$mask` is the movemask of the lanes that count.
macro_rules! simd_vec {
    ($T:ident, $F:ident, $N:literal, $mask:literal) => {
        impl $T {
            pub const ZERO: Self = Self(m([0.0; 4]));
            pub const ONE: Self = Self(m([1.0; 4]));

            #[inline]
            pub const fn splat(v: f32) -> Self {
                Self(m([v; 4]))
            }

            #[inline]
            pub fn min(self, r: Self) -> Self {
                Self(anvil_platform::simd::min_ps(self.0, r.0))
            }

            #[inline]
            pub fn max(self, r: Self) -> Self {
                Self(anvil_platform::simd::max_ps(self.0, r.0))
            }

            #[inline]
            pub fn abs(self) -> Self {
                // SAFETY: as above.
                Self(unsafe { _mm_andnot_ps(_mm_set1_ps(SIGN), self.0) })
            }

            /// `self * a + b`, fused.
            #[inline]
            pub fn mul_add(self, a: Self, b: Self) -> Self {
                // SAFETY: as above, and FMA is in the baseline.
                Self(unsafe { _mm_fmadd_ps(self.0, a.0, b.0) })
            }

            #[cfg(test)]
            /// Whether every counted lane differs from `rhs`'s by at most `max_abs_diff`.
            #[inline]
            pub fn abs_diff_eq(self, rhs: Self, max_abs_diff: f32) -> bool {
                // SAFETY: as above.
                unsafe {
                    let d = _mm_andnot_ps(_mm_set1_ps(SIGN), _mm_sub_ps(self.0, rhs.0));
                    let ok = _mm_cmple_ps(d, _mm_set1_ps(max_abs_diff));
                    _mm_movemask_ps(ok) & $mask == $mask
                }
            }

            #[inline]
            pub fn length_squared(self) -> f32 {
                self.dot(self)
            }

            #[inline]
            pub fn length(self) -> f32 {
                self.length_squared().sqrt()
            }

            #[inline]
            pub fn length_recip(self) -> f32 {
                1.0 / self.length()
            }

            /// Unit length; zero, infinite and NaN vectors give NaN lanes. (`rsqrtps` plus a Newton step measured
            /// 15-20% slower than `sqrtps` + `divps` over a slice, so the exact form is the only one.)
            #[inline]
            pub fn normalize(self) -> Self {
                // SAFETY: as above.
                Self(unsafe { _mm_div_ps(self.0, _mm_sqrt_ps(self.len_sq_splat())) })
            }

            /// `None` when the length is zero, infinite or NaN.
            #[inline]
            pub fn try_normalize(self) -> Option<Self> {
                let rcp = self.length_recip();
                (rcp.is_finite() && rcp > 0.0).then(|| self * rcp)
            }

            /// Unit length, or `fallback` when the length is zero, infinite or NaN.
            #[inline]
            pub fn normalize_or(self, fallback: Self) -> Self {
                self.try_normalize().unwrap_or(fallback)
            }

            /// Unit length, or zero when the length is zero, infinite or NaN.
            #[inline]
            pub fn normalize_or_zero(self) -> Self {
                self.normalize_or(Self::ZERO)
            }





            /// Whether every counted lane is finite.
            #[inline]
            pub fn is_finite(self) -> bool {
                // SAFETY: as above. `|x| < inf` is false for NaN too.
                unsafe {
                    let a = _mm_andnot_ps(_mm_set1_ps(SIGN), self.0);
                    _mm_movemask_ps(_mm_cmplt_ps(a, _mm_set1_ps(f32::INFINITY))) & $mask == $mask
                }
            }

            #[inline]
            pub fn min_element(self) -> f32 {
                self.to_array().into_iter().fold(f32::INFINITY, f32::min)
            }

        }



        impl Sum for $T {
            #[inline]
            fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
                iter.fold(Self::ZERO, |a, b| a + b)
            }
        }


        impl From<[f32; $N]> for $T {
            #[inline]
            fn from(a: [f32; $N]) -> Self {
                Self::from_array(a)
            }
        }

        impl From<$T> for [f32; $N] {
            #[inline]
            fn from(v: $T) -> Self {
                v.to_array()
            }
        }

        impl From<__m128> for $T {
            #[inline]
            fn from(v: __m128) -> Self {
                Self(v)
            }
        }

        impl From<$T> for __m128 {
            #[inline]
            fn from(v: $T) -> Self {
                v.0
            }
        }

        impl Default for $T {
            #[inline]
            fn default() -> Self {
                Self::ZERO
            }
        }

        impl PartialEq for $T {
            #[inline]
            fn eq(&self, r: &Self) -> bool {
                // SAFETY: as above.
                unsafe { _mm_movemask_ps(_mm_cmpeq_ps(self.0, r.0)) & $mask == $mask }
            }
        }

        impl Deref for $T {
            type Target = $F;
            #[inline]
            fn deref(&self) -> &$F {
                // SAFETY: `repr(transparent)` over four `f32`s, which `$F` reads the leading fields of.
                unsafe { &*(self as *const Self).cast::<$F>() }
            }
        }

        impl DerefMut for $T {
            #[inline]
            fn deref_mut(&mut self) -> &mut $F {
                // SAFETY: as in `deref`.
                unsafe { &mut *(self as *mut Self).cast::<$F>() }
            }
        }

        impl Neg for $T {
            type Output = Self;
            #[inline]
            fn neg(self) -> Self {
                // SAFETY: as above.
                Self(unsafe { _mm_xor_ps(self.0, _mm_set1_ps(SIGN)) })
            }
        }

        simd_vec!(@op $T, Add, add, AddAssign, add_assign, _mm_add_ps);
        simd_vec!(@op $T, Sub, sub, SubAssign, sub_assign, _mm_sub_ps);
        simd_vec!(@op $T, Mul, mul, MulAssign, mul_assign, _mm_mul_ps);
        simd_vec!(@op $T, Div, div, DivAssign, div_assign, _mm_div_ps);

        impl Mul<$T> for f32 {
            type Output = $T;
            #[inline]
            fn mul(self, r: $T) -> $T {
                // SAFETY: as above.
                $T(unsafe { _mm_mul_ps(_mm_set1_ps(self), r.0) })
            }
        }

        #[cfg(feature = "bytemuck")]
        // SAFETY: sixteen bytes of `f32`s, no padding, any bit pattern is a value.
        unsafe impl bytemuck::Zeroable for $T {}
        #[cfg(feature = "bytemuck")]
        // SAFETY: as above.
        unsafe impl bytemuck::Pod for $T {}
    };
    (@op $T:ident, $Op:ident, $op:ident, $OpA:ident, $opa:ident, $f:ident) => {
        impl $Op for $T {
            type Output = Self;
            #[inline]
            fn $op(self, r: Self) -> Self {
                // SAFETY: SSE (see the module docs).
                Self(unsafe { $f(self.0, r.0) })
            }
        }
        impl $Op<f32> for $T {
            type Output = Self;
            #[inline]
            fn $op(self, r: f32) -> Self {
                // SAFETY: as above.
                Self(unsafe { $f(self.0, _mm_set1_ps(r)) })
            }
        }
        impl $OpA for $T {
            #[inline]
            fn $opa(&mut self, r: Self) {
                *self = $Op::$op(*self, r);
            }
        }
        impl $OpA<f32> for $T {
            #[inline]
            fn $opa(&mut self, r: f32) {
                *self = $Op::$op(*self, r);
            }
        }
    };
}

/// Three `f32`s in an SSE register (the fourth lane is padding): the box and plane maths of culling.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Vec3A(__m128);

simd_vec!(Vec3A, Xyz, 3, 7);

impl Vec3A {
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);
    pub const MIN: Self = Self::splat(f32::MIN);
    pub const MAX: Self = Self::splat(f32::MAX);

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self(m([x, y, z, z]))
    }

    #[inline]
    pub const fn from_array(a: [f32; 3]) -> Self {
        Self::new(a[0], a[1], a[2])
    }

    #[inline]
    pub fn to_array(self) -> [f32; 3] {
        [self.x, self.y, self.z]
    }

    /// The first three lanes of `v`.
    #[inline]
    pub fn from_vec4(v: Vec4) -> Self {
        Self(v.0)
    }

    /// `length_squared` in every lane (two shuffles and two adds, cheaper than `dpps`).
    #[inline(always)]
    fn len_sq_splat(self) -> __m128 {
        // SAFETY: SSE4.1 baseline.
        unsafe {
            sum_splat(_mm_blend_ps::<8>(
                _mm_mul_ps(self.0, self.0),
                _mm_setzero_ps(),
            ))
        }
    }

    /// `(x·x' + y·y') + z·z'` (shuffles and adds: much faster than `dpps` when only the scalar is wanted).
    #[inline]
    pub fn dot(self, r: Self) -> f32 {
        // SAFETY: SSE baseline.
        unsafe {
            let p = _mm_mul_ps(self.0, r.0);
            let sum = _mm_add_ss(
                _mm_add_ss(p, _mm_shuffle_ps::<1>(p, p)),
                _mm_movehl_ps(p, p),
            );
            _mm_cvtss_f32(sum)
        }
    }

    #[inline]
    pub fn cross(self, r: Self) -> Self {
        // SAFETY: SSE + FMA baseline. `cross = yzx(a * yzx(b) - yzx(a) * b)`.
        unsafe {
            let a_yzx = _mm_shuffle_ps::<0xC9>(self.0, self.0);
            let b_yzx = _mm_shuffle_ps::<0xC9>(r.0, r.0);
            let t = _mm_fmsub_ps(self.0, b_yzx, _mm_mul_ps(a_yzx, r.0));
            Self(_mm_shuffle_ps::<0xC9>(t, t))
        }
    }

    /// `(x, y, z, w)`.
    #[inline]
    pub fn extend(self, w: f32) -> Vec4 {
        // SAFETY: SSE4.1 baseline.
        Vec4(unsafe { _mm_blend_ps::<8>(self.0, _mm_set1_ps(w)) })
    }

    /// Whether `self <= rhs` in all three lanes (false with a NaN).
    #[inline]
    pub fn all_le(self, rhs: Self) -> bool {
        // SAFETY: as above.
        unsafe { _mm_movemask_ps(_mm_cmple_ps(self.0, rhs.0)) & 7 == 7 }
    }

    /// Whether `self > rhs` in any of the three lanes.
    #[inline]
    pub fn any_gt(self, rhs: Self) -> bool {
        // SAFETY: as above.
        unsafe { _mm_movemask_ps(_mm_cmpgt_ps(self.0, rhs.0)) & 7 != 0 }
    }
}

impl From<Vec3> for Vec3A {
    #[inline]
    fn from(v: Vec3) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl From<Vec3A> for Vec3 {
    #[inline]
    fn from(v: Vec3A) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

impl Index<usize> for Vec3A {
    type Output = f32;
    #[inline]
    fn index(&self, i: usize) -> &f32 {
        debug_assert!(i < 3);
        // SAFETY: four `f32`s; the caller keeps `i < 3`.
        unsafe { &*(self as *const Self).cast::<f32>().add(i) }
    }
}

impl fmt::Debug for Vec3A {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Vec3A")
            .field(&self.x)
            .field(&self.y)
            .field(&self.z)
            .finish()
    }
}

/// Four `f32`s in an SSE register.
#[derive(Clone, Copy)]
#[repr(transparent)]
pub struct Vec4(__m128);

simd_vec!(Vec4, Xyzw, 4, 15);

impl Vec4 {
    pub const W: Self = Self::new(0.0, 0.0, 0.0, 1.0);

    #[inline]
    pub const fn new(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self(m([x, y, z, w]))
    }

    #[inline]
    pub const fn from_array(a: [f32; 4]) -> Self {
        Self(m(a))
    }

    #[inline]
    pub const fn to_array(self) -> [f32; 4] {
        // SAFETY: four `f32`s.
        unsafe { core::mem::transmute(self.0) }
    }

    /// `length_squared` in every lane (two shuffles and two adds, cheaper than `dpps`).
    #[inline(always)]
    fn len_sq_splat(self) -> __m128 {
        // SAFETY: SSE4.1 baseline.
        unsafe { sum_splat(_mm_mul_ps(self.0, self.0)) }
    }

    /// `(x·x' + z·z') + (y·y' + w·w')` (shuffles and adds: much faster than `dpps` when only the scalar is wanted).
    #[inline]
    pub fn dot(self, r: Self) -> f32 {
        // SAFETY: SSE baseline.
        unsafe {
            let p = _mm_mul_ps(self.0, r.0);
            let t = _mm_add_ps(p, _mm_movehl_ps(p, p));
            _mm_cvtss_f32(_mm_add_ss(t, _mm_shuffle_ps::<1>(t, t)))
        }
    }

    #[inline]
    pub fn with_w(mut self, w: f32) -> Self {
        self.w = w;
        self
    }

    /// The first three lanes.
    #[inline]
    pub fn xyz(self) -> Vec3 {
        Vec3::new(self.x, self.y, self.z)
    }

    /// The first three lanes (as [`Vec4::xyz`]).
    #[inline]
    pub fn truncate(self) -> Vec3 {
        self.xyz()
    }
}

impl Index<usize> for Vec4 {
    type Output = f32;
    #[inline]
    fn index(&self, i: usize) -> &f32 {
        debug_assert!(i < 4);
        // SAFETY: four `f32`s; the caller keeps `i < 4`.
        unsafe { &*(self as *const Self).cast::<f32>().add(i) }
    }
}

impl fmt::Debug for Vec4 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Vec4")
            .field(&self.x)
            .field(&self.y)
            .field(&self.z)
            .field(&self.w)
            .finish()
    }
}

/// A 2×2 matrix by its columns.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Mat2 {
    pub x_axis: Vec2,
    pub y_axis: Vec2,
}

impl Mat2 {
    #[inline]
    pub const fn from_cols(x_axis: Vec2, y_axis: Vec2) -> Self {
        Self { x_axis, y_axis }
    }
}

impl Mul<Vec2> for Mat2 {
    type Output = Vec2;
    #[inline]
    fn mul(self, v: Vec2) -> Vec2 {
        Vec2::new(
            self.x_axis.x * v.x + self.y_axis.x * v.y,
            self.x_axis.y * v.x + self.y_axis.y * v.y,
        )
    }
}

/// Two `f64`s: pointer positions in physical pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct DVec2 {
    pub x: f64,
    pub y: f64,
}

impl fmt::Display for DVec2 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}, {}]", self.x, self.y)
    }
}

impl DVec2 {
    #[inline]
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    #[inline]
    pub const fn as_vec2(self) -> Vec2 {
        Vec2::new(self.x as f32, self.y as f32)
    }
}

impl Mul<f64> for DVec2 {
    type Output = Self;
    #[inline]
    fn mul(self, r: f64) -> Self {
        Self::new(self.x * r, self.y * r)
    }
}

impl Div<f64> for DVec2 {
    type Output = Self;
    #[inline]
    fn div(self, r: f64) -> Self {
        Self::new(self.x / r, self.y / r)
    }
}

/// Per-lane comparison results of [`Vec2`] / [`Vec3`] ([`Vec3::cmple`], ...).
macro_rules! bool_vec {
    ($B:ident, { $($f:ident),+ }) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct $B {
            $(pub $f: bool),+
        }

        impl $B {
            #[inline]
            pub const fn new($($f: bool),+) -> Self {
                Self { $($f),+ }
            }

            /// Whether any lane is set.
            #[inline]
            pub const fn any(self) -> bool {
                $(self.$f)||+
            }

            /// Whether every lane is set.
            #[inline]
            pub const fn all(self) -> bool {
                $(self.$f)&&+
            }
        }
    };
}

bool_vec!(BVec2, { x, y });
bool_vec!(BVec3, { x, y, z });

/// Integer vectors: `new`, `splat`, `min`, `max`, the operators with themselves and with the scalar (division and
/// remainder truncate; `/ 0` panics as for the scalar), arrays.
macro_rules! int_vec {
    ($T:ident, $S:ty, $n:literal, { $($f:ident),+ }) => {
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        #[repr(C)]
        pub struct $T {
            $(pub $f: $S),+
        }

        impl $T {
            pub const ZERO: Self = Self::splat(0);
            pub const ONE: Self = Self::splat(1);

            #[inline]
            pub const fn new($($f: $S),+) -> Self {
                Self { $($f),+ }
            }

            #[inline]
            pub const fn splat(v: $S) -> Self {
                Self { $($f: v),+ }
            }


            #[inline]
            pub const fn to_array(self) -> [$S; $n] {
                // SAFETY: `repr(C)` of `$n` `$S`s.
                unsafe { core::mem::transmute(self) }
            }


            #[inline]
            pub fn max(self, r: Self) -> Self {
                Self { $($f: self.$f.max(r.$f)),+ }
            }

        }




        impl fmt::Display for $T {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("[")?;
                for (i, v) in self.to_array().iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{v}")?;
                }
                f.write_str("]")
            }
        }

        int_vec!(@op $T, $S, Add, add, AddAssign, add_assign, +, { $($f),+ });
        int_vec!(@op $T, $S, Sub, sub, SubAssign, sub_assign, -, { $($f),+ });
        int_vec!(@op $T, $S, Mul, mul, MulAssign, mul_assign, *, { $($f),+ });
        impl Mul<$T> for $S {
            type Output = $T;
            #[inline]
            fn mul(self, r: $T) -> $T {
                $T { $($f: self * r.$f),+ }
            }
        }
        int_vec!(@op $T, $S, Div, div, DivAssign, div_assign, /, { $($f),+ });
    };
    (@op $T:ident, $S:ty, $Op:ident, $op:ident, $OpA:ident, $opa:ident, $sym:tt, { $($f:ident),+ }) => {
        impl $Op for $T {
            type Output = Self;
            #[inline]
            fn $op(self, r: Self) -> Self {
                Self { $($f: self.$f $sym r.$f),+ }
            }
        }
        impl $Op<$S> for $T {
            type Output = Self;
            #[inline]
            fn $op(self, r: $S) -> Self {
                Self { $($f: self.$f $sym r),+ }
            }
        }
        impl $OpA for $T {
            #[inline]
            fn $opa(&mut self, r: Self) {
                $(self.$f = self.$f $sym r.$f;)+
            }
        }
        impl $OpA<$S> for $T {
            #[inline]
            fn $opa(&mut self, r: $S) {
                $(self.$f = self.$f $sym r;)+
            }
        }
    };
}

int_vec!(UVec2, u32, 2, { x, y });
int_vec!(UVec3, u32, 3, { x, y, z });
int_vec!(UVec4, u32, 4, { x, y, z, w });
int_vec!(IVec2, i32, 2, { x, y });
int_vec!(IVec3, i32, 3, { x, y, z });

impl UVec2 {
    #[inline]
    pub const fn as_vec2(self) -> Vec2 {
        Vec2::new(self.x as f32, self.y as f32)
    }

    #[inline]
    pub const fn extend(self, z: u32) -> UVec3 {
        UVec3::new(self.x, self.y, z)
    }
}

impl UVec3 {
    #[inline]
    pub const fn extend(self, w: u32) -> UVec4 {
        UVec4::new(self.x, self.y, self.z, w)
    }
}

impl Vec3 {
    /// Each lane truncated toward zero (saturating, NaN is 0), as `as`.
    #[inline]
    pub const fn as_ivec3(self) -> IVec3 {
        IVec3::new(self.x as i32, self.y as i32, self.z as i32)
    }
}

#[cfg(feature = "bytemuck")]
mod pod {
    use super::*;

    macro_rules! pod {
        ($($T:ty),+) => {$(
            // SAFETY: `repr(C)` of equal-size plain numbers: no padding, any bit pattern is a value.
            unsafe impl bytemuck::Zeroable for $T {}
            // SAFETY: as above.
            unsafe impl bytemuck::Pod for $T {}
        )+};
    }
    pod!(Vec2, Vec3, Mat2, DVec2, UVec2, UVec3, UVec4, IVec2, IVec3);
}
