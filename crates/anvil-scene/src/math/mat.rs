//! Rotations and transforms: the unit quaternion [`Quat`], the 3×3 matrices [`Mat3`] / [`Mat3A`], the 4×4 [`Mat4`]
//! and the affine [`Affine3A`], all column-major and over the SSE vectors of `vec.rs` (same invariant: x86-64-v3,
//! AVX2 + FMA, no detection). `Quat`, `Mat4` and `Affine3A` are 16-byte aligned `f32` data in the shader layout
//! (`Mat4`: four `Vec4` columns, 64 bytes; castable with [`bytemuck`] under the `bytemuck` feature).
//!
//! Precision: products and transforms are fused multiply-adds (one rounding per term); the rotation constructors
//! (`Quat::from_axis_angle`, `Quat::from_rotation_*`, `Mat4::from_rotation_*`, `Mat4::perspective_*`) take the sine
//! and cosine from the fast `f32` `sin_cos` / `tan` (absolute error <= 1.5e-7 in the sine and cosine, relative
//! 3.5e-7 in the tangent). [`Mat4::inverse`] and [`Affine3A::inverse`] are Cramer's rule in `f32`: a singular
//! matrix gives infinities or NaNs, and the error grows with the condition number.

use core::arch::x86_64::*;
use core::ops::{Mul, MulAssign};

#[cfg_attr(test, allow(unused_imports))]
use anvil_platform::math::Float as _;

use super::vec::{Vec3, Vec3A, Vec4};

/// A constant `__m128` from its lanes.
#[inline(always)]
const fn m(lanes: [f32; 4]) -> __m128 {
    // SAFETY: `[f32; 4]` and `__m128` have the same size and every bit pattern is valid.
    unsafe { core::mem::transmute(lanes) }
}

#[inline(always)]
fn sx(v: __m128) -> __m128 {
    // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
    unsafe { _mm_permute_ps::<0x00>(v) }
}

#[inline(always)]
fn sy(v: __m128) -> __m128 {
    // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
    unsafe { _mm_permute_ps::<0x55>(v) }
}

#[inline(always)]
fn sz(v: __m128) -> __m128 {
    // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
    unsafe { _mm_permute_ps::<0xAA>(v) }
}

#[inline(always)]
fn sw(v: __m128) -> __m128 {
    // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
    unsafe { _mm_permute_ps::<0xFF>(v) }
}

/// `c0 * x + c1 * y + c2 * z` with `x`, `y`, `z` already broadcast.
#[inline(always)]
fn comb3(c0: __m128, c1: __m128, c2: __m128, x: __m128, y: __m128, z: __m128) -> __m128 {
    // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
    unsafe { _mm_fmadd_ps(c2, z, _mm_fmadd_ps(c1, y, _mm_mul_ps(c0, x))) }
}

/// `c0 * x + c1 * y + c2 * z + add` with `x`, `y`, `z` already broadcast.
#[inline(always)]
fn comb3_add(
    c0: __m128,
    c1: __m128,
    c2: __m128,
    x: __m128,
    y: __m128,
    z: __m128,
    add: __m128,
) -> __m128 {
    // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
    unsafe { _mm_fmadd_ps(c2, z, _mm_fmadd_ps(c1, y, _mm_fmadd_ps(c0, x, add))) }
}

/// The first three lanes as a `Vec3`.
#[inline(always)]
fn to_vec3(v: __m128) -> Vec3 {
    Vec3A::from(v).into()
}

/// `(v.x, v.y, v.z, 0)`.
#[inline(always)]
fn load3(v: Vec3) -> __m128 {
    // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
    unsafe { _mm_set_ps(0.0, v.z, v.y, v.x) }
}

/// The columns of the rotation matrix of the unit quaternion `q` (their fourth lanes are junk): one fused
/// multiply-add pair each over permutations of `q`.
#[inline(always)]
fn rotation_cols(q: __m128) -> [__m128; 3] {
    // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
    unsafe {
        let q2 = _mm_add_ps(q, q);
        let (x2, y2, z2) = (sx(q2), sy(q2), sz(q2));
        // With (x, y, z, w) = q and the doubled products: column 0 = e0 + y2·a + z2·b,
        // column 1 = e1 − x2·a + z2·c, column 2 = e2 − x2·b − y2·c.
        let a = _mm_xor_ps(_mm_permute_ps::<0x31>(q), m([-0.0, 0.0, -0.0, 0.0])); // (−y, x, −w)
        let b = _mm_xor_ps(_mm_permute_ps::<0x0E>(q), m([-0.0, 0.0, 0.0, 0.0])); // (−z, w, x)
        let c = _mm_xor_ps(_mm_permute_ps::<0x1B>(q), m([-0.0, -0.0, 0.0, 0.0])); // (−w, −z, y)
        [
            _mm_fmadd_ps(z2, b, _mm_fmadd_ps(y2, a, m([1.0, 0.0, 0.0, 0.0]))),
            _mm_fmadd_ps(z2, c, _mm_fnmadd_ps(x2, a, m([0.0, 1.0, 0.0, 0.0]))),
            _mm_fnmadd_ps(y2, c, _mm_fnmadd_ps(x2, b, m([0.0, 0.0, 1.0, 0.0]))),
        ]
    }
}

/// The quaternion of the rotation with orthonormal columns `x`, `y`, `z` (DirectXMath's `XMQuaternionRotationMatrix`:
/// the largest component first, so the square root is never of a small number).
#[inline]
fn quat_from_axes(x: Vec3, y: Vec3, z: Vec3) -> Quat {
    let (m00, m01, m02) = (x.x, x.y, x.z);
    let (m10, m11, m12) = (y.x, y.y, y.z);
    let (m20, m21, m22) = (z.x, z.y, z.z);
    if m22 <= 0.0 {
        // x² + y² >= z² + w²
        let dif10 = m11 - m00;
        let omm22 = 1.0 - m22;
        if dif10 <= 0.0 {
            let four_xsq = omm22 - dif10;
            let inv4x = 0.5 / four_xsq.sqrt();
            Quat::from_xyzw(
                four_xsq * inv4x,
                (m01 + m10) * inv4x,
                (m02 + m20) * inv4x,
                (m12 - m21) * inv4x,
            )
        } else {
            let four_ysq = omm22 + dif10;
            let inv4y = 0.5 / four_ysq.sqrt();
            Quat::from_xyzw(
                (m01 + m10) * inv4y,
                four_ysq * inv4y,
                (m12 + m21) * inv4y,
                (m20 - m02) * inv4y,
            )
        }
    } else {
        // z² + w² >= x² + y²
        let sum10 = m11 + m00;
        let opm22 = 1.0 + m22;
        if sum10 <= 0.0 {
            let four_zsq = opm22 - sum10;
            let inv4z = 0.5 / four_zsq.sqrt();
            Quat::from_xyzw(
                (m02 + m20) * inv4z,
                (m12 + m21) * inv4z,
                four_zsq * inv4z,
                (m01 - m10) * inv4z,
            )
        } else {
            let four_wsq = opm22 + sum10;
            let inv4w = 0.5 / four_wsq.sqrt();
            Quat::from_xyzw(
                (m12 - m21) * inv4w,
                (m20 - m02) * inv4w,
                (m01 - m10) * inv4w,
                four_wsq * inv4w,
            )
        }
    }
}

/// Splits the matrix with columns `c0`, `c1`, `c2` (lane 3 ignored) into scale, rotation and the translation `t`.
/// The scale's X is negative when the matrix mirrors (negative determinant).
#[inline]
fn decompose(c0: Vec3A, c1: Vec3A, c2: Vec3A, t: Vec3) -> (Vec3, Quat, Vec3) {
    let det = c2.dot(c0.cross(c1));
    let scale = Vec3::new(c0.length() * 1.0f32.copysign(det), c1.length(), c2.length());
    let rotation = quat_from_axes(
        Vec3::from(c0) * (1.0 / scale.x),
        Vec3::from(c1) * (1.0 / scale.y),
        Vec3::from(c2) * (1.0 / scale.z),
    );
    (scale, rotation, t)
}

/// The order of the three rotations of [`Quat::from_euler`] / [`Quat::to_euler`]: the angles are given about
/// the axes in the order the variant is spelled (`XYZ`: `Rx(a) · Ry(b) · Rz(c)`, `ZYX`: `Rz(a) · Ry(b) · Rx(c)`).
/// Only the orders the engine's games use are here.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EulerRot {
    XYZ,
    ZYX,
}

/// A rotation as a unit quaternion `(x, y, z, w)`; the constructors and products keep it unit up to rounding.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub struct Quat(__m128);

impl Quat {
    pub const IDENTITY: Self = Self::from_xyzw(0.0, 0.0, 0.0, 1.0);

    #[inline]
    pub const fn from_xyzw(x: f32, y: f32, z: f32, w: f32) -> Self {
        Self(m([x, y, z, w]))
    }

    #[inline]
    pub fn from_rotation_x(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self::from_xyzw(s, 0.0, 0.0, c)
    }

    #[inline]
    pub fn from_rotation_y(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self::from_xyzw(0.0, s, 0.0, c)
    }

    #[cfg(test)]
    #[inline]
    pub fn from_rotation_z(angle: f32) -> Self {
        let (s, c) = (angle * 0.5).sin_cos();
        Self::from_xyzw(0.0, 0.0, s, c)
    }

    /// The rotation of `m`, whose columns must be orthonormal (a rotation).
    #[inline]
    pub fn from_mat3(m: &Mat3) -> Self {
        quat_from_axes(m.x_axis, m.y_axis, m.z_axis)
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

    /// The rotation by the three angles in `order` (see [`EulerRot`]); the product of the three half-angle
    /// quaternions in closed form (fast `sin_cos`, absolute error <= 1.5e-7 per factor).
    #[inline]
    pub fn from_euler(order: EulerRot, a: f32, b: f32, c: f32) -> Self {
        let (sa, ca) = (a * 0.5).sin_cos();
        let (sb, cb) = (b * 0.5).sin_cos();
        let (sc, cc) = (c * 0.5).sin_cos();
        match order {
            EulerRot::XYZ => Self::from_xyzw(
                sa * cb * cc + ca * sb * sc,
                ca * sb * cc - sa * cb * sc,
                ca * cb * sc + sa * sb * cc,
                ca * cb * cc - sa * sb * sc,
            ),
            EulerRot::ZYX => Self::from_xyzw(
                ca * cb * sc - sa * sb * cc,
                ca * sb * cc + sa * cb * sc,
                sa * cb * cc - ca * sb * sc,
                ca * cb * cc + sa * sb * sc,
            ),
        }
    }

    /// The angles `(a, b, c)` with `Quat::from_euler(order, a, b, c) == self` (a unit quaternion), `b` in
    /// `[-pi/2, pi/2]`. At gimbal lock (`|sin b| > 0.99999`) `c` is 0 and `a` takes the whole rotation. Fast
    /// `asin` / `atan2` (absolute error about 4e-7 rad; `asin` is conditioned worse near `b = ±pi/2`).
    #[inline]
    pub fn to_euler(self, order: EulerRot) -> (f32, f32, f32) {
        const LOCK: f32 = 0.99999;
        let [x, y, z, w] = self.to_array();
        let (xx, yy, zz) = (x * x, y * y, z * z);
        match order {
            EulerRot::XYZ => {
                let sb = (2.0 * (x * z + y * w)).clamp(-1.0, 1.0);
                if sb.abs() < LOCK {
                    (
                        (-2.0 * (y * z - x * w)).atan2(1.0 - 2.0 * (xx + yy)),
                        sb.asin(),
                        (-2.0 * (x * y - z * w)).atan2(1.0 - 2.0 * (yy + zz)),
                    )
                } else {
                    (
                        (2.0 * (y * z + x * w)).atan2(1.0 - 2.0 * (xx + zz)),
                        core::f32::consts::FRAC_PI_2.copysign(sb),
                        0.0,
                    )
                }
            }
            EulerRot::ZYX => {
                let sb = (2.0 * (y * w - x * z)).clamp(-1.0, 1.0);
                if sb.abs() < LOCK {
                    (
                        (2.0 * (x * y + z * w)).atan2(1.0 - 2.0 * (yy + zz)),
                        sb.asin(),
                        (2.0 * (y * z + x * w)).atan2(1.0 - 2.0 * (xx + yy)),
                    )
                } else {
                    (
                        (-2.0 * (x * y - z * w)).atan2(1.0 - 2.0 * (xx + zz)),
                        core::f32::consts::FRAC_PI_2.copysign(sb),
                        0.0,
                    )
                }
            }
        }
    }

    /// The shortest rotation taking the unit vector `from` to the unit vector `to` (a half turn about some
    /// perpendicular axis when they are opposite).
    #[inline]
    pub fn from_rotation_arc(from: Vec3, to: Vec3) -> Self {
        debug_assert!(from.is_normalized() && to.is_normalized());
        const NEAR_ONE: f32 = 1.0 - 2.0 * f32::EPSILON;
        let dot = from.dot(to);
        if dot > NEAR_ONE {
            Self::IDENTITY
        } else if dot < -NEAR_ONE {
            let axis = from.any_orthonormal_vector();
            Self::from_xyzw(axis.x, axis.y, axis.z, 0.0)
        } else {
            let c = from.cross(to);
            Self::from_xyzw(c.x, c.y, c.z, 1.0 + dot).normalize()
        }
    }

    /// The inverse rotation of a unit quaternion: its conjugate.
    #[inline]
    pub fn inverse(self) -> Self {
        debug_assert!(self.is_normalized());
        // SAFETY: x86-64-v3 is the build baseline (module docs).
        Self(unsafe { _mm_xor_ps(self.0, m([-0.0, -0.0, -0.0, 0.0])) })
    }

    /// Unit length by division by the length (exact to rounding). Zero, infinite and NaN quaternions give NaNs.
    #[inline]
    pub fn normalize(self) -> Self {
        Self(Vec4::from(self.0).normalize().into())
    }

    /// Whether the length is 1 within 1e-4.
    #[inline]
    pub fn is_normalized(self) -> bool {
        (Vec4::from(self.0).length_squared() - 1.0).abs() <= 2e-4
    }

    #[cfg(test)]
    /// Whether every component is finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            let abs = _mm_andnot_ps(_mm_set1_ps(-0.0), self.0);
            _mm_movemask_ps(_mm_cmple_ps(abs, _mm_set1_ps(f32::MAX))) == 15
        }
    }

    /// `self * v`: `v` rotated by the unit quaternion, as `v + w·t + q.xyz × t` with `t = 2 q.xyz × v`.
    #[inline]
    pub fn mul_vec3(self, v: Vec3) -> Vec3 {
        let q = Vec3A::from(self.0);
        let v = Vec3A::from(load3(v));
        let t = q.cross(v) * 2.0;
        let w = Vec3A::from(sw(self.0));
        (q.cross(t) + w.mul_add(t, v)).into()
    }

    /// The Hamilton product `self * r` (`r` applied first), from one multiply and three fused multiply-adds over
    /// permutations of `r`.
    #[inline]
    pub fn mul_quat(self, r: Self) -> Self {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            let (a, b) = (self.0, r.0);
            // r.x = w1x2 + x1w2 + y1z2 − z1y2, r.y = w1y2 − x1z2 + y1w2 + z1x2,
            // r.z = w1z2 + x1y2 − y1x2 + z1w2, r.w = w1w2 − x1x2 − y1y2 − z1z2.
            let x_term = _mm_xor_ps(_mm_permute_ps::<0x1B>(b), m([0.0, -0.0, 0.0, -0.0])); // (w2, −z2, y2, −x2)
            let y_term = _mm_xor_ps(_mm_permute_ps::<0x4E>(b), m([0.0, 0.0, -0.0, -0.0])); // (z2, w2, −x2, −y2)
            let z_term = _mm_xor_ps(_mm_permute_ps::<0xB1>(b), m([-0.0, 0.0, 0.0, -0.0])); // (−y2, x2, w2, −z2)
            Self(_mm_fmadd_ps(
                sz(a),
                z_term,
                _mm_fmadd_ps(
                    sy(a),
                    y_term,
                    _mm_fmadd_ps(sx(a), x_term, _mm_mul_ps(sw(a), b)),
                ),
            ))
        }
    }
}

impl Default for Quat {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl PartialEq for Quat {
    #[inline]
    fn eq(&self, r: &Self) -> bool {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe { _mm_movemask_ps(_mm_cmpeq_ps(self.0, r.0)) == 15 }
    }
}

impl Mul<Quat> for Quat {
    type Output = Quat;
    #[inline]
    fn mul(self, r: Quat) -> Quat {
        self.mul_quat(r)
    }
}

impl MulAssign<Quat> for Quat {
    #[inline]
    fn mul_assign(&mut self, r: Quat) {
        *self = self.mul_quat(r);
    }
}

impl Mul<Vec3> for Quat {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        self.mul_vec3(v)
    }
}

/// A 3×3 matrix by its columns (the packed layout, 36 bytes; [`Mat3A`] is the SSE one, which its products use).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Mat3 {
    pub x_axis: Vec3,
    pub y_axis: Vec3,
    pub z_axis: Vec3,
}

impl Mat3 {
    pub const IDENTITY: Self = Self::from_diagonal(Vec3::ONE);

    #[inline]
    pub const fn from_cols(x_axis: Vec3, y_axis: Vec3, z_axis: Vec3) -> Self {
        Self {
            x_axis,
            y_axis,
            z_axis,
        }
    }

    #[inline]
    pub const fn from_diagonal(d: Vec3) -> Self {
        Self::from_cols(
            Vec3::new(d.x, 0.0, 0.0),
            Vec3::new(0.0, d.y, 0.0),
            Vec3::new(0.0, 0.0, d.z),
        )
    }

    /// The rotation of the unit quaternion `q`.
    #[inline]
    pub fn from_quat(q: Quat) -> Self {
        let [c0, c1, c2] = rotation_cols(q.0);
        Self::from_cols(to_vec3(c0), to_vec3(c1), to_vec3(c2))
    }

    /// The rotation by `angle` radians around the unit vector `axis` (Rodrigues; fast `sin_cos`).
    #[inline]
    pub fn from_axis_angle(axis: Vec3, angle: f32) -> Self {
        debug_assert!(axis.is_normalized());
        let (s, c) = angle.sin_cos();
        let omc = 1.0 - c;
        let (x, y, z) = (axis.x, axis.y, axis.z);
        let (xs, ys, zs) = (x * s, y * s, z * s);
        let (xy, xz, yz) = (x * y * omc, x * z * omc, y * z * omc);
        Self::from_cols(
            Vec3::new(x * x * omc + c, xy + zs, xz - ys),
            Vec3::new(xy - zs, y * y * omc + c, yz + xs),
            Vec3::new(xz + ys, yz - xs, z * z * omc + c),
        )
    }

    #[inline]
    pub fn from_rotation_x(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::from_cols(Vec3::X, Vec3::new(0.0, c, s), Vec3::new(0.0, -s, c))
    }

    #[inline]
    pub fn from_rotation_y(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::from_cols(Vec3::new(c, 0.0, -s), Vec3::Y, Vec3::new(s, 0.0, c))
    }

    #[inline]
    pub fn from_rotation_z(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::from_cols(Vec3::new(c, s, 0.0), Vec3::new(-s, c, 0.0), Vec3::Z)
    }

    #[inline]
    pub const fn transpose(&self) -> Self {
        Self::from_cols(
            Vec3::new(self.x_axis.x, self.y_axis.x, self.z_axis.x),
            Vec3::new(self.x_axis.y, self.y_axis.y, self.z_axis.y),
            Vec3::new(self.x_axis.z, self.y_axis.z, self.z_axis.z),
        )
    }

    /// `self * v`.
    #[inline]
    pub fn mul_vec3(&self, v: Vec3) -> Vec3 {
        Mat3A::from(*self) * v
    }

    #[inline]
    pub fn to_cols_array(&self) -> [f32; 9] {
        // SAFETY: `repr(C)`, nine `f32`s.
        unsafe { core::mem::transmute(*self) }
    }
}

impl Default for Mat3 {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<Vec3> for Mat3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        self.mul_vec3(v)
    }
}

impl Mul<Mat3> for Mat3 {
    type Output = Mat3;
    /// `self * r` (`r` applied first).
    #[inline]
    fn mul(self, r: Mat3) -> Mat3 {
        let a = Mat3A::from(self);
        Mat3::from_cols(a * r.x_axis, a * r.y_axis, a * r.z_axis)
    }
}

impl MulAssign<Mat3> for Mat3 {
    #[inline]
    fn mul_assign(&mut self, r: Mat3) {
        *self = *self * r;
    }
}

impl From<Mat3A> for Mat3 {
    #[inline]
    fn from(m: Mat3A) -> Self {
        Self::from_cols(m.x_axis.into(), m.y_axis.into(), m.z_axis.into())
    }
}

impl From<Mat3> for Mat3A {
    #[inline]
    fn from(m: Mat3) -> Self {
        Self::from_cols(m.x_axis.into(), m.y_axis.into(), m.z_axis.into())
    }
}

/// A 3×3 matrix by its columns, each in an SSE register (the fourth lanes are padding).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Mat3A {
    pub x_axis: Vec3A,
    pub y_axis: Vec3A,
    pub z_axis: Vec3A,
}

impl Mat3A {
    pub const IDENTITY: Self = Self::from_cols(Vec3A::X, Vec3A::Y, Vec3A::Z);

    #[inline]
    pub const fn from_cols(x_axis: Vec3A, y_axis: Vec3A, z_axis: Vec3A) -> Self {
        Self {
            x_axis,
            y_axis,
            z_axis,
        }
    }

    #[inline]
    pub fn determinant(&self) -> f32 {
        self.z_axis.dot(self.x_axis.cross(self.y_axis))
    }

    /// The inverse as the transposed cross products over the determinant.
    #[inline]
    pub fn inverse(&self) -> Self {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            let t0 = self.y_axis.cross(self.z_axis);
            let t1 = self.z_axis.cross(self.x_axis);
            let t2 = self.x_axis.cross(self.y_axis);
            let inv_det = 1.0 / self.z_axis.dot(t2);
            let (t0, t1, t2): (__m128, __m128, __m128) = (t0.into(), t1.into(), t2.into());
            let lo01 = _mm_unpacklo_ps(t0, t1);
            let lo2 = _mm_unpacklo_ps(t2, t2);
            let hi01 = _mm_unpackhi_ps(t0, t1);
            let hi2 = _mm_unpackhi_ps(t2, t2);
            let inv_det = _mm_set1_ps(inv_det);
            Self::from_cols(
                _mm_mul_ps(_mm_movelh_ps(lo01, lo2), inv_det).into(),
                _mm_mul_ps(_mm_movehl_ps(lo2, lo01), inv_det).into(),
                _mm_mul_ps(_mm_movelh_ps(hi01, hi2), inv_det).into(),
            )
        }
    }

    /// `self * v`.
    #[inline]
    pub fn mul_vec3a(&self, v: Vec3A) -> Vec3A {
        let v: __m128 = v.into();
        comb3(
            self.x_axis.into(),
            self.y_axis.into(),
            self.z_axis.into(),
            sx(v),
            sy(v),
            sz(v),
        )
        .into()
    }
}

impl Default for Mat3A {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<Vec3A> for Mat3A {
    type Output = Vec3A;
    #[inline]
    fn mul(self, v: Vec3A) -> Vec3A {
        self.mul_vec3a(v)
    }
}

impl Mul<Vec3> for Mat3A {
    type Output = Vec3;
    #[inline]
    fn mul(self, v: Vec3) -> Vec3 {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            to_vec3(comb3(
                self.x_axis.into(),
                self.y_axis.into(),
                self.z_axis.into(),
                _mm_set1_ps(v.x),
                _mm_set1_ps(v.y),
                _mm_set1_ps(v.z),
            ))
        }
    }
}

/// A 4×4 matrix by its four `Vec4` columns (64 bytes, the shader layout).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Mat4 {
    pub x_axis: Vec4,
    pub y_axis: Vec4,
    pub z_axis: Vec4,
    pub w_axis: Vec4,
}

#[cfg(feature = "bytemuck")]
// SAFETY: 64 bytes of `f32`s, no padding, any bit pattern is a value.
unsafe impl bytemuck::Zeroable for Mat4 {}
#[cfg(feature = "bytemuck")]
// SAFETY: as above.
unsafe impl bytemuck::Pod for Mat4 {}

impl Mat4 {
    pub const ZERO: Self = Self::from_cols(Vec4::ZERO, Vec4::ZERO, Vec4::ZERO, Vec4::ZERO);
    pub const IDENTITY: Self = Self::from_cols(
        Vec4::new(1.0, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 1.0, 0.0, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 0.0),
        Vec4::new(0.0, 0.0, 0.0, 1.0),
    );

    #[inline]
    pub const fn from_cols(x_axis: Vec4, y_axis: Vec4, z_axis: Vec4, w_axis: Vec4) -> Self {
        Self {
            x_axis,
            y_axis,
            z_axis,
            w_axis,
        }
    }

    #[inline]
    pub fn from_translation(t: Vec3) -> Self {
        Self::from_cols(
            Self::IDENTITY.x_axis,
            Self::IDENTITY.y_axis,
            Self::IDENTITY.z_axis,
            t.extend(1.0),
        )
    }

    #[cfg(test)]
    #[inline]
    pub const fn from_scale(s: Vec3) -> Self {
        Self::from_cols(
            Vec4::new(s.x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, s.y, 0.0, 0.0),
            Vec4::new(0.0, 0.0, s.z, 0.0),
            Self::IDENTITY.w_axis,
        )
    }

    #[cfg(test)]
    /// The rotation of the unit quaternion `q`.
    #[inline]
    pub fn from_quat(q: Quat) -> Self {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            let [c0, c1, c2] = rotation_cols(q.0);
            let zero = _mm_setzero_ps();
            Self::from_cols(
                _mm_blend_ps::<8>(c0, zero).into(),
                _mm_blend_ps::<8>(c1, zero).into(),
                _mm_blend_ps::<8>(c2, zero).into(),
                Self::IDENTITY.w_axis,
            )
        }
    }

    #[cfg(test)]
    #[inline]
    pub fn from_rotation_x(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::from_cols(
            Self::IDENTITY.x_axis,
            Vec4::new(0.0, c, s, 0.0),
            Vec4::new(0.0, -s, c, 0.0),
            Self::IDENTITY.w_axis,
        )
    }

    #[cfg(test)]
    #[inline]
    pub fn from_rotation_y(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::from_cols(
            Vec4::new(c, 0.0, -s, 0.0),
            Self::IDENTITY.y_axis,
            Vec4::new(s, 0.0, c, 0.0),
            Self::IDENTITY.w_axis,
        )
    }

    #[cfg(test)]
    #[inline]
    pub fn from_rotation_z(angle: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Self::from_cols(
            Vec4::new(c, s, 0.0, 0.0),
            Vec4::new(-s, c, 0.0, 0.0),
            Self::IDENTITY.z_axis,
            Self::IDENTITY.w_axis,
        )
    }

    /// The right-handed, Y-up, zero-to-one-depth projection with reverse Z (near plane at depth 1) and an infinite
    /// far plane; `fov_y` in radians, `aspect_ratio` = width / height. `cot(fov_y / 2)` comes from the fast `tan`.
    #[inline]
    pub fn perspective_infinite_reverse_rh(fov_y: f32, aspect_ratio: f32, z_near: f32) -> Self {
        let f = 1.0 / (0.5 * fov_y).tan();
        Self::from_cols(
            Vec4::new(f / aspect_ratio, 0.0, 0.0, 0.0),
            Vec4::new(0.0, f, 0.0, 0.0),
            Vec4::new(0.0, 0.0, 0.0, -1.0),
            Vec4::new(0.0, 0.0, z_near, 0.0),
        )
    }

    /// The rotation / scale `m` with the translation `t`.
    #[inline]
    pub fn from_mat3_translation(m: Mat3, t: Vec3) -> Self {
        Self::from_cols(
            m.x_axis.extend(0.0),
            m.y_axis.extend(0.0),
            m.z_axis.extend(0.0),
            t.extend(1.0),
        )
    }

    #[inline]
    pub fn from_cols_array(a: &[f32; 16]) -> Self {
        // SAFETY: `repr(C)`, sixteen `f32`s, any bit pattern is a value.
        unsafe { core::mem::transmute(*a) }
    }

    #[inline]
    pub fn to_cols_array_2d(&self) -> [[f32; 4]; 4] {
        // SAFETY: `repr(C)`, sixteen `f32`s.
        unsafe { core::mem::transmute(*self) }
    }

    /// Whether every element is finite.
    #[inline]
    pub fn is_finite(&self) -> bool {
        // SAFETY: x86-64-v3 is the build baseline (module docs).
        unsafe {
            let ok = |c: Vec4| {
                let abs = _mm_andnot_ps(_mm_set1_ps(-0.0), c.into());
                _mm_cmple_ps(abs, _mm_set1_ps(f32::MAX))
            };
            let all = _mm_and_ps(
                _mm_and_ps(ok(self.x_axis), ok(self.y_axis)),
                _mm_and_ps(ok(self.z_axis), ok(self.w_axis)),
            );
            _mm_movemask_ps(all) == 15
        }
    }

    #[inline]
    pub fn transpose(&self) -> Self {
        // SAFETY: x86-64-v3 is the build baseline (module docs).
        unsafe {
            let (c0, c1, c2, c3): (__m128, __m128, __m128, __m128) = (
                self.x_axis.into(),
                self.y_axis.into(),
                self.z_axis.into(),
                self.w_axis.into(),
            );
            let t0 = _mm_unpacklo_ps(c0, c1);
            let t1 = _mm_unpacklo_ps(c2, c3);
            let t2 = _mm_unpackhi_ps(c0, c1);
            let t3 = _mm_unpackhi_ps(c2, c3);
            Self::from_cols(
                _mm_movelh_ps(t0, t1).into(),
                _mm_movehl_ps(t1, t0).into(),
                _mm_movelh_ps(t2, t3).into(),
                _mm_movehl_ps(t3, t2).into(),
            )
        }
    }

    /// `self * v`.
    #[inline]
    pub fn mul_vec4(&self, v: Vec4) -> Vec4 {
        // SAFETY: x86-64-v3 is the build baseline (module docs).
        unsafe {
            let v: __m128 = v.into();
            _mm_fmadd_ps(
                self.w_axis.into(),
                sw(v),
                comb3(
                    self.x_axis.into(),
                    self.y_axis.into(),
                    self.z_axis.into(),
                    sx(v),
                    sy(v),
                    sz(v),
                ),
            )
            .into()
        }
    }

    /// Row `index` (`< 4`).
    #[inline]
    pub fn row(&self, index: usize) -> Vec4 {
        Vec4::new(
            self.x_axis[index],
            self.y_axis[index],
            self.z_axis[index],
            self.w_axis[index],
        )
    }

    #[cfg(test)]
    #[inline]
    pub fn to_cols_array(&self) -> [f32; 16] {
        // SAFETY: `repr(C)`, sixteen `f32`s.
        unsafe { core::mem::transmute(*self) }
    }

    #[cfg(test)]
    /// Whether every element differs from `rhs`'s by at most `max_abs_diff`.
    #[inline]
    pub fn abs_diff_eq(&self, rhs: Self, max_abs_diff: f32) -> bool {
        self.x_axis.abs_diff_eq(rhs.x_axis, max_abs_diff)
            & self.y_axis.abs_diff_eq(rhs.y_axis, max_abs_diff)
            & self.z_axis.abs_diff_eq(rhs.z_axis, max_abs_diff)
            & self.w_axis.abs_diff_eq(rhs.w_axis, max_abs_diff)
    }

    /// `self * (x, y, z, 1)` for the affine matrix `self` (the last row is not read).
    #[inline]
    pub fn transform_point3(&self, p: Vec3) -> Vec3 {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            to_vec3(comb3_add(
                self.x_axis.into(),
                self.y_axis.into(),
                self.z_axis.into(),
                _mm_set1_ps(p.x),
                _mm_set1_ps(p.y),
                _mm_set1_ps(p.z),
                self.w_axis.into(),
            ))
        }
    }

    /// [`Mat4::transform_point3`] for a `Vec3A`.
    #[inline]
    pub fn transform_point3a(&self, p: Vec3A) -> Vec3A {
        let p: __m128 = p.into();
        comb3_add(
            self.x_axis.into(),
            self.y_axis.into(),
            self.z_axis.into(),
            sx(p),
            sy(p),
            sz(p),
            self.w_axis.into(),
        )
        .into()
    }

    /// `self * (v, 0)`: the linear part of the affine matrix `self` only.
    #[inline]
    pub fn transform_vector3(&self, v: Vec3) -> Vec3 {
        // SAFETY: x86-64-v3 is the build baseline (module docs).
        unsafe {
            to_vec3(comb3(
                self.x_axis.into(),
                self.y_axis.into(),
                self.z_axis.into(),
                _mm_set1_ps(v.x),
                _mm_set1_ps(v.y),
                _mm_set1_ps(v.z),
            ))
        }
    }

    /// `self * (x, y, z, 1)` divided by the resulting `w` (a perspective projection's point).
    #[inline]
    pub fn project_point3(&self, p: Vec3) -> Vec3 {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            let r = comb3_add(
                self.x_axis.into(),
                self.y_axis.into(),
                self.z_axis.into(),
                _mm_set1_ps(p.x),
                _mm_set1_ps(p.y),
                _mm_set1_ps(p.z),
                self.w_axis.into(),
            );
            to_vec3(_mm_div_ps(r, sw(r)))
        }
    }

    /// Splits an affine matrix into scale, rotation and translation (see [`Affine3A::to_scale_rotation_translation`]).
    #[inline]
    pub fn to_scale_rotation_translation(&self) -> (Vec3, Quat, Vec3) {
        decompose(
            Vec3A::from_vec4(self.x_axis),
            Vec3A::from_vec4(self.y_axis),
            Vec3A::from_vec4(self.z_axis),
            self.w_axis.xyz(),
        )
    }

    /// The inverse by Cramer's rule over the 2×2 sub-determinants (GLM's scheme, four columns per step).
    #[inline]
    pub fn inverse(&self) -> Self {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            let (c0, c1, c2, c3): (__m128, __m128, __m128, __m128) = (
                self.x_axis.into(),
                self.y_axis.into(),
                self.z_axis.into(),
                self.w_axis.into(),
            );
            // For rows p, q: (c2p c3q − c3p c2q, same, c1p c3q − c3p c1q, c1p c2q − c2p c1q).
            macro_rules! fac {
                ($p:literal, $q:literal) => {{
                    const PPPP: i32 = $p * 0x55;
                    const QQQQ: i32 = $q * 0x55;
                    let a = _mm_shuffle_ps::<PPPP>(c2, c1);
                    let b = _mm_blend_ps::<8>(
                        _mm_shuffle_ps::<QQQQ>(c3, c3),
                        _mm_shuffle_ps::<QQQQ>(c2, c2),
                    );
                    let c = _mm_blend_ps::<8>(
                        _mm_shuffle_ps::<PPPP>(c3, c3),
                        _mm_shuffle_ps::<PPPP>(c2, c2),
                    );
                    let d = _mm_shuffle_ps::<QQQQ>(c2, c1);
                    _mm_fmsub_ps(a, b, _mm_mul_ps(c, d))
                }};
            }
            // (c1k, c0k, c0k, c0k)
            macro_rules! vk {
                ($k:literal) => {
                    _mm_blend_ps::<1>(
                        _mm_shuffle_ps::<{ $k * 0x55 }>(c0, c0),
                        _mm_shuffle_ps::<{ $k * 0x55 }>(c1, c1),
                    )
                };
            }
            let (f0, f1, f2) = (fac!(2, 3), fac!(1, 3), fac!(1, 2));
            let (f3, f4, f5) = (fac!(0, 3), fac!(0, 2), fac!(0, 1));
            let (v0, v1, v2, v3) = (vk!(0), vk!(1), vk!(2), vk!(3));
            let inv0 = _mm_fmadd_ps(v3, f2, _mm_fnmadd_ps(v2, f1, _mm_mul_ps(v1, f0)));
            let inv1 = _mm_fmadd_ps(v3, f4, _mm_fnmadd_ps(v2, f3, _mm_mul_ps(v0, f0)));
            let inv2 = _mm_fmadd_ps(v3, f5, _mm_fnmadd_ps(v1, f3, _mm_mul_ps(v0, f1)));
            let inv3 = _mm_fmadd_ps(v2, f5, _mm_fnmadd_ps(v1, f4, _mm_mul_ps(v0, f2)));
            let sign_a = m([0.0, -0.0, 0.0, -0.0]);
            let sign_b = m([-0.0, 0.0, -0.0, 0.0]);
            let i0 = _mm_xor_ps(inv0, sign_a);
            let i1 = _mm_xor_ps(inv1, sign_b);
            let i2 = _mm_xor_ps(inv2, sign_a);
            let i3 = _mm_xor_ps(inv3, sign_b);
            // The first row of the cofactor matrix, then the determinant = c0 · row0.
            let row0 = _mm_movelh_ps(_mm_unpacklo_ps(i0, i1), _mm_unpacklo_ps(i2, i3));
            let det = Vec4::from(c0).dot(Vec4::from(row0));
            let inv_det = _mm_set1_ps(1.0 / det);
            Self::from_cols(
                _mm_mul_ps(i0, inv_det).into(),
                _mm_mul_ps(i1, inv_det).into(),
                _mm_mul_ps(i2, inv_det).into(),
                _mm_mul_ps(i3, inv_det).into(),
            )
        }
    }
}

impl Default for Mat4 {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<Vec4> for Mat4 {
    type Output = Vec4;
    #[inline]
    fn mul(self, v: Vec4) -> Vec4 {
        self.mul_vec4(v)
    }
}

impl Mul<Mat4> for Mat4 {
    type Output = Mat4;
    /// `self * r` (`r` applied first), four fused multiply-add chains.
    #[inline]
    fn mul(self, r: Mat4) -> Mat4 {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            let dup = |v: Vec4| {
                let v: __m128 = v.into();
                _mm256_set_m128(v, v)
            };
            let (a0, a1, a2, a3) = (
                dup(self.x_axis),
                dup(self.y_axis),
                dup(self.z_axis),
                dup(self.w_axis),
            );
            let pair = |b: __m256| {
                _mm256_fmadd_ps(
                    a3,
                    _mm256_permute_ps::<0xFF>(b),
                    _mm256_fmadd_ps(
                        a2,
                        _mm256_permute_ps::<0xAA>(b),
                        _mm256_fmadd_ps(
                            a1,
                            _mm256_permute_ps::<0x55>(b),
                            _mm256_mul_ps(a0, _mm256_permute_ps::<0x00>(b)),
                        ),
                    ),
                )
            };
            let p = (&r as *const Mat4).cast::<f32>();
            let lo = pair(_mm256_loadu_ps(p));
            let hi = pair(_mm256_loadu_ps(p.add(8)));
            let mut out = core::mem::MaybeUninit::<Mat4>::uninit();
            let o = out.as_mut_ptr().cast::<f32>();
            _mm256_storeu_ps(o, lo);
            _mm256_storeu_ps(o.add(8), hi);
            out.assume_init()
        }
    }
}

impl Mul<Affine3A> for Mat4 {
    type Output = Mat4;
    /// `self * Mat4::from(r)` without building the 4×4 (`r` applied first).
    #[inline]
    fn mul(self, r: Affine3A) -> Mat4 {
        let (a0, a1, a2): (__m128, __m128, __m128) =
            (self.x_axis.into(), self.y_axis.into(), self.z_axis.into());
        let col = |b: Vec3A| -> Vec4 {
            let b: __m128 = b.into();
            comb3(a0, a1, a2, sx(b), sy(b), sz(b)).into()
        };
        let t: __m128 = r.translation.into();
        Mat4::from_cols(
            col(r.matrix3.x_axis),
            col(r.matrix3.y_axis),
            col(r.matrix3.z_axis),
            comb3_add(a0, a1, a2, sx(t), sy(t), sz(t), self.w_axis.into()).into(),
        )
    }
}

impl From<Affine3A> for Mat4 {
    #[inline]
    fn from(a: Affine3A) -> Self {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            let zero = _mm_setzero_ps();
            Self::from_cols(
                _mm_blend_ps::<8>(a.matrix3.x_axis.into(), zero).into(),
                _mm_blend_ps::<8>(a.matrix3.y_axis.into(), zero).into(),
                _mm_blend_ps::<8>(a.matrix3.z_axis.into(), zero).into(),
                a.translation.extend(1.0),
            )
        }
    }
}

/// A 3D affine transform: a [`Mat3A`] linear part and a translation (64 bytes).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Affine3A {
    pub matrix3: Mat3A,
    pub translation: Vec3A,
}

impl Affine3A {
    pub const IDENTITY: Self = Self {
        matrix3: Mat3A::IDENTITY,
        translation: Vec3A::ZERO,
    };

    #[inline]
    pub const fn from_cols(x_axis: Vec3A, y_axis: Vec3A, z_axis: Vec3A, w_axis: Vec3A) -> Self {
        Self {
            matrix3: Mat3A::from_cols(x_axis, y_axis, z_axis),
            translation: w_axis,
        }
    }

    #[inline]
    pub fn from_translation(t: Vec3) -> Self {
        Self {
            matrix3: Mat3A::IDENTITY,
            translation: t.into(),
        }
    }

    #[inline]
    pub fn from_scale(s: Vec3) -> Self {
        Self::from_mat3(Mat3::from_diagonal(s))
    }

    #[inline]
    pub fn from_mat3(m: Mat3) -> Self {
        Self {
            matrix3: m.into(),
            translation: Vec3A::ZERO,
        }
    }

    #[inline]
    pub fn from_mat3_translation(m: Mat3, t: Vec3) -> Self {
        Self {
            matrix3: m.into(),
            translation: t.into(),
        }
    }

    /// The rotation of the unit quaternion `q`.
    #[inline]
    pub fn from_quat(q: Quat) -> Self {
        Self::from_rotation_translation(q, Vec3::ZERO)
    }

    /// `rotation` (a unit quaternion), then `translation`.
    #[inline]
    pub fn from_rotation_translation(rotation: Quat, translation: Vec3) -> Self {
        Self::from_scale_rotation_translation(Vec3::ONE, rotation, translation)
    }

    /// The affine part of `m` (its last row is dropped).
    #[inline]
    pub fn from_mat4(m: Mat4) -> Self {
        Self {
            matrix3: Mat3A::from_cols(
                Vec3A::from_vec4(m.x_axis),
                Vec3A::from_vec4(m.y_axis),
                Vec3A::from_vec4(m.z_axis),
            ),
            translation: Vec3A::from_vec4(m.w_axis),
        }
    }

    /// `scale`, then `rotation` (a unit quaternion), then `translation`.
    #[inline]
    pub fn from_scale_rotation_translation(scale: Vec3, rotation: Quat, translation: Vec3) -> Self {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            let [c0, c1, c2] = rotation_cols(rotation.0);
            Self {
                matrix3: Mat3A::from_cols(
                    _mm_mul_ps(c0, _mm_set1_ps(scale.x)).into(),
                    _mm_mul_ps(c1, _mm_set1_ps(scale.y)).into(),
                    _mm_mul_ps(c2, _mm_set1_ps(scale.z)).into(),
                ),
                translation: translation.into(),
            }
        }
    }

    /// `self * (p, 1)`.
    #[inline]
    pub fn transform_point3(&self, p: Vec3) -> Vec3 {
        // SAFETY: x86-64-v3 is the build baseline (module docs); the intrinsics take and return values.
        unsafe {
            to_vec3(comb3_add(
                self.matrix3.x_axis.into(),
                self.matrix3.y_axis.into(),
                self.matrix3.z_axis.into(),
                _mm_set1_ps(p.x),
                _mm_set1_ps(p.y),
                _mm_set1_ps(p.z),
                self.translation.into(),
            ))
        }
    }

    /// [`Affine3A::transform_point3`] for a `Vec3A`.
    #[inline]
    pub fn transform_point3a(&self, p: Vec3A) -> Vec3A {
        let p: __m128 = p.into();
        comb3_add(
            self.matrix3.x_axis.into(),
            self.matrix3.y_axis.into(),
            self.matrix3.z_axis.into(),
            sx(p),
            sy(p),
            sz(p),
            self.translation.into(),
        )
        .into()
    }

    /// `self * (v, 0)`: the linear part only.
    #[inline]
    pub fn transform_vector3(&self, v: Vec3) -> Vec3 {
        self.matrix3 * v
    }

    /// Scale, rotation and translation; the scale's X is negative when the matrix mirrors. The matrix must be
    /// scale × rotation (no shear).
    #[inline]
    pub fn to_scale_rotation_translation(&self) -> (Vec3, Quat, Vec3) {
        decompose(
            self.matrix3.x_axis,
            self.matrix3.y_axis,
            self.matrix3.z_axis,
            self.translation.into(),
        )
    }

    #[inline]
    pub fn inverse(&self) -> Self {
        let inv = self.matrix3.inverse();
        Self {
            matrix3: inv,
            translation: -inv.mul_vec3a(self.translation),
        }
    }
}

impl Default for Affine3A {
    #[inline]
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mul<Affine3A> for Affine3A {
    type Output = Affine3A;
    /// `self * b` (`b` applied first), fused multiply-adds.
    #[inline]
    fn mul(self, b: Affine3A) -> Affine3A {
        // SAFETY: x86-64-v3 is the build baseline (module docs); `Affine3A` is `repr(C)`, 16 `f32`s, so it is read
        // and written as two 256-bit halves: the columns `x, y` and the column `z` with the translation.
        unsafe {
            let dup = |v: Vec3A| {
                let v: __m128 = v.into();
                _mm256_set_m128(v, v)
            };
            let a = &self.matrix3;
            let (a0, a1, a2) = (dup(a.x_axis), dup(a.y_axis), dup(a.z_axis));
            let pair = |b: __m256, add: __m256| {
                _mm256_fmadd_ps(
                    a2,
                    _mm256_permute_ps::<0xAA>(b),
                    _mm256_fmadd_ps(
                        a1,
                        _mm256_permute_ps::<0x55>(b),
                        _mm256_fmadd_ps(a0, _mm256_permute_ps::<0x00>(b), add),
                    ),
                )
            };
            let p = (&b as *const Affine3A).cast::<f32>();
            let zero = _mm256_setzero_ps();
            let lo = pair(_mm256_loadu_ps(p), zero);
            // The translation's lane pair adds `self.translation`, the `z` column's adds nothing.
            let add = _mm256_set_m128(self.translation.into(), _mm_setzero_ps());
            let hi = pair(_mm256_loadu_ps(p.add(8)), add);
            let mut out = core::mem::MaybeUninit::<Affine3A>::uninit();
            let o = out.as_mut_ptr().cast::<f32>();
            _mm256_storeu_ps(o, lo);
            _mm256_storeu_ps(o.add(8), hi);
            out.assume_init()
        }
    }
}
