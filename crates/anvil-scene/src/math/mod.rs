//! The engine's maths: vectors (`vec.rs`), matrices and quaternions (`mat.rs`) and the few shapes the scene needs: a
//! unit direction ([`Dir3`]), a ray ([`Ray3d`]), a 2D [`Rect`] and the camera's six-plane [`ViewFrustum`].
//!
//! Everything workspace code needs comes through [`prelude`] (or this module's root for the rarer names). The types
//! are x86-64-v3 SSE / FMA code (see `vec.rs`); `Vec3A`, `Vec4`, `Quat`, `Mat4` and `Affine3A` are `__m128` based.
//!
//! # Speed over determinism
//! Results are not bit-identical across platforms. The scalar `f32` methods of
//! [`Float`](anvil_platform::math::Float) (`sin`, `exp`, `powf`, ...) are fast approximations with a documented domain and
//! error (`Precise` has the correctly rounded kernels), and so are the rotation constructors (`Quat::from_axis_angle`, `Quat::from_rotation_*`,
//! `Mat4::from_rotation_*`, `Mat4::perspective_*`), which call the fast `sin_cos`; see each type for its accuracy.

mod mat;
mod vec;

pub use mat::*;
pub use vec::*;

pub mod prelude {
    pub use super::{Dir3, Ray3d, Rect};
    pub use super::{mat::*, vec::*};
    pub use anvil_platform::math::Float as _;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidDirectionError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dir3(Vec3);

impl Dir3 {
    pub const Y: Self = Self(Vec3::Y);
    pub const NEG_Z: Self = Self(Vec3::NEG_Z);

    #[inline]
    pub fn new(value: Vec3) -> Result<Self, InvalidDirectionError> {
        let length = value.length();
        if length.is_finite() && length > 0.0 {
            Ok(Self(value / length))
        } else {
            Err(InvalidDirectionError)
        }
    }

    #[inline]
    pub const fn as_vec3(self) -> Vec3 {
        self.0
    }

    /// `value` as is; it must already be normalised (debug builds check).
    #[inline]
    pub fn new_unchecked(value: Vec3) -> Self {
        debug_assert!(
            (value.length_squared() - 1.0).abs() <= 2e-2,
            "Dir3::new_unchecked: the vector is not normalized"
        );
        Self(value)
    }
}

impl TryFrom<Vec3> for Dir3 {
    type Error = InvalidDirectionError;

    #[inline]
    fn try_from(value: Vec3) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}

impl From<Dir3> for Vec3 {
    #[inline]
    fn from(value: Dir3) -> Self {
        value.0
    }
}

impl core::ops::Deref for Dir3 {
    type Target = Vec3;
    #[inline]
    fn deref(&self) -> &Vec3 {
        &self.0
    }
}

impl core::ops::Neg for Dir3 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self(-self.0)
    }
}

impl core::ops::Mul<f32> for Dir3 {
    type Output = Vec3;
    #[inline]
    fn mul(self, rhs: f32) -> Vec3 {
        self.0 * rhs
    }
}

impl core::ops::Mul<Dir3> for f32 {
    type Output = Vec3;
    #[inline]
    fn mul(self, rhs: Dir3) -> Vec3 {
        self * rhs.0
    }
}

impl core::ops::Mul<Dir3> for Quat {
    type Output = Dir3;
    #[inline]
    fn mul(self, direction: Dir3) -> Dir3 {
        Dir3::new_unchecked(self * direction.0)
    }
}

/// A half-line: the point `origin` and the unit `direction`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray3d {
    pub origin: Vec3,
    pub direction: Dir3,
}

impl Ray3d {
    #[inline]
    pub fn get_point(&self, distance: f32) -> Vec3 {
        self.origin + *self.direction * distance
    }
}

/// A 2D axis-aligned rectangle by its corners (`min` ≤ `max` when built by [`Rect::new`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rect {
    pub min: Vec2,
    pub max: Vec2,
}

impl Rect {
    /// The rectangle between the corners `(x0, y0)` and `(x1, y1)`, in either order.
    #[inline]
    pub const fn new(x0: f32, y0: f32, x1: f32, y1: f32) -> Self {
        Self {
            min: Vec2::new(x0.min(x1), y0.min(y1)),
            max: Vec2::new(x0.max(x1), y0.max(y1)),
        }
    }

    #[inline]
    pub const fn width(&self) -> f32 {
        self.max.x - self.min.x
    }

    #[inline]
    pub const fn height(&self) -> f32 {
        self.max.y - self.min.y
    }

    #[inline]
    pub const fn size(&self) -> Vec2 {
        Vec2::new(self.max.x - self.min.x, self.max.y - self.min.y)
    }

    #[inline]
    pub const fn center(&self) -> Vec2 {
        Vec2::new(
            0.5 * (self.min.x + self.max.x),
            0.5 * (self.min.y + self.max.y),
        )
    }
}

/// One plane of a [`ViewFrustum`]: points with `normal · p + d ≥ 0` are inside. The normal is unit length.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct HalfSpace {
    normal_d: Vec4,
}

impl HalfSpace {
    /// The plane `normal_d` = (normal, d), normalised by the normal's length.
    #[inline]
    fn new(normal_d: Vec4) -> Self {
        Self {
            normal_d: normal_d * normal_d.xyz().length_recip(),
        }
    }

    #[inline]
    pub const fn normal_d(&self) -> Vec4 {
        self.normal_d
    }
}

/// A view's six half-spaces (left, right, top, bottom, near, far), facing inward, stored structure-of-arrays in
/// eight AVX lanes (planes 6 and 7 are padding) so one pass of 256-bit FMAs tests a sphere or box against all six
/// planes with no early-out branch: [`ViewFrustum::intersects_obb`], [`ViewFrustum::intersects_sphere`].
///
/// Precision: the plane tests are fused multiply-adds, so a box or sphere within about 1e-6 (relative to its
/// distance) of a plane may land on either side of it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C, align(32))]
pub struct ViewFrustum {
    nx: [f32; 8],
    ny: [f32; 8],
    nz: [f32; 8],
    d: [f32; 8],
}

/// Where an oriented box lies against a frustum ([`ViewFrustum::classify_obb`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObbClass {
    /// Fails [`ViewFrustum::intersects_obb`].
    Outside,
    /// Passes [`ViewFrustum::intersects_obb`] without lying inside every active plane by the margin.
    Straddling,
    /// Inside every active plane by the margin (so every box inside it is not `Outside`).
    Contained,
}

impl ViewFrustum {
    const NEAR_PLANE_IDX: usize = 4;
    const FAR_PLANE_IDX: usize = 5;
    const INACTIVE_HALF_SPACE: Vec4 = Vec4::new(0.0, 0.0, 0.0, f32::INFINITY);

    /// The six half-spaces, in the order left, right, top, bottom, near, far.
    #[inline]
    fn from_half_spaces(half_spaces: [HalfSpace; 6]) -> Self {
        let mut frustum = Self {
            nx: [0.0; 8],
            ny: [0.0; 8],
            nz: [0.0; 8],
            d: [1.0; 8],
        };
        for (i, half_space) in half_spaces.iter().enumerate() {
            frustum.set_half_space(i, *half_space);
        }
        frustum
    }

    /// Plane `index` (`< 6`).
    #[inline]
    fn half_space(&self, index: usize) -> HalfSpace {
        debug_assert!(index < 6);
        HalfSpace {
            normal_d: Vec4::new(
                self.nx[index],
                self.ny[index],
                self.nz[index],
                self.d[index],
            ),
        }
    }

    /// Replaces plane `index` (`< 6`).
    #[inline]
    fn set_half_space(&mut self, index: usize, half_space: HalfSpace) {
        debug_assert!(index < 6);
        let v = half_space.normal_d;
        self.nx[index] = v.x;
        self.ny[index] = v.y;
        self.nz[index] = v.z;
        self.d[index] = v.w;
    }

    /// The six half-spaces, in the order left, right, top, bottom, near, far.
    #[inline]
    pub fn half_spaces(&self) -> [HalfSpace; 6] {
        core::array::from_fn(|i| self.half_space(i))
    }

    /// The frustum of `clip_from_world` (planes from the matrix rows; the far plane is its `z = 0` clip plane).
    #[inline]
    pub fn from_clip_from_world(clip_from_world: &Mat4) -> Self {
        let mut frustum = Self::from_clip_from_world_no_far(clip_from_world);
        frustum.set_half_space(Self::FAR_PLANE_IDX, HalfSpace::new(clip_from_world.row(2)));
        frustum
    }

    /// The frustum of `clip_from_world` with the far plane `far` view-space units in front of the view.
    ///
    /// Assumes the engine's reverse-Z perspective convention, where clip `w` is the view depth (`-view_z`): the
    /// far half-space is `far - w >= 0`, so it follows the camera's own scale like the near plane does.
    #[inline]
    pub fn from_clip_from_world_custom_far(clip_from_world: &Mat4, far: f32) -> Self {
        let mut frustum = Self::from_clip_from_world_no_far(clip_from_world);
        frustum.set_half_space(
            Self::FAR_PLANE_IDX,
            HalfSpace::new(Vec4::W * far - clip_from_world.row(3)),
        );
        frustum
    }

    // Gribb-Hartmann plane extraction from the rows of the clip matrix.
    fn from_clip_from_world_no_far(clip_from_world: &Mat4) -> Self {
        let row0 = clip_from_world.row(0);
        let row1 = clip_from_world.row(1);
        let row2 = clip_from_world.row(2);
        let row3 = clip_from_world.row(3);
        Self::from_half_spaces([
            HalfSpace::new(row3 + row0),
            HalfSpace::new(row3 - row0),
            HalfSpace::new(row3 + row1),
            HalfSpace::new(row3 - row1),
            HalfSpace::new(row3 - row2),
            // The inactive far plane must keep its zero normal (normalising it would make NaNs).
            HalfSpace {
                normal_d: Self::INACTIVE_HALF_SPACE,
            },
        ])
    }

    /// Which of the six plane lanes count: the four sides always, near / far when asked for.
    #[inline(always)]
    const fn active_planes(intersect_near: bool, intersect_far: bool) -> u32 {
        0x0F | ((intersect_near as u32) << Self::NEAR_PLANE_IDX)
            | ((intersect_far as u32) << Self::FAR_PLANE_IDX)
    }

    /// Whether the oriented box (`center` ± `half_extents` in local space, placed by `world_from_local`) is inside or
    /// touches the planes; the near and far planes only count when asked for.
    ///
    /// Uses the box's projected radius on each plane normal (`Σ |n · axis_j| · half_j`), the standard test: a box
    /// is rejected only when it lies fully behind one plane, so one outside past a frustum edge or corner (behind
    /// no single plane) still counts as inside, as with any plane-only culling.
    #[inline]
    pub fn intersects_obb(
        &self,
        world_from_local: &Affine3A,
        center: Vec3A,
        half_extents: Vec3A,
        intersect_near: bool,
        intersect_far: bool,
    ) -> bool {
        use core::arch::x86_64::*;
        let (dist, reach) = self.obb_lanes(world_from_local, center, half_extents);
        // SAFETY: AVX2 is the baseline (x86-64-v3).
        let outside = unsafe {
            _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(
                _mm256_add_ps(dist, reach),
                _mm256_setzero_ps(),
            ))
        };
        outside as u32 & Self::active_planes(intersect_near, intersect_far) == 0
    }

    /// [`Self::intersects_obb`] and containment from one evaluation of the box against the planes: contained when
    /// the box lies inside every active plane by at least `margin` (then every box inside it passes
    /// [`Self::intersects_obb`] despite rounding).
    #[inline]
    pub fn classify_obb(
        &self,
        world_from_local: &Affine3A,
        center: Vec3A,
        half_extents: Vec3A,
        margin: f32,
        intersect_near: bool,
        intersect_far: bool,
    ) -> ObbClass {
        use core::arch::x86_64::*;
        let (dist, reach) = self.obb_lanes(world_from_local, center, half_extents);
        let active = Self::active_planes(intersect_near, intersect_far);
        // SAFETY: AVX2 is the baseline (x86-64-v3). Not `>=` (NaN included) fails the plane.
        let (outside, short) = unsafe {
            (
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(
                    _mm256_add_ps(dist, reach),
                    _mm256_setzero_ps(),
                )),
                _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_NGE_UQ>(
                    _mm256_sub_ps(dist, reach),
                    _mm256_set1_ps(margin),
                )),
            )
        };
        if outside as u32 & active != 0 {
            ObbClass::Outside
        } else if short as u32 & active != 0 {
            ObbClass::Straddling
        } else {
            ObbClass::Contained
        }
    }

    /// Per plane lane, the box centre's signed distance and the box's projected radius (`Σ |n · axis_j| · half_j`).
    #[inline(always)]
    fn obb_lanes(
        &self,
        world_from_local: &Affine3A,
        center: Vec3A,
        half_extents: Vec3A,
    ) -> (core::arch::x86_64::__m256, core::arch::x86_64::__m256) {
        use core::arch::x86_64::*;
        let c = world_from_local.transform_point3a(center);
        let m = &world_from_local.matrix3;
        // SAFETY: AVX2 + FMA are the baseline (x86-64-v3); `self` is 32-byte aligned with 8-lane arrays.
        unsafe {
            let nx = _mm256_load_ps(self.nx.as_ptr());
            let ny = _mm256_load_ps(self.ny.as_ptr());
            let nz = _mm256_load_ps(self.nz.as_ptr());
            let d = _mm256_load_ps(self.d.as_ptr());
            let dist = _mm256_fmadd_ps(
                nx,
                _mm256_set1_ps(c.x),
                _mm256_fmadd_ps(
                    ny,
                    _mm256_set1_ps(c.y),
                    _mm256_fmadd_ps(nz, _mm256_set1_ps(c.z), d),
                ),
            );
            // n · axis_j for every plane at once.
            let along = |axis: Vec3A| {
                _mm256_fmadd_ps(
                    nx,
                    _mm256_set1_ps(axis.x),
                    _mm256_fmadd_ps(
                        ny,
                        _mm256_set1_ps(axis.y),
                        _mm256_mul_ps(nz, _mm256_set1_ps(axis.z)),
                    ),
                )
            };
            let sign = _mm256_set1_ps(-0.0);
            let a0 = _mm256_andnot_ps(sign, along(m.x_axis));
            let a1 = _mm256_andnot_ps(sign, along(m.y_axis));
            let a2 = _mm256_andnot_ps(sign, along(m.z_axis));
            let reach = _mm256_fmadd_ps(
                a0,
                _mm256_set1_ps(half_extents.x),
                _mm256_fmadd_ps(
                    a1,
                    _mm256_set1_ps(half_extents.y),
                    _mm256_mul_ps(a2, _mm256_set1_ps(half_extents.z)),
                ),
            );
            (dist, reach)
        }
    }

    /// Whether the sphere (`center`, `radius`) is inside or touches the planes; the far plane only counts when
    /// asked for.
    #[inline]
    pub fn intersects_sphere(&self, center: Vec3A, radius: f32, intersect_far: bool) -> bool {
        use core::arch::x86_64::*;
        // SAFETY: AVX2 + FMA are the baseline (x86-64-v3); `self` is 32-byte aligned with 8-lane arrays.
        unsafe {
            let nx = _mm256_load_ps(self.nx.as_ptr());
            let ny = _mm256_load_ps(self.ny.as_ptr());
            let nz = _mm256_load_ps(self.nz.as_ptr());
            let d = _mm256_load_ps(self.d.as_ptr());
            let dist = _mm256_fmadd_ps(
                nx,
                _mm256_set1_ps(center.x),
                _mm256_fmadd_ps(
                    ny,
                    _mm256_set1_ps(center.y),
                    _mm256_fmadd_ps(nz, _mm256_set1_ps(center.z), d),
                ),
            );
            let outside = _mm256_cmp_ps::<_CMP_LT_OQ>(
                _mm256_add_ps(dist, _mm256_set1_ps(radius)),
                _mm256_setzero_ps(),
            );
            _mm256_movemask_ps(outside) as u32 & Self::active_planes(true, intersect_far) == 0
        }
    }
}
