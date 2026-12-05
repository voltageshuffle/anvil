//! The engine's maths surface: glam's vectors, matrices and quaternions (the only maths dependency, with
//! libm-backed `f32` functions so results match between platforms) plus the few shapes the scene needs: a unit
//! direction ([`Dir3`]), a ray ([`Ray3d`]), a 2D [`Rect`] and the camera's six-plane [`ViewFrustum`].
//!
//! Everything workspace code needs comes through [`prelude`] (or this module's root for the rarer names).

pub use glam::prelude::*;

pub mod prelude {
    pub use super::{Dir3, Ray3d, Rect};
    pub use anvil_platform::math::Float as _;
    pub use glam::prelude::*;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidDirectionError;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dir3(Vec3);

impl Dir3 {
    pub const X: Self = Self(Vec3::X);
    pub const Y: Self = Self(Vec3::Y);
    pub const Z: Self = Self(Vec3::Z);
    pub const NEG_X: Self = Self(Vec3::NEG_X);
    pub const NEG_Y: Self = Self(Vec3::NEG_Y);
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

    /// `value` as is; it must already be normalised (debug builds check).
    #[inline]
    pub fn new_unchecked(value: Vec3) -> Self {
        debug_assert!(
            (value.length_squared() - 1.0).abs() <= 2e-2,
            "Dir3::new_unchecked: the vector is not normalized"
        );
        Self(value)
    }

    #[inline]
    pub const fn as_vec3(&self) -> Vec3 {
        self.0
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
    pub fn new(normal_d: Vec4) -> Self {
        Self {
            normal_d: normal_d * normal_d.xyz().length_recip(),
        }
    }

    #[inline]
    pub fn normal(&self) -> Vec3A {
        Vec3A::from_vec4(self.normal_d)
    }

    #[inline]
    pub const fn normal_d(&self) -> Vec4 {
        self.normal_d
    }
}

/// A view's six half-spaces (left, right, top, bottom, near, far), facing inward.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewFrustum {
    pub half_spaces: [HalfSpace; 6],
}

impl ViewFrustum {
    pub const NEAR_PLANE_IDX: usize = 4;
    pub const FAR_PLANE_IDX: usize = 5;
    const INACTIVE_HALF_SPACE: Vec4 = Vec4::new(0.0, 0.0, 0.0, f32::INFINITY);

    /// The frustum of `clip_from_world` (planes from the matrix rows; the far plane is its `z = 0` clip plane).
    #[inline]
    pub fn from_clip_from_world(clip_from_world: &Mat4) -> Self {
        let mut frustum = Self::from_clip_from_world_no_far(clip_from_world);
        frustum.half_spaces[Self::FAR_PLANE_IDX] = HalfSpace::new(clip_from_world.row(2));
        frustum
    }

    /// The frustum of `clip_from_world` with the far plane `far` in front of the view (at `view_translation`
    /// looking away from `view_backward`).
    #[inline]
    pub fn from_clip_from_world_custom_far(
        clip_from_world: &Mat4,
        view_translation: &Vec3,
        view_backward: &Vec3,
        far: f32,
    ) -> Self {
        let mut frustum = Self::from_clip_from_world_no_far(clip_from_world);
        let far_center = *view_translation - far * *view_backward;
        frustum.half_spaces[Self::FAR_PLANE_IDX] =
            HalfSpace::new(view_backward.extend(-view_backward.dot(far_center)));
        frustum
    }

    // Gribb-Hartmann plane extraction from the rows of the clip matrix.
    fn from_clip_from_world_no_far(clip_from_world: &Mat4) -> Self {
        let row0 = clip_from_world.row(0);
        let row1 = clip_from_world.row(1);
        let row2 = clip_from_world.row(2);
        let row3 = clip_from_world.row(3);
        Self {
            half_spaces: [
                HalfSpace::new(row3 + row0),
                HalfSpace::new(row3 - row0),
                HalfSpace::new(row3 + row1),
                HalfSpace::new(row3 - row1),
                HalfSpace::new(row3 + row2),
                HalfSpace::new(Self::INACTIVE_HALF_SPACE),
            ],
        }
    }
}
