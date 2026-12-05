//! Culling volumes: the entity-local [`Aabb`], a world [`Sphere`] and the camera's six-plane
//! [`Frustum`].
//!
//! Boxes are centre + half-extents in `Vec3A` (the SIMD lanes the plane tests use). Frusta are the
//! reverse-Z, infinite-far perspective ones the cameras build ([`crate::camera::Projection`]) or the
//! gfx views derive from a clip matrix; the plane tests treat the far plane as optional.

use crate::math::ViewFrustum;
use crate::math::{Affine3A, Mat3A, Vec3, Vec3A};
use anvil_ecs::component::Component;

/// An axis-aligned box in an entity's local space: the culling volume of a mesh (derived by
/// [`crate::ScenePlugin`] from its positions unless the entity carries its own).
#[derive(Component, Clone, Copy, Debug, Default, PartialEq)]
pub struct Aabb {
    pub center: Vec3A,
    pub half_extents: Vec3A,
}

impl Aabb {
    #[inline]
    pub fn from_min_max(minimum: Vec3, maximum: Vec3) -> Self {
        let minimum = Vec3A::from(minimum);
        let maximum = Vec3A::from(maximum);
        Self {
            center: 0.5 * (maximum + minimum),
            half_extents: 0.5 * (maximum - minimum),
        }
    }

    pub fn enclosing(points: impl IntoIterator<Item = Vec3>) -> Option<Self> {
        let mut points = points.into_iter();
        let mut min = points.next()?;
        let mut max = min;
        for p in points {
            min = min.min(p);
            max = max.max(p);
        }
        Some(Self::from_min_max(min, max))
    }

    #[inline]
    pub fn min(&self) -> Vec3A {
        self.center - self.half_extents
    }

    #[inline]
    pub fn max(&self) -> Vec3A {
        self.center + self.half_extents
    }

    /// The radius of the box's shadow on the unit `p_normal` once the box is placed by `world_from_local`.
    #[inline]
    pub fn relative_radius(&self, p_normal: &Vec3A, world_from_local: &Mat3A) -> f32 {
        Vec3A::new(
            p_normal.dot(world_from_local.x_axis),
            p_normal.dot(world_from_local.y_axis),
            p_normal.dot(world_from_local.z_axis),
        )
        .abs()
        .dot(self.half_extents)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Sphere {
    pub center: Vec3A,
    pub radius: f32,
}

/// A view's six half-spaces (left, right, top, bottom, near, far); the planes face inward.
/// Cameras carry one, kept by [`crate::ScenePlugin`].
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct Frustum(pub ViewFrustum);

impl core::ops::Deref for Frustum {
    type Target = ViewFrustum;
    #[inline]
    fn deref(&self) -> &ViewFrustum {
        &self.0
    }
}

impl core::ops::DerefMut for Frustum {
    #[inline]
    fn deref_mut(&mut self) -> &mut ViewFrustum {
        &mut self.0
    }
}

impl Frustum {
    /// Whether `sphere` is inside or touches the planes up to near (`intersect_far`: up to far).
    #[inline]
    pub fn intersects_sphere(&self, sphere: &Sphere, intersect_far: bool) -> bool {
        let centre = sphere.center.extend(1.0);
        let last = if intersect_far {
            ViewFrustum::FAR_PLANE_IDX
        } else {
            ViewFrustum::NEAR_PLANE_IDX
        };
        !self.half_spaces[..=last]
            .iter()
            .any(|h| h.normal_d().dot(centre) + sphere.radius <= 0.0)
    }

    /// Whether the oriented box `aabb` placed by `world_from_local` is inside or touches the planes;
    /// the near and far planes only count when asked for.
    #[inline]
    pub fn intersects_obb(
        &self,
        aabb: &Aabb,
        world_from_local: &Affine3A,
        intersect_near: bool,
        intersect_far: bool,
    ) -> bool {
        let centre = world_from_local.transform_point3a(aabb.center).extend(1.0);
        for (idx, half_space) in self.half_spaces.iter().enumerate() {
            if (idx == ViewFrustum::NEAR_PLANE_IDX && !intersect_near)
                || (idx == ViewFrustum::FAR_PLANE_IDX && !intersect_far)
            {
                continue;
            }
            let reach = aabb.relative_radius(&half_space.normal(), &world_from_local.matrix3);
            if half_space.normal_d().dot(centre) + reach <= 0.0 {
                return false;
            }
        }
        true
    }
}
