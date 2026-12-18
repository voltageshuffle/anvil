//! Culling volumes: the entity-local [`Aabb`] and the camera's six-plane [`Frustum`].
//!
//! Boxes are centre + half-extents in `Vec3A` (the SIMD lanes the plane tests use). Frusta are the
//! reverse-Z, infinite-far perspective ones the cameras build ([`crate::camera::Projection`]); the plane
//! tests treat the near and far planes as optional.

use crate::math::ViewFrustum;
use crate::math::{Affine3A, Vec3, Vec3A};

/// An axis-aligned box in an entity's local space: the culling volume of a mesh (derived by
/// [`crate::ScenePlugin`] from its positions unless the entity carries its own).
#[derive(Clone, Copy, Default, PartialEq)]
pub struct Aabb {
    pub center: Vec3A,
    pub half_extents: Vec3A,
}
impl anvil_ecs::component::Component for Aabb {
    const HAS_SUMMARY_TICK: bool = true;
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

    /// The box of `positions` (`None` when empty), eight vertices per step: 24 floats are three 8-lane
    /// registers whose lane `k` always holds coordinate `(8m + k) % 3`, so the min / max need no shuffles.
    /// NaN coordinates are ignored where they would otherwise poison the box (`minps` / `maxps` keep the
    /// accumulator); an all-NaN mesh gives an infinite box.
    pub fn from_positions(positions: &[[f32; 3]]) -> Option<Self> {
        use anvil_platform::arch::{_mm256_loadu_ps, _mm256_set1_ps, _mm256_storeu_ps};
        use anvil_platform::simd::{max_ps256, min_ps256};
        if positions.is_empty() {
            return None;
        }
        let (chunks, rest) = positions.as_chunks::<8>();
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        if !chunks.is_empty() {
            let mut lanes_lo = [0.0f32; 24];
            let mut lanes_hi = [0.0f32; 24];
            // SAFETY: AVX2 is the build's baseline; every chunk is 24 contiguous `f32`s (3 × 8 lanes) and the
            // accumulator arrays are 24 `f32`s.
            unsafe {
                let inf = _mm256_set1_ps(f32::INFINITY);
                let (mut lo0, mut lo1, mut lo2) = (inf, inf, inf);
                let ninf = _mm256_set1_ps(f32::NEG_INFINITY);
                let (mut hi0, mut hi1, mut hi2) = (ninf, ninf, ninf);
                for chunk in chunks {
                    let p = chunk.as_ptr().cast::<f32>();
                    let (a, b, c) = (
                        _mm256_loadu_ps(p),
                        _mm256_loadu_ps(p.add(8)),
                        _mm256_loadu_ps(p.add(16)),
                    );
                    lo0 = min_ps256(a, lo0);
                    lo1 = min_ps256(b, lo1);
                    lo2 = min_ps256(c, lo2);
                    hi0 = max_ps256(a, hi0);
                    hi1 = max_ps256(b, hi1);
                    hi2 = max_ps256(c, hi2);
                }
                let (l, h) = (lanes_lo.as_mut_ptr(), lanes_hi.as_mut_ptr());
                _mm256_storeu_ps(l, lo0);
                _mm256_storeu_ps(l.add(8), lo1);
                _mm256_storeu_ps(l.add(16), lo2);
                _mm256_storeu_ps(h, hi0);
                _mm256_storeu_ps(h.add(8), hi1);
                _mm256_storeu_ps(h.add(16), hi2);
            }
            for k in 0..24 {
                lo[k % 3] = lo[k % 3].min(lanes_lo[k]);
                hi[k % 3] = hi[k % 3].max(lanes_hi[k]);
            }
        }
        for p in rest {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        Some(Self::from_min_max(
            Vec3::from_array(lo),
            Vec3::from_array(hi),
        ))
    }

    #[inline]
    pub fn min(&self) -> Vec3A {
        self.center - self.half_extents
    }

    #[inline]
    pub fn max(&self) -> Vec3A {
        self.center + self.half_extents
    }
}

/// A view's six half-spaces (left, right, top, bottom, near, far); the planes face inward.
/// Cameras carry one, kept by [`crate::ScenePlugin`].
#[derive(Clone, Copy, Default)]
pub struct Frustum(pub ViewFrustum);
anvil_ecs::components!(Frustum);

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
    /// Where the oriented box `aabb` placed by `world_from_local` lies, `margin` deciding contained
    /// ([`ViewFrustum::classify_obb`]).
    #[inline]
    pub fn classify_obb(
        &self,
        aabb: &Aabb,
        world_from_local: &Affine3A,
        margin: f32,
        intersect_near: bool,
        intersect_far: bool,
    ) -> crate::math::ObbClass {
        self.0.classify_obb(
            world_from_local,
            aabb.center,
            aabb.half_extents,
            margin,
            intersect_near,
            intersect_far,
        )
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
        self.0.intersects_obb(
            world_from_local,
            aabb.center,
            aabb.half_extents,
            intersect_near,
            intersect_far,
        )
    }
}
