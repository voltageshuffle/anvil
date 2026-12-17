//! The camera: one perspective, reverse-Z, infinite-far projection looking along its transform's −Z.
//!
//! A [`Camera`] draws either the main window ([`RenderTarget::PrimaryWindow`]) or an [`Image`]
//! ([`RenderTarget::Image`], offscreen views) and is active or not; `order` sorts the image
//! views. Only the window camera keeps screen-space data here: [`ScenePlugin`](crate::ScenePlugin) mirrors the
//! window's size and scale into it and refreshes its aspect, `clip_from_view` and [`Frustum`] on change, which
//! is what [`ScreenProjection`] uses. An image camera's aspect is its owner's to set (the gfx layer derives the
//! matrices from the target's size); its [`Frustum`] still follows transform and projection.
//!
//! Screen-space queries go through a [`ScreenProjection`], a `Copy` value a system builds once per run with
//! [`Camera::screen_projection`] (both inverses happen there), so each query is one matrix product. It is not
//! stored on the camera: it is derived from the camera's [`GlobalTransform`], which may change after any read.
//! `world_to_ndc` multiplies by the folded `clip_from_view * view_from_world`, so it rounds like the frustum's
//! matrix, not like the two products applied in turn; rays keep the two steps (`view_from_clip`, then the
//! camera's affine).

use crate::color::Color;
use crate::math::{Affine3A, Dir3, Mat4, Ray3d, UVec2, Vec2, Vec3, ViewFrustum};
use anvil_ecs::prelude::*;
use anvil_platform::math::Precise as _;

use crate::assets::Handle;
use crate::image::Image;
use crate::primitives::Frustum;
use crate::transform::{GlobalTransform, Transform};
use crate::window::Window;

#[derive(Clone)]
pub struct Camera {
    pub is_active: bool,
    pub order: isize,
    /// What an image target is cleared to before drawing (default: transparent).
    pub clear_color: Color,
    /// The window camera's target, written by the plugin: physical pixels (zero until known) and scale factor.
    pub target_size: UVec2,
    pub target_scale: f32,
    /// The window camera's projection matrix at `target_size`, written by the plugin.
    pub clip_from_view: Mat4,
}
impl anvil_ecs::component::Component for Camera {
    fn register_required_components(
        _requiree: anvil_ecs::component::ComponentId,
        r: &mut anvil_ecs::component::RequiredComponentsRegistrator,
    ) {
        r.register_required::<Transform>(<Transform as ::core::default::Default>::default);
        r.register_required::<RenderTarget>(<RenderTarget as ::core::default::Default>::default);
        r.register_required::<Projection>(<Projection as ::core::default::Default>::default);
        r.register_required::<Frustum>(<Frustum as ::core::default::Default>::default);
        r.register_required::<CachedProjection>(
            <CachedProjection as ::core::default::Default>::default,
        );
    }
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            is_active: true,
            order: 0,
            clear_color: Color::NONE,
            target_size: UVec2::ZERO,
            target_scale: 1.0,
            clip_from_view: Mat4::ZERO,
        }
    }
}

/// A screen-space query that has no answer.
#[derive(Clone, Copy, Eq, PartialEq)]
pub enum ViewportConversionError {
    /// The target's size is not known yet.
    NoTargetSize,
    /// The point is outside the depth range, or the maths is degenerate.
    OutOfView,
}

impl Camera {
    pub fn physical_target_size(&self) -> Option<UVec2> {
        (self.target_size != UVec2::ZERO).then_some(self.target_size)
    }

    pub fn logical_target_size(&self) -> Option<Vec2> {
        self.physical_target_size()
            .map(|size| size.as_vec2() / self.target_scale)
    }

    /// The world ↔ screen mapping of this camera at `camera_transform`: one affine and one 4×4 inverse, so build
    /// it once per system run, outside any per-entity loop.
    #[inline]
    pub fn screen_projection(&self, camera_transform: &GlobalTransform) -> ScreenProjection {
        let world_from_view = camera_transform.affine();
        ScreenProjection {
            clip_from_world: self.clip_from_view * world_from_view.inverse(),
            view_from_clip: self.clip_from_view.inverse(),
            world_from_view,
            size: self.logical_target_size(),
        }
    }
}

/// A camera's world ↔ screen mapping at one transform, from [`Camera::screen_projection`]. An image camera's (zero
/// `clip_from_view`) maps every point to `None` / [`ViewportConversionError::NoTargetSize`].
#[derive(Clone, Copy)]
pub struct ScreenProjection {
    /// `clip_from_view * view_from_world`.
    clip_from_world: Mat4,
    /// `clip_from_view.inverse()`; NaN while `clip_from_view` is zero (then `size` is `None`).
    view_from_clip: Mat4,
    world_from_view: Affine3A,
    /// The logical target size; `None` until the window's size is known.
    size: Option<Vec2>,
}

impl ScreenProjection {
    /// The NDC position of a world point; `None` when the maths is degenerate.
    #[inline]
    pub fn world_to_ndc(&self, world_point: Vec3) -> Option<Vec3> {
        let ndc = self.clip_from_world.project_point3(world_point);
        (!ndc.is_nan()).then_some(ndc)
    }

    /// Logical window position (origin top-left) of a world point inside the depth range.
    #[inline]
    pub fn world_to_viewport(&self, world_position: Vec3) -> Result<Vec2, ViewportConversionError> {
        let size = self.size.ok_or(ViewportConversionError::NoTargetSize)?;
        let mut ndc = self
            .world_to_ndc(world_position)
            .ok_or(ViewportConversionError::OutOfView)?;
        if !(0.0..=1.0).contains(&ndc.z) {
            return Err(ViewportConversionError::OutOfView);
        }
        ndc.y = -ndc.y;
        Ok((ndc.truncate() + Vec2::ONE) / 2.0 * size)
    }

    /// The world ray under a logical window position (origin top-left).
    #[inline]
    pub fn viewport_to_world(
        &self,
        viewport_position: Vec2,
    ) -> Result<Ray3d, ViewportConversionError> {
        let size = self.size.ok_or(ViewportConversionError::NoTargetSize)?;
        let mut ndc = viewport_position / size * 2.0 - Vec2::ONE;
        ndc.y = -ndc.y;
        // Reverse Z: depth 1 is the near plane; 0 is NaN, so the far point sits at epsilon.
        let near = self.view_from_clip.project_point3(ndc.extend(1.0));
        let far = self.view_from_clip.project_point3(ndc.extend(f32::EPSILON));
        let direction = Dir3::new(self.world_from_view.transform_vector3(far - near))
            .ok()
            .ok_or(ViewportConversionError::OutOfView)?;
        Ok(Ray3d {
            origin: self.world_from_view.transform_point3(near),
            direction,
        })
    }
}

/// Where a [`Camera`] draws.
#[derive(Clone, Default, Eq, PartialEq)]
pub enum RenderTarget {
    #[default]
    PrimaryWindow,
    Image(Handle<Image>),
}
anvil_ecs::components!(RenderTarget);

/// The camera's perspective: vertical field of view (radians), aspect (width / height) and the near plane;
/// the matrix is reverse-Z with an infinite far plane, `far` bounds only the [`Frustum`] and the shadows.
#[derive(Clone, Copy, PartialEq)]
pub struct Projection {
    pub fov: f32,
    pub aspect_ratio: f32,
    pub near: f32,
    pub far: f32,
}
anvil_ecs::components!(Projection);

impl Default for Projection {
    fn default() -> Self {
        Self {
            fov: core::f32::consts::FRAC_PI_4,
            aspect_ratio: 1.0,
            near: 0.1,
            far: 1000.0,
        }
    }
}

impl Projection {
    /// The reverse-Z, infinite-far, right-handed, Y-up, zero-to-one-depth projection
    /// ([`Mat4::perspective_infinite_reverse_rh`]).
    pub fn get_clip_from_view(&self) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(self.fov, self.aspect_ratio, self.near)
    }

    /// Fits the aspect to a `width` × `height` target (positive sizes only).
    pub fn update(&mut self, width: f32, height: f32) {
        self.aspect_ratio = width / height;
    }
}

/// The projection matrix of the camera's [`Projection`], rebuilt only when `fov`, `aspect_ratio` or `near` change
/// (`far` is not part of it).
#[derive(Default)]
pub(crate) struct CachedProjection {
    key: Option<[f32; 3]>,
    clip_from_view: Mat4,
}
anvil_ecs::components!(CachedProjection);

fn cached_clip(cache: &mut Mut<'_, CachedProjection>, projection: &Projection) -> Mat4 {
    let key = [projection.fov, projection.aspect_ratio, projection.near];
    if cache.key != Some(key) {
        let cache = &mut **cache;
        cache.key = Some(key);
        cache.clip_from_view = projection.get_clip_from_view();
    }
    cache.clip_from_view
}

pub(crate) fn frustum_from_cached_clip(
    clip_from_view: Mat4,
    camera_transform: &GlobalTransform,
    far: f32,
) -> Frustum {
    let clip_from_world = clip_from_view * camera_transform.affine().inverse();
    Frustum(ViewFrustum::from_clip_from_world_custom_far(
        &clip_from_world,
        far,
    ))
}

/// An image camera's exposure; a marker view may use it with `ev100` 0.
#[derive(Clone, Copy, PartialEq)]
pub struct Exposure {
    pub ev100: f32,
}
anvil_ecs::components!(Exposure);

impl Exposure {
    pub fn exposure(&self) -> f32 {
        (-self.ev100).exp2_precise() / 1.2
    }
}

/// Mirrors the primary window's size and scale into the window cameras and refits their projection.
pub(crate) fn update_window_cameras(
    window: Option<Res<Window>>,
    mut cameras: Query<(
        &mut Camera,
        &mut Projection,
        &RenderTarget,
        &mut CachedProjection,
    )>,
) {
    let Some(window) = window else {
        return;
    };
    let (size, scale) = (window.physical_size(), window.scale_factor());
    if size.x == 0 || size.y == 0 {
        return;
    }
    let logical = size.as_vec2() / scale;
    let aspect = logical.x / logical.y;
    for (mut camera, mut projection, target, mut cache) in &mut cameras {
        if *target != RenderTarget::PrimaryWindow {
            continue;
        }
        if projection.aspect_ratio != aspect {
            projection.update(logical.x, logical.y);
        }
        let clip = cached_clip(&mut cache, &projection);
        if camera.target_size != size
            || camera.target_scale != scale
            || camera.clip_from_view != clip
        {
            camera.target_size = size;
            camera.target_scale = scale;
            camera.clip_from_view = clip;
        }
    }
}

/// Recomputes the [`Frustum`] of every camera whose transform or projection changed.
pub(crate) fn update_frusta(
    mut cameras: Query<
        (
            &GlobalTransform,
            &Projection,
            &mut Frustum,
            &mut CachedProjection,
        ),
        Or<(Changed<GlobalTransform>, Changed<Projection>)>,
    >,
) {
    for (transform, projection, mut frustum, mut cache) in &mut cameras {
        *frustum = frustum_from_cached_clip(
            cached_clip(&mut cache, projection),
            transform,
            projection.far,
        );
    }
}
