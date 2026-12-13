//! The gfx view: per-camera matrices, frustum and viewport, derived from the camera's world
//! transform and projection.
//!
//! The view uniform is a scalar-layout struct (explicit padding, `bytemuck::Pod`) that `anvil_view.slang` declares again;
//! `build.rs` checks the two agree.
//!
//! The world projection is reverse-Z perspective.
//!
//! Feature `skin-affine` stores a bone as the three rows of its affine transform ([`Bone`], 48 bytes) instead of a
//! `Mat4`; `anvil_mesh.slang` reads three rows per bone (define `ANVIL_SKIN_AFFINE`).

use anvil_ecs::component::Component;
use anvil_scene::math::{Mat4, Vec2, Vec4};

use super::gpu;

/// The light rig of a doll view (an offscreen camera's component): gamma-space colours in `xyz`, `dir` the
/// view-space direction to the light, `on` = 1 marks the view for the shaders (the default, all zero, is a world view).
#[repr(C)]
#[derive(Component, Copy, Clone, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DollRig {
    pub light: Vec4,
    pub sky: Vec4,
    pub ground: Vec4,
    pub dir: Vec4,
    pub on: f32,
    pub _pad: [f32; 3],
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ViewUniform {
    pub clip_from_world: Mat4,
    pub world_from_clip: Mat4,
    pub world_from_view: Mat4,
    pub view_from_world: Mat4,
    pub clip_from_view: Mat4,
    pub world_position: Vec4,
    pub viewport: Vec4,
    pub frustum: [Vec4; 6],
    pub rig: DollRig,
    pub exposure: f32,
    pub _pad: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct GfxView {
    pub uniform: ViewUniform,
    pub viewport_size: Vec2,
}

impl GfxView {
    /// `clip_from_view` is the projection; `world_from_view` the camera's world transform; `viewport` is
    /// `(x_origin, y_origin, width, height)` in physical pixels.
    pub fn new(
        world_from_view: Mat4,
        clip_from_view: Mat4,
        viewport: Vec4,
        exposure: f32,
        rig: DollRig,
    ) -> Self {
        let view_from_world = world_from_view.inverse();
        let clip_from_world = clip_from_view * view_from_world;
        // One inverse fewer than `clip_from_world.inverse()`; equal up to rounding (a few ulp).
        let world_from_clip = world_from_view * clip_from_view.inverse();
        let uniform = ViewUniform {
            clip_from_world,
            world_from_clip,
            world_from_view,
            view_from_world,
            clip_from_view,
            world_position: world_from_view.w_axis.truncate().extend(0.0),
            viewport,
            frustum: frustum_planes(clip_from_world),
            rig,
            exposure,
            _pad: [0.0; 3],
        };
        Self {
            uniform,
            viewport_size: Vec2::new(viewport.z, viewport.w),
        }
    }
}

fn frustum_planes(clip_from_world: Mat4) -> [Vec4; 6] {
    let m = clip_from_world;
    let row = |i: usize| Vec4::new(m.x_axis[i], m.y_axis[i], m.z_axis[i], m.w_axis[i]);
    let r0 = row(0);
    let r1 = row(1);
    let r2 = row(2);
    let r3 = row(3);
    // left, right, bottom, top, near, far (reverse-Z: near is z<=w, far is z>=0).
    let planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2, r2];
    planes.map(|p| {
        let n = p.truncate();
        let len = n.length();
        if len > 1e-8 { p / len } else { p }
    })
}

/// The shaders read `time` only.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Globals {
    pub time: f32,
    pub _pad: [f32; 3],
}

impl Globals {
    pub fn new(time: f32) -> Self {
        Self {
            time,
            _pad: [0.0; 3],
        }
    }
}

#[derive(Clone, Copy)]
pub struct ViewAddrs {
    pub view: u64,
    pub globals: u64,
}

impl ViewAddrs {
    pub fn push(arena: &mut gpu::FrameArena, view: &ViewUniform, globals: &Globals) -> Self {
        Self {
            view: arena.push(view),
            globals: arena.push(globals),
        }
    }
}

/// One bone of a palette: a `Mat4`, or with feature `skin-affine` the three rows of its affine transform (48 bytes;
/// the fourth row is implied (0, 0, 0, 1)). Palettes are written in this form where they are produced.
#[cfg(not(feature = "skin-affine"))]
pub type Bone = Mat4;
#[cfg(feature = "skin-affine")]
pub type Bone = [Vec4; 3];

/// The [`Bone`] form of an affine `m`.
#[cfg(not(feature = "skin-affine"))]
#[inline]
pub fn bone_of(m: Mat4) -> Bone {
    m
}
#[cfg(feature = "skin-affine")]
#[inline]
pub fn bone_of(m: Mat4) -> Bone {
    let t = m.transpose();
    [t.x_axis, t.y_axis, t.z_axis]
}

/// The matrix of a [`Bone`].
#[cfg(not(feature = "skin-affine"))]
#[inline]
pub fn bone_matrix(b: &Bone) -> Mat4 {
    *b
}
#[cfg(feature = "skin-affine")]
#[inline]
pub fn bone_matrix(b: &Bone) -> Mat4 {
    Mat4::from_cols(b[0], b[1], b[2], Vec4::new(0.0, 0.0, 0.0, 1.0)).transpose()
}

/// One draw's record in the frame arena: the vertex shader reads `draws[instance]`, the draw's `firstInstance`.
/// `bones` is the palette's address, `bone_count` [`Bone`]s (an unskinned draw: the default palette, `bone_count` 1).
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawData {
    pub world_from_local: Mat4,
    pub bones: u64,
    pub tag: u32,
    pub bone_count: u32,
}
