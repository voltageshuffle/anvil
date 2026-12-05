//! The gfx view: per-camera matrices, frustum and viewport, derived from the camera's world
//! transform and projection.
//!
//! The view uniform is a scalar-layout struct (explicit padding, `bytemuck::Pod`) that `anvil_view.slang` declares again;
//! `build.rs` checks the two agree.
//!
//! The world projection is reverse-Z perspective. An offscreen view's light rig rides in `color_grading`
//! (gain = light colour, lift = sky, gamma = ground, contrast = direction to the light).

use anvil_scene::math::{Mat4, Vec2, Vec3, Vec4};

use super::gpu;

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ColorGradingUniform {
    pub balance: [Vec4; 3],
    pub saturation: Vec4,
    pub contrast: Vec4,
    pub gamma: Vec4,
    pub gain: Vec4,
    pub lift: Vec4,
    pub midtone_range: Vec2,
    pub exposure: f32,
    pub hue: f32,
    pub post_saturation: f32,
    pub _pad: [f32; 3],
}

impl Default for ColorGradingUniform {
    fn default() -> Self {
        Self {
            balance: [
                Vec4::new(1.0, 0.0, 0.0, 0.0),
                Vec4::new(0.0, 1.0, 0.0, 0.0),
                Vec4::new(0.0, 0.0, 1.0, 0.0),
            ],
            saturation: Vec4::ONE,
            contrast: Vec4::ONE,
            gamma: Vec4::ONE,
            gain: Vec4::ONE,
            lift: Vec4::ZERO,
            midtone_range: Vec2::new(0.2, 0.7),
            exposure: 0.0,
            hue: 0.0,
            post_saturation: 1.0,
            _pad: [0.0; 3],
        }
    }
}

impl ColorGradingUniform {
    pub fn from_parts(
        saturation: Vec3,
        contrast: Vec3,
        gamma: Vec3,
        gain: Vec3,
        lift: Vec3,
        midtone_range: Vec2,
        exposure: f32,
        hue: f32,
        post_saturation: f32,
    ) -> Self {
        Self {
            balance: Self::default().balance,
            saturation: saturation.extend(0.0),
            contrast: contrast.extend(0.0),
            gamma: gamma.extend(0.0),
            gain: gain.extend(0.0),
            lift: lift.extend(0.0),
            midtone_range,
            exposure,
            hue,
            post_saturation,
            _pad: [0.0; 3],
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ViewUniform {
    pub clip_from_world: Mat4,
    pub unjittered_clip_from_world: Mat4,
    pub world_from_clip: Mat4,
    pub world_from_view: Mat4,
    pub view_from_world: Mat4,
    pub clip_from_view: Mat4,
    pub view_from_clip: Mat4,
    pub world_position: Vec4,
    pub viewport: Vec4,
    pub main_pass_viewport: Vec4,
    pub frustum: [Vec4; 6],
    pub lod_view_world_position: Vec4,
    pub color_grading: ColorGradingUniform,
    pub exposure: f32,
    pub mip_bias: f32,
    pub frame_count: u32,
    pub _pad: u32,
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
        color_grading: ColorGradingUniform,
        frame_count: u32,
    ) -> Self {
        let view_from_world = world_from_view.inverse();
        let clip_from_world = clip_from_view * view_from_world;
        // One inverse fewer than `clip_from_world.inverse()`; equal up to rounding (a few ulp).
        let view_from_clip = clip_from_view.inverse();
        let world_from_clip = world_from_view * view_from_clip;
        let world_position = world_from_view.w_axis.truncate();
        let frustum = frustum_planes(clip_from_world);
        let uniform = ViewUniform {
            clip_from_world,
            unjittered_clip_from_world: clip_from_world,
            world_from_clip,
            world_from_view,
            view_from_world,
            clip_from_view,
            view_from_clip,
            world_position: world_position.extend(exposure),
            viewport,
            main_pass_viewport: viewport,
            frustum,
            lod_view_world_position: world_position.extend(0.0),
            color_grading,
            exposure,
            mip_bias: 0.0,
            frame_count,
            _pad: 0,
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

#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Globals {
    pub time: f32,
    pub delta_time: f32,
    pub frame_count: u32,
    pub _pad: u32,
}

impl Globals {
    /// The shaders read `time` only; `delta_time` is the nominal 60 Hz step.
    pub fn new(time: f32, frame_count: u32) -> Self {
        Self {
            time,
            delta_time: 0.016,
            frame_count,
            _pad: 0,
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

/// One draw's record in the frame arena: the vertex shader reads `draws[instance]`, the draw's `firstInstance`.
/// `bones` is the palette's address (an unskinned draw: the default palette, `bone_count` 1).
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DrawData {
    pub world_from_local: Mat4,
    pub bones: u64,
    pub tag: u32,
    pub bone_count: u32,
}
