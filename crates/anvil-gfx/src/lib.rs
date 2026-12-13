//! The engine's generic Vulkan render infrastructure: device, buffers, textures, meshes, pipelines, the view and
//! material data, the compiled shader table and the quad UI (layout, batching, draw pass). Vulkan is
//! the only backend; Linux and Windows are the only targets. [`gpu`] is the thin Vulkan layer over `anvil-vk`; shaders
//! are Slang, compiled to SPIR-V by `build.rs` (`shader` only looks the variants up), so no shader compiler runs at
//! startup. A game crate adds its own drawers and shaders over this crate (its `build.rs` imports this crate's shader
//! library modules from the directory this crate publishes as `DEP_ANVIL_GFX_SHADERS`).
//!
//! # Design
//! - **One world.** There is no render sub-app or extract schedule: the frame is a main-world system that reads the
//!   gameplay components directly.
//! - **Bindless, device addresses, push constants** (see [`gpu`]). Per-frame data (views, globals, per-draw records,
//!   UI vertices) goes in the frame's bump arena (`frame.arena`); material records are persistent buffers. Each Rust
//!   mirror of a shader struct is checked against slangc's reflection at build time.
//! - **Gamma-space end to end:** every texture uploads UNORM and is sampled raw; blending happens on gamma values;
//!   the swapchain is UNORM too. There is no sRGB decode or encode anywhere.
//! - **Reverse Z.** Depth bias and winding follow it (a positive bias moves toward the camera).
//!
//! # Contracts
//! - `Image` is CPU-authoritative and re-uploadable per frame (video frames, procedural images);
//!   GPU-only targets (no CPU data) are created once.
//! - `DollRig`, `Visibility` (Hidden = not drawn), `NoFrustumCulling`.
//!
//! Features (none on by default): `ui` (the quad UI and its shader), `gputime` (GPU timestamps), and the window
//! system surfaces `wayland` / `x11` (Linux; forwarded to `anvil-window`). The rest switch an algorithm or a layout
//! at compile time: `frames3` runs three frames in flight instead of two (`gpu::FRAMES`; more CPU run-ahead and
//! latency, fewer CPU stalls); `upload-rebar` writes `create_buffer_init` data straight into host-visible
//! device-local memory where the device has a resizable BAR or unified memory (no staging copy or barrier; staged
//! otherwise); `sync-timeline` tracks frame completion with one device timeline semaphore instead of a fence per
//! frame slot (needs `timelineSemaphore`); `packed-vertex` shrinks the mesh vertex stream from 68 to 56 bytes
//! (10-bit snorm normal and tangent, 8-bit unorm skin weights; `mesh`); `skin-affine` stores a bone as a 3x4 affine
//! matrix, 48 instead of 64 bytes (`view::Bone`, shader define `ANVIL_SKIN_AFFINE`).
#![no_std]
extern crate alloc;

/// The ECS and scene surface the UI layer uses.
pub mod prelude {
    pub use anvil_app::{EntityPut, InitDefault};
    pub use anvil_appcore::prelude::*;
    pub use anvil_base::prelude::*;
    pub use anvil_ecs::prelude::*;
    pub use anvil_platform::math::Float as _;
    pub use anvil_scene::color::{Color, LinearRgba, Srgba};
    pub use anvil_scene::math::prelude::*;
    pub use anvil_scene::prelude::*;
    pub use anvil_scene::transform::prelude::*;
    pub use anvil_scene::window::Window;
    pub use anvil_utils::prelude::*;
    pub use log::{debug, error, info, warn};
}

pub mod buffer;
pub mod gpu;
#[cfg(feature = "gputime")]
pub mod gputime;
pub mod material;
pub mod mesh;
mod pack;
pub mod pipeline;
pub mod shader;
pub mod texture;
#[cfg(feature = "ui")]
pub mod ui;
#[cfg(feature = "ui")]
pub mod ui_draw;
pub mod view;
