//! The thin Vulkan 1.3 layer under the drawers, over `anvil-vk`, `anvil-platform` and `anvil-window::RawWindow`, nothing else
//! (no ash, no allocator crate, no std). It is Vulkan's own model, not a portable facade: pipeline state is
//! `anvil_vk` values ([`vk`]), shaders see one bindless set, buffers by device address and one push-constant range.
//!
//! # API
//! - [`create`] opens the loader, makes the instance, the window surface and the device, and returns the
//!   [`Device`] and the [`Surface`]. [`enumerate_adapters`] lists the Vulkan adapters (Options → Video).
//! - [`Device`] (`Copy`: the one device of the process; the [`Surface`] destroys it when dropped) creates resources and
//!   queues uploads: [`Device::write_buffer`], [`Device::write_texture_data`], [`Device::create_buffer_init`],
//!   [`Device::create_texture_with_data`]. The writes of a frame land before any of its commands, in call order.
//! - Resources ([`Buffer`], [`Texture`], [`TextureView`], [`RenderPipeline`], [`ComputePipeline`]) are `Copy` indices
//!   into device-owned tables (see `resources`); a view belongs to its texture. [`Device::destroy_buffer`],
//!   [`Device::destroy_texture`], [`Device::destroy_pipeline`] and [`Device::destroy_compute_pipeline`] defer the
//!   Vulkan destroy until the frames that may use the resource completed
//!   (the graveyard); the accessors (`Device::buffer_address`, `Device::view_index`, ...) read the tables.
//! - A frame: `let mut frame = surface.begin_frame()?;` record into `frame.encoder`
//!   ([`CommandEncoder::begin_rendering`], copies, timestamps) with the frame's data in `frame.arena`
//!   ([`FrameArena`]), then `surface.end_frame(frame)`. Readback: [`CommandEncoder::copy_texture_to_buffer`] into a
//!   `MAP_READ` buffer, `surface.end_frame`, `surface.wait_last_frame()`, then [`Device::buffer_mapped`].
//!   [`Surface::resize`] must be called once before the first frame on platforms where the surface does not fix
//!   its own extent (Wayland).
//! - Compute and indirect drawing: [`Device::create_compute_pipeline`], then on the encoder, outside a pass,
//!   [`CommandEncoder::set_compute_pipeline`], [`CommandEncoder::push`], [`CommandEncoder::dispatch`] and
//!   [`CommandEncoder::dispatch_indirect`]; inside a pass [`RenderPass::draw_indexed_indirect`] and
//!   [`RenderPass::draw_indexed_indirect_count`] (the device has `multiDrawIndirect`, `drawIndirectFirstInstance`
//!   and `drawIndirectCount`). Buffers a shader writes have `STORAGE` usage, argument buffers `INDIRECT`; the caller
//!   orders them with [`CommandEncoder::fill_buffer`] and [`CommandEncoder::buffer_barrier`] ([`BufferUse`]; a
//!   compute-written `MAP_READ` buffer needs a barrier to [`BufferUse::HOST_READ`] before the host reads it).
//!
//! # Binding contract (shared with the Slang shaders, see `bindless`)
//! - **One pipeline layout** for every pipeline: set 0 is the global bindless set (sampled-image arrays for 2D, 2D-array
//!   and cube views, an immutable table of 33 samplers) and one 128-byte push-constant range for the vertex,
//!   fragment and compute stages. A [`TextureView`] with a `TEXTURE_BINDING` texture owns a slot in its array
//!   ([`Device::view_index`]); the slot is written when the view is created and freed with its texture through the
//!   graveyard. The set is bound once per command buffer, again only after a pass of secondaries. A sampler is an index
//!   ([`sampler_index`], [`SAMPLER_LINEAR_CLAMP`]).
//! - **Buffers are read by device address** ([`Device::buffer_address`], [`ArenaRange::address`]): every buffer has
//!   `SHADER_DEVICE_ADDRESS` and its memory is allocated with the address flag. There are no buffer descriptors.
//!   Vertex and index buffers stay fixed-function bindings ([`BufferRange`]).
//! - **Scalar block layout**, column-major matrices, no robustness features: shaders carry no bounds clamps except on
//!   indices that come from files.
//! - The device requires Vulkan 1.3 (dynamic rendering, synchronization2, `shaderDemoteToHelperInvocation`,
//!   `samplerAnisotropy`, `textureCompressionBC`) and the 1.2 descriptor-indexing and buffer-device-address features;
//!   see `device`.
// FFI layer: each call's contract is the Vulkan spec, and the Vulkan structs are zeroed `Default`s (with `s_type` set)
// that the code fills field by field, pointers included.
#![allow(
    clippy::field_reassign_with_default,
    reason = "Vulkan structs are zeroed defaults filled field by field"
)]

mod arena;
mod barriers;
mod bindless;
mod conv;
mod device;
mod encoder;
mod frame;
mod loader;
mod memory;
mod pipeline;
mod resources;
mod types;
mod upload;

pub use anvil_vk as vk;
pub use arena::{ArenaRange, FrameArena, StreamBuffer};
pub use bindless::{PUSH_BYTES, SAMPLER_LINEAR_CLAMP, sampler_index};
pub use device::{Device, create};
pub use encoder::{CommandEncoder, RenderPass, Secondary, SecondaryPass};
pub use frame::{FRAMES, Frame, Surface};
pub use loader::{AdapterInfo, AdapterKind, InitError, enumerate_adapters};
pub use resources::*;
pub use types::*;
