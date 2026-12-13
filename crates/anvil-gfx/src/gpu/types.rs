//! Descriptor structs of the gpu layer. Pipeline state is Vulkan's own (`anvil_vk` enums, re-exported as
//! [`super::vk`]); what stays ours are the few structs that group it, and the pass / texture / buffer descriptors.

use core::ops::{BitAnd, BitOr, BitOrAssign};

pub use anvil_scene::image::{TextureFormat, TextureUsages, TextureViewDimension};

use anvil_vk as vk;

use super::resources::{Texture, TextureView};

pub type BufferAddress = u64;

/// Declares a flag-set newtype with `empty`, `contains`, `|`, `|=` and `&`.
macro_rules! flag_set {
    ($(#[$meta:meta])* $name:ident($bits:ty) { $($(#[$cmeta:meta])* $c:ident = $v:expr;)* }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        pub struct $name($bits);
        impl $name {
            $($(#[$cmeta])* pub const $c: Self = Self($v);)*
            pub const fn empty() -> Self {
                Self(0)
            }
            pub const fn bits(self) -> $bits {
                self.0
            }
            pub const fn is_empty(self) -> bool {
                self.0 == 0
            }
            pub const fn contains(self, other: Self) -> bool {
                self.0 & other.0 == other.0
            }
            pub const fn intersects(self, other: Self) -> bool {
                self.0 & other.0 != 0
            }
        }
        impl BitOr for $name {
            type Output = Self;
            fn bitor(self, rhs: Self) -> Self {
                Self(self.0 | rhs.0)
            }
        }
        impl BitOrAssign for $name {
            fn bitor_assign(&mut self, rhs: Self) {
                self.0 |= rhs.0;
            }
        }
        impl BitAnd for $name {
            type Output = Self;
            fn bitand(self, rhs: Self) -> Self {
                Self(self.0 & rhs.0)
            }
        }
    };
}

flag_set! {
    /// What a buffer may be used for. `MAP_READ` buffers are host-visible (readback, see [`super::Buffer::mapped`]);
    /// every other buffer is device-local, written through the upload path and read by shaders through its device
    /// address (every buffer has `SHADER_DEVICE_ADDRESS`). `STORAGE` marks a buffer shaders write through its
    /// address (compute); `INDIRECT` one that holds draw or dispatch arguments. `COPY_DST` also allows
    /// [`super::CommandEncoder::fill_buffer`].
    BufferUsages(u32) {
        COPY_SRC = 1;
        COPY_DST = 2;
        VERTEX = 16;
        INDEX = 32;
        MAP_READ = 64;
        STORAGE = 128;
        INDIRECT = 256;
    }
}

flag_set! {
    /// How a buffer is accessed by the commands on one side of [`super::CommandEncoder::buffer_barrier`]: the
    /// stages and accesses the barrier waits for (`from`) or makes the data visible to (`to`). Several may be
    /// combined on either side.
    BufferUse(u8) {
        /// [`super::CommandEncoder::fill_buffer`] or a copy into the buffer.
        TRANSFER_WRITE = 1;
        /// A compute shader writes the buffer through its address.
        COMPUTE_WRITE = 2;
        /// A compute shader reads the buffer through its address.
        COMPUTE_READ = 4;
        /// Draw or dispatch arguments (and the count of an indirect-count draw).
        INDIRECT_READ = 8;
        /// A vertex or fragment shader reads the buffer through its address.
        SHADER_READ = 16;
        /// The host reads a `MAP_READ` buffer ([`super::Device::buffer_mapped`]) after the frame's fence; a `to`
        /// side only.
        HOST_READ = 32;
    }
}

flag_set! {
    ColorWrites(u8) {
        RED = 1;
        GREEN = 2;
        BLUE = 4;
        ALPHA = 8;
        ALL = 15;
    }
}

// ---- resources ----

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Extent3d {
    pub width: u32,
    pub height: u32,
    pub depth_or_array_layers: u32,
}

impl Default for Extent3d {
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        }
    }
}

pub struct BufferDescriptor<'a> {
    pub label: Option<&'a str>,
    pub size: BufferAddress,
    pub usage: BufferUsages,
}

/// A buffer created with its contents (queued like [`super::Device::write_buffer`]). The buffer's size is
/// `contents.len()` rounded up to 4.
pub struct BufferInitDescriptor<'a> {
    pub label: Option<&'a str>,
    pub contents: &'a [u8],
    pub usage: BufferUsages,
}

pub struct TextureDescriptor<'a> {
    pub label: Option<&'a str>,
    pub size: Extent3d,
    pub mip_level_count: u32,
    pub format: TextureFormat,
    pub usage: TextureUsages,
}

#[derive(Clone, Default)]
pub struct TextureViewDescriptor<'a> {
    pub label: Option<&'a str>,
    pub dimension: Option<TextureViewDimension>,
    pub base_mip_level: u32,
    pub mip_level_count: Option<u32>,
    pub base_array_layer: u32,
    pub array_layer_count: Option<u32>,
}

// ---- pipelines ----

#[derive(Clone, Copy)]
pub struct VertexAttribute {
    pub format: vk::Format,
    pub offset: BufferAddress,
    pub shader_location: u32,
}

#[derive(Clone)]
pub struct VertexBufferLayout<'a> {
    pub array_stride: BufferAddress,
    pub step_mode: vk::VertexInputRate,
    pub attributes: &'a [VertexAttribute],
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendComponent {
    pub src_factor: vk::BlendFactor,
    pub dst_factor: vk::BlendFactor,
    pub operation: vk::BlendOp,
}

impl BlendComponent {
    pub const REPLACE: Self = Self {
        src_factor: vk::BlendFactor::ONE,
        dst_factor: vk::BlendFactor::ZERO,
        operation: vk::BlendOp::ADD,
    };
    pub const OVER: Self = Self {
        src_factor: vk::BlendFactor::ONE,
        dst_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
        operation: vk::BlendOp::ADD,
    };
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlendState {
    pub color: BlendComponent,
    pub alpha: BlendComponent,
}

impl BlendState {
    pub const REPLACE: Self = Self {
        color: BlendComponent::REPLACE,
        alpha: BlendComponent::REPLACE,
    };
    pub const ALPHA_BLENDING: Self = Self {
        color: BlendComponent {
            src_factor: vk::BlendFactor::SRC_ALPHA,
            dst_factor: vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
            operation: vk::BlendOp::ADD,
        },
        alpha: BlendComponent::OVER,
    };
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ColorTargetState {
    pub format: TextureFormat,
    pub blend: Option<BlendState>,
    pub write_mask: ColorWrites,
}

#[derive(Clone, Copy, PartialEq, Default)]
pub struct DepthBiasState {
    pub constant: i32,
    pub slope_scale: f32,
    pub clamp: f32,
}

#[derive(Clone, Copy, PartialEq)]
pub struct DepthStencilState {
    pub format: TextureFormat,
    pub depth_write_enabled: bool,
    pub depth_compare: vk::CompareOp,
    pub bias: DepthBiasState,
}

/// The rasterizer's primitive assembly: the topology, which faces are culled and which winding is front.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct PrimitiveState {
    pub topology: vk::PrimitiveTopology,
    pub cull_mode: vk::CullModeFlags,
    pub front_face: vk::FrontFace,
}

impl Default for PrimitiveState {
    fn default() -> Self {
        Self {
            topology: vk::PrimitiveTopology::TRIANGLE_LIST,
            cull_mode: vk::CullModeFlags::NONE,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
        }
    }
}

pub struct RenderPipelineDescriptor<'a> {
    pub label: Option<&'a str>,
    /// The shader module both stages come from (one `VkShaderModule` per table entry, shared by its pipelines).
    pub shader: &'a crate::shader::Shader,
    pub vertex_entry: &'a str,
    pub fragment_entry: Option<&'a str>,
    pub vertex_buffers: &'a [VertexBufferLayout<'a>],
    /// The colour attachment formats (a `None` slot is an unused attachment). Every target shares the first
    /// target's blend state and write mask (`independentBlend` is off).
    pub targets: &'a [Option<ColorTargetState>],
    pub depth_stencil: Option<DepthStencilState>,
    pub primitive: PrimitiveState,
}

pub struct ComputePipelineDescriptor<'a> {
    pub label: Option<&'a str>,
    /// The shader module the entry comes from (shared with the table entry's other pipelines).
    pub shader: &'a crate::shader::Shader,
    /// A `[shader("compute")]` entry point of the module.
    pub entry: &'a str,
}

/// One record of an indexed indirect draw buffer (`VkDrawIndexedIndirectCommand`): [`Self::STRIDE`] bytes.
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
#[repr(C)]
pub struct DrawIndexedIndirectCommand {
    pub index_count: u32,
    pub instance_count: u32,
    pub first_index: u32,
    pub vertex_offset: i32,
    pub first_instance: u32,
}

impl DrawIndexedIndirectCommand {
    pub const STRIDE: u32 = core::mem::size_of::<Self>() as u32;
}

// ---- passes ----

#[derive(Clone, Copy, PartialEq)]
pub enum Load<V> {
    Load,
    Clear(V),
    /// The pass overwrites every texel without blending: the old contents are not needed.
    DontCare,
}

/// A colour attachment: a single-mip, single-layer 2D view of a `RENDER_ATTACHMENT` texture. `store: false` when the
/// contents are not needed after the pass.
#[derive(Clone, Copy)]
pub struct Attachment {
    pub view: TextureView,
    pub load: Load<[f32; 4]>,
    pub store: bool,
}

/// A depth attachment. `read_only`: depth is loaded and kept (tested, never written; the texture may be sampled in
/// the same pass), and `load` / `store` are ignored.
#[derive(Clone, Copy)]
pub struct DepthAttachment {
    pub view: TextureView,
    pub load: Load<f32>,
    pub store: bool,
    pub read_only: bool,
}

/// A render pass: at most 8 colour attachments, an optional depth attachment, and every tracked texture its shaders
/// sample through the bindless set (`reads`: moved to the sampled layout in the pass's barrier, whole texture).
pub struct Rendering<'a> {
    pub colors: &'a [Attachment],
    pub depth: Option<DepthAttachment>,
    pub reads: &'a [Texture],
}

// ---- surface ----

/// The window's present mode with the fallback chain of [`super::Surface`]: AutoVsync / FifoRelaxed →
/// FIFO_RELAXED → FIFO; AutoNoVsync / Immediate → IMMEDIATE → MAILBOX → FIFO; others → themselves → FIFO.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PresentMode {
    AutoVsync,
    AutoNoVsync,
    Fifo,
    FifoRelaxed,
    Immediate,
    Mailbox,
}
