//! The frame's command encoder and its render passes. They record straight into the frame's command buffer: no
//! intermediate command lists.
//!
//! The frame's command buffer already has the bindless set bound (set 0 of the one global pipeline layout, bound
//! once by [`super::Surface::begin_frame`]); pipelines, vertex buffers and the index buffer are de-duplicated
//! against what is bound in the command buffer, across passes. Push constants persist across pipelines (all share
//! the layout), but a drawer pushes its whole struct after its first `set_pipeline` in a pass.
//!
//! Barriers come from the texture-state tracker (`barriers`), under the device's lock: [`CommandEncoder::begin_rendering`]
//! moves the attachments and the [`Rendering::reads`] textures with one batched `vkCmdPipelineBarrier2`; copies and
//! [`CommandEncoder::read_barrier`] barrier just before themselves. Only render targets, depth, copy destinations and
//! the swapchain are tracked; textures made by `create_texture_with_data` are uploaded ones and stay in the shader
//! layout (see `upload`), so they are never attachments or copy endpoints. Buffers have no tracker: the frame's
//! first command orders its uploads after earlier frames, and the arena is host-written before the submit.

use core::ops::Range;

use anvil_vk as vk;

use super::barriers::{Batch, Range as Sub, Use};
use super::conv;
use super::device::Device;
use super::resources::{Buffer, BufferRange, RenderPipeline, Texture};
use super::types::Extent3d;
use super::types::{Load, Rendering};

/// Vertex-buffer slots tracked (Vulkan guarantees at least 16 bindings; the drawers use far fewer).
const MAX_VERTEX: usize = 16;
const MAX_COLOR: usize = 8;

pub struct CommandEncoder {
    dev: Device,
    cb: vk::CommandBuffer,
    #[cfg(feature = "gputime")]
    query_pool: vk::QueryPool,
    #[cfg(feature = "gputime")]
    pub(super) timestamps: u32,
    #[cfg(feature = "gputime")]
    timestamps_on: bool,
    pub(super) batch: Batch,
    pipeline: vk::Pipeline,
    vertex: [(vk::Buffer, u64); MAX_VERTEX],
    index: (vk::Buffer, u64, vk::IndexType),
}

fn whole(t: &Texture) -> Sub {
    Sub {
        mip: 0,
        mips: t.0.mip_level_count,
        layer: 0,
        layers: t.0.size.depth_or_array_layers,
    }
}

impl CommandEncoder {
    pub(super) fn new(dev: Device, cb: vk::CommandBuffer, batch: Batch) -> Self {
        Self {
            dev,
            cb,
            #[cfg(feature = "gputime")]
            query_pool: vk::QueryPool::NULL,
            #[cfg(feature = "gputime")]
            timestamps: 0,
            #[cfg(feature = "gputime")]
            timestamps_on: false,
            batch,
            pipeline: vk::Pipeline::NULL,
            vertex: [(vk::Buffer::NULL, 0); MAX_VERTEX],
            index: (vk::Buffer::NULL, 0, vk::IndexType::UINT16),
        }
    }

    /// Points the encoder at the slot's query pool; `on` when the frame writes timestamps.
    #[cfg(feature = "gputime")]
    pub(super) fn with_timestamps(mut self, query_pool: vk::QueryPool, on: bool) -> Self {
        self.query_pool = query_pool;
        self.timestamps_on = on;
        self
    }

    pub(super) fn cb(&self) -> vk::CommandBuffer {
        self.cb
    }

    #[cfg(feature = "gputime")]
    pub(super) fn finish(self) -> (bool, u32, Batch) {
        (self.timestamps_on, self.timestamps, self.batch)
    }

    #[cfg(not(feature = "gputime"))]
    pub(super) fn finish(self) -> Batch {
        self.batch
    }

    pub fn begin_rendering(&mut self, r: &Rendering<'_>) -> RenderPass<'_> {
        self.begin_rendering_with_reads(r, core::iter::empty())
    }

    pub(crate) fn begin_rendering_with_reads<'t>(
        &mut self,
        r: &Rendering<'t>,
        reads: impl Iterator<Item = &'t Texture>,
    ) -> RenderPass<'_> {
        assert!(
            r.colors.len() <= MAX_COLOR,
            "more than {MAX_COLOR} colour attachments"
        );
        let d = &*self.dev.0;
        let (mut width, mut height) = (0, 0);
        {
            let mut states = d.states.lock();
            let mut extent_of = |v: &super::resources::TextureView| {
                let t = &v.0.texture.0;
                debug_assert!(!t.uploaded, "an uploaded texture is never an attachment");
                debug_assert!(
                    v.0.mips == 1 && v.0.layers == 1,
                    "attachment views are single-mip, single-layer"
                );
                width = conv::mip_dim(t.size.width, v.0.base_mip);
                height = conv::mip_dim(t.size.height, v.0.base_mip);
            };
            for a in r.colors {
                extent_of(a.view);
                let v = &a.view.0;
                let range = Sub {
                    mip: v.base_mip,
                    mips: 1,
                    layer: v.base_layer,
                    layers: 1,
                };
                let discard = !matches!(a.load, Load::Load);
                states.transition(
                    v.texture.0.state,
                    v.texture.0.raw,
                    range,
                    Use::ColorWrite,
                    discard,
                    &mut self.batch,
                );
            }
            if let Some(dp) = &r.depth {
                extent_of(dp.view);
                let v = &dp.view.0;
                let range = Sub {
                    mip: v.base_mip,
                    mips: 1,
                    layer: v.base_layer,
                    layers: 1,
                };
                let (use_, discard) = if dp.read_only {
                    (Use::Sampled, false)
                } else {
                    (Use::DepthWrite, !matches!(dp.load, Load::Load))
                };
                states.transition(
                    v.texture.0.state,
                    v.texture.0.raw,
                    range,
                    use_,
                    discard,
                    &mut self.batch,
                );
            }
            for t in r.reads.iter().copied().chain(reads) {
                states.transition(
                    t.0.state,
                    t.0.raw,
                    whole(t),
                    Use::Sampled,
                    false,
                    &mut self.batch,
                );
            }
        }
        let (fns, cb) = (&d.fns, self.cb);
        self.batch.flush(fns, cb);

        let mut colors = [vk::RenderingAttachmentInfo::default(); MAX_COLOR];
        for (info, a) in colors.iter_mut().zip(r.colors) {
            info.image_view = a.view.0.raw;
            info.image_layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
            match a.load {
                Load::Clear(v) => {
                    info.load_op = vk::AttachmentLoadOp::CLEAR;
                    info.clear_value.color.float32 = v;
                }
                Load::Load => info.load_op = vk::AttachmentLoadOp::LOAD,
                Load::DontCare => info.load_op = vk::AttachmentLoadOp::DONT_CARE,
            }
            info.store_op = if a.store {
                vk::AttachmentStoreOp::STORE
            } else {
                vk::AttachmentStoreOp::DONT_CARE
            };
        }
        let mut depth = vk::RenderingAttachmentInfo::default();
        if let Some(dp) = &r.depth {
            depth.image_view = dp.view.0.raw;
            if dp.read_only {
                depth.image_layout = vk::ImageLayout::READ_ONLY_OPTIMAL;
                depth.load_op = vk::AttachmentLoadOp::LOAD;
                depth.store_op = vk::AttachmentStoreOp::NONE;
            } else {
                depth.image_layout = vk::ImageLayout::ATTACHMENT_OPTIMAL;
                match dp.load {
                    Load::Clear(v) => {
                        depth.load_op = vk::AttachmentLoadOp::CLEAR;
                        depth.clear_value.depth_stencil = vk::ClearDepthStencilValue {
                            depth: v,
                            stencil: 0,
                        };
                    }
                    Load::Load => depth.load_op = vk::AttachmentLoadOp::LOAD,
                    Load::DontCare => depth.load_op = vk::AttachmentLoadOp::DONT_CARE,
                }
                depth.store_op = if dp.store {
                    vk::AttachmentStoreOp::STORE
                } else {
                    vk::AttachmentStoreOp::DONT_CARE
                };
            }
        }
        let mut info = vk::RenderingInfo::default();
        info.render_area = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width, height },
        };
        info.layer_count = 1;
        info.color_attachment_count = r.colors.len() as u32;
        info.p_color_attachments = colors.as_ptr();
        if r.depth.is_some() {
            info.p_depth_attachment = &depth;
        }
        // SAFETY: `cb` is recording outside a pass; the attachment infos outlive the call.
        unsafe { (fns.cmd_begin_rendering)(cb, &info) };
        // The default viewport flips Y (see the module docs of `gpu`); the default scissor is the attachment.
        set_viewport(fns, cb, [0.0, 0.0, width as f32, height as f32], [0.0, 1.0]);
        set_scissor(fns, cb, 0, 0, width, height);
        RenderPass { enc: self }
    }

    /// Moves every texture of `textures` (whole) to the sampled layout before the commands that follow: for
    /// textures that passes sample without listing them in [`Rendering::reads`].
    pub fn read_barrier<'t>(&mut self, textures: impl Iterator<Item = &'t Texture>) {
        let d = &*self.dev.0;
        {
            let mut states = d.states.lock();
            for t in textures {
                states.transition(
                    t.0.state,
                    t.0.raw,
                    whole(t),
                    Use::Sampled,
                    false,
                    &mut self.batch,
                );
            }
        }
        self.batch.flush(&d.fns, self.cb);
    }

    /// Copies mip `mip` of every layer of `src` to `dst` (both tracked textures of the same format, `extent`
    /// texels from the origin; `extent.depth_or_array_layers` layers).
    pub fn copy_texture(&mut self, src: &Texture, dst: &Texture, mip: u32, extent: Extent3d) {
        debug_assert!(
            !src.0.uploaded && !dst.0.uploaded,
            "an uploaded texture is never a copy endpoint"
        );
        let d = &*self.dev.0;
        let range = Sub {
            mip,
            mips: 1,
            layer: 0,
            layers: extent.depth_or_array_layers,
        };
        {
            let mut states = d.states.lock();
            states.transition(
                src.0.state,
                src.0.raw,
                range,
                Use::CopySrc,
                false,
                &mut self.batch,
            );
            states.transition(
                dst.0.state,
                dst.0.raw,
                range,
                Use::CopyDst,
                false,
                &mut self.batch,
            );
        }
        self.batch.flush(&d.fns, self.cb);
        let layers = |t: &Texture| vk::ImageSubresourceLayers {
            aspect_mask: conv::aspect(t.0.format),
            mip_level: mip,
            base_array_layer: 0,
            layer_count: extent.depth_or_array_layers,
        };
        let mut r = vk::ImageCopy2::default();
        r.src_subresource = layers(src);
        r.dst_subresource = layers(dst);
        r.extent = vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        };
        let mut info = vk::CopyImageInfo2::default();
        info.src_image = src.0.raw;
        info.src_image_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        info.dst_image = dst.0.raw;
        info.dst_image_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        info.region_count = 1;
        info.p_regions = &r;
        // SAFETY: `cb` is recording outside a pass; `r` outlives the call.
        unsafe { (d.fns.cmd_copy_image2)(self.cb, &info) };
    }

    /// Copies mip 0, layer 0 of `src` to `dst` (a `MAP_READ` buffer), rows `bytes_per_row` apart (a multiple of
    /// the texel size; bytes per row of blocks for a compressed format). The copy is made visible to the host:
    /// read it after the frame's fence (see `Surface::wait_last_frame`).
    pub fn copy_texture_to_buffer(&mut self, src: &Texture, dst: &Buffer, bytes_per_row: u32) {
        debug_assert!(
            !src.0.uploaded,
            "an uploaded texture is never a copy endpoint"
        );
        let d = &*self.dev.0;
        let t = &src.0;
        let range = Sub {
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
        };
        d.states
            .lock()
            .transition(t.state, t.raw, range, Use::CopySrc, false, &mut self.batch);
        self.batch.flush(&d.fns, self.cb);
        let (block_w, _) = t.format.block_dimensions();
        let mut r = vk::BufferImageCopy2::default();
        r.buffer_row_length = bytes_per_row / t.format.block_copy_size() * block_w;
        r.image_subresource = vk::ImageSubresourceLayers {
            aspect_mask: conv::aspect(t.format),
            mip_level: 0,
            base_array_layer: 0,
            layer_count: 1,
        };
        r.image_extent = vk::Extent3D {
            width: t.size.width,
            height: t.size.height,
            depth: 1,
        };
        let mut info = vk::CopyImageToBufferInfo2::default();
        info.src_image = t.raw;
        info.src_image_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        info.dst_buffer = dst.raw();
        info.region_count = 1;
        info.p_regions = &r;
        // SAFETY: `cb` is recording outside a pass; `r` outlives the call.
        unsafe { (d.fns.cmd_copy_image_to_buffer2)(self.cb, &info) };
        let mut b = vk::BufferMemoryBarrier2::default();
        b.src_stage_mask = vk::PipelineStageFlags2::COPY;
        b.src_access_mask = vk::AccessFlags2::TRANSFER_WRITE;
        b.dst_stage_mask = vk::PipelineStageFlags2::HOST;
        b.dst_access_mask = vk::AccessFlags2::HOST_READ;
        b.src_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
        b.dst_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
        b.buffer = dst.raw();
        b.offset = 0;
        b.size = vk::WHOLE_SIZE;
        let mut dep = vk::DependencyInfo::default();
        dep.buffer_memory_barrier_count = 1;
        dep.p_buffer_memory_barriers = &b;
        // SAFETY: `cb` is recording outside a pass; `b` outlives the call.
        unsafe { (d.fns.cmd_pipeline_barrier2)(self.cb, &dep) };
    }

    /// Writes timestamp `index` (< 64) after everything recorded so far; read it with
    /// [`super::Frame::timestamps`] when the slot comes round again. A no-op unless timestamps are on
    /// ([`super::Surface::set_timestamps`]).
    #[cfg(feature = "gputime")]
    pub fn write_timestamp(&mut self, index: u32) {
        if self.timestamps_on && index < super::frame::TIMESTAMPS {
            // SAFETY: `cb` is recording; the pool exists whenever timestamps are on.
            unsafe {
                (self.dev.0.fns.cmd_write_timestamp2)(
                    self.cb,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                    self.query_pool,
                    index,
                )
            };
            self.timestamps = self.timestamps.max(index + 1);
        }
    }
}

pub struct RenderPass<'a> {
    enc: &'a mut CommandEncoder,
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        // SAFETY: closes the pass begun by `begin_rendering`.
        unsafe { (self.enc.dev.0.fns.cmd_end_rendering)(self.enc.cb) };
    }
}

impl RenderPass<'_> {
    pub fn set_pipeline(&mut self, pipeline: &RenderPipeline) {
        let enc = &mut *self.enc;
        let p = pipeline.0.pipeline;
        if enc.pipeline != p {
            // SAFETY: `cb` is recording inside the pass.
            unsafe {
                (enc.dev.0.fns.cmd_bind_pipeline)(enc.cb, vk::PipelineBindPoint::GRAPHICS, p)
            };
            enc.pipeline = p;
        }
    }

    /// Writes `data` into the push constants at byte `offset` (both a multiple of 4, within
    /// [`super::PUSH_BYTES`]). Values persist across pipelines, so push a drawer's whole struct after its first
    /// `set_pipeline` in a pass.
    pub fn push_constants(&mut self, offset: u32, data: &[u8]) {
        debug_assert!(
            offset % 4 == 0
                && data.len() % 4 == 0
                && offset as usize + data.len() <= super::PUSH_BYTES as usize
        );
        let enc = &*self.enc;
        // SAFETY: `cb` is recording inside the pass; the layout is the bindless one with its single push range for
        // both stages.
        unsafe {
            (enc.dev.0.fns.cmd_push_constants)(
                enc.cb,
                enc.dev.0.bindless.layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                offset,
                data.len() as u32,
                data.as_ptr().cast(),
            );
        }
    }

    pub fn push<T: bytemuck::Pod>(&mut self, offset: u32, v: &T) {
        self.push_constants(offset, bytemuck::bytes_of(v));
    }

    pub fn set_vertex_buffer(&mut self, slot: u32, range: BufferRange) {
        let enc = &mut *self.enc;
        let want = (range.raw, range.offset);
        if enc.vertex[slot as usize] != want {
            enc.vertex[slot as usize] = want;
            // SAFETY: `cb` is recording inside the pass.
            unsafe { (enc.dev.0.fns.cmd_bind_vertex_buffers)(enc.cb, slot, 1, &want.0, &want.1) };
        }
    }

    pub fn set_index_buffer(&mut self, range: BufferRange, ty: vk::IndexType) {
        let enc = &mut *self.enc;
        let want = (range.raw, range.offset, ty);
        if enc.index != want {
            enc.index = want;
            // SAFETY: `cb` is recording inside the pass.
            unsafe { (enc.dev.0.fns.cmd_bind_index_buffer)(enc.cb, want.0, want.1, want.2) };
        }
    }

    pub fn set_viewport(&mut self, x: f32, y: f32, w: f32, h: f32, min_depth: f32, max_depth: f32) {
        set_viewport(
            &self.enc.dev.0.fns,
            self.enc.cb,
            [x, y, w, h],
            [min_depth, max_depth],
        );
    }

    pub fn set_scissor_rect(&mut self, x: u32, y: u32, width: u32, height: u32) {
        set_scissor(&self.enc.dev.0.fns, self.enc.cb, x, y, width, height);
    }

    pub fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>) {
        let enc = &*self.enc;
        // SAFETY: `cb` is recording inside the pass with a pipeline bound.
        unsafe {
            (enc.dev.0.fns.cmd_draw)(
                enc.cb,
                vertices.end - vertices.start,
                instances.end - instances.start,
                vertices.start,
                instances.start,
            );
        }
    }

    pub fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>) {
        let enc = &*self.enc;
        // SAFETY: as above, with an index buffer bound.
        unsafe {
            (enc.dev.0.fns.cmd_draw_indexed)(
                enc.cb,
                indices.end - indices.start,
                instances.end - instances.start,
                indices.start,
                base_vertex,
                instances.start,
            );
        }
    }
}

/// Y flipped: the SPIR-V is built without `ADJUST_COORDINATE_SPACE`, so the viewport has a negative height.
/// `rect` is x, y, width, height in pixels; `depth` the min and max depth.
fn set_viewport(
    fns: &vk::DeviceFns,
    cb: vk::CommandBuffer,
    [x, y, w, h]: [f32; 4],
    [min, max]: [f32; 2],
) {
    let v = vk::Viewport {
        x,
        y: y + h,
        width: w,
        height: -h,
        min_depth: min,
        max_depth: max,
    };
    // SAFETY: `cb` is recording.
    unsafe { (fns.cmd_set_viewport)(cb, 0, 1, &v) };
}

fn set_scissor(fns: &vk::DeviceFns, cb: vk::CommandBuffer, x: u32, y: u32, w: u32, h: u32) {
    let r = vk::Rect2D {
        offset: vk::Offset2D {
            x: x as i32,
            y: y as i32,
        },
        extent: vk::Extent2D {
            width: w,
            height: h,
        },
    };
    // SAFETY: `cb` is recording.
    unsafe { (fns.cmd_set_scissor)(cb, 0, 1, &r) };
}
