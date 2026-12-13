//! The frame's command encoder and its render passes. They record straight into the frame's command buffer: no
//! intermediate command lists.
//!
//! The frame's command buffer already has the bindless set bound (set 0 of the one global pipeline layout, bound
//! once by [`super::Surface::begin_frame`]); pipelines, vertex buffers and the index buffer are de-duplicated
//! against what is bound in the command buffer, across passes. Push constants persist across pipelines (all share
//! the layout), but a drawer pushes its whole struct after its first `set_pipeline` in a pass.
//!
//! Parallel recording: [`CommandEncoder::secondary`] hands out a [`Secondary`], a secondary command buffer for the
//! draws of one pass (inheriting its attachment formats), with the bindless set, the viewport and the scissor set.
//! It is `Send`: each comes from its own command pool (the slot's [`SecondaryPools`], reset with the slot), so any
//! thread records one while the frame's encoder waits. [`CommandEncoder::begin_rendering_secondaries`] begins the
//! pass for them and [`SecondaryPass::execute`] runs them in order; the primary's bound state is undefined after
//! that, so the pass's end forgets the de-duplicated binds and marks the bindless set lost for both bind points: the
//! next primary pass ([`CommandEncoder::begin_rendering`]) and the next [`CommandEncoder::set_compute_pipeline`]
//! rebind it for theirs. Recording reads the device's tables without a lock: no resource is created or destroyed
//! (arena overflow included) on any thread while a `Secondary` records on another. Timestamps are the primary's
//! alone: a [`Secondary`]'s pass never writes one ([`RenderPass::write_timestamp`]).
//!
//! Barriers come from the texture-state tracker (`barriers`), under the device's lock: [`CommandEncoder::begin_rendering`]
//! moves the attachments and the [`Rendering::reads`] textures with one batched `vkCmdPipelineBarrier2`; copies and
//! [`CommandEncoder::read_barrier`] barrier just before themselves. Only render targets, depth, copy destinations and
//! the swapchain are tracked; textures made by `create_texture_with_data` are uploaded ones and stay in the shader
//! layout (see `upload`), so they are never attachments or copy endpoints. Buffers have no tracker: the frame's
//! first command orders its uploads after earlier frames, and the arena is host-written before the submit.
//! GPU-written buffers (compute output, [`CommandEncoder::fill_buffer`]) are ordered by the caller with
//! [`CommandEncoder::buffer_barrier`], one memory barrier between two [`BufferUse`]s.
//!
//! Compute: outside a pass the encoder binds a [`ComputePipeline`] ([`CommandEncoder::set_compute_pipeline`]), pushes
//! constants ([`CommandEncoder::push`]) and dispatches (directly or from an `INDIRECT` buffer). The bindless set is
//! bound for the compute bind point too, once per command buffer. A pass draws from `INDIRECT` buffers
//! ([`RenderPass::draw_indexed_indirect`], [`RenderPass::draw_indexed_indirect_count`]). A depth texture a compute
//! shader samples is moved by [`CommandEncoder::read_barrier`] like any sampled texture.

use core::ops::Range;

use anvil_vk as vk;

use super::barriers::buffer_use_params;
use super::barriers::{Batch, Range as Sub, Use};
use super::bindless::STAGES;
use super::conv;
use super::device::{Device, DeviceInner};
use super::resources::{
    Buffer, BufferRange, ComputePipeline, RenderPipeline, Texture, TextureHot, TextureView,
};
use super::types::{BufferAddress, BufferUse, Extent3d, Load, Rendering, TextureFormat};
use super::upload::memory_barrier;

/// Vertex-buffer slots tracked (Vulkan guarantees at least 16 bindings; the drawers use far fewer).
const MAX_VERTEX: usize = 16;
const MAX_COLOR: usize = 8;

pub struct CommandEncoder {
    dev: Device,
    cb: vk::CommandBuffer,
    /// The slot's secondary command buffers (empty on a [`Secondary`]'s own encoder).
    pub(super) secondaries: SecondaryPools,
    #[cfg(feature = "gputime")]
    query_pool: vk::QueryPool,
    #[cfg(feature = "gputime")]
    pub(super) timestamps: u32,
    #[cfg(feature = "gputime")]
    timestamps_on: bool,
    pub(super) batch: Batch,
    pipeline: vk::Pipeline,
    compute_pipeline: vk::Pipeline,
    vertex: [(vk::Buffer, u64); MAX_VERTEX],
    index: (vk::Buffer, u64, vk::IndexType),
    /// The bindless set is unbound for the graphics / compute bind point (secondaries ran); rebound lazily.
    graphics_set_lost: bool,
    compute_set_lost: bool,
}

fn whole(t: &TextureHot) -> Sub {
    Sub {
        mip: 0,
        mips: t.mips,
        layer: 0,
        layers: t.size.depth_or_array_layers,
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
            secondaries: SecondaryPools::default(),
            pipeline: vk::Pipeline::NULL,
            compute_pipeline: vk::Pipeline::NULL,
            vertex: [(vk::Buffer::NULL, 0); MAX_VERTEX],
            index: (vk::Buffer::NULL, 0, vk::IndexType::UINT16),
            graphics_set_lost: false,
            compute_set_lost: false,
        }
    }

    /// Forgets the de-duplicated binds: the command buffer's state is undefined (after secondaries ran).
    fn forget_binds(&mut self) {
        self.pipeline = vk::Pipeline::NULL;
        self.compute_pipeline = vk::Pipeline::NULL;
        self.vertex = [(vk::Buffer::NULL, 0); MAX_VERTEX];
        self.index = (vk::Buffer::NULL, 0, vk::IndexType::UINT16);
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

    pub(crate) fn begin_rendering_with_reads(
        &mut self,
        r: &Rendering<'_>,
        reads: impl Iterator<Item = Texture>,
    ) -> RenderPass<'_> {
        self.begin(r, reads, vk::RenderingFlags::empty());
        RenderPass {
            enc: self,
            secondary: false,
        }
    }

    /// Begins a pass whose draws come from [`Secondary`]s made for `r` ([`Self::secondary`]), run by
    /// [`SecondaryPass::execute`].
    pub fn begin_rendering_secondaries(&mut self, r: &Rendering<'_>) -> SecondaryPass<'_> {
        self.begin(
            r,
            core::iter::empty(),
            vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS,
        );
        SecondaryPass { enc: self }
    }

    /// A secondary command buffer for draws inside a pass with `r`'s attachments
    /// ([`Self::begin_rendering_secondaries`]): begun, with the bindless set bound and the full-attachment viewport
    /// and scissor. Record it on any thread ([`Secondary::pass`]) before the pass executes it.
    pub fn secondary(&mut self, r: &Rendering<'_>) -> Secondary {
        let d = self.dev.0;
        let cb = self.secondaries.next(d);
        let mut colors = [vk::Format::UNDEFINED; MAX_COLOR];
        let (mut width, mut height) = (0, 0);
        let mut format_of = |view: TextureView| {
            let v = d.views.hot(view.0);
            let t = d.textures.hot(v.texture);
            width = conv::mip_dim(t.size.width, v.base_mip);
            height = conv::mip_dim(t.size.height, v.base_mip);
            conv::format(t.format)
        };
        for (f, a) in colors.iter_mut().zip(r.colors) {
            *f = format_of(a.view);
        }
        let depth = r
            .depth
            .as_ref()
            .map_or(vk::Format::UNDEFINED, |dp| format_of(dp.view));
        let mut rendering = vk::CommandBufferInheritanceRenderingInfo::default();
        rendering.color_attachment_count = r.colors.len() as u32;
        rendering.p_color_attachment_formats = colors.as_ptr();
        rendering.depth_attachment_format = depth;
        rendering.rasterization_samples = vk::SampleCountFlags::TYPE_1;
        let mut inheritance = vk::CommandBufferInheritanceInfo::default();
        inheritance.p_next = (&raw const rendering).cast();
        let mut begin = vk::CommandBufferBeginInfo::default();
        begin.flags = vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT
            | vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE;
        begin.p_inheritance_info = &inheritance;
        // SAFETY: `cb` comes from a pool reset with the slot; the infos outlive the call.
        super::device::check(
            unsafe { (d.fns.begin_command_buffer)(cb, &begin) },
            "vkBeginCommandBuffer",
        );
        bind_bindless(d, cb, vk::PipelineBindPoint::GRAPHICS);
        set_viewport(&d.fns, cb, width, height);
        set_scissor(&d.fns, cb, 0, 0, width, height);
        Secondary {
            enc: CommandEncoder::new(self.dev, cb, Batch::default()),
        }
    }

    /// Moves the attachments and `reads`, then begins the pass (`flags`: its contents).
    fn begin(
        &mut self,
        r: &Rendering<'_>,
        reads: impl Iterator<Item = Texture>,
        flags: vk::RenderingFlags,
    ) {
        assert!(
            r.colors.len() <= MAX_COLOR,
            "more than {MAX_COLOR} colour attachments"
        );
        let d = self.dev.0;
        let (mut width, mut height) = (0, 0);
        {
            let mut states = d.states.lock();
            let mut attach = |view: TextureView, use_: Use, discard: bool| {
                let v = d.views.hot(view.0);
                let t = d.textures.hot(v.texture);
                debug_assert!(!t.uploaded, "an uploaded texture is never an attachment");
                debug_assert!(
                    d.views.cold(view.0).mips == 1 && d.views.cold(view.0).layers == 1,
                    "attachment views are single-mip, single-layer"
                );
                width = conv::mip_dim(t.size.width, v.base_mip);
                height = conv::mip_dim(t.size.height, v.base_mip);
                let range = Sub {
                    mip: v.base_mip,
                    mips: 1,
                    layer: v.base_layer,
                    layers: 1,
                };
                states.transition(v.texture, t.raw, range, use_, discard, &mut self.batch);
            };
            for a in r.colors {
                attach(a.view, Use::ColorWrite, !matches!(a.load, Load::Load));
            }
            if let Some(dp) = &r.depth {
                let (use_, discard) = if dp.read_only {
                    (Use::Sampled, false)
                } else {
                    (Use::DepthWrite, !matches!(dp.load, Load::Load))
                };
                attach(dp.view, use_, discard);
            }
            for t in r.reads.iter().copied().chain(reads) {
                let th = d.textures.hot(t.0);
                states.transition(t.0, th.raw, whole(th), Use::Sampled, false, &mut self.batch);
            }
        }
        let (fns, cb) = (&d.fns, self.cb);
        self.batch.flush(fns, cb);

        let mut colors = [vk::RenderingAttachmentInfo::default(); MAX_COLOR];
        for (info, a) in colors.iter_mut().zip(r.colors) {
            info.image_view = d.views.hot(a.view.0).raw;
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
            depth.image_view = d.views.hot(dp.view.0).raw;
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
        info.flags = flags;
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
        // The default viewport flips Y (see the module docs of `gpu`); the default scissor is the attachment. A pass of
        // secondaries records nothing but them: they set their own (and bind the set).
        if flags.is_empty() {
            if self.graphics_set_lost {
                bind_bindless(d, cb, vk::PipelineBindPoint::GRAPHICS);
                self.graphics_set_lost = false;
            }
            set_viewport(fns, cb, width, height);
            set_scissor(fns, cb, 0, 0, width, height);
        }
    }

    /// Moves every texture of `textures` (whole) to the sampled layout before the commands that follow: for
    /// textures that passes sample without listing them in [`Rendering::reads`].
    pub fn read_barrier(&mut self, textures: impl Iterator<Item = Texture>) {
        let d = self.dev.0;
        {
            let mut states = d.states.lock();
            for t in textures {
                let th = d.textures.hot(t.0);
                states.transition(t.0, th.raw, whole(th), Use::Sampled, false, &mut self.batch);
            }
        }
        self.batch.flush(&d.fns, self.cb);
    }

    /// Copies mip `mip` of every layer of `src` to `dst` (both tracked textures of the same format, `extent`
    /// texels from the origin; `extent.depth_or_array_layers` layers).
    pub fn copy_texture(&mut self, src: Texture, dst: Texture, mip: u32, extent: Extent3d) {
        let d = self.dev.0;
        let (s, t) = (d.textures.hot(src.0), d.textures.hot(dst.0));
        debug_assert!(
            !s.uploaded && !t.uploaded,
            "an uploaded texture is never a copy endpoint"
        );
        let range = Sub {
            mip,
            mips: 1,
            layer: 0,
            layers: extent.depth_or_array_layers,
        };
        {
            let mut states = d.states.lock();
            states.transition(src.0, s.raw, range, Use::CopySrc, false, &mut self.batch);
            states.transition(dst.0, t.raw, range, Use::CopyDst, false, &mut self.batch);
        }
        self.batch.flush(&d.fns, self.cb);
        let layers = |format: TextureFormat| vk::ImageSubresourceLayers {
            aspect_mask: conv::aspect(format),
            mip_level: mip,
            base_array_layer: 0,
            layer_count: extent.depth_or_array_layers,
        };
        let mut r = vk::ImageCopy2::default();
        r.src_subresource = layers(s.format);
        r.dst_subresource = layers(t.format);
        r.extent = vk::Extent3D {
            width: extent.width,
            height: extent.height,
            depth: 1,
        };
        let mut info = vk::CopyImageInfo2::default();
        info.src_image = s.raw;
        info.src_image_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
        info.dst_image = t.raw;
        info.dst_image_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
        info.region_count = 1;
        info.p_regions = &r;
        // SAFETY: `cb` is recording outside a pass; `r` outlives the call.
        unsafe { (d.fns.cmd_copy_image2)(self.cb, &info) };
    }

    /// Copies mip 0, layer 0 of `src` to `dst` (a `MAP_READ` buffer), rows `bytes_per_row` apart (a multiple of
    /// the texel size; bytes per row of blocks for a compressed format). The copy is made visible to the host:
    /// read it after the frame's fence (see `Surface::wait_last_frame`).
    pub fn copy_texture_to_buffer(&mut self, src: Texture, dst: Buffer, bytes_per_row: u32) {
        let d = self.dev.0;
        let t = d.textures.hot(src.0);
        debug_assert!(!t.uploaded, "an uploaded texture is never a copy endpoint");
        let dst = d.buffers.hot(dst.0).raw;
        let range = Sub {
            mip: 0,
            mips: 1,
            layer: 0,
            layers: 1,
        };
        d.states
            .lock()
            .transition(src.0, t.raw, range, Use::CopySrc, false, &mut self.batch);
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
        info.dst_buffer = dst;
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
        b.buffer = dst;
        b.offset = 0;
        b.size = vk::WHOLE_SIZE;
        let mut dep = vk::DependencyInfo::default();
        dep.buffer_memory_barrier_count = 1;
        dep.p_buffer_memory_barriers = &b;
        // SAFETY: `cb` is recording outside a pass; `b` outlives the call.
        unsafe { (d.fns.cmd_pipeline_barrier2)(self.cb, &dep) };
    }

    /// Binds `pipeline` for the dispatches that follow (outside a pass). Pushed constants persist across pipelines,
    /// except over a pass of secondaries.
    pub fn set_compute_pipeline(&mut self, pipeline: ComputePipeline) {
        let p = *self.dev.0.pipelines.hot(pipeline.0);
        if self.compute_pipeline != p {
            // A lost set implies a forgotten pipeline, so the check lives in this branch.
            if self.compute_set_lost {
                bind_bindless(self.dev.0, self.cb, vk::PipelineBindPoint::COMPUTE);
                self.compute_set_lost = false;
            }
            // SAFETY: `cb` is recording outside a pass.
            unsafe {
                (self.dev.0.fns.cmd_bind_pipeline)(self.cb, vk::PipelineBindPoint::COMPUTE, p)
            };
            self.compute_pipeline = p;
        }
    }

    /// Writes `v` into the push constants at byte `offset` (a multiple of 4, `offset + size_of::<T>()` within
    /// [`super::PUSH_BYTES`]) for the compute pipeline that dispatches next; the range is the same one
    /// [`RenderPass::push`] writes.
    pub fn push<T: bytemuck::Pod>(&mut self, offset: u32, v: &T) {
        push_bytes(
            &self.dev.0.fns,
            self.dev.0.bindless.layout,
            self.cb,
            offset,
            bytemuck::bytes_of(v),
        );
    }

    /// Runs the bound compute pipeline over `x * y * z` workgroups.
    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        // SAFETY: `cb` is recording outside a pass with a compute pipeline bound.
        unsafe { (self.dev.0.fns.cmd_dispatch)(self.cb, x, y, z) };
    }

    /// Runs the bound compute pipeline over the workgroup counts in the three `u32`s (`x`, `y`, `z`) at `args`, in
    /// an `INDIRECT` buffer; `args.offset` is a multiple of 4.
    pub fn dispatch_indirect(&mut self, args: BufferRange) {
        let d = self.dev.0;
        debug_assert!(
            d.buffers
                .cold(args.buffer.0)
                .usage
                .contains(super::BufferUsages::INDIRECT)
        );
        let raw = d.buffers.hot(args.buffer.0).raw;
        // SAFETY: as `dispatch`; the buffer has `INDIRECT` usage and holds the arguments.
        unsafe { (d.fns.cmd_dispatch_indirect)(self.cb, raw, args.offset) };
    }

    /// Fills `size` bytes of `range` with `value` (`range.offset` and `size` multiples of 4; the buffer has
    /// `COPY_DST` usage). Order readers with [`Self::buffer_barrier`] from [`BufferUse::TRANSFER_WRITE`].
    pub fn fill_buffer(&mut self, range: BufferRange, size: BufferAddress, value: u32) {
        let d = self.dev.0;
        debug_assert!(
            d.buffers
                .cold(range.buffer.0)
                .usage
                .contains(super::BufferUsages::COPY_DST)
        );
        let raw = d.buffers.hot(range.buffer.0).raw;
        // SAFETY: `cb` is recording outside a pass; the buffer has `TRANSFER_DST` usage and the range is inside it.
        unsafe { (d.fns.cmd_fill_buffer)(self.cb, raw, range.offset, size, value) };
    }

    /// Orders the buffer accesses in `to` of the commands that follow after the accesses in `from` of the commands
    /// recorded so far (earlier frames' included), and makes `from`'s writes visible to `to`. One memory barrier
    /// for every buffer; outside a pass.
    pub fn buffer_barrier(&mut self, from: BufferUse, to: BufferUse) {
        let (src_stage, src_access) = buffer_use_params(from);
        let (dst_stage, dst_access) = buffer_use_params(to);
        memory_barrier(
            &self.dev.0.fns,
            self.cb,
            src_stage,
            src_access,
            dst_stage,
            dst_access,
        );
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
    /// Records a [`Secondary`]: the pass is the primary's, nothing to close.
    secondary: bool,
}

impl RenderPass<'_> {
    /// [`CommandEncoder::write_timestamp`] between two draws of the pass. Never in a [`Secondary`]'s pass: its
    /// encoder has no query pool, so the index would never be written.
    #[cfg(feature = "gputime")]
    pub fn write_timestamp(&mut self, index: u32) {
        debug_assert!(!self.secondary, "a timestamp in a secondary's pass");
        self.enc.write_timestamp(index);
    }
}

impl Drop for RenderPass<'_> {
    fn drop(&mut self) {
        if !self.secondary {
            // SAFETY: closes the pass begun by `begin_rendering`.
            unsafe { (self.enc.dev.0.fns.cmd_end_rendering)(self.enc.cb) };
        }
    }
}

/// A secondary command buffer for one pass's draws ([`CommandEncoder::secondary`]).
pub struct Secondary {
    enc: CommandEncoder,
}

// SAFETY: the command buffer comes from its own pool, so one thread at a time records it; recording reads the
// device's tables, and no resource is created or destroyed (arena overflow included) on any thread while a
// `Secondary` records on another.
unsafe impl Send for Secondary {}

impl Secondary {
    /// The draws, recorded into the secondary (as many passes as wanted, in order).
    pub fn pass(&mut self) -> RenderPass<'_> {
        RenderPass {
            enc: &mut self.enc,
            secondary: true,
        }
    }
}

/// A pass begun for [`Secondary`]s ([`CommandEncoder::begin_rendering_secondaries`]); ends on drop.
pub struct SecondaryPass<'a> {
    enc: &'a mut CommandEncoder,
}

impl SecondaryPass<'_> {
    /// Ends `secondaries` and runs them, in order.
    pub fn execute(&mut self, secondaries: &[Secondary]) {
        let d = self.enc.dev.0;
        let mut cbs = [vk::CommandBuffer::NULL; 32];
        for chunk in secondaries.chunks(cbs.len()) {
            for (cb, s) in cbs.iter_mut().zip(chunk) {
                // SAFETY: `s.enc.cb` is a recording secondary, outside any pass of its own.
                super::device::check(
                    unsafe { (d.fns.end_command_buffer)(s.enc.cb) },
                    "vkEndCommandBuffer",
                );
                *cb = s.enc.cb;
            }
            // SAFETY: the primary is inside a pass begun for secondaries with their formats; they are ended.
            unsafe { (d.fns.cmd_execute_commands)(self.enc.cb, chunk.len() as u32, cbs.as_ptr()) };
        }
    }
}

impl Drop for SecondaryPass<'_> {
    fn drop(&mut self) {
        let d = self.enc.dev.0;
        // SAFETY: closes the pass begun by `begin_rendering_secondaries`.
        unsafe { (d.fns.cmd_end_rendering)(self.enc.cb) };
        // The secondaries left the primary's state undefined: the next pass or compute pipeline rebinds the set.
        self.enc.graphics_set_lost = true;
        self.enc.compute_set_lost = true;
        self.enc.forget_binds();
    }
}

/// The slot's secondary command buffers, each with its own pool so any thread records one. Grown on demand, kept
/// across frames, reset with the slot.
#[derive(Default)]
pub(super) struct SecondaryPools {
    pools: alloc::vec::Vec<(vk::CommandPool, vk::CommandBuffer)>,
    used: usize,
}

impl SecondaryPools {
    /// Resets the pools the slot's last frame used. The slot's fence was waited.
    pub(super) fn reset(&mut self, d: &DeviceInner) {
        for &(pool, _) in &self.pools[..self.used] {
            // SAFETY: the pool's command buffer is done (the slot's fence).
            super::device::check(
                unsafe {
                    (d.fns.reset_command_pool)(d.handle, pool, vk::CommandPoolResetFlags::empty())
                },
                "vkResetCommandPool",
            );
        }
        self.used = 0;
    }

    /// The device is idle.
    pub(super) fn destroy(&mut self, d: &DeviceInner) {
        for &(pool, _) in &self.pools {
            // SAFETY: the device is idle; each pool is destroyed once.
            unsafe { (d.fns.destroy_command_pool)(d.handle, pool, core::ptr::null()) };
        }
        self.pools.clear();
        self.used = 0;
    }

    fn next(&mut self, d: &DeviceInner) -> vk::CommandBuffer {
        if self.used == self.pools.len() {
            self.grow(d);
        }
        self.used += 1;
        self.pools[self.used - 1].1
    }

    #[cold]
    fn grow(&mut self, d: &DeviceInner) {
        let mut info = vk::CommandPoolCreateInfo::default();
        info.flags = vk::CommandPoolCreateFlags::TRANSIENT;
        info.queue_family_index = d.queue_family;
        let mut pool = vk::CommandPool::NULL;
        // SAFETY: valid create info and out pointer.
        super::device::check(
            unsafe { (d.fns.create_command_pool)(d.handle, &info, core::ptr::null(), &mut pool) },
            "vkCreateCommandPool",
        );
        let mut alloc = vk::CommandBufferAllocateInfo::default();
        alloc.command_pool = pool;
        alloc.level = vk::CommandBufferLevel::SECONDARY;
        alloc.command_buffer_count = 1;
        let mut cb = vk::CommandBuffer::NULL;
        // SAFETY: valid allocate info and out pointer (one buffer).
        super::device::check(
            unsafe { (d.fns.allocate_command_buffers)(d.handle, &alloc, &mut cb) },
            "vkAllocateCommandBuffers",
        );
        self.pools.push((pool, cb));
    }
}

/// Binds the bindless set (set 0 of the global layout) on `cb` for `point`.
pub(super) fn bind_bindless(d: &DeviceInner, cb: vk::CommandBuffer, point: vk::PipelineBindPoint) {
    // SAFETY: `cb` is recording; the set was allocated from the layout of the global pipeline layout.
    unsafe {
        (d.fns.cmd_bind_descriptor_sets)(
            cb,
            point,
            d.bindless.layout,
            0,
            1,
            &d.bindless.set,
            0,
            core::ptr::null(),
        )
    };
}

impl RenderPass<'_> {
    pub fn set_pipeline(&mut self, pipeline: RenderPipeline) {
        let enc = &mut *self.enc;
        let p = *enc.dev.0.pipelines.hot(pipeline.0);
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
    fn push_constants(&mut self, offset: u32, data: &[u8]) {
        let enc = &*self.enc;
        push_bytes(
            &enc.dev.0.fns,
            enc.dev.0.bindless.layout,
            enc.cb,
            offset,
            data,
        );
    }

    pub fn push<T: bytemuck::Pod>(&mut self, offset: u32, v: &T) {
        self.push_constants(offset, bytemuck::bytes_of(v));
    }

    pub fn set_vertex_buffer(&mut self, slot: u32, range: BufferRange) {
        let enc = &mut *self.enc;
        let want = (enc.dev.0.buffers.hot(range.buffer.0).raw, range.offset);
        if enc.vertex[slot as usize] != want {
            enc.vertex[slot as usize] = want;
            // SAFETY: `cb` is recording inside the pass.
            unsafe { (enc.dev.0.fns.cmd_bind_vertex_buffers)(enc.cb, slot, 1, &want.0, &want.1) };
        }
    }

    pub fn set_index_buffer(&mut self, range: BufferRange, ty: vk::IndexType) {
        let enc = &mut *self.enc;
        let want = (enc.dev.0.buffers.hot(range.buffer.0).raw, range.offset, ty);
        if enc.index != want {
            enc.index = want;
            // SAFETY: `cb` is recording inside the pass.
            unsafe { (enc.dev.0.fns.cmd_bind_index_buffer)(enc.cb, want.0, want.1, want.2) };
        }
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

    /// Draws `draw_count` indexed draws from the [`super::DrawIndexedIndirectCommand`]s `stride` bytes apart at
    /// `commands`, in an `INDIRECT` buffer (`offset` a multiple of 4).
    pub fn draw_indexed_indirect(&mut self, commands: BufferRange, draw_count: u32, stride: u32) {
        let d = self.enc.dev.0;
        debug_assert!(
            d.buffers
                .cold(commands.buffer.0)
                .usage
                .contains(super::BufferUsages::INDIRECT)
        );
        let raw = d.buffers.hot(commands.buffer.0).raw;
        // SAFETY: as `draw_indexed`; the buffer has `INDIRECT` usage and holds the records.
        unsafe {
            (d.fns.cmd_draw_indexed_indirect)(self.enc.cb, raw, commands.offset, draw_count, stride)
        };
    }

    /// Like [`Self::draw_indexed_indirect`], but the draw count is the `u32` at `count` (its own `INDIRECT`
    /// buffer, `offset` a multiple of 4) clamped to `max_draw_count`: a compute shader decides how many records
    /// are valid.
    pub fn draw_indexed_indirect_count(
        &mut self,
        commands: BufferRange,
        count: BufferRange,
        max_draw_count: u32,
        stride: u32,
    ) {
        let d = self.enc.dev.0;
        debug_assert!(
            d.buffers
                .cold(commands.buffer.0)
                .usage
                .contains(super::BufferUsages::INDIRECT)
        );
        debug_assert!(
            d.buffers
                .cold(count.buffer.0)
                .usage
                .contains(super::BufferUsages::INDIRECT)
        );
        let (commands_raw, count_raw) = (
            d.buffers.hot(commands.buffer.0).raw,
            d.buffers.hot(count.buffer.0).raw,
        );
        // SAFETY: as `draw_indexed_indirect`; `drawIndirectCount` is enabled.
        unsafe {
            (d.fns.cmd_draw_indexed_indirect_count)(
                self.enc.cb,
                commands_raw,
                commands.offset,
                count_raw,
                count.offset,
                max_draw_count,
                stride,
            )
        };
    }
}

/// Writes `data` into the push constants at byte `offset` (both a multiple of 4, within [`super::PUSH_BYTES`]).
/// Every push names all of the range's stages ([`STAGES`]): the range is one, shared by graphics and compute.
fn push_bytes(
    fns: &vk::DeviceFns,
    layout: vk::PipelineLayout,
    cb: vk::CommandBuffer,
    offset: u32,
    data: &[u8],
) {
    debug_assert!(
        offset % 4 == 0
            && data.len() % 4 == 0
            && offset as usize + data.len() <= super::PUSH_BYTES as usize
    );
    // SAFETY: `cb` is recording; the layout is the bindless one with its single push range.
    unsafe {
        (fns.cmd_push_constants)(
            cb,
            layout,
            STAGES,
            offset,
            data.len() as u32,
            data.as_ptr().cast(),
        );
    }
}

/// The full-attachment viewport, Y flipped: the SPIR-V is built without `ADJUST_COORDINATE_SPACE`, so the height is
/// negative.
fn set_viewport(fns: &vk::DeviceFns, cb: vk::CommandBuffer, width: u32, height: u32) {
    let v = vk::Viewport {
        x: 0.0,
        y: height as f32,
        width: width as f32,
        height: -(height as f32),
        min_depth: 0.0,
        max_depth: 1.0,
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
