//! The texture-state tracker: what every texture subresource was last used for, so a pass or a copy can emit
//! exactly the image barriers it needs.
//!
//! A texture owns one slot (its texture id) holding a [`Use`] per `layer * mips + mip`, or one [`Use`] for the
//! whole texture while they agree. [`TextureStates::transition`] moves a range to a new use and appends the
//! barriers into a [`Batch`] (contiguous subresources with the same old use merge); the caller emits the batch as
//! one `vkCmdPipelineBarrier2`. Transitions happen under one lock, in submission order, so the tracker's
//! view is the order the GPU executes.
//!
//! A barrier is emitted when the use changes or the old use wrote (write-after-write and write-after-read need an
//! execution dependency; read-after-read needs nothing).
//!
//! Buffers are not tracked: [`buffer_use_params`] gives the stages and accesses of a [`BufferUse`], and
//! [`super::CommandEncoder::buffer_barrier`] emits one memory barrier between two of them.

use anvil_platform::vec::Vec;

use anvil_vk as vk;

use super::types::BufferUse;

/// The stages and accesses of the uses in `u` (their union).
pub(super) fn buffer_use_params(u: BufferUse) -> (vk::PipelineStageFlags2, vk::AccessFlags2) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let mut stage = S::NONE;
    let mut access = A::NONE;
    for (bit, s, a) in [
        (
            BufferUse::TRANSFER_WRITE,
            S::ALL_TRANSFER,
            A::TRANSFER_WRITE,
        ),
        (
            BufferUse::COMPUTE_WRITE,
            S::COMPUTE_SHADER,
            A::SHADER_STORAGE_WRITE,
        ),
        (
            BufferUse::COMPUTE_READ,
            S::COMPUTE_SHADER,
            A::SHADER_STORAGE_READ,
        ),
        (
            BufferUse::INDIRECT_READ,
            S::DRAW_INDIRECT,
            A::INDIRECT_COMMAND_READ,
        ),
        (
            BufferUse::SHADER_READ,
            S::VERTEX_SHADER | S::FRAGMENT_SHADER,
            A::SHADER_STORAGE_READ,
        ),
        (BufferUse::HOST_READ, S::HOST, A::HOST_READ),
    ] {
        if u.intersects(bit) {
            stage |= s;
            access |= a;
        }
    }
    (stage, access)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Use {
    Undefined,
    Acquired,
    /// Sampled by shaders, compute included (a depth texture: `READ_ONLY_OPTIMAL`, also a read-only depth attachment).
    Sampled,
    ColorWrite,
    DepthWrite,
    CopySrc,
    CopyDst,
    Present,
}

impl Use {
    fn is_write(self) -> bool {
        matches!(self, Self::ColorWrite | Self::DepthWrite | Self::CopyDst)
    }

    pub(super) fn params(
        self,
        depth: bool,
    ) -> (vk::ImageLayout, vk::PipelineStageFlags2, vk::AccessFlags2) {
        use vk::{AccessFlags2 as A, ImageLayout as L, PipelineStageFlags2 as S};
        match self {
            Self::Undefined => (L::UNDEFINED, S::NONE, A::NONE),
            Self::Acquired => (L::UNDEFINED, S::COLOR_ATTACHMENT_OUTPUT, A::NONE),
            Self::Sampled if depth => (
                L::READ_ONLY_OPTIMAL,
                S::VERTEX_SHADER
                    | S::FRAGMENT_SHADER
                    | S::COMPUTE_SHADER
                    | S::EARLY_FRAGMENT_TESTS
                    | S::LATE_FRAGMENT_TESTS,
                A::SHADER_SAMPLED_READ | A::DEPTH_STENCIL_ATTACHMENT_READ,
            ),
            Self::Sampled => (
                L::SHADER_READ_ONLY_OPTIMAL,
                S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COMPUTE_SHADER,
                A::SHADER_SAMPLED_READ,
            ),
            Self::ColorWrite => (
                L::COLOR_ATTACHMENT_OPTIMAL,
                S::COLOR_ATTACHMENT_OUTPUT,
                A::COLOR_ATTACHMENT_READ | A::COLOR_ATTACHMENT_WRITE,
            ),
            Self::DepthWrite => (
                L::ATTACHMENT_OPTIMAL,
                S::EARLY_FRAGMENT_TESTS | S::LATE_FRAGMENT_TESTS,
                A::DEPTH_STENCIL_ATTACHMENT_READ | A::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
            Self::CopySrc => (L::TRANSFER_SRC_OPTIMAL, S::COPY, A::TRANSFER_READ),
            // Copies and the first-read zero fill (`vkCmdClear*Image` runs in the CLEAR stage).
            Self::CopyDst => (
                L::TRANSFER_DST_OPTIMAL,
                S::COPY | S::CLEAR,
                A::TRANSFER_WRITE,
            ),
            Self::Present => (L::PRESENT_SRC_KHR, S::NONE, A::NONE),
        }
    }
}

#[derive(Default)]
struct State {
    layers: u32,
    mips: u32,
    depth: bool,
    /// The one use of every subresource, while they agree; `uses` is stale then.
    uniform: Option<Use>,
    /// A use per `layer * mips + mip`, valid while `uniform` is `None`. Kept allocated once split.
    uses: Vec<Use>,
}

#[derive(Default)]
pub(super) struct TextureStates {
    /// Indexed by texture id; a freed row is the empty default.
    slots: Vec<State>,
}

#[derive(Default)]
pub(super) struct Batch {
    pub(super) images: Vec<vk::ImageMemoryBarrier2>,
    /// Upload recording scratch, kept so the frame's copies do not allocate.
    pub(super) buffer_regions: Vec<vk::BufferCopy2>,
    pub(super) image_regions: Vec<vk::BufferImageCopy2>,
    pub(super) written: Vec<(u32, u32)>,
    /// The stage the frame's first use of the acquired swapchain image needs the acquire semaphore waited at.
    pub(super) acquire_stage: vk::PipelineStageFlags2,
    /// Per buffer, the bounding half-open range of the copies emitted since the last copy-to-copy barrier.
    pub(super) buffer_write_spans: WriteSpans,
}

/// Per-[`super::Buffer`] index write ranges, `(u64::MAX, 0)` for none; `touched` lists the set ones for the reset.
#[derive(Default)]
pub(super) struct WriteSpans {
    spans: Vec<(u64, u64)>,
    touched: Vec<u32>,
}

impl WriteSpans {
    pub(super) fn get(&self, id: u32) -> Option<(u64, u64)> {
        self.spans.get(id as usize).copied().filter(|s| s.0 < s.1)
    }

    pub(super) fn widen(&mut self, id: u32, start: u64, end: u64) {
        let i = id as usize;
        if i >= self.spans.len() {
            self.spans.resize(i + 1, (u64::MAX, 0));
        }
        let span = &mut self.spans[i];
        if span.0 >= span.1 {
            self.touched.push(id);
        }
        span.0 = span.0.min(start);
        span.1 = span.1.max(end);
    }

    pub(super) fn clear(&mut self) {
        for id in self.touched.drain(..) {
            self.spans[id as usize] = (u64::MAX, 0);
        }
    }
}

// SAFETY: the barriers' and copy regions' `p_next` is always null; the vectors are plain data.
unsafe impl Send for Batch {}
// SAFETY: as above.
unsafe impl Sync for Batch {}

impl Batch {
    fn push(&mut self, b: vk::ImageMemoryBarrier2) {
        if let Some(last) = self.images.last_mut()
            && last.image == b.image
            && last.old_layout == b.old_layout
            && last.new_layout == b.new_layout
            && last.src_stage_mask == b.src_stage_mask
            && last.src_access_mask == b.src_access_mask
            && last.dst_stage_mask == b.dst_stage_mask
            && last.dst_access_mask == b.dst_access_mask
            && last.subresource_range.aspect_mask == b.subresource_range.aspect_mask
        {
            let (lr, br) = (&mut last.subresource_range, &b.subresource_range);
            if lr.base_array_layer == br.base_array_layer
                && lr.layer_count == br.layer_count
                && lr.base_mip_level + lr.level_count == br.base_mip_level
            {
                lr.level_count += br.level_count;
                return;
            }
            if lr.base_mip_level == br.base_mip_level
                && lr.level_count == br.level_count
                && lr.base_array_layer + lr.layer_count == br.base_array_layer
            {
                lr.layer_count += br.layer_count;
                return;
            }
        }
        self.images.push(b);
    }

    pub(super) fn flush(&mut self, fns: &vk::DeviceFns, cb: vk::CommandBuffer) {
        if self.images.is_empty() {
            return;
        }
        let mut dep = vk::DependencyInfo::default();
        dep.image_memory_barrier_count = self.images.len() as u32;
        dep.p_image_memory_barriers = self.images.as_ptr();
        // SAFETY: `cb` is recording; the barriers live across the call.
        unsafe { (fns.cmd_pipeline_barrier2)(cb, &dep) };
        self.images.clear();
    }
}

#[derive(Clone, Copy)]
pub(super) struct Range {
    pub(super) mip: u32,
    pub(super) mips: u32,
    pub(super) layer: u32,
    pub(super) layers: u32,
}

impl TextureStates {
    pub(super) fn init(&mut self, id: u32, layers: u32, mips: u32, depth: bool, initial: Use) {
        let id = id as usize;
        if self.slots.len() <= id {
            self.slots.resize_with(id + 1, State::default);
        }
        self.slots[id] = State {
            layers,
            mips,
            depth,
            uniform: Some(initial),
            uses: Vec::new(),
        };
    }

    pub(super) fn free(&mut self, id: u32) {
        self.slots[id as usize] = State::default();
    }

    pub(super) fn reset(&mut self, id: u32, u: Use) {
        self.slots[id as usize].uniform = Some(u);
    }

    /// Moves `range` of texture `id` (image `image`) to `new`, appending the barriers it needs to `out`.
    /// `discard` drops the old contents (the pass clears or the whole range is overwritten): the barrier's old
    /// layout is `UNDEFINED`.
    pub(super) fn transition(
        &mut self,
        id: u32,
        image: vk::Image,
        range: Range,
        new: Use,
        discard: bool,
        out: &mut Batch,
    ) {
        let state = &mut self.slots[id as usize];
        let full = range.mip == 0
            && range.mips == state.mips
            && range.layer == 0
            && range.layers == state.layers;
        let depth = state.depth;
        let aspect = if depth {
            vk::ImageAspectFlags::DEPTH
        } else {
            vk::ImageAspectFlags::COLOR
        };
        let mut emit = |old: Use, mip: u32, mips: u32, layer: u32, layers: u32| {
            if old == new && !old.is_write() {
                return;
            }
            let (old_layout, mut src_stage, src_access) = old.params(depth);
            if old == Use::Acquired {
                // The acquire semaphore is waited at the stage of the image's first use.
                src_stage = if new == Use::CopySrc {
                    vk::PipelineStageFlags2::COPY
                } else {
                    vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT
                };
                debug_assert!(out.acquire_stage == vk::PipelineStageFlags2::NONE);
                out.acquire_stage = src_stage;
            }
            let (new_layout, dst_stage, dst_access) = new.params(depth);
            let mut b = vk::ImageMemoryBarrier2::default();
            b.src_stage_mask = src_stage;
            b.src_access_mask = src_access;
            b.dst_stage_mask = dst_stage;
            b.dst_access_mask = dst_access;
            b.old_layout = if discard {
                vk::ImageLayout::UNDEFINED
            } else {
                old_layout
            };
            b.new_layout = new_layout;
            b.src_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
            b.dst_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
            b.image = image;
            b.subresource_range = vk::ImageSubresourceRange {
                aspect_mask: aspect,
                base_mip_level: mip,
                level_count: mips,
                base_array_layer: layer,
                layer_count: layers,
            };
            out.push(b);
        };
        if let Some(old) = state.uniform {
            if full {
                emit(old, 0, range.mips, 0, range.layers);
                state.uniform = Some(new);
                return;
            }
            if old == new && !old.is_write() {
                return;
            }
            state.uses.clear();
            state.uses.resize((state.layers * state.mips) as usize, old);
            state.uniform = None;
        }
        let uses = &mut state.uses;
        for layer in range.layer..range.layer + range.layers {
            // Runs of mips with the same old use become one barrier.
            let row = (layer * state.mips) as usize;
            let mut mip = range.mip;
            let end = range.mip + range.mips;
            while mip < end {
                let old = uses[row + mip as usize];
                let mut run_end = mip + 1;
                while run_end < end && uses[row + run_end as usize] == old {
                    run_end += 1;
                }
                emit(old, mip, run_end - mip, layer, 1);
                if !full {
                    for u in &mut uses[row + mip as usize..row + run_end as usize] {
                        *u = new;
                    }
                }
                mip = run_end;
            }
        }
        if full {
            state.uniform = Some(new);
        }
    }
}
