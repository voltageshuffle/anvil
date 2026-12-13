//! Queued uploads: [`Device::write_buffer`], [`Device::write_texture_data`] and the creation helpers that queue one.
//!
//! A write copies its bytes straight into the queued uploads' persistently mapped staging chunk (4 MiB, each new
//! chunk twice the last; a full chunk is retired, never copied, and released once the GPU read it) and notes a
//! copy. [`super::Surface::end_frame`] swaps the queue into the frame slot and records the copies at the start of
//! the frame's command buffer, in call order. Copies into buffers that existed before they were queued come behind
//! one barrier that orders them after every earlier access to a buffer: copies and fills
//! ([`super::CommandEncoder::fill_buffer`]), compute writes, and the vertex-input, indirect-argument and vertex /
//! fragment / compute shader reads; a fresh `create_buffer_init` buffer and image-only work skip it. After the
//! buffer copies one barrier makes them visible to all of those.
//!
//! With `upload-rebar`, `create_buffer_init` writes the contents straight into the new buffer when the device has
//! host-visible device-local memory on a heap past the 256 MiB window of a non-resizable BAR (`Place::Static`):
//! no staging copy, no copy command and no barrier, since nothing used a new buffer before. Without such memory
//! (decided once, when the allocator is made) or when it is full the buffer takes the staged path above. Later
//! `write_buffer` calls on such a buffer are staged copies as usual; image data is always staged.
//!
//! Textures made by `create_texture_with_data` are *uploaded* textures: written only here, resting in
//! `SHADER_READ_ONLY_OPTIMAL` (`READ_ONLY_OPTIMAL` for depth) and untracked (the tracker holds them as sampled for
//! good). Each run of writes to one wraps its copies in barriers `UNDEFINED` (first write) or the sampled layout ->
//! `TRANSFER_DST` -> the sampled layout. Other textures copy through the state tracker. Rows are tightly packed, so
//! `bufferRowLength` is the row's texels; staging offsets of texture data are 16-aligned.

use alloc::vec::Vec;

use anvil_vk as vk;

use anvil_scene::image::checked_image_byte_len;

use super::barriers::Batch;
use super::conv::{align_up, mip_dim};
use super::device::{Device, DeviceInner, Init};
use super::memory::{Allocation, Place};
use core::sync::atomic::Ordering;

use super::resources::{Buffer, Texture, TextureHot};
use super::types::{
    BufferAddress, BufferDescriptor, BufferInitDescriptor, BufferUsages, TextureDescriptor,
    TextureFormat,
};

const UPLOAD_CHUNK: u64 = 4 << 20;
/// A staging buffer larger than this is released once the workload stops needing it (`Staging::trim`).
const KEEP: u64 = 64 << 20;

/// A queued copy; `src` is the staging chunk holding its bytes at `src_offset`.
enum Pending {
    Buffer {
        dst: vk::Buffer,
        /// `dst`'s [`Buffer`] index, the key of the write spans.
        dst_id: u32,
        dst_offset: u64,
        src: vk::Buffer,
        src_offset: u64,
        size: u64,
    },
    Image {
        dst: Texture,
        mip: u32,
        layer: u32,
        src: vk::Buffer,
        src_offset: u64,
        row_bytes: u32,
    },
}

#[derive(Default)]
pub(super) struct Uploads {
    /// The mapped staging chunk the writes land in; the GPU reads it through the recorded copies.
    pub(super) staging: Staging,
    /// Bytes of `staging` used.
    len: u64,
    /// Chunks filled earlier in this batch (`reserve`); released by `trim` once the GPU is done with them.
    retired: Vec<Staging>,
    copies: Vec<Pending>,
    /// The render targets created since the last frame: each is cleared to zero (colour all-zero, depth 0.0) and
    /// then sits in the transfer-destination layout, as its tracker state says.
    clears: Vec<PendingClear>,
    /// Some queued copy writes a buffer that existed before it was queued: `record` needs the global barrier.
    orders_buffers: bool,
}

struct PendingClear {
    dst: Texture,
    /// Block compressed formats cannot be cleared: the staging chunk and offset of the zero block span to copy
    /// instead.
    compressed_src: Option<(vk::Buffer, u64)>,
}

impl Uploads {
    pub(super) fn is_empty(&self) -> bool {
        self.copies.is_empty() && self.clears.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.copies.clear();
        self.clears.clear();
        self.len = 0;
        self.orders_buffers = false;
    }

    /// `clear` after the frame was submitted: also counts the staging buffer's use for `Staging::trim`.
    pub(super) fn finish_frame(&mut self) {
        self.staging.small_uses = if self.len > KEEP {
            0
        } else {
            self.staging.small_uses.saturating_add(1)
        };
        self.clear();
    }

    /// Releases the retired chunks and an oversized staging buffer. Only valid when the GPU is done with them.
    pub(super) fn trim(&mut self, d: &DeviceInner) {
        for mut s in self.retired.drain(..) {
            s.release(d);
        }
        self.staging.trim(d);
    }

    /// Releases every staging buffer (teardown; the device is idle).
    pub(super) fn release(&mut self, d: &DeviceInner) {
        self.trim(d);
        self.staging.release(d);
    }

    pub(super) fn push_clear(&mut self, d: &DeviceInner, texture: Texture) {
        let t = d.textures.hot(texture.0);
        let compressed_src = if t.format.is_compressed() {
            let (block_w, block_h) = t.format.block_dimensions();
            let block_bytes = t.format.block_copy_size();
            let blocks = u64::from(t.size.width.div_ceil(block_w))
                * u64::from(t.size.height.div_ceil(block_h));
            let n = blocks * u64::from(block_bytes);
            let (p, src, at) = self.reserve(d, 16, n);
            // BC1 transparent black: equal zero endpoints, every selector 3 (the transparent entry). BC2 and BC3
            // zero blocks decode to transparent black.
            const BC1: [u8; 8] = [0, 0, 0, 0, 255, 255, 255, 255];
            // SAFETY: `p` is valid for `n` bytes of mapped staging; `n` is a multiple of the block size.
            unsafe {
                if t.format == TextureFormat::Bc1RgbaUnorm {
                    for i in 0..blocks as usize {
                        core::ptr::copy_nonoverlapping(BC1.as_ptr(), p.add(i * 8), 8);
                    }
                } else {
                    core::ptr::write_bytes(p, 0, n as usize);
                }
            }
            Some((src, at))
        } else {
            None
        };
        self.clears.push(PendingClear {
            dst: texture,
            compressed_src,
        });
    }

    /// `n` bytes of staging at `align`: the pointer (valid for `n` bytes until the next `reserve`), the staging
    /// buffer and the offset in it. A reservation that does not fit retires the current chunk (its bytes stay where
    /// they are, read by the copies already queued from it) and starts a new one of twice the size, at least `n`:
    /// nothing is copied, since reading a mapped upload buffer (write-combined, often device-local) back is slow.
    fn reserve(&mut self, d: &DeviceInner, align: u64, n: u64) -> (*mut u8, vk::Buffer, u64) {
        let mut at = align_up(self.len, align);
        if at + n > self.staging.size {
            let mut next = Staging::with_capacity(d, n.max(self.staging.size * 2));
            core::mem::swap(&mut self.staging, &mut next);
            if self.len > 0 {
                self.retired.push(next);
            } else {
                next.release(d);
            }
            at = 0;
        }
        self.len = at + n;
        let p = match self.staging.alloc {
            // SAFETY: the mapping holds `at + n` bytes.
            Some(a) => unsafe { a.mapped.0.add(at as usize) },
            // Only an empty reservation of an unused buffer gets here; nothing is written through it.
            None => core::ptr::NonNull::dangling().as_ptr(),
        };
        (p, self.staging.buffer, at)
    }

    /// `data` for `dst` at `offset`; `copy_size >= data.len()` zero-pads the copy. `fresh`: `dst` was created by
    /// the call that queues this write, so nothing earlier used it.
    pub(super) fn push_buffer(
        &mut self,
        d: &DeviceInner,
        dst: Buffer,
        offset: u64,
        data: &[u8],
        copy_size: u64,
        fresh: bool,
    ) {
        debug_assert!(
            offset + copy_size <= d.buffers.cold(dst.0).size,
            "write past the end of the buffer"
        );
        let dst_id = dst.0;
        let dst = d.buffers.hot(dst_id).raw;
        self.orders_buffers |= !fresh;
        let (p, src, at) = self.reserve(d, 1, copy_size);
        if let Some(Pending::Buffer {
            dst: last,
            dst_offset,
            src: last_src,
            src_offset,
            size,
            ..
        }) = self.copies.last_mut()
            && *last == dst
            && *last_src == src
            && *dst_offset + *size == offset
            && *src_offset + *size == at
        {
            *size += copy_size;
        } else {
            self.copies.push(Pending::Buffer {
                dst,
                dst_id,
                dst_offset: offset,
                src,
                src_offset: at,
                size: copy_size,
            });
        }
        // SAFETY: `p` is valid for `copy_size >= data.len()` bytes of mapped staging, which `data` (host memory)
        // does not overlap.
        unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
            core::ptr::write_bytes(p.add(data.len()), 0, copy_size as usize - data.len());
        }
    }

    pub(super) fn push_image(
        &mut self,
        d: &DeviceInner,
        texture: Texture,
        mip: u32,
        layer: u32,
        data: &[u8],
        row_bytes: u32,
    ) {
        let (p, src, at) = self.reserve(d, 16, data.len() as u64);
        // SAFETY: `p` is valid for `data.len()` bytes of mapped staging, which `data` does not overlap. The
        // alignment gap stays unwritten: no copy reads it.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
        self.copies.push(Pending::Image {
            dst: texture,
            mip,
            layer,
            src,
            src_offset: at,
            row_bytes,
        });
    }

    pub(super) fn record(&self, d: &DeviceInner, cb: vk::CommandBuffer, batch: &mut Batch) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        if self.is_empty() {
            return;
        }
        let fns = &d.fns;
        // Orders the buffer copies after everything earlier frames did to the same buffers (write-after-read and
        // write-after-write). Only copies into buffers that existed before need it: a fresh buffer's first write
        // has no earlier use, and images are ordered by their own barriers (the tracker's, the upload barriers).
        if self.orders_buffers {
            // Earlier frames' reads need only an execution dependency (write-after-read); their copies', fills'
            // (`CLEAR` stage) and compute shaders' writes also need the write made available (write-after-write).
            memory_barrier(
                fns,
                cb,
                S::COPY
                    | S::CLEAR
                    | S::VERTEX_INPUT
                    | S::VERTEX_SHADER
                    | S::FRAGMENT_SHADER
                    | S::COMPUTE_SHADER
                    | S::DRAW_INDIRECT,
                A::TRANSFER_WRITE | A::SHADER_STORAGE_WRITE,
                S::COPY,
                A::TRANSFER_WRITE,
            );
        }
        self.record_clears(d, cb, batch);
        if self.copies.is_empty() {
            return;
        }
        // The staging chunks hold every copy's bytes (written by the pushes; the GPU finished with their last use
        // when the slot's fence was waited).

        // Buffers: runs of ascending regions of one buffer from one chunk are one copy command.
        let mut regions = core::mem::take(&mut batch.buffer_regions);
        let mut spans = core::mem::take(&mut batch.buffer_write_spans);
        // The open run: its chunk, its buffer (raw and index), first offset and end.
        let mut run: Option<(vk::Buffer, vk::Buffer, u32, u64, u64)> = None;
        for c in &self.copies {
            let Pending::Buffer {
                dst,
                dst_id,
                dst_offset,
                src,
                src_offset,
                size,
            } = c
            else {
                continue;
            };
            let raw = *dst;
            let end = dst_offset + size;
            if let Some((from, buf, id, start, max_end)) = run
                && !(from == *src && buf == raw && *dst_offset >= max_end)
            {
                copy_buffer_run(fns, cb, from, buf, &mut regions);
                spans.widen(id, start, max_end);
                run = None;
            }
            // An overlapping or backwards write to a buffer written since the last copy barrier: the later write
            // must win, so it waits for everything before it (the span is the bounding range, a superset).
            if let Some((s, e)) = spans.get(*dst_id)
                && *dst_offset < e
                && s < end
            {
                if let Some((from, buf, ..)) = run.take() {
                    copy_buffer_run(fns, cb, from, buf, &mut regions);
                }
                memory_barrier(
                    fns,
                    cb,
                    S::COPY,
                    A::TRANSFER_WRITE,
                    S::COPY,
                    A::TRANSFER_WRITE,
                );
                spans.clear();
            }
            run = Some(match run {
                Some((from, buf, id, start, _)) => (from, buf, id, start, end),
                None => (*src, raw, *dst_id, *dst_offset, end),
            });
            let mut r = vk::BufferCopy2::default();
            r.src_offset = *src_offset;
            r.dst_offset = *dst_offset;
            r.size = *size;
            regions.push(r);
        }
        if let Some((from, buf, ..)) = run {
            copy_buffer_run(fns, cb, from, buf, &mut regions);
            buffer_writes_barrier(fns, cb);
        }
        spans.clear();
        batch.buffer_write_spans = spans;

        // Textures: runs of one texture from one chunk are one copy command behind one barrier batch. Writing a
        // subresource again ends the run first, so the second write waits for the first; a chunk change ends the
        // copy command only (the layout opening and closing stay around the texture's whole run).
        let mut image_regions = core::mem::take(&mut batch.image_regions);
        let mut written = core::mem::take(&mut batch.written);
        let mut run_image = vk::Image::NULL;
        let mut run_src = vk::Buffer::NULL;
        let mut run_close: Option<vk::ImageMemoryBarrier2> = None;
        for c in &self.copies {
            let Pending::Image {
                dst,
                mip,
                layer,
                src,
                src_offset,
                row_bytes,
            } = c
            else {
                continue;
            };
            let t = d.textures.hot(dst.0);
            if run_image == t.raw && written.contains(&(*mip, *layer)) {
                // Writing a subresource again: the second write waits for the first, inside one transfer-layout
                // run (the layout opening and closing stay around the whole run).
                copy_image_run(fns, cb, run_src, run_image, batch, &mut image_regions, None);
                memory_barrier(
                    fns,
                    cb,
                    S::COPY,
                    A::TRANSFER_WRITE,
                    S::COPY,
                    A::TRANSFER_WRITE,
                );
                written.clear();
            } else if run_image == t.raw && run_src != *src {
                copy_image_run(fns, cb, run_src, run_image, batch, &mut image_regions, None);
            } else if run_image != t.raw {
                copy_image_run(
                    fns,
                    cb,
                    run_src,
                    run_image,
                    batch,
                    &mut image_regions,
                    run_close.take(),
                );
                written.clear();
                run_image = t.raw;
                if t.uploaded {
                    let first = !t.written.swap(true, Ordering::Relaxed);
                    let sampled = sampled_layout(t);
                    let old = if first {
                        vk::ImageLayout::UNDEFINED
                    } else {
                        sampled
                    };
                    batch.images.push(upload_barrier(
                        t,
                        old,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ));
                    run_close = Some(upload_barrier(
                        t,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        sampled,
                    ));
                }
            }
            run_src = *src;
            written.push((*mip, *layer));
            // A tracked texture is never written by the upload path (see the module docs).
            debug_assert!(
                t.uploaded,
                "write_texture on a texture that was not made with data"
            );
            let (block_w, _) = t.format.block_dimensions();
            let mut r = vk::BufferImageCopy2::default();
            r.buffer_offset = *src_offset;
            r.buffer_row_length = row_bytes / t.format.block_copy_size() * block_w;
            r.image_subresource = vk::ImageSubresourceLayers {
                aspect_mask: super::conv::aspect(t.format),
                mip_level: *mip,
                base_array_layer: *layer,
                layer_count: 1,
            };
            r.image_extent = vk::Extent3D {
                width: mip_dim(t.size.width, *mip),
                height: mip_dim(t.size.height, *mip),
                depth: 1,
            };
            image_regions.push(r);
        }
        copy_image_run(
            fns,
            cb,
            run_src,
            run_image,
            batch,
            &mut image_regions,
            run_close.take(),
        );
        batch.buffer_regions = regions;
        batch.image_regions = image_regions;
        batch.written = written;
        batch.flush(fns, cb);
    }
}

impl Uploads {
    fn record_clears(&self, d: &DeviceInner, cb: vk::CommandBuffer, batch: &mut Batch) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        let fns = &d.fns;
        if self.clears.is_empty() {
            return;
        }
        for c in &self.clears {
            let mut b = upload_barrier(
                d.textures.hot(c.dst.0),
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            b.dst_stage_mask = S::COPY | S::CLEAR;
            b.dst_access_mask = A::TRANSFER_WRITE;
            batch.images.push(b);
        }
        batch.flush(fns, cb);
        for c in &self.clears {
            let t = d.textures.hot(c.dst.0);
            if let Some((src, src_offset)) = c.compressed_src {
                // Compressed formats cannot be cleared: copy the staged zero blocks into every layer and mip
                // (smaller mips read a prefix of identical blocks).
                let mut regions = core::mem::take(&mut batch.image_regions);
                for layer in 0..t.size.depth_or_array_layers {
                    for mip in 0..t.mips {
                        let mut r = vk::BufferImageCopy2::default();
                        r.buffer_offset = src_offset;
                        r.image_subresource = vk::ImageSubresourceLayers {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: mip,
                            base_array_layer: layer,
                            layer_count: 1,
                        };
                        r.image_extent = vk::Extent3D {
                            width: mip_dim(t.size.width, mip),
                            height: mip_dim(t.size.height, mip),
                            depth: 1,
                        };
                        regions.push(r);
                    }
                }
                let mut info = vk::CopyBufferToImageInfo2::default();
                info.src_buffer = src;
                info.dst_image = t.raw;
                info.dst_image_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
                info.region_count = regions.len() as u32;
                info.p_regions = regions.as_ptr();
                // SAFETY: `cb` is recording outside a pass; the image is in `TRANSFER_DST_OPTIMAL` after the
                // batch; the regions outlive the call.
                unsafe { (fns.cmd_copy_buffer_to_image2)(cb, &info) };
                regions.clear();
                batch.image_regions = regions;
                continue;
            }
            let range = vk::ImageSubresourceRange {
                aspect_mask: super::conv::aspect(t.format),
                base_mip_level: 0,
                level_count: t.mips,
                base_array_layer: 0,
                layer_count: t.size.depth_or_array_layers,
            };
            // SAFETY: `cb` is recording outside a pass; the image is in `TRANSFER_DST_OPTIMAL` after the batch.
            unsafe {
                if t.format.is_depth() {
                    let v = vk::ClearDepthStencilValue {
                        depth: 0.0,
                        stencil: 0,
                    };
                    (fns.cmd_clear_depth_stencil_image)(
                        cb,
                        t.raw,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &v,
                        1,
                        &range,
                    );
                } else {
                    let v = vk::ClearColorValue::default();
                    (fns.cmd_clear_color_image)(
                        cb,
                        t.raw,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &v,
                        1,
                        &range,
                    );
                }
            }
        }
    }
}

/// The layout an uploaded texture rests in.
fn sampled_layout(t: &TextureHot) -> vk::ImageLayout {
    if t.format.is_depth() {
        vk::ImageLayout::READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    }
}

fn upload_barrier(
    t: &TextureHot,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2 {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let mut b = vk::ImageMemoryBarrier2::default();
    if new == vk::ImageLayout::TRANSFER_DST_OPTIMAL {
        b.src_stage_mask = if old == vk::ImageLayout::UNDEFINED {
            S::NONE
        } else {
            // Whatever may still read the sampled layout (a depth texture also as a read-only attachment).
            super::barriers::Use::Sampled.params(t.format.is_depth()).1
        };
        b.dst_stage_mask = S::COPY;
        b.dst_access_mask = A::TRANSFER_WRITE;
    } else {
        b.src_stage_mask = S::COPY;
        b.src_access_mask = A::TRANSFER_WRITE;
        // The bindless set is visible to compute too.
        b.dst_stage_mask = S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COMPUTE_SHADER;
        b.dst_access_mask = A::SHADER_SAMPLED_READ;
    }
    b.old_layout = old;
    b.new_layout = new;
    b.src_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
    b.dst_queue_family_index = vk::QUEUE_FAMILY_IGNORED;
    b.image = t.raw;
    b.subresource_range = vk::ImageSubresourceRange {
        aspect_mask: super::conv::aspect(t.format),
        base_mip_level: 0,
        level_count: t.mips,
        base_array_layer: 0,
        layer_count: t.size.depth_or_array_layers,
    };
    b
}

pub(super) fn buffer_writes_barrier(fns: &vk::DeviceFns, cb: vk::CommandBuffer) {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    memory_barrier(
        fns,
        cb,
        S::COPY,
        A::TRANSFER_WRITE,
        S::VERTEX_INPUT
            | S::VERTEX_SHADER
            | S::FRAGMENT_SHADER
            | S::COMPUTE_SHADER
            | S::DRAW_INDIRECT
            | S::COPY
            | S::CLEAR,
        A::VERTEX_ATTRIBUTE_READ
            | A::INDEX_READ
            | A::UNIFORM_READ
            | A::SHADER_READ
            | A::INDIRECT_COMMAND_READ
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE
            | A::SHADER_STORAGE_WRITE,
    );
}

pub(super) fn memory_barrier(
    fns: &vk::DeviceFns,
    cb: vk::CommandBuffer,
    src_stage: vk::PipelineStageFlags2,
    src_access: vk::AccessFlags2,
    dst_stage: vk::PipelineStageFlags2,
    dst_access: vk::AccessFlags2,
) {
    let mut b = vk::MemoryBarrier2::default();
    b.src_stage_mask = src_stage;
    b.src_access_mask = src_access;
    b.dst_stage_mask = dst_stage;
    b.dst_access_mask = dst_access;
    let mut dep = vk::DependencyInfo::default();
    dep.memory_barrier_count = 1;
    dep.p_memory_barriers = &b;
    // SAFETY: `cb` is recording; the barrier outlives the call.
    unsafe { (fns.cmd_pipeline_barrier2)(cb, &dep) };
}

fn copy_buffer_run(
    fns: &vk::DeviceFns,
    cb: vk::CommandBuffer,
    src: vk::Buffer,
    dst: vk::Buffer,
    regions: &mut Vec<vk::BufferCopy2>,
) {
    if regions.is_empty() {
        return;
    }
    let mut info = vk::CopyBufferInfo2::default();
    info.src_buffer = src;
    info.dst_buffer = dst;
    info.region_count = regions.len() as u32;
    info.p_regions = regions.as_ptr();
    // SAFETY: `cb` is recording; the regions outlive the call.
    unsafe { (fns.cmd_copy_buffer2)(cb, &info) };
    regions.clear();
}

fn copy_image_run(
    fns: &vk::DeviceFns,
    cb: vk::CommandBuffer,
    src: vk::Buffer,
    dst: vk::Image,
    batch: &mut Batch,
    regions: &mut Vec<vk::BufferImageCopy2>,
    close: Option<vk::ImageMemoryBarrier2>,
) {
    batch.flush(fns, cb);
    if regions.is_empty() {
        return;
    }
    let mut info = vk::CopyBufferToImageInfo2::default();
    info.src_buffer = src;
    info.dst_image = dst;
    info.dst_image_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
    info.region_count = regions.len() as u32;
    info.p_regions = regions.as_ptr();
    // SAFETY: `cb` is recording; the regions outlive the call.
    unsafe { (fns.cmd_copy_buffer_to_image2)(cb, &info) };
    regions.clear();
    batch.images.extend(close);
}

pub(super) struct Staging {
    /// The buffer's table row, meaningful while `alloc` is `Some`.
    handle: Buffer,
    pub(super) buffer: vk::Buffer,
    pub(super) alloc: Option<Allocation>,
    size: u64,
    /// Consecutive uses of this allocation that stayed within `KEEP`.
    small_uses: u8,
}

impl Default for Staging {
    fn default() -> Self {
        Self::new()
    }
}

impl Staging {
    pub(super) const fn new() -> Self {
        Self {
            handle: Buffer(0),
            buffer: vk::Buffer::NULL,
            alloc: None,
            size: 0,
            small_uses: 0,
        }
    }

    /// A new staging buffer of at least `need` bytes: x2 from `UPLOAD_CHUNK`.
    fn with_capacity(d: &DeviceInner, need: u64) -> Self {
        let mut size = UPLOAD_CHUNK;
        while size < need {
            size *= 2;
        }
        let handle = d.new_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            BufferUsages::empty(),
            Place::Upload,
            true,
            Some("upload staging"),
        );
        Self {
            handle,
            buffer: d.buffers.hot(handle.0).raw,
            alloc: Some(d.buffers.cold(handle.0).alloc),
            size,
            small_uses: 0,
        }
    }

    pub(super) fn release(&mut self, d: &DeviceInner) {
        if self.alloc.take().is_some() {
            d.bury(super::device::Dead::Buffer(self.handle));
        }
        self.buffer = vk::Buffer::NULL;
        self.size = 0;
        self.small_uses = 0;
    }

    pub(super) fn trim(&mut self, d: &DeviceInner) {
        if self.size > KEEP && self.small_uses >= 3 {
            self.release(d);
        }
    }
}

impl Device {
    /// Queues `data` for `dst` at `offset`: the frame's writes land in call order before any of its commands,
    /// through one staging copy per frame. A write continuing the previous one (same buffer, next bytes) joins
    /// its copy. `offset` and `data.len()` are multiples of 4.
    pub fn write_buffer(&self, dst: Buffer, offset: BufferAddress, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.0
            .pending
            .lock()
            .push_buffer(self.0, dst, offset, data, data.len() as u64, false);
    }

    /// Queues `data` for the start of `dst`, zero-padded to a multiple of 4 bytes (the padding is written too).
    pub(crate) fn write_buffer_padded(&self, dst: Buffer, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let size = (data.len() as u64).next_multiple_of(4);
        self.0
            .pending
            .lock()
            .push_buffer(self.0, dst, 0, data, size, false);
    }

    /// A buffer of `contents.len()` rounded up to 4, its contents queued like [`Self::write_buffer`]. `COPY_DST`
    /// is added to the usage.
    pub fn create_buffer_init(&self, desc: &BufferInitDescriptor<'_>) -> Buffer {
        let size = (desc.contents.len() as u64).next_multiple_of(4);
        #[cfg(feature = "upload-rebar")]
        if let Some(buffer) = self.create_buffer_written(desc, size) {
            return buffer;
        }
        let buffer = self.create_buffer(&BufferDescriptor {
            label: desc.label,
            size,
            usage: desc.usage | BufferUsages::COPY_DST,
        });
        if size > 0 {
            // A new buffer: nothing earlier touched it, so the copy needs no dependency on earlier frames.
            self.0
                .pending
                .lock()
                .push_buffer(self.0, buffer, 0, desc.contents, size, true);
        }
        buffer
    }

    /// `create_buffer_init` with the contents written by the CPU into host-visible device-local memory: `None` when
    /// the device has no such memory, there is none left for a buffer of `size` bytes, or the buffer is a readback
    /// one.
    #[cfg(feature = "upload-rebar")]
    fn create_buffer_written(&self, desc: &BufferInitDescriptor<'_>, size: u64) -> Option<Buffer> {
        let usage = desc.usage | BufferUsages::COPY_DST;
        let d = self.0;
        if size == 0 || usage.contains(BufferUsages::MAP_READ) || !d.allocator.lock().has_static {
            return None;
        }
        let buffer = d
            .try_new_buffer(
                size,
                super::conv::buffer_usage(usage),
                usage,
                Place::Static,
                false,
                desc.label,
            )
            .ok()?;
        let p = d.buffers.cold(buffer.0).alloc.mapped.0;
        let n = desc.contents.len();
        // SAFETY: `Place::Static` memory is host-visible and persistently mapped, holding `size >= n` bytes at `p`;
        // the contents (host memory) do not overlap it, and no GPU work has used the new buffer.
        unsafe {
            core::ptr::copy_nonoverlapping(desc.contents.as_ptr(), p, n);
            core::ptr::write_bytes(p.add(n), 0, size as usize - n);
        }
        Some(buffer)
    }

    /// A texture with `data` queued as its contents: layer-major, each layer's mip chain largest first, rows
    /// of blocks tightly packed. `COPY_DST` is added to the usage.
    pub fn create_texture_with_data(&self, desc: &TextureDescriptor<'_>, data: &[u8]) -> Texture {
        // The whole payload is checked before anything is created or queued: the loop below relies on it.
        assert_eq!(
            checked_image_byte_len(
                desc.size.width,
                desc.size.height,
                desc.size.depth_or_array_layers,
                desc.mip_level_count,
                desc.format
            ),
            Some(data.len()),
            "texture data holds {} bytes, which does not match the descriptor's layout",
            data.len()
        );
        let texture = self.create_texture_impl(
            &TextureDescriptor {
                label: desc.label,
                size: desc.size,
                mip_level_count: desc.mip_level_count,
                format: desc.format,
                usage: desc.usage | super::types::TextureUsages::COPY_DST,
            },
            Init::Uploaded,
        );
        self.queue_texture_data(texture, data);
        texture
    }

    /// Queues `data` over every layer and mip of `texture` (same layout as [`Self::create_texture_with_data`]),
    /// under one lock. `data.len()` must be exactly the texture's payload size.
    pub fn write_texture_data(&self, texture: Texture, data: &[u8]) {
        let t = self.0.textures.hot(texture.0);
        assert_eq!(
            checked_image_byte_len(
                t.size.width,
                t.size.height,
                t.size.depth_or_array_layers,
                t.mips,
                t.format
            ),
            Some(data.len()),
            "texture data holds {} bytes, which does not match the texture's layout",
            data.len()
        );
        self.queue_texture_data(texture, data);
    }

    /// The one subresource loop: `data` must already be checked against `texture`'s layout.
    fn queue_texture_data(&self, texture: Texture, data: &[u8]) {
        let t = self.0.textures.hot(texture.0);
        let (block_w, block_h) = t.format.block_dimensions();
        let block_bytes = t.format.block_copy_size();
        let mut offset = 0usize;
        let mut up = self.0.pending.lock();
        for layer in 0..t.size.depth_or_array_layers {
            for mip in 0..t.mips {
                let (w, h) = (mip_dim(t.size.width, mip), mip_dim(t.size.height, mip));
                let row_bytes = w.div_ceil(block_w) * block_bytes;
                let len = row_bytes as usize * h.div_ceil(block_h) as usize;
                let end = offset + len;
                up.push_image(self.0, texture, mip, layer, &data[offset..end], row_bytes);
                offset = end;
            }
        }
    }
}
