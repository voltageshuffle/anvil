//! Queued uploads: [`Device::write_buffer`], [`Device::write_texture`] and the creation helpers that queue one.
//!
//! A write copies its bytes straight into the queued uploads' persistently mapped staging buffer (grown x2 from
//! 4 MiB) and notes a copy. [`super::Surface::end_frame`] swaps the queue into the frame slot and records the copies at
//! the start of the frame's command buffer, in call order, behind one global barrier that orders them after
//! everything the earlier frames did to the same memory. Textures made by `create_texture_with_data` are
//! *uploaded* textures: they are written only here, live in `SHADER_READ_ONLY_OPTIMAL` and are not tracked (the
//! tracker holds them as sampled for good). Each run of writes to one wraps the copies in barriers
//! `UNDEFINED` (first write) or `SHADER_READ_ONLY` -> `TRANSFER_DST` -> `SHADER_READ_ONLY`. Other textures copy
//! through the state tracker. Rows are tightly packed, so `bufferRowLength` is the row's texels; staging offsets of
//! texture data are 16-aligned.

use alloc::vec::Vec;

use anvil_vk as vk;

use super::barriers::Batch;
use super::conv::{align_up, mip_dim};
use super::device::{Device, DeviceInner};
use super::memory::{Allocation, Place};
use core::sync::atomic::Ordering;

use super::resources::{Buffer, Texture, TextureInner};
use super::types::{
    BufferAddress, BufferDescriptor, BufferInitDescriptor, BufferUsages, Extent3d,
    TextureDescriptor,
};

const UPLOAD_CHUNK: u64 = 4 << 20;
/// A staging buffer larger than this is released after the frame (one huge load must not pin memory).
const KEEP: u64 = 64 << 20;

enum Pending {
    Buffer {
        dst: Buffer,
        dst_offset: u64,
        src_offset: u64,
        size: u64,
    },
    Image {
        dst: Texture,
        mip: u32,
        layer: u32,
        src_offset: u64,
        row_bytes: u32,
        extent: Extent3d,
    },
}

#[derive(Default)]
pub(super) struct Uploads {
    /// The mapped staging buffer the writes land in; the GPU reads it through the recorded copies.
    pub(super) staging: Staging,
    /// Bytes of `staging` used.
    len: u64,
    copies: Vec<Pending>,
    /// The render targets created since the last frame: each is cleared to zero (colour all-zero, depth 0.0) and
    /// then sits in the transfer-destination layout, as its tracker state says.
    clears: Vec<Texture>,
}

impl Uploads {
    pub(super) fn is_empty(&self) -> bool {
        self.copies.is_empty() && self.clears.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.copies.clear();
        self.clears.clear();
        self.len = 0;
    }

    /// Releases an oversized staging buffer. Only valid when the GPU is done with it.
    pub(super) fn trim(&mut self, d: &DeviceInner) {
        self.staging.trim(d);
    }

    pub(super) fn push_clear(&mut self, texture: &Texture) {
        self.clears.push(texture.clone());
    }

    /// `n` bytes of staging at `align`, growing (and copying the used bytes over) when they do not fit. The
    /// returned pointer is valid for `n` bytes until the next `reserve`.
    fn reserve(&mut self, d: &DeviceInner, align: u64, n: u64) -> *mut u8 {
        let at = align_up(self.len, align);
        let need = at + n;
        if need > self.staging.size {
            let mut grown = Staging::with_capacity(d, need);
            if let (Some(old), Some(new)) = (self.staging.alloc, grown.alloc)
                && self.len > 0
            {
                // SAFETY: both mappings hold at least `len` bytes (the old one was reserved up to it) and
                // are distinct buffers.
                unsafe {
                    core::ptr::copy_nonoverlapping(old.mapped.0, new.mapped.0, self.len as usize)
                };
            }
            core::mem::swap(&mut self.staging, &mut grown);
            grown.release(d);
        }
        self.len = need;
        match self.staging.alloc {
            // SAFETY: the mapping holds `need` bytes, `at <= need`.
            Some(a) => unsafe { a.mapped.0.add(at as usize) },
            // Only an empty reservation of an unused buffer gets here; nothing is written through it.
            None => core::ptr::NonNull::dangling().as_ptr(),
        }
    }

    /// `data` for `dst` at `offset`; `copy_size >= data.len()` zero-pads the copy.
    pub(super) fn push_buffer(
        &mut self,
        d: &DeviceInner,
        dst: &Buffer,
        offset: u64,
        data: &[u8],
        copy_size: u64,
    ) {
        debug_assert!(
            offset + copy_size <= dst.size(),
            "write past the end of the buffer"
        );
        let at = self.len;
        if let Some(Pending::Buffer {
            dst: last,
            dst_offset,
            src_offset,
            size,
        }) = self.copies.last_mut()
            && last == dst
            && *dst_offset + *size == offset
            && *src_offset + *size == at
        {
            *size += copy_size;
        } else {
            self.copies.push(Pending::Buffer {
                dst: dst.clone(),
                dst_offset: offset,
                src_offset: at,
                size: copy_size,
            });
        }
        let p = self.reserve(d, 1, copy_size);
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
        texture: &Texture,
        mip: u32,
        layer: u32,
        data: &[u8],
        row_bytes: u32,
        extent: Extent3d,
    ) {
        let at = align_up(self.len, 16);
        let p = self.reserve(d, 16, data.len() as u64);
        // SAFETY: `p` is valid for `data.len()` bytes of mapped staging, which `data` does not overlap. The
        // alignment gap stays unwritten: no copy reads it.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len()) };
        self.copies.push(Pending::Image {
            dst: texture.clone(),
            mip,
            layer,
            src_offset: at,
            row_bytes,
            extent,
        });
    }

    pub(super) fn record(&self, d: &DeviceInner, cb: vk::CommandBuffer, batch: &mut Batch) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        if self.is_empty() {
            return;
        }
        let fns = &d.fns;
        let staging = &self.staging;
        // Orders this frame's copies after everything earlier frames did (write-after-read and
        // write-after-write on buffers; images are ordered by the tracker's barriers).
        memory_barrier(
            fns,
            cb,
            S::ALL_COMMANDS,
            A::MEMORY_WRITE,
            S::COPY,
            A::TRANSFER_WRITE,
        );
        self.record_clears(fns, cb, batch);
        if self.copies.is_empty() {
            return;
        }
        // The staging buffer holds every copy's bytes (written by the pushes; the GPU finished with its last use
        // when the slot's fence was waited).

        // Buffers: runs of ascending regions of one buffer are one copy command.
        let mut regions = core::mem::take(&mut batch.buffer_regions);
        let mut run: Option<(vk::Buffer, u64)> = None;
        for c in &self.copies {
            let Pending::Buffer {
                dst,
                dst_offset,
                src_offset,
                size,
            } = c
            else {
                continue;
            };
            let raw = dst.raw();
            match run {
                Some((buf, max_end)) if buf == raw && *dst_offset >= max_end => {}
                Some((buf, _)) => {
                    copy_buffer_run(fns, cb, staging.buffer, buf, &mut regions);
                    if buf == raw {
                        // An overlapping or backwards write to the same buffer: the later one must win.
                        memory_barrier(
                            fns,
                            cb,
                            S::COPY,
                            A::TRANSFER_WRITE,
                            S::COPY,
                            A::TRANSFER_WRITE,
                        );
                    }
                }
                None => {}
            }
            run = Some((raw, dst_offset + size));
            let mut r = vk::BufferCopy2::default();
            r.src_offset = *src_offset;
            r.dst_offset = *dst_offset;
            r.size = *size;
            regions.push(r);
        }
        if let Some((buf, _)) = run {
            copy_buffer_run(fns, cb, staging.buffer, buf, &mut regions);
            buffer_writes_barrier(fns, cb);
        }

        // Textures: runs of one texture are one copy command behind one barrier batch. Writing a subresource
        // again ends the run first, so the second write waits for the first.
        let mut image_regions = core::mem::take(&mut batch.image_regions);
        let mut written = core::mem::take(&mut batch.written);
        let mut run_image = vk::Image::NULL;
        let mut run_close: Option<vk::ImageMemoryBarrier2> = None;
        for c in &self.copies {
            let Pending::Image {
                dst,
                mip,
                layer,
                src_offset,
                row_bytes,
                extent,
            } = c
            else {
                continue;
            };
            let t = &dst.0;
            if run_image != t.raw || written.contains(&(*mip, *layer)) {
                copy_image_run(
                    fns,
                    cb,
                    staging.buffer,
                    run_image,
                    batch,
                    &mut image_regions,
                    run_close.take(),
                );
                written.clear();
                run_image = t.raw;
                if t.uploaded {
                    let first = !t.written.swap(true, Ordering::Relaxed);
                    let old = if first {
                        vk::ImageLayout::UNDEFINED
                    } else {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    };
                    batch.images.push(upload_barrier(
                        t,
                        old,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    ));
                    run_close = Some(upload_barrier(
                        t,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    ));
                }
            }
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
                width: extent.width.min(mip_dim(t.size.width, *mip)),
                height: extent.height.min(mip_dim(t.size.height, *mip)),
                depth: 1,
            };
            image_regions.push(r);
        }
        copy_image_run(
            fns,
            cb,
            staging.buffer,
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
    fn record_clears(&self, fns: &vk::DeviceFns, cb: vk::CommandBuffer, batch: &mut Batch) {
        use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
        if self.clears.is_empty() {
            return;
        }
        for t in &self.clears {
            let mut b = upload_barrier(
                &t.0,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            );
            b.dst_stage_mask = S::COPY | S::CLEAR;
            b.dst_access_mask = A::TRANSFER_WRITE;
            batch.images.push(b);
        }
        batch.flush(fns, cb);
        for t in &self.clears {
            let t = &t.0;
            let range = vk::ImageSubresourceRange {
                aspect_mask: super::conv::aspect(t.format),
                base_mip_level: 0,
                level_count: t.mip_level_count,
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

fn upload_barrier(
    t: &TextureInner,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
) -> vk::ImageMemoryBarrier2 {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let shaders = S::VERTEX_SHADER | S::FRAGMENT_SHADER;
    let mut b = vk::ImageMemoryBarrier2::default();
    if new == vk::ImageLayout::TRANSFER_DST_OPTIMAL {
        b.src_stage_mask = if old == vk::ImageLayout::UNDEFINED {
            S::NONE
        } else {
            shaders
        };
        b.dst_stage_mask = S::COPY;
        b.dst_access_mask = A::TRANSFER_WRITE;
    } else {
        b.src_stage_mask = S::COPY;
        b.src_access_mask = A::TRANSFER_WRITE;
        b.dst_stage_mask = shaders;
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
        level_count: t.mip_level_count,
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
        S::VERTEX_INPUT | S::VERTEX_SHADER | S::FRAGMENT_SHADER | S::COPY,
        A::VERTEX_ATTRIBUTE_READ
            | A::INDEX_READ
            | A::UNIFORM_READ
            | A::SHADER_READ
            | A::TRANSFER_READ
            | A::TRANSFER_WRITE,
    );
}

fn memory_barrier(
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
    pub(super) buffer: vk::Buffer,
    pub(super) alloc: Option<Allocation>,
    size: u64,
}

impl Default for Staging {
    fn default() -> Self {
        Self::new()
    }
}

impl Staging {
    pub(super) const fn new() -> Self {
        Self {
            buffer: vk::Buffer::NULL,
            alloc: None,
            size: 0,
        }
    }

    /// A new staging buffer of at least `need` bytes: x2 from `UPLOAD_CHUNK`.
    fn with_capacity(d: &DeviceInner, need: u64) -> Self {
        let mut size = UPLOAD_CHUNK;
        while size < need {
            size *= 2;
        }
        let (buffer, alloc) = d.create_raw_buffer(
            size,
            vk::BufferUsageFlags::TRANSFER_SRC,
            Place::Upload,
            true,
        );
        d.name(vk::ObjectType::BUFFER, buffer.0, Some("upload staging"));
        Self {
            buffer,
            alloc: Some(alloc),
            size,
        }
    }

    pub(super) fn release(&mut self, d: &DeviceInner) {
        if let Some(alloc) = self.alloc.take() {
            d.bury(super::device::Dead::Buffer {
                buffer: self.buffer,
                alloc,
            });
        }
        self.buffer = vk::Buffer::NULL;
        self.size = 0;
    }

    pub(super) fn trim(&mut self, d: &DeviceInner) {
        if self.size > KEEP {
            self.release(d);
        }
    }
}

impl Device {
    /// Queues `data` for `dst` at `offset`: the frame's writes land in call order before any of its commands,
    /// through one staging copy per frame. A write continuing the previous one (same buffer, next bytes) joins
    /// its copy. `offset` and `data.len()` are multiples of 4.
    pub fn write_buffer(&self, dst: &Buffer, offset: BufferAddress, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.0
            .uploads
            .lock()
            .push_buffer(&self.0, dst, offset, data, data.len() as u64);
    }

    /// Queues `data`, `row_bytes` per row of blocks (tightly packed), for `extent` texels of mip `mip_level` of
    /// layer `layer` of `texture`. The texture ends the upload in the transfer layout; the first pass that samples
    /// it moves it to the shader-read layout.
    pub fn write_texture(
        &self,
        texture: &Texture,
        mip_level: u32,
        layer: u32,
        data: &[u8],
        row_bytes: u32,
        extent: Extent3d,
    ) {
        self.0
            .uploads
            .lock()
            .push_image(&self.0, texture, mip_level, layer, data, row_bytes, extent);
    }

    /// A buffer of `contents.len()` rounded up to 4, its contents queued like [`Self::write_buffer`]. `COPY_DST`
    /// is added to the usage.
    pub fn create_buffer_init(&self, desc: &BufferInitDescriptor<'_>) -> Buffer {
        let size = (desc.contents.len() as u64).next_multiple_of(4);
        let buffer = self.create_buffer(&BufferDescriptor {
            label: desc.label,
            size,
            usage: desc.usage | BufferUsages::COPY_DST,
        });
        if size > 0 {
            self.0
                .uploads
                .lock()
                .push_buffer(&self.0, &buffer, 0, desc.contents, size);
        }
        buffer
    }

    /// A texture with `data` queued as its contents: layer-major, each layer's mip chain largest first, rows
    /// of blocks tightly packed. `COPY_DST` is added to the usage.
    pub fn create_texture_with_data(&self, desc: &TextureDescriptor<'_>, data: &[u8]) -> Texture {
        let texture = self.create_texture_impl(
            &TextureDescriptor {
                label: desc.label,
                size: desc.size,
                mip_level_count: desc.mip_level_count,
                format: desc.format,
                usage: desc.usage | super::types::TextureUsages::COPY_DST,
            },
            true,
        );
        let (block_w, block_h) = desc.format.block_dimensions();
        let block_bytes = desc.format.block_copy_size();
        let mut offset = 0usize;
        let mut up = self.0.uploads.lock();
        for layer in 0..desc.size.depth_or_array_layers {
            for mip in 0..desc.mip_level_count {
                let (w, h) = (
                    mip_dim(desc.size.width, mip),
                    mip_dim(desc.size.height, mip),
                );
                let row_bytes = w.div_ceil(block_w) * block_bytes;
                let len = row_bytes as usize * h.div_ceil(block_h) as usize;
                let end = offset + len;
                assert!(
                    end <= data.len(),
                    "texture data holds {} bytes, layer {layer} mip {mip} ends at {end}",
                    data.len()
                );
                let extent = Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                };
                up.push_image(
                    &self.0,
                    &texture,
                    mip,
                    layer,
                    &data[offset..end],
                    row_bytes,
                    extent,
                );
                offset = end;
            }
        }
        texture
    }
}
