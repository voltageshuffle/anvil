//! The resource handles and the device-owned tables behind them. A handle is a `Copy` index into one table
//! (`PartialEq` compares the index); the data lives in flat columns, hot fields apart from cold ones.
//!
//! Nothing is freed when a handle goes out of scope. [`Device::destroy_buffer`], [`Device::destroy_texture`] and
//! [`Device::destroy_pipeline`] queue the destroy in the graveyard with the serial of the frame being recorded; the
//! graveyard runs it, and frees the table row, once every frame that may use the resource completed. A queued write
//! or copy that names the resource (by handle) therefore stays valid until the frame that carries it completed. A
//! texture owns the views made from it: destroying the texture destroys them. A handle must not be used after its
//! destroy was queued, except by the frame being recorded.
//!
//! The tables are not synchronised: resources are created, read and destroyed on the thread that records frames
//! (a row read through `&` is copied out before the next creation can move the column). A [`super::Secondary`]
//! reads them on another thread: no resource is created or destroyed (arena overflow included) on any thread while
//! a `Secondary` records on another.

use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use anvil_vk as vk;

use super::device::{Dead, Device};
use super::memory::Allocation;
use super::types::{
    BufferAddress, BufferUsages, Extent3d, TextureFormat, TextureUsages, TextureViewDescriptor,
    TextureViewDimension,
};

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Buffer(pub(super) u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Texture(pub(super) u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureView(pub(super) u32);

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RenderPipeline(pub(super) u32);

/// A compute pipeline; a row of the same table as [`RenderPipeline`]s.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct ComputePipeline(pub(super) u32);

/// "No view" in a texture's view list.
pub(super) const NO_VIEW: u32 = u32::MAX;

/// The rows of one resource kind in parallel `hot` and `cold` columns (`cold` is `()` for kinds without any). A
/// freed row is reused; its hot handle is the kind's null handle, which is how teardown finds live rows.
pub(super) struct Table<H, C = ()> {
    hot: UnsafeCell<Vec<H>>,
    cold: UnsafeCell<Vec<C>>,
    free: UnsafeCell<Vec<u32>>,
}

// SAFETY: see the module docs: a table is written on the recording thread only, and never while a `Secondary`
// reads it on another.
unsafe impl<H: Send, C: Send> Sync for Table<H, C> {}

impl<H, C> Table<H, C> {
    pub(super) const fn new() -> Self {
        Self {
            hot: UnsafeCell::new(Vec::new()),
            cold: UnsafeCell::new(Vec::new()),
            free: UnsafeCell::new(Vec::new()),
        }
    }

    pub(super) fn insert(&self, hot: H, cold: C) -> u32 {
        // SAFETY: single-threaded use; no row reference is alive across a call.
        unsafe {
            let (h, c, free) = (
                &mut *self.hot.get(),
                &mut *self.cold.get(),
                &mut *self.free.get(),
            );
            match free.pop() {
                Some(id) => {
                    h[id as usize] = hot;
                    c[id as usize] = cold;
                    id
                }
                None => {
                    h.push(hot);
                    c.push(cold);
                    (h.len() - 1) as u32
                }
            }
        }
    }

    #[inline]
    pub(super) fn hot(&self, id: u32) -> &H {
        // SAFETY: as in `insert`; `id` came from `insert`.
        let h = unsafe { &*self.hot.get() };
        debug_assert!((id as usize) < h.len());
        unsafe { h.get_unchecked(id as usize) }
    }

    #[inline]
    pub(super) fn cold(&self, id: u32) -> &C {
        // SAFETY: as in `hot`.
        let c = unsafe { &*self.cold.get() };
        debug_assert!((id as usize) < c.len());
        unsafe { c.get_unchecked(id as usize) }
    }

    /// Frees row `id`: its hot row becomes `dead` (the null handle) and the id is reused by a later `insert`.
    pub(super) fn release(&self, id: u32, dead: H) {
        // SAFETY: as in `insert`.
        unsafe {
            (&mut *self.hot.get())[id as usize] = dead;
            (&mut *self.free.get()).push(id);
        }
    }

    pub(super) fn len(&self) -> u32 {
        // SAFETY: as in `insert`.
        unsafe { (*self.hot.get()).len() as u32 }
    }
}

pub(super) struct BufferHot {
    pub(super) raw: vk::Buffer,
    pub(super) address: u64,
}

impl BufferHot {
    pub(super) const fn dead() -> Self {
        Self {
            raw: vk::Buffer::NULL,
            address: 0,
        }
    }
}

pub(super) struct BufferCold {
    pub(super) size: BufferAddress,
    pub(super) usage: BufferUsages,
    pub(super) alloc: Allocation,
}

pub(super) struct TextureHot {
    pub(super) raw: vk::Image,
    pub(super) size: Extent3d,
    pub(super) mips: u32,
    pub(super) format: TextureFormat,
    /// Made by `create_texture_with_data`: written only by the upload path, in the shader layout, untracked.
    pub(super) uploaded: bool,
    /// An uploaded texture has been written by a recorded frame (its layout is no longer `UNDEFINED`).
    pub(super) written: AtomicBool,
}

impl TextureHot {
    pub(super) const fn dead() -> Self {
        Self {
            raw: vk::Image::NULL,
            size: Extent3d {
                width: 0,
                height: 0,
                depth_or_array_layers: 0,
            },
            mips: 0,
            format: TextureFormat::R8Unorm,
            uploaded: false,
            written: AtomicBool::new(false),
        }
    }
}

pub(super) struct TextureCold {
    /// `None` for a swapchain image (the swapchain owns it).
    pub(super) alloc: Option<Allocation>,
    pub(super) usage: TextureUsages,
    /// The newest view made from the texture (a list through [`ViewCold::next`]), [`NO_VIEW`] when none.
    views: AtomicU32,
}

pub(super) struct ViewHot {
    pub(super) raw: vk::ImageView,
    pub(super) texture: u32,
    /// The bindless slot, [`u32::MAX`] without `TEXTURE_BINDING`.
    pub(super) index: u32,
    pub(super) base_mip: u32,
    pub(super) base_layer: u32,
}

impl ViewHot {
    pub(super) const fn dead() -> Self {
        Self {
            raw: vk::ImageView::NULL,
            texture: 0,
            index: u32::MAX,
            base_mip: 0,
            base_layer: 0,
        }
    }
}

pub(super) struct ViewCold {
    pub(super) mips: u32,
    pub(super) layers: u32,
    /// The bindless array the slot belongs to.
    pub(super) binding: u32,
    /// The next older view of the same texture.
    pub(super) next: u32,
}

#[derive(Clone, Copy)]
pub struct BufferRange {
    pub(super) buffer: Buffer,
    pub(super) offset: BufferAddress,
}

impl Buffer {
    pub fn range(self, offset: BufferAddress) -> BufferRange {
        BufferRange {
            buffer: self,
            offset,
        }
    }
}

impl BufferRange {
    /// The range starting `bytes` further into the same buffer.
    #[cfg(feature = "ui")]
    pub(crate) fn at(self, bytes: BufferAddress) -> Self {
        Self {
            buffer: self.buffer,
            offset: self.offset + bytes,
        }
    }
}

impl Device {
    /// Queues the buffer's destroy (see the module docs).
    pub fn destroy_buffer(&self, buffer: Buffer) {
        self.0.bury(Dead::Buffer(buffer));
    }

    /// Queues the texture's destroy, and its views'.
    pub fn destroy_texture(&self, texture: Texture) {
        self.0.bury(Dead::Texture(texture));
    }

    pub fn destroy_pipeline(&self, pipeline: RenderPipeline) {
        self.0.bury(Dead::Pipeline(pipeline));
    }

    pub fn destroy_compute_pipeline(&self, pipeline: ComputePipeline) {
        self.0.bury(Dead::Pipeline(RenderPipeline(pipeline.0)));
    }

    pub fn buffer_size(&self, buffer: Buffer) -> BufferAddress {
        self.0.buffers.cold(buffer.0).size
    }

    pub fn buffer_address(&self, buffer: Buffer) -> u64 {
        self.0.buffers.hot(buffer.0).address
    }

    /// A `MAP_READ` buffer's bytes (persistently mapped, host-coherent). They hold what the GPU wrote once the
    /// frame that wrote them completed ([`super::Surface::wait_last_frame`]). `None` for other buffers.
    pub fn buffer_mapped(&self, buffer: Buffer) -> Option<&[u8]> {
        let cold = self.0.buffers.cold(buffer.0);
        let ptr = cold.alloc.mapped.0;
        if !cold.usage.contains(BufferUsages::MAP_READ) || ptr.is_null() {
            return None;
        }
        // SAFETY: the allocation is mapped for as long as the buffer lives and holds at least `size` bytes; the
        // contract above says when the GPU has stopped writing it.
        Some(unsafe { core::slice::from_raw_parts(ptr, cold.size as usize) })
    }

    pub fn texture_size(&self, texture: Texture) -> Extent3d {
        self.0.textures.hot(texture.0).size
    }

    pub fn texture_format(&self, texture: Texture) -> TextureFormat {
        self.0.textures.hot(texture.0).format
    }

    pub fn texture_usage(&self, texture: Texture) -> TextureUsages {
        self.0.textures.cold(texture.0).usage
    }

    /// The view's index in its bindless array, what shaders take; [`u32::MAX`] when the texture has no
    /// `TEXTURE_BINDING` usage.
    pub fn view_index(&self, view: TextureView) -> u32 {
        self.0.views.hot(view.0).index
    }

    pub fn view_texture(&self, view: TextureView) -> Texture {
        Texture(self.0.views.hot(view.0).texture)
    }

    /// A view of `texture`; it lives until the texture is destroyed.
    pub fn create_view(&self, texture: Texture, desc: &TextureViewDescriptor<'_>) -> TextureView {
        let d = self.0;
        let t = d.textures.hot(texture.0);
        let tc = d.textures.cold(texture.0);
        let (size, mip_levels, format, usage, image) = (t.size, t.mips, t.format, tc.usage, t.raw);
        let mips = desc
            .mip_level_count
            .unwrap_or(mip_levels - desc.base_mip_level);
        let layers = desc
            .array_layer_count
            .unwrap_or(size.depth_or_array_layers - desc.base_array_layer);
        let dimension = desc.dimension.unwrap_or(if layers == 1 {
            TextureViewDimension::D2
        } else {
            TextureViewDimension::D2Array
        });
        let mut info = vk::ImageViewCreateInfo::default();
        info.image = image;
        info.view_type = super::conv::view_type(dimension);
        info.format = super::conv::format(format);
        info.subresource_range = vk::ImageSubresourceRange {
            aspect_mask: super::conv::aspect(format),
            base_mip_level: desc.base_mip_level,
            level_count: mips,
            base_array_layer: desc.base_array_layer,
            layer_count: layers,
        };
        let mut raw = vk::ImageView::NULL;
        // SAFETY: valid create info and out pointer.
        let r = unsafe { (d.fns.create_image_view)(d.handle, &info, core::ptr::null(), &mut raw) };
        super::device::check(r, "vkCreateImageView");
        d.name(vk::ObjectType::IMAGE_VIEW, raw.0, desc.label);
        let index = if usage.contains(TextureUsages::TEXTURE_BINDING) {
            d.bindless
                .bind(d.handle, &d.fns, raw, dimension, format.is_depth())
        } else {
            u32::MAX
        };
        let views = &tc.views;
        let id = d.views.insert(
            ViewHot {
                raw,
                texture: texture.0,
                index,
                base_mip: desc.base_mip_level,
                base_layer: desc.base_array_layer,
            },
            ViewCold {
                mips,
                layers,
                binding: super::bindless::binding_of(dimension),
                next: views.load(Ordering::Relaxed),
            },
        );
        views.store(id, Ordering::Relaxed);
        TextureView(id)
    }
}

impl TextureCold {
    pub(super) fn new(alloc: Option<Allocation>, usage: TextureUsages) -> Self {
        Self {
            alloc,
            usage,
            views: AtomicU32::new(NO_VIEW),
        }
    }

    /// The newest view, [`NO_VIEW`] when the texture has none; the rest follow through [`ViewCold::next`].
    pub(super) fn first_view(&self) -> u32 {
        self.views.load(Ordering::Relaxed)
    }
}
