//! The resource handles: `Arc`s of an inner that owns the Vulkan objects and their memory. `Clone` is cheap and
//! `PartialEq` compares identity. Dropping the last handle pushes the raw objects into the device's graveyard,
//! destroyed once every frame that may use them completed.

use alloc::sync::Arc;
use core::sync::atomic::AtomicBool;

use anvil_vk as vk;

use super::device::{Dead, DeviceInner};
use super::memory::Allocation;
use super::types::{
    BufferAddress, BufferUsages, Extent3d, TextureFormat, TextureUsages, TextureViewDescriptor,
    TextureViewDimension,
};

macro_rules! identity_eq {
    ($($t:ident),*) => {$(
        impl PartialEq for $t {
            fn eq(&self, other: &Self) -> bool {
                Arc::ptr_eq(&self.0, &other.0)
            }
        }
        impl Eq for $t {}
    )*};
}

identity_eq!(Buffer, Texture, TextureView, RenderPipeline);

#[derive(Clone)]
pub struct Buffer(pub(super) Arc<BufferInner>);

pub(super) struct BufferInner {
    pub(super) dev: Arc<DeviceInner>,
    pub(super) raw: vk::Buffer,
    pub(super) alloc: Allocation,
    pub(super) size: BufferAddress,
    pub(super) usage: BufferUsages,
    pub(super) address: u64,
}

impl Drop for BufferInner {
    fn drop(&mut self) {
        self.dev.bury(Dead::Buffer {
            buffer: self.raw,
            alloc: self.alloc,
        });
    }
}

impl Buffer {
    pub fn size(&self) -> BufferAddress {
        self.0.size
    }

    pub fn usage(&self) -> BufferUsages {
        self.0.usage
    }

    pub fn raw(&self) -> vk::Buffer {
        self.0.raw
    }

    pub fn address(&self) -> u64 {
        self.0.address
    }

    pub fn range(&self, offset: BufferAddress) -> BufferRange {
        BufferRange {
            raw: self.0.raw,
            offset,
        }
    }

    /// A `MAP_READ` buffer's bytes (persistently mapped, host-coherent). They hold what the GPU wrote once the
    /// frame that wrote them completed ([`super::Surface::wait_last_frame`]). `None` for other buffers.
    pub fn mapped(&self) -> Option<&[u8]> {
        let ptr = self.0.alloc.mapped.0;
        if !self.0.usage.contains(BufferUsages::MAP_READ) || ptr.is_null() {
            return None;
        }
        // SAFETY: the allocation is mapped for as long as the buffer lives and holds at least `size` bytes; the
        // contract above says when the GPU has stopped writing it.
        Some(unsafe { core::slice::from_raw_parts(ptr, self.0.size as usize) })
    }
}

#[derive(Clone, Copy)]
pub struct BufferRange {
    pub(super) raw: vk::Buffer,
    pub(super) offset: BufferAddress,
}

impl BufferRange {
    /// The range starting `bytes` further into the same buffer.
    #[cfg(feature = "ui")]
    pub(crate) fn at(self, bytes: BufferAddress) -> Self {
        Self {
            raw: self.raw,
            offset: self.offset + bytes,
        }
    }
}

#[derive(Clone)]
pub struct Texture(pub(super) Arc<TextureInner>);

pub(super) struct TextureInner {
    pub(super) dev: Arc<DeviceInner>,
    pub(super) raw: vk::Image,
    pub(super) alloc: Option<Allocation>,
    pub(super) state: u32,
    pub(super) size: Extent3d,
    pub(super) mip_level_count: u32,
    pub(super) format: TextureFormat,
    pub(super) usage: TextureUsages,
    /// Made by `create_texture_with_data`: written only by the upload path, in the shader layout, untracked.
    pub(super) uploaded: bool,
    /// An uploaded texture has been written by a recorded frame (its layout is no longer `UNDEFINED`).
    pub(super) written: AtomicBool,
}

impl Drop for TextureInner {
    fn drop(&mut self) {
        if let Some(alloc) = self.alloc {
            self.dev.bury(Dead::Image {
                image: self.raw,
                alloc,
                state: self.state,
            });
        }
    }
}

impl Texture {
    /// Written only by the upload path and outside the state tracker (made with data).
    #[cfg(feature = "ui")]
    pub(crate) fn is_uploaded(&self) -> bool {
        self.0.uploaded
    }

    pub fn size(&self) -> Extent3d {
        self.0.size
    }

    pub fn width(&self) -> u32 {
        self.0.size.width
    }

    pub fn height(&self) -> u32 {
        self.0.size.height
    }

    pub fn depth_or_array_layers(&self) -> u32 {
        self.0.size.depth_or_array_layers
    }

    pub fn mip_level_count(&self) -> u32 {
        self.0.mip_level_count
    }

    pub fn format(&self) -> TextureFormat {
        self.0.format
    }

    pub fn usage(&self) -> TextureUsages {
        self.0.usage
    }

    pub fn raw(&self) -> vk::Image {
        self.0.raw
    }

    pub fn create_view(&self, desc: &TextureViewDescriptor<'_>) -> TextureView {
        let t = &self.0;
        let mips = desc
            .mip_level_count
            .unwrap_or(t.mip_level_count - desc.base_mip_level);
        let layers = desc
            .array_layer_count
            .unwrap_or(t.size.depth_or_array_layers - desc.base_array_layer);
        let dimension = desc.dimension.unwrap_or(if layers == 1 {
            TextureViewDimension::D2
        } else {
            TextureViewDimension::D2Array
        });
        let mut info = vk::ImageViewCreateInfo::default();
        info.image = t.raw;
        info.view_type = super::conv::view_type(dimension);
        info.format = super::conv::format(t.format);
        info.subresource_range = vk::ImageSubresourceRange {
            aspect_mask: super::conv::aspect(t.format),
            base_mip_level: desc.base_mip_level,
            level_count: mips,
            base_array_layer: desc.base_array_layer,
            layer_count: layers,
        };
        let dev = &t.dev;
        let mut raw = vk::ImageView::NULL;
        // SAFETY: valid create info and out pointer.
        let r =
            unsafe { (dev.fns.create_image_view)(dev.handle, &info, core::ptr::null(), &mut raw) };
        super::device::check(r, "vkCreateImageView");
        dev.name(vk::ObjectType::IMAGE_VIEW, raw.0, desc.label);
        let index = if t.usage.contains(TextureUsages::TEXTURE_BINDING) {
            dev.bindless
                .bind(dev.handle, &dev.fns, raw, dimension, t.format.is_depth())
        } else {
            u32::MAX
        };
        TextureView(Arc::new(TextureViewInner {
            texture: self.clone(),
            raw,
            owned: true,
            base_mip: desc.base_mip_level,
            mips,
            base_layer: desc.base_array_layer,
            layers,
            index,
            binding: super::bindless::binding_of(dimension),
        }))
    }
}

#[derive(Clone)]
pub struct TextureView(pub(super) Arc<TextureViewInner>);

pub(super) struct TextureViewInner {
    pub(super) texture: Texture,
    pub(super) raw: vk::ImageView,
    pub(super) owned: bool,
    pub(super) base_mip: u32,
    pub(super) mips: u32,
    pub(super) base_layer: u32,
    pub(super) layers: u32,
    pub(super) index: u32,
    pub(super) binding: u32,
}

impl Drop for TextureViewInner {
    fn drop(&mut self) {
        if self.owned {
            let dev = &self.texture.0.dev;
            dev.bury(Dead::ImageView(self.raw));
            if self.index != u32::MAX {
                dev.bury(Dead::Slot {
                    binding: self.binding,
                    slot: self.index,
                });
            }
        }
    }
}

impl TextureView {
    pub fn texture(&self) -> &Texture {
        &self.0.texture
    }

    pub fn raw(&self) -> vk::ImageView {
        self.0.raw
    }

    /// The view's index in its bindless array, what shaders take; [`u32::MAX`] when the texture has no
    /// `TEXTURE_BINDING` usage.
    pub fn index(&self) -> u32 {
        self.0.index
    }
}

#[derive(Clone)]
pub struct RenderPipeline(pub(super) Arc<RenderPipelineInner>);

pub(super) struct RenderPipelineInner {
    pub(super) dev: Arc<DeviceInner>,
    pub(super) pipeline: vk::Pipeline,
}

impl Drop for RenderPipelineInner {
    fn drop(&mut self) {
        self.dev.bury(Dead::Pipeline(self.pipeline));
    }
}
