//! Our descriptor types as Vulkan values, one function per type (the pipeline state is already Vulkan's own).

use anvil_vk as vk;

use super::types::{BufferUsages, ColorWrites, TextureFormat, TextureUsages, TextureViewDimension};

pub(super) fn format(f: TextureFormat) -> vk::Format {
    match f {
        TextureFormat::R8Unorm => vk::Format::R8_UNORM,
        TextureFormat::Rg8Unorm => vk::Format::R8G8_UNORM,
        TextureFormat::Rgba8Unorm => vk::Format::R8G8B8A8_UNORM,
        TextureFormat::Bgra8Unorm => vk::Format::B8G8R8A8_UNORM,
        TextureFormat::Rg16Float => vk::Format::R16G16_SFLOAT,
        TextureFormat::Rgba16Float => vk::Format::R16G16B16A16_SFLOAT,
        TextureFormat::Rg11b10Float => vk::Format::B10G11R11_UFLOAT_PACK32,
        TextureFormat::Depth16Unorm => vk::Format::D16_UNORM,
        TextureFormat::Depth32Float => vk::Format::D32_SFLOAT,
        TextureFormat::Bc1RgbaUnorm => vk::Format::BC1_RGBA_UNORM_BLOCK,
        TextureFormat::Bc2RgbaUnorm => vk::Format::BC2_UNORM_BLOCK,
        TextureFormat::Bc3RgbaUnorm => vk::Format::BC3_UNORM_BLOCK,
    }
}

pub(super) fn surface_format(f: vk::Format) -> Option<TextureFormat> {
    match f {
        vk::Format::B8G8R8A8_UNORM => Some(TextureFormat::Bgra8Unorm),
        vk::Format::R8G8B8A8_UNORM => Some(TextureFormat::Rgba8Unorm),
        _ => None,
    }
}

pub(super) fn aspect(f: TextureFormat) -> vk::ImageAspectFlags {
    if f.is_depth() {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    }
}

pub(super) fn buffer_usage(u: BufferUsages) -> vk::BufferUsageFlags {
    let mut r = vk::BufferUsageFlags::empty();
    for (ours, theirs) in [
        (BufferUsages::COPY_SRC, vk::BufferUsageFlags::TRANSFER_SRC),
        (BufferUsages::COPY_DST, vk::BufferUsageFlags::TRANSFER_DST),
        (BufferUsages::VERTEX, vk::BufferUsageFlags::VERTEX_BUFFER),
        (BufferUsages::INDEX, vk::BufferUsageFlags::INDEX_BUFFER),
        (BufferUsages::STORAGE, vk::BufferUsageFlags::STORAGE_BUFFER),
        (
            BufferUsages::INDIRECT,
            vk::BufferUsageFlags::INDIRECT_BUFFER,
        ),
    ] {
        if u.contains(ours) {
            r |= theirs;
        }
    }
    r
}

/// The Vulkan usage of a texture: exactly what `u` asks for (`COPY_DST` is `TRANSFER_DST`).
pub(super) fn image_usage(u: TextureUsages, f: TextureFormat) -> vk::ImageUsageFlags {
    let mut r = vk::ImageUsageFlags::empty();
    if u.contains(TextureUsages::COPY_DST) {
        r |= vk::ImageUsageFlags::TRANSFER_DST;
    }
    if u.contains(TextureUsages::COPY_SRC) {
        r |= vk::ImageUsageFlags::TRANSFER_SRC;
    }
    if u.contains(TextureUsages::TEXTURE_BINDING) {
        r |= vk::ImageUsageFlags::SAMPLED;
    }
    if u.contains(TextureUsages::RENDER_ATTACHMENT) {
        r |= if f.is_depth() {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT
        } else {
            vk::ImageUsageFlags::COLOR_ATTACHMENT
        };
    }
    r
}

pub(super) fn view_type(d: TextureViewDimension) -> vk::ImageViewType {
    match d {
        TextureViewDimension::D2 => vk::ImageViewType::TYPE_2D,
        TextureViewDimension::D2Array => vk::ImageViewType::TYPE_2D_ARRAY,
        TextureViewDimension::Cube => vk::ImageViewType::CUBE,
    }
}

pub(super) fn color_write_mask(w: ColorWrites) -> vk::ColorComponentFlags {
    let mut r = vk::ColorComponentFlags::empty();
    for (ours, theirs) in [
        (ColorWrites::RED, vk::ColorComponentFlags::R),
        (ColorWrites::GREEN, vk::ColorComponentFlags::G),
        (ColorWrites::BLUE, vk::ColorComponentFlags::B),
        (ColorWrites::ALPHA, vk::ColorComponentFlags::A),
    ] {
        if w.contains(ours) {
            r |= theirs;
        }
    }
    r
}

pub(super) const fn align_up(n: u64, m: u64) -> u64 {
    (n + m - 1) & !(m - 1)
}

pub(super) const fn mip_dim(size: u32, level: u32) -> u32 {
    let s = size >> level;
    if s == 0 { 1 } else { s }
}
