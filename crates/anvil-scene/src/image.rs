//! The image asset: a 2D texture (optionally layered / cube) the gfx layer uploads as it stands.
//!
//! Every texture is `D2`, single-sampled, with `layers` array layers (6 for a cube) and `mip_levels` levels;
//! the CPU bytes, when present, are layer-major (each layer's mip chain largest first) and the layer
//! re-uploads whenever the asset changes. An [`Image`] without bytes is a GPU-only target. Formats are the
//! raw UNORM / float ones the engine's data uses (the engine's convention: no sRGB split, sampled raw).
//! The sampler is linear-filtered with a repeat-or-clamp address mode and an anisotropy clamp
//! ([`ImageSampler`]); nothing else about samplers is ever varied.

use anvil_platform::slice::SliceExt;
use anvil_platform::vec::Vec;

use crate::math::UVec2;

/// The texture formats the engine uses: the engine's raw UNORM / float data, DXT-compressed colour and the two
/// depth formats (no sRGB split: textures are sampled raw). `Rg11b10Float` is a 4-byte unsigned float colour target
/// with no alpha.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    R8Unorm,
    Rg8Unorm,
    Rgba8Unorm,
    Bgra8Unorm,
    Rg16Float,
    Rgba16Float,
    Rg11b10Float,
    Depth16Unorm,
    Depth32Float,
    Bc1RgbaUnorm,
    Bc2RgbaUnorm,
    Bc3RgbaUnorm,
}

// A one-byte key: a `SmallMap<TextureFormat, _>` (the few formats a pass keeps pipelines for) compares them all at once.
anvil_platform::small_key!(TextureFormat => u8);

impl TextureFormat {
    pub const fn block_copy_size(self) -> u32 {
        match self {
            Self::R8Unorm => 1,
            Self::Rg8Unorm | Self::Depth16Unorm => 2,
            Self::Rgba8Unorm
            | Self::Bgra8Unorm
            | Self::Rg16Float
            | Self::Rg11b10Float
            | Self::Depth32Float => 4,
            Self::Rgba16Float | Self::Bc1RgbaUnorm => 8,
            Self::Bc2RgbaUnorm | Self::Bc3RgbaUnorm => 16,
        }
    }

    pub const fn block_dimensions(self) -> (u32, u32) {
        if self.is_compressed() { (4, 4) } else { (1, 1) }
    }

    pub const fn is_compressed(self) -> bool {
        matches!(
            self,
            Self::Bc1RgbaUnorm | Self::Bc2RgbaUnorm | Self::Bc3RgbaUnorm
        )
    }

    pub const fn is_depth(self) -> bool {
        matches!(self, Self::Depth16Unorm | Self::Depth32Float)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::R8Unorm => "R8Unorm",
            Self::Rg8Unorm => "Rg8Unorm",
            Self::Rgba8Unorm => "Rgba8Unorm",
            Self::Bgra8Unorm => "Bgra8Unorm",
            Self::Rg16Float => "Rg16Float",
            Self::Rgba16Float => "Rgba16Float",
            Self::Rg11b10Float => "Rg11b10Float",
            Self::Depth16Unorm => "Depth16Unorm",
            Self::Depth32Float => "Depth32Float",
            Self::Bc1RgbaUnorm => "Bc1RgbaUnorm",
            Self::Bc2RgbaUnorm => "Bc2RgbaUnorm",
            Self::Bc3RgbaUnorm => "Bc3RgbaUnorm",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TextureUsages(u8);

impl TextureUsages {
    pub const COPY_SRC: Self = Self(1);
    pub const COPY_DST: Self = Self(2);
    pub const TEXTURE_BINDING: Self = Self(4);
    pub const RENDER_ATTACHMENT: Self = Self(8);

    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

impl core::ops::BitOr for TextureUsages {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum TextureViewDimension {
    D2,
    D2Array,
    Cube,
}

/// How an image is sampled: bilinear + trilinear, one address mode for both axes, an anisotropy clamp (1 = off).
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ImageSampler {
    pub repeat: bool,
    pub anisotropy: u16,
}

impl ImageSampler {
    pub const CLAMP: Self = Self {
        repeat: false,
        anisotropy: 1,
    };
    pub const REPEAT: Self = Self {
        repeat: true,
        anisotropy: 1,
    };
}

impl Default for ImageSampler {
    fn default() -> Self {
        Self::CLAMP
    }
}

#[derive(Clone)]
pub struct Image {
    pub data: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub mip_levels: u32,
    pub format: TextureFormat,
    pub usage: TextureUsages,
    pub view: TextureViewDimension,
    pub sampler: ImageSampler,
}

impl Image {
    fn base(width: u32, height: u32, layers: u32, mips: u32, format: TextureFormat) -> Self {
        Self {
            data: None,
            width,
            height,
            layers,
            mip_levels: mips,
            format,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view: if layers > 1 {
                TextureViewDimension::D2Array
            } else {
                TextureViewDimension::D2
            },
            sampler: ImageSampler::CLAMP,
        }
    }

    /// A single-layer, single-level image over `data` (exactly `width × height` texels of `format`).
    pub fn new(width: u32, height: u32, format: TextureFormat, data: Vec<u8>) -> Self {
        Self::layered(width, height, 1, 1, format, data)
    }

    /// An image over pre-laid-out `data` (layer-major, mips included). Panics unless `data` is exactly
    /// [`checked_image_byte_len`] bytes.
    pub fn layered(
        width: u32,
        height: u32,
        layers: u32,
        mip_levels: u32,
        format: TextureFormat,
        data: Vec<u8>,
    ) -> Self {
        let mut image = Self::base(width, height, layers, mip_levels, format);
        assert!(data.len() == image.byte_len());
        image.data = Some(data);
        image
    }

    /// Every texel (block, for compressed formats) of every layer set to `texel` (one texel's or block's bytes in `format`); one level.
    pub fn fill(width: u32, height: u32, layers: u32, format: TextureFormat, texel: &[u8]) -> Self {
        let mut image = Self::base(width, height, layers, 1, format);
        assert!(texel.len() == texel_bytes(format));
        let blocks = image.byte_len() / texel.len();
        // Zero (the common clear) is a calloc: no pass over the bytes, and untouched pages stay unmapped.
        image.data = Some(if texel.iter().all(|&b| b == 0) {
            anvil_platform::vec![0; blocks * texel.len()]
        } else if let &[byte] = texel {
            anvil_platform::vec![byte; blocks]
        } else {
            texel.repeat(blocks)
        });
        image
    }

    /// A one-layer image without CPU bytes that is only ever sampled (the GPU zero-initialises it).
    pub fn uninit(width: u32, height: u32, format: TextureFormat) -> Self {
        Self::base(width, height, 1, 1, format)
    }

    /// A GPU-only render target (at least 1×1) that shaders can also sample and the readback can copy.
    pub fn target(width: u32, height: u32, format: TextureFormat) -> Self {
        let mut image = Self::base(width.max(1), height.max(1), 1, 1, format);
        image.usage = TextureUsages::RENDER_ATTACHMENT
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC;
        image
    }

    pub fn size(&self) -> UVec2 {
        UVec2::new(self.width, self.height)
    }

    /// Changes the size; CPU bytes, if any, are cut or zero-extended to fit. The new size must suit the image's
    /// mip count.
    pub fn resize(&mut self, width: u32, height: u32) {
        let len = layout_len(width, height, self.layers, self.mip_levels, self.format);
        self.width = width;
        self.height = height;
        if let Some(data) = &mut self.data {
            data.resize(len, 0);
        }
    }

    /// The bytes of every layer's full mip chain.
    pub fn byte_len(&self) -> usize {
        layout_len(
            self.width,
            self.height,
            self.layers,
            self.mip_levels,
            self.format,
        )
    }
}

fn layout_len(width: u32, height: u32, layers: u32, mips: u32, format: TextureFormat) -> usize {
    checked_image_byte_len(width, height, layers, mips, format).expect("valid image layout")
}

/// The bytes of `layers` layers of a `mip_levels`-level chain (layer-major, each chain largest first, rows tightly
/// packed by block), or `None` for a zero extent or layer count, a mip count outside `1..=` the full chain, or a
/// size that overflows the uploader's `u32` row pitch or `usize`. Both the constructors and the gfx upload
/// validate payloads against this.
pub fn checked_image_byte_len(
    width: u32,
    height: u32,
    layers: u32,
    mip_levels: u32,
    format: TextureFormat,
) -> Option<usize> {
    if width == 0 || height == 0 || layers == 0 {
        return None;
    }
    if mip_levels == 0 || mip_levels > u32::BITS - width.max(height).leading_zeros() {
        return None;
    }
    let (block_w, block_h) = format.block_dimensions();
    let block_bytes = format.block_copy_size();
    let (mut w, mut h) = (width, height);
    let mut chain = 0usize;
    for _ in 0..mip_levels {
        let row_bytes = w.div_ceil(block_w).checked_mul(block_bytes)? as usize;
        chain = chain.checked_add(row_bytes.checked_mul(h.div_ceil(block_h) as usize)?)?;
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    chain.checked_mul(layers as usize)
}

fn texel_bytes(format: TextureFormat) -> usize {
    format.block_copy_size() as usize
}
