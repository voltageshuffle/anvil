//! The gfx GPU texture cache: `Image` (CPU-authoritative) → GPU texture/view/sampler, keyed by
//! asset id.
//!
//! The host hands over `Image`s; this module uploads their bytes (layer-major, each layer's mip chain largest first),
//! re-uploading when the CPU data changes (video frames, procedural images) and recreating the texture when its
//! shape changes (resize). GPU-only targets (no CPU data) are created once and never re-uploaded.
//!
//! One cache for every texture (the engine's UNORM convention: no sRGB split). The view is the
//! image's own view dimension; the sampler is its linear filter with repeat or clamp addressing.

use alloc::vec::Vec;

use super::gpu::{Extent3d, TextureFormat, TextureUsages, TextureViewDimension};
use anvil_platform::collections::{HashMap, HashSet};
use anvil_scene::assets::{AssetEvent, AssetId, Assets};
use anvil_scene::image::{Image, ImageSampler};

use super::device::GfxDevice;
use super::gpu;

pub struct GpuTexture {
    pub texture: gpu::Texture,
    pub view: gpu::TextureView,
    pub sampler_index: u32,
    pub size: Extent3d,
    pub format: TextureFormat,
    pub mip_level_count: u32,
}

impl GpuTexture {
    pub fn size_2d(&self) -> anvil_scene::math::UVec2 {
        anvil_scene::math::UVec2::new(self.size.width, self.size.height)
    }
}

#[derive(Default)]
pub struct GpuTextures {
    entries: HashMap<AssetId<Image>, Entry>,
    changed: HashSet<AssetId<Image>>,
    /// The ids of the entries without CPU data (render targets). Passes that sample
    /// them without listing them in their `reads` rely on the driver's `read_barrier` over [`Self::targets`].
    target_ids: Vec<AssetId<Image>>,
    initialized: bool,
}

struct Entry {
    gpu: GpuTexture,
    shape: Shape,
    /// Length of the validated CPU payload (0 without CPU data).
    byte_len: usize,
}

#[derive(Clone, PartialEq)]
struct Shape {
    width: u32,
    height: u32,
    layers: u32,
    mip_levels: u32,
    format: TextureFormat,
    usage: TextureUsages,
    view: TextureViewDimension,
    sampler: ImageSampler,
    /// CPU data decides the texture's kind: an uploaded one (with data) or a render target (without).
    has_data: bool,
}

impl Shape {
    fn of(img: &Image) -> Self {
        Self {
            width: img.width,
            height: img.height,
            layers: img.layers,
            mip_levels: img.mip_levels,
            format: img.format,
            usage: img.usage,
            view: img.view,
            sampler: img.sampler,
            has_data: img.data.is_some(),
        }
    }
}

impl GpuTextures {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, id: AssetId<Image>) -> Option<&GpuTexture> {
        self.entries.get(&id).map(|e| &e.gpu)
    }

    pub fn targets(&self) -> impl Iterator<Item = &gpu::Texture> {
        self.target_ids
            .iter()
            .filter_map(|id| self.entries.get(id))
            .map(|e| &e.gpu.texture)
    }

    /// Bootstrap from all images, then upload only changed assets; pass every image asset event since the last call,
    /// including across skipped renders.
    pub fn update<'a>(
        &mut self,
        gfx: &GfxDevice,
        images: &Assets<Image>,
        events: impl IntoIterator<Item = &'a AssetEvent<Image>>,
    ) {
        if !self.initialized {
            for (id, img) in images.iter() {
                self.upload_one(gfx, id, img);
            }
            self.initialized = true;
            return;
        }

        let mut changed = core::mem::take(&mut self.changed);
        changed.extend(events.into_iter().map(|event| event.id()));
        for id in changed.drain() {
            if let Some(img) = images.get(id) {
                self.upload_one(gfx, id, img);
            } else if self.entries.remove(&id).is_some() {
                self.target_ids.retain(|t| *t != id);
            }
        }
        self.changed = changed;
    }

    fn upload_one(&mut self, gfx: &GfxDevice, id: AssetId<Image>, img: &Image) {
        let shape = Shape::of(img);
        if let Some(entry) = self.entries.get_mut(&id) {
            if entry.shape == shape {
                // Same texture: re-upload CPU data if present (the per-frame mutable images).
                if let Some(data) = &img.data {
                    assert_eq!(
                        data.len(),
                        entry.byte_len,
                        "image payload length differs from its layout"
                    );
                    write_texture_data(gfx, &entry.gpu, data);
                }
                return;
            }
            // Shape changed (resize): recreate.
            entry.gpu = create_texture(gfx, img);
            entry.shape = shape;
            entry.byte_len = img.data.as_ref().map_or(0, |d| d.len());
            self.target_ids.retain(|t| *t != id);
            if img.data.is_none() {
                self.target_ids.push(id);
            }
            return;
        }
        let gpu = create_texture(gfx, img);
        let byte_len = img.data.as_ref().map_or(0, |d| d.len());
        self.entries.insert(
            id,
            Entry {
                gpu,
                shape,
                byte_len,
            },
        );
        if img.data.is_none() {
            self.target_ids.push(id);
        }
    }
}

fn create_texture(gfx: &GfxDevice, img: &Image) -> GpuTexture {
    let size = Extent3d {
        width: img.width,
        height: img.height,
        depth_or_array_layers: img.layers,
    };
    let desc = gpu::TextureDescriptor {
        label: Some("anvil_gfx_texture"),
        size,
        mip_level_count: img.mip_levels,
        format: img.format,
        usage: img.usage | TextureUsages::COPY_DST | TextureUsages::COPY_SRC,
    };
    let texture = match &img.data {
        Some(data) => gfx.device.create_texture_with_data(&desc, data),
        None => gfx.device.create_texture(&desc),
    };
    let view = texture.create_view(&gpu::TextureViewDescriptor {
        dimension: Some(img.view),
        ..Default::default()
    });
    GpuTexture {
        texture,
        view,
        sampler_index: gpu::sampler_index(img.sampler.repeat, img.sampler.anisotropy),
        size,
        format: img.format,
        mip_level_count: img.mip_levels,
    }
}

fn write_texture_data(gfx: &GfxDevice, gpu: &GpuTexture, data: &[u8]) {
    let (bw, bh) = gpu.format.block_dimensions();
    let block_bytes = gpu.format.block_copy_size();
    let mut offset = 0usize;
    for layer in 0..gpu.size.depth_or_array_layers {
        let (mut mw, mut mh) = (gpu.size.width, gpu.size.height);
        for mip in 0..gpu.mip_level_count {
            let wb = mw.div_ceil(bw);
            let hb = mh.div_ceil(bh);
            let row_bytes = wb * block_bytes;
            let end = offset + row_bytes as usize * hb as usize;
            gfx.device.write_texture(
                &gpu.texture,
                mip,
                layer,
                &data[offset..end],
                row_bytes,
                Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
            );
            offset = end;
            mw = (mw / 2).max(1);
            mh = (mh / 2).max(1);
        }
    }
}
