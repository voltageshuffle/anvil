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
use anvil_scene::assets::{AssetEvent, AssetId, AssetTable, Assets};
use anvil_scene::image::{Image, ImageSampler};

use super::gpu;

pub struct GpuTexture {
    pub texture: gpu::Texture,
    pub view: gpu::TextureView,
    /// The view's bindless index (what shaders take).
    pub view_index: u32,
    pub sampler_index: u32,
    pub size: Extent3d,
    pub format: TextureFormat,
    /// A render target: no CPU data, so the state tracker owns its layout.
    pub target: bool,
}

impl GpuTexture {
    pub fn size_2d(&self) -> anvil_scene::math::UVec2 {
        anvil_scene::math::UVec2::new(self.size.width, self.size.height)
    }
}

#[derive(Default)]
pub struct GpuTextures {
    entries: AssetTable<Image, Entry>,
    changed: Vec<AssetId<Image>>,
    /// The ids of the entries without CPU data (render targets). Passes that sample
    /// them without listing them in their `reads` rely on the driver's `read_barrier` over [`Self::targets`].
    target_ids: Vec<AssetId<Image>>,
    initialized: bool,
    /// Bumped whenever a texture is created, recreated or removed (its view index or tracked flag may differ).
    generation: u64,
}

struct Entry {
    gpu: GpuTexture,
    shape: Shape,
    /// Length of the validated CPU payload (0 without CPU data).
    byte_len: usize,
    /// The plain 2D view of layer 0 of an array image, made by [`GpuTextures::first_layer_view`]; it dies with
    /// the texture.
    layer0: Option<gpu::TextureView>,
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
        self.entries.get(id).map(|e| &e.gpu)
    }

    /// Moves whenever an entry is created, recreated or removed; a cache of [`Self::get`] results stays valid
    /// while it is unchanged.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    pub fn targets(&self) -> impl Iterator<Item = gpu::Texture> {
        self.target_ids
            .iter()
            .filter_map(|&id| self.entries.get(id))
            .map(|e| e.gpu.texture)
    }

    /// Bootstrap from all images, then upload only changed assets; pass every image asset event since the last call,
    /// including across skipped renders.
    pub fn update<'a>(
        &mut self,
        gfx: &gpu::Device,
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
        changed.clear();
        changed.extend(events.into_iter().map(|event| event.id()));
        // Index order, oldest generation first: a slot's removal lands before its successor's upload.
        changed.sort_unstable();
        changed.dedup();
        for &id in &changed {
            if let Some(img) = images.get(id) {
                self.upload_one(gfx, id, img);
            } else if let Some(entry) = self.entries.remove(id) {
                gfx.destroy_texture(entry.gpu.texture);
                self.target_ids.retain(|t| *t != id);
                self.generation += 1;
            }
        }
        self.changed = changed;
    }

    fn upload_one(&mut self, gfx: &gpu::Device, id: AssetId<Image>, img: &Image) {
        let shape = Shape::of(img);
        if let Some(entry) = self.entries.get_mut(id) {
            if entry.shape == shape {
                // Same texture: re-upload CPU data if present (the per-frame mutable images).
                if let Some(data) = &img.data {
                    assert_eq!(
                        data.len(),
                        entry.byte_len,
                        "image payload length differs from its layout"
                    );
                    gfx.write_texture_data(entry.gpu.texture, data);
                }
                return;
            }
            // Shape changed (resize): recreate.
            gfx.destroy_texture(entry.gpu.texture);
            entry.gpu = create_texture(gfx, img);
            entry.shape = shape;
            entry.layer0 = None;
            self.generation += 1;
            entry.byte_len = img.data.as_ref().map_or(0, |d| d.len());
            self.target_ids.retain(|t| *t != id);
            if img.data.is_none() {
                self.target_ids.push(id);
            }
            return;
        }
        self.generation += 1;
        let gpu = create_texture(gfx, img);
        let byte_len = img.data.as_ref().map_or(0, |d| d.len());
        self.entries.insert(
            id,
            Entry {
                gpu,
                shape,
                byte_len,
                layer0: None,
            },
        );
        if img.data.is_none() {
            self.target_ids.push(id);
        }
    }

    /// Layer 0 of `id`'s image as a plain 2D view (the image's own view when that is one): what a shader reads
    /// when it samples a flipbook or another array image as one picture. Made on first use.
    pub fn first_layer_view(
        &mut self,
        gfx: &gpu::Device,
        id: AssetId<Image>,
    ) -> Option<gpu::TextureView> {
        let entry = self.entries.get_mut(id)?;
        if entry.shape.view == TextureViewDimension::D2 {
            return Some(entry.gpu.view);
        }
        Some(*entry.layer0.get_or_insert_with(|| {
            gfx.create_view(
                entry.gpu.texture,
                &gpu::TextureViewDescriptor {
                    dimension: Some(TextureViewDimension::D2),
                    base_array_layer: 0,
                    array_layer_count: Some(1),
                    ..Default::default()
                },
            )
        }))
    }
}

fn create_texture(gfx: &gpu::Device, img: &Image) -> GpuTexture {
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
        Some(data) => gfx.create_texture_with_data(&desc, data),
        None => gfx.create_texture(&desc),
    };
    let view = gfx.create_view(
        texture,
        &gpu::TextureViewDescriptor {
            dimension: Some(img.view),
            ..Default::default()
        },
    );
    GpuTexture {
        texture,
        view,
        view_index: gfx.view_index(view),
        sampler_index: gpu::sampler_index(img.sampler.repeat, img.sampler.anisotropy),
        size,
        format: img.format,
        target: img.data.is_none(),
    }
}
