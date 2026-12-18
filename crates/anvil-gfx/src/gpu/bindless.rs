//! The one global descriptor set every pipeline shares, and the one pipeline layout built on it.
//!
//! Set 0 holds every sampled texture view in three arrays plus a table of immutable samplers; a shader reaches a
//! texture by the index [`super::TextureView`] stored in a push constant or a record, and a sampler by
//! [`sampler_index`]. The layout has `UPDATE_AFTER_BIND_POOL` and every binding is `PARTIALLY_BOUND |
//! UPDATE_AFTER_BIND | UPDATE_UNUSED_WHILE_PENDING`, so a view's descriptor is written once, when the view is
//! created, and the set is never reallocated (a command buffer binds it once, again only after a pass of
//! secondaries: see `encoder`).
//!
//! | binding | type | count |
//! |---|---|---|
//! | 0 | SAMPLED_IMAGE, 2D views (colour or depth) | [`TEX2D`] |
//! | 1 | SAMPLED_IMAGE, 2D-array views | [`TEX2D_ARRAY`] |
//! | 2 | SAMPLED_IMAGE, cube views | [`TEX_CUBE`] |
//! | 3 | SAMPLER, immutable | [`SAMPLERS`] |
//! | 4 | SAMPLER, immutable, comparison | 1 |
//!
//! The pipeline layout is this set plus one push-constant range, [`PUSH_BYTES`] bytes for the vertex, fragment and
//! compute stages ([`STAGES`]; every push names all of them, since the range is shared). Slots return to their free
//! list when the graveyard destroys the view's texture, so a slot is never rewritten while a frame that may sample
//! it is in flight.

use anvil_platform::vec::Vec;
use core::ptr::null;

use anvil_platform::sync::Mutex;
use anvil_vk as vk;

use super::device::check;
use super::types::TextureViewDimension;

pub(super) const TEX2D: u32 = 65536;
pub(super) const TEX2D_ARRAY: u32 = 4096;
pub(super) const TEX_CUBE: u32 = 1024;
/// The sampled images of the whole set; the device must offer at least this many (update-after-bind).
pub(super) const SAMPLED_IMAGES: u32 = TEX2D + TEX2D_ARRAY + TEX_CUBE;
/// The sampler table: `2 * 16` per-image samplers, then [`SAMPLER_LINEAR_CLAMP`].
pub(super) const SAMPLERS: u32 = 33;
/// Binding of the shadow sampler: linear / linear, mip nearest, clamp to edge, comparison `depth_ref >= texel`
/// (1 = the reference is at or in front of the stored depth, in the reverse-Z convention). One hardware fetch of a
/// depth texture filters the four texels' comparison results bilinearly.
const SHADOW_BINDING: u32 = 4;
/// The push-constant range every pipeline has.
pub const PUSH_BYTES: u32 = 128;

/// The stages the set and the push-constant range are visible to.
pub(super) const STAGES: vk::ShaderStageFlags = vk::ShaderStageFlags(
    vk::ShaderStageFlags::VERTEX.0
        | vk::ShaderStageFlags::FRAGMENT.0
        | vk::ShaderStageFlags::COMPUTE.0,
);

/// Linear / linear, mip nearest, clamp to edge: the sampler of every post, tonemap, glow and UI pass.
pub const SAMPLER_LINEAR_CLAMP: u32 = 32;

/// The sampler-table index of an image sampler: `16 * repeat + (anisotropy - 1)`, anisotropy clamped to 1..=16.
pub fn sampler_index(repeat: bool, anisotropy: u16) -> u32 {
    16 * u32::from(repeat) + u32::from(anisotropy.clamp(1, 16)) - 1
}

pub(super) fn binding_of(d: TextureViewDimension) -> u32 {
    match d {
        TextureViewDimension::D2 => 0,
        TextureViewDimension::D2Array => 1,
        TextureViewDimension::Cube => 2,
    }
}

struct Slots {
    free: Vec<u32>,
    next: u32,
    cap: u32,
}

impl Slots {
    const fn new(cap: u32) -> Self {
        Self {
            free: Vec::new(),
            next: 0,
            cap,
        }
    }
}

pub(super) struct Bindless {
    pub(super) set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    pub(super) set: vk::DescriptorSet,
    samplers: [vk::Sampler; SAMPLERS as usize],
    shadow_sampler: vk::Sampler,
    pub(super) layout: vk::PipelineLayout,
    /// The slot allocators; also the lock that serialises the set's descriptor writes.
    slots: Mutex<[Slots; 3]>,
}

impl Bindless {
    pub(super) fn new(device: vk::Device, fns: &vk::DeviceFns, max_anisotropy: f32) -> Self {
        let mut samplers = [vk::Sampler::NULL; SAMPLERS as usize];
        for (i, s) in samplers.iter_mut().enumerate() {
            let mut info = vk::SamplerCreateInfo::default();
            info.mag_filter = vk::Filter::LINEAR;
            info.min_filter = vk::Filter::LINEAR;
            info.mipmap_mode = if i == SAMPLER_LINEAR_CLAMP as usize {
                vk::SamplerMipmapMode::NEAREST
            } else {
                vk::SamplerMipmapMode::LINEAR
            };
            let mode = if i >= 16 && i != SAMPLER_LINEAR_CLAMP as usize {
                vk::SamplerAddressMode::REPEAT
            } else {
                vk::SamplerAddressMode::CLAMP_TO_EDGE
            };
            info.address_mode_u = mode;
            info.address_mode_v = mode;
            info.address_mode_w = mode;
            if i != SAMPLER_LINEAR_CLAMP as usize {
                let aniso = (i % 16 + 1) as f32;
                info.max_anisotropy = aniso.min(max_anisotropy);
                info.anisotropy_enable = vk::Bool32::from(info.max_anisotropy > 1.0);
            } else {
                info.max_anisotropy = 1.0;
            }
            info.compare_op = vk::CompareOp::NEVER;
            info.min_lod = 0.0;
            info.max_lod = vk::LOD_CLAMP_NONE;
            info.border_color = vk::BorderColor::FLOAT_TRANSPARENT_BLACK;
            // SAFETY: valid create info and out pointer.
            check(
                unsafe { (fns.create_sampler)(device, &info, null(), s) },
                "vkCreateSampler",
            );
        }

        let mut shadow_sampler = vk::Sampler::NULL;
        {
            let mut info = vk::SamplerCreateInfo::default();
            info.mag_filter = vk::Filter::LINEAR;
            info.min_filter = vk::Filter::LINEAR;
            info.mipmap_mode = vk::SamplerMipmapMode::NEAREST;
            info.address_mode_u = vk::SamplerAddressMode::CLAMP_TO_EDGE;
            info.address_mode_v = vk::SamplerAddressMode::CLAMP_TO_EDGE;
            info.address_mode_w = vk::SamplerAddressMode::CLAMP_TO_EDGE;
            info.max_anisotropy = 1.0;
            info.compare_enable = vk::Bool32::from(true);
            info.compare_op = vk::CompareOp::GREATER_OR_EQUAL;
            info.min_lod = 0.0;
            info.max_lod = vk::LOD_CLAMP_NONE;
            info.border_color = vk::BorderColor::FLOAT_TRANSPARENT_BLACK;
            // SAFETY: valid create info and out pointer.
            check(
                unsafe { (fns.create_sampler)(device, &info, null(), &mut shadow_sampler) },
                "vkCreateSampler",
            );
        }

        let stages = STAGES;
        let counts = [TEX2D, TEX2D_ARRAY, TEX_CUBE];
        let mut bindings = [vk::DescriptorSetLayoutBinding::default(); 5];
        for (i, b) in bindings.iter_mut().enumerate() {
            b.binding = i as u32;
            b.stage_flags = stages;
            if i < 3 {
                b.descriptor_type = vk::DescriptorType::SAMPLED_IMAGE;
                b.descriptor_count = counts[i];
            } else if i == SHADOW_BINDING as usize {
                b.descriptor_type = vk::DescriptorType::SAMPLER;
                b.descriptor_count = 1;
                b.p_immutable_samplers = &raw const shadow_sampler;
            } else {
                b.descriptor_type = vk::DescriptorType::SAMPLER;
                b.descriptor_count = SAMPLERS;
                b.p_immutable_samplers = samplers.as_ptr();
            }
        }
        let flags = vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
        let binding_flags = [flags; 5];
        let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default();
        flags_info.binding_count = 5;
        flags_info.p_binding_flags = binding_flags.as_ptr();
        let mut layout_info = vk::DescriptorSetLayoutCreateInfo::default();
        layout_info.p_next = (&raw const flags_info).cast();
        layout_info.flags = vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL;
        layout_info.binding_count = 5;
        layout_info.p_bindings = bindings.as_ptr();
        let mut set_layout = vk::DescriptorSetLayout::NULL;
        // SAFETY: valid create info (the chain and arrays outlive the call) and out pointer.
        check(
            unsafe {
                (fns.create_descriptor_set_layout)(device, &layout_info, null(), &mut set_layout)
            },
            "vkCreateDescriptorSetLayout",
        );

        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: SAMPLED_IMAGES,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLER,
                descriptor_count: SAMPLERS + 1,
            },
        ];
        let mut pool_info = vk::DescriptorPoolCreateInfo::default();
        pool_info.flags = vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND;
        pool_info.max_sets = 1;
        pool_info.pool_size_count = 2;
        pool_info.p_pool_sizes = sizes.as_ptr();
        let mut pool = vk::DescriptorPool::NULL;
        // SAFETY: valid create info and out pointer.
        check(
            unsafe { (fns.create_descriptor_pool)(device, &pool_info, null(), &mut pool) },
            "vkCreateDescriptorPool",
        );
        let mut alloc = vk::DescriptorSetAllocateInfo::default();
        alloc.descriptor_pool = pool;
        alloc.descriptor_set_count = 1;
        alloc.p_set_layouts = &set_layout;
        let mut set = vk::DescriptorSet::NULL;
        // SAFETY: valid allocate info and out pointer.
        check(
            unsafe { (fns.allocate_descriptor_sets)(device, &alloc, &mut set) },
            "vkAllocateDescriptorSets",
        );

        let range = vk::PushConstantRange {
            stage_flags: stages,
            offset: 0,
            size: PUSH_BYTES,
        };
        let mut pl_info = vk::PipelineLayoutCreateInfo::default();
        pl_info.set_layout_count = 1;
        pl_info.p_set_layouts = &set_layout;
        pl_info.push_constant_range_count = 1;
        pl_info.p_push_constant_ranges = &range;
        let mut layout = vk::PipelineLayout::NULL;
        // SAFETY: valid create info and out pointer.
        check(
            unsafe { (fns.create_pipeline_layout)(device, &pl_info, null(), &mut layout) },
            "vkCreatePipelineLayout",
        );

        Self {
            set_layout,
            pool,
            set,
            samplers,
            shadow_sampler,
            layout,
            slots: Mutex::new([
                Slots::new(TEX2D),
                Slots::new(TEX2D_ARRAY),
                Slots::new(TEX_CUBE),
            ]),
        }
    }

    /// Gives `view` a slot in the array of `dimension` and writes its descriptor. `depth` views are read in
    /// `READ_ONLY_OPTIMAL`, the layout of the `Sampled` state (see `barriers`).
    pub(super) fn bind(
        &self,
        device: vk::Device,
        fns: &vk::DeviceFns,
        view: vk::ImageView,
        dimension: TextureViewDimension,
        depth: bool,
    ) -> u32 {
        let binding = binding_of(dimension);
        let mut slots = self.slots.lock();
        let s = &mut slots[binding as usize];
        let slot = match s.free.pop() {
            Some(slot) => slot,
            None => {
                // Out of slots is out of descriptors: the live views depend on the content loaded.
                if s.next >= s.cap {
                    anvil_platform::process::abort();
                }
                s.next += 1;
                s.next - 1
            }
        };
        let mut image = vk::DescriptorImageInfo::default();
        image.image_view = view;
        image.image_layout = if depth {
            vk::ImageLayout::READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        let mut write = vk::WriteDescriptorSet::default();
        write.dst_set = self.set;
        write.dst_binding = binding;
        write.dst_array_element = slot;
        write.descriptor_count = 1;
        write.descriptor_type = vk::DescriptorType::SAMPLED_IMAGE;
        write.p_image_info = &image;
        // SAFETY: valid write (`image` outlives the call); the lock serialises writes to the set.
        unsafe { (fns.update_descriptor_sets)(device, 1, &write, 0, null()) };
        slot
    }

    pub(super) fn release(&self, binding: u32, slot: u32) {
        self.slots.lock()[binding as usize].free.push(slot);
    }

    pub(super) fn destroy(&mut self, device: vk::Device, fns: &vk::DeviceFns) {
        // SAFETY: the device is idle; each object is destroyed once, the set with its pool.
        unsafe {
            (fns.destroy_pipeline_layout)(device, self.layout, null());
            (fns.destroy_descriptor_pool)(device, self.pool, null());
            (fns.destroy_descriptor_set_layout)(device, self.set_layout, null());
            for s in self.samplers {
                (fns.destroy_sampler)(device, s, null());
            }
            (fns.destroy_sampler)(device, self.shadow_sampler, null());
        }
    }
}
