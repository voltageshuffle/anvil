//! Graphics and compute pipelines.
//!
//! Every pipeline uses the device's one pipeline layout (the bindless set plus the push-constant range, see
//! `bindless`). A graphics `VkPipeline` takes its target formats from a `VkPipelineRenderingCreateInfo`, has
//! dynamic viewport and scissor, blend constants 0 and no depth bias clamp (the feature is off); both stages come
//! from one SPIR-V module. A compute pipeline is one entry point of a module. A `VkShaderModule` is made once per
//! shader-table entry, on the first pipeline built from it, and shared by every later pipeline from that entry (it
//! lives until the device is destroyed). Pipelines are created through one `VkPipelineCache`.
//!
//! The cache persists when the application names a file for it ([`super::create`]): it is loaded at device creation
//! and written back by [`Device::save_pipeline_cache`] and when the device is destroyed. The file is a
//! [`CacheFileHeader`] (magic, the adapter's vendor, device, driver version and `pipelineCacheUUID`, payload length
//! and hash) followed by the driver's `vkGetPipelineCacheData` bytes. The file is untrusted: a wrong magic, another
//! adapter or driver, a short file or a hash mismatch starts an empty cache instead (drivers check their own header
//! but need not survive a corrupted payload). A save is skipped while the driver's data has the size it had at the
//! last load or save (the cache only grows within a session, so an equal size means nothing was added); it writes a
//! sibling `.tmp` file and renames it over the old one, so a crash mid-write leaves the previous cache.
//!
//! Drawers share vertex layouts between pipelines whose vertex shaders read different subsets (shadow casting
//! reads only the position of the world layout), so the pipeline keeps only the attributes at locations the
//! vertex entry point declares as inputs ([`vertex_inputs`]). Unread attributes cost nothing on the GPU, but
//! validation reports each one.

use anvil_platform::string::String;
use anvil_platform::sync::atomic::Ordering;
use anvil_platform::vec::Vec;
use core::ffi::c_void;
use core::ptr::null;

use anvil_platform::{fs, path};
use anvil_vk as vk;

use super::conv;
use super::device::{Device, check};
use super::resources::{ComputePipeline, RenderPipeline};
use super::types::{ColorTargetState, ComputePipelineDescriptor, RenderPipelineDescriptor};
use crate::shader::Shader;

fn entry_name(entry: &str) -> Vec<u8> {
    let mut v = Vec::with_capacity(entry.len() + 1);
    v.extend_from_slice(entry.as_bytes());
    v.push(0);
    v
}

/// The `Location`s of entry point `entry`'s vertex-stage `Input` variables as a bit set, from the SPIR-V. `None`
/// (keep every attribute) when the module does not say: no such entry point, an input without a `Location` that is
/// not a built-in (e.g. a struct with member locations), or a location past 63.
fn vertex_inputs(spirv: &[u32], entry: &str) -> Option<u64> {
    const OP_ENTRY_POINT: u32 = 15;
    const OP_VARIABLE: u32 = 59;
    const OP_DECORATE: u32 = 71;
    const EXEC_VERTEX: u32 = 0;
    const DEC_BUILTIN: u32 = 11;
    const DEC_LOCATION: u32 = 30;
    const STORAGE_INPUT: u32 = 1;

    let mut interface: &[u32] = &[];
    let mut locations: Vec<(u32, u32)> = Vec::new();
    let mut builtins: Vec<u32> = Vec::new();
    let mut inputs: Vec<u32> = Vec::new();
    let mut at = 5; // past the header
    while at < spirv.len() {
        let (count, op) = ((spirv[at] >> 16) as usize, spirv[at] & 0xffff);
        let inst = spirv.get(at..at + count.max(1))?;
        match op {
            OP_ENTRY_POINT if inst.len() > 3 && inst[1] == EXEC_VERTEX => {
                // The name is a NUL-terminated string packed little-endian into words.
                let words = &inst[3..];
                let name_words = words.iter().position(|w| w.to_le_bytes().contains(&0))? + 1;
                let bytes = words[..name_words].iter().flat_map(|w| w.to_le_bytes());
                if bytes.take_while(|&b| b != 0).eq(entry.bytes()) {
                    interface = &words[name_words..];
                }
            }
            OP_DECORATE if inst.len() >= 4 && inst[2] == DEC_LOCATION => {
                locations.push((inst[1], inst[3]))
            }
            OP_DECORATE if inst.len() >= 3 && inst[2] == DEC_BUILTIN => builtins.push(inst[1]),
            OP_VARIABLE if inst.len() >= 4 && inst[3] == STORAGE_INPUT => inputs.push(inst[2]),
            _ => {}
        }
        at += count.max(1);
    }
    if interface.is_empty() {
        return None;
    }
    let mut mask = 0u64;
    for id in interface.iter().filter(|id| inputs.contains(id)) {
        match locations.iter().find(|(target, _)| target == id) {
            Some(&(_, loc)) if loc < 64 => mask |= 1 << loc,
            None if builtins.contains(id) => {}
            _ => return None,
        }
    }
    Some(mask)
}

/// The shader modules made so far, one per shader-table entry.
pub(super) struct ShaderModules {
    list: Vec<ModuleEntry>,
}

struct ModuleEntry {
    /// The table entry's identity: its blob and the start of its bytes in it.
    key: (usize, usize),
    module: vk::ShaderModule,
    /// [`vertex_inputs`] of each of the entry's `entries`, in order.
    inputs: Vec<Option<u64>>,
}

impl ShaderModules {
    pub(super) const fn new() -> Self {
        Self { list: Vec::new() }
    }

    /// The index in `list` of `shader`'s module, made on first use.
    fn index(&mut self, d: &super::device::DeviceInner, shader: &Shader) -> usize {
        let key = (shader.blob.as_ptr() as usize, shader.bytes.start);
        match self.list.iter().position(|e| e.key == key) {
            Some(at) => at,
            None => {
                let words = shader.words();
                let mut info = vk::ShaderModuleCreateInfo::default();
                info.code_size = core::mem::size_of_val(words.as_slice());
                info.p_code = words.as_ptr();
                let mut module = vk::ShaderModule::NULL;
                // SAFETY: valid create info (`words` outlives the call) and out pointer.
                check(
                    unsafe { (d.fns.create_shader_module)(d.handle, &info, null(), &mut module) },
                    "vkCreateShaderModule",
                );
                self.list.push(ModuleEntry {
                    key,
                    module,
                    inputs: shader
                        .entries
                        .iter()
                        .map(|e| vertex_inputs(&words, e))
                        .collect(),
                });
                self.list.len() - 1
            }
        }
    }

    /// `shader`'s module, made on first use.
    fn module(&mut self, d: &super::device::DeviceInner, shader: &Shader) -> vk::ShaderModule {
        let at = self.index(d, shader);
        self.list[at].module
    }

    /// `shader`'s module, made on first use, and the vertex inputs `vertex_entry` reads.
    fn get(
        &mut self,
        d: &super::device::DeviceInner,
        shader: &Shader,
        vertex_entry: &str,
    ) -> (vk::ShaderModule, Option<u64>) {
        let at = self.index(d, shader);
        let e = &self.list[at];
        let read = shader
            .entries
            .iter()
            .position(|&n| n == vertex_entry)
            .and_then(|i| e.inputs[i]);
        (e.module, read)
    }

    pub(super) fn destroy(&mut self, device: vk::Device, fns: &vk::DeviceFns) {
        for e in self.list.drain(..) {
            // SAFETY: the device is idle and every pipeline made from the module is destroyed.
            unsafe { (fns.destroy_shader_module)(device, e.module, null()) };
        }
    }
}

/// What a cache file must match to be loaded: the adapter and driver that wrote it.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct CacheKey {
    pub(super) vendor: u32,
    pub(super) device: u32,
    pub(super) driver: u32,
    pub(super) uuid: [u8; vk::UUID_SIZE as usize],
}

const CACHE_MAGIC: [u8; 8] = *b"ANVILPC1";

/// The header in front of the driver's bytes in a cache file (module doc).
#[repr(C)]
#[derive(Clone, Copy)]
struct CacheFileHeader {
    magic: [u8; 8],
    vendor: u32,
    device: u32,
    driver: u32,
    _pad: u32,
    uuid: [u8; vk::UUID_SIZE as usize],
    len: u64,
    hash: u64,
}

anvil_platform::unsafe_pod!(CacheFileHeader);

const HEADER_LEN: usize = size_of::<CacheFileHeader>();

/// A checksum of the payload, stable across builds (the engine's map hasher is not meant to be saved): an
/// FNV-style multiply-xor over 8-byte words, then the tail bytes.
fn payload_hash(data: &[u8]) -> u64 {
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut h = 0xcbf2_9ce4_8422_2325u64 ^ data.len() as u64;
    let (words, tail) = data.as_chunks::<8>();
    for w in words {
        h = (h ^ u64::from_le_bytes(*w))
            .wrapping_mul(PRIME)
            .rotate_left(29);
    }
    for &b in tail {
        h = (h ^ u64::from(b)).wrapping_mul(PRIME);
    }
    h
}

/// The cache file at `path` (header included) when it is intact and was written by this adapter and driver.
fn load_cache_file(path: &str, key: &CacheKey) -> Option<Vec<u8>> {
    let bytes = fs::read(path).ok()?;
    if bytes.len() < HEADER_LEN {
        return None;
    }
    let h: CacheFileHeader = anvil_platform::pod::pod_read_unaligned(&bytes[..HEADER_LEN]);
    let data = &bytes[HEADER_LEN..];
    let found = CacheKey {
        vendor: h.vendor,
        device: h.device,
        driver: h.driver,
        uuid: h.uuid,
    };
    if h.magic != CACHE_MAGIC
        || found != *key
        || h.len != data.len() as u64
        || h.hash != payload_hash(data)
    {
        anvil_platform::info!(
            "pipeline cache ",
            path,
            ": stale or damaged, starting empty"
        );
        return None;
    }
    Some(bytes)
}

/// The pipeline cache every pipeline is created through, seeded from the file at `path` when it is valid for
/// `key`. Returns the cache and the driver's data size for it (`vkGetPipelineCacheData`; 0 if the query fails).
/// The file is key- and hash-checked, so the seed is data the driver wrote; data the driver finds incompatible
/// still creates the cache, empty (as the spec requires), so creation fails only on exhaustion.
pub(super) fn new_cache(
    device: vk::Device,
    fns: &vk::DeviceFns,
    key: &CacheKey,
    path: Option<&str>,
) -> (vk::PipelineCache, usize) {
    let file = path.and_then(|p| load_cache_file(p, key));
    let initial = file.as_deref().map_or(&[][..], |f| &f[HEADER_LEN..]);
    let mut info = vk::PipelineCacheCreateInfo::default();
    info.initial_data_size = initial.len();
    info.p_initial_data = initial.as_ptr().cast();
    let mut cache = vk::PipelineCache::NULL;
    // SAFETY: valid create info (the initial data outlives the call) and out pointer.
    check(
        unsafe { (fns.create_pipeline_cache)(device, &info, null(), &mut cache) },
        "vkCreatePipelineCache",
    );
    let mut size = 0usize;
    // SAFETY: a size query (null data pointer) on the new cache.
    let r =
        unsafe { (fns.get_pipeline_cache_data)(device, cache, &mut size, core::ptr::null_mut()) };
    (cache, if r == vk::VkResult::SUCCESS { size } else { 0 })
}

impl Device {
    /// Writes the pipeline cache to the file named at creation (module doc); a no-op without one, or when no
    /// pipeline was added since the last load or save. Failures are logged: the cache is an optimisation.
    pub fn save_pipeline_cache(&self) {
        self.0.save_pipeline_cache();
    }
}

impl super::device::DeviceInner {
    pub(super) fn save_pipeline_cache(&self) {
        let Some(file) = &self.cache_path else {
            return;
        };
        let mut size = 0usize;
        // SAFETY: a size query (null data pointer) on the device's cache.
        let r = unsafe {
            (self.fns.get_pipeline_cache_data)(
                self.handle,
                self.pipeline_cache,
                &mut size,
                core::ptr::null_mut(),
            )
        };
        if r != vk::VkResult::SUCCESS || size == self.cache_saved.load(Ordering::Relaxed) {
            return;
        }
        let mut bytes = anvil_platform::vec![0u8; HEADER_LEN + size];
        // SAFETY: `size` bytes are writable after the header; the driver lowers `size` to what it wrote.
        let r = unsafe {
            (self.fns.get_pipeline_cache_data)(
                self.handle,
                self.pipeline_cache,
                &mut size,
                bytes[HEADER_LEN..].as_mut_ptr().cast::<c_void>(),
            )
        };
        // INCOMPLETE: pipelines were added between the two calls; the next save catches up.
        if r != vk::VkResult::SUCCESS {
            return;
        }
        bytes.truncate(HEADER_LEN + size);
        let k = &self.cache_key;
        let header = CacheFileHeader {
            magic: CACHE_MAGIC,
            vendor: k.vendor,
            device: k.device,
            driver: k.driver,
            _pad: 0,
            uuid: k.uuid,
            len: size as u64,
            hash: payload_hash(&bytes[HEADER_LEN..]),
        };
        bytes[..HEADER_LEN].copy_from_slice(anvil_platform::pod::bytes_of(&header));
        if let Some(dir) = path::parent(file)
            && !dir.is_empty()
            && let Err(e) = fs::create_dir_all(dir)
        {
            anvil_platform::warn!("pipeline cache: cannot create ", dir, ": ", e);
            return;
        }
        let mut tmp = String::with_capacity(file.len() + 4);
        tmp.push_str(file);
        tmp.push_str(".tmp");
        match fs::write(&tmp, &bytes).and_then(|()| fs::rename(&tmp, file)) {
            Ok(()) => self.cache_saved.store(size, Ordering::Relaxed),
            Err(e) => anvil_platform::warn!("pipeline cache: cannot write ", file, ": ", e),
        }
    }
}

fn blend_attachment(t: &ColorTargetState) -> vk::PipelineColorBlendAttachmentState {
    let mut a = vk::PipelineColorBlendAttachmentState::default();
    a.color_write_mask = conv::color_write_mask(t.write_mask);
    if let Some(b) = t.blend {
        a.blend_enable = vk::TRUE;
        a.src_color_blend_factor = b.color.src_factor;
        a.dst_color_blend_factor = b.color.dst_factor;
        a.color_blend_op = b.color.operation;
        a.src_alpha_blend_factor = b.alpha.src_factor;
        a.dst_alpha_blend_factor = b.alpha.dst_factor;
        a.alpha_blend_op = b.alpha.operation;
    }
    a
}

impl Device {
    pub fn create_render_pipeline(&self, desc: &RenderPipelineDescriptor<'_>) -> RenderPipeline {
        let d = self.0;
        let (module, read) = d.modules.lock().get(d, desc.shader, desc.vertex_entry);
        let vs_name = entry_name(desc.vertex_entry);
        let fs_name = desc.fragment_entry.map(entry_name);
        let mut stages = [vk::PipelineShaderStageCreateInfo::default(); 2];
        stages[0].stage = vk::ShaderStageFlags::VERTEX;
        stages[0].module = module;
        stages[0].p_name = vs_name.as_ptr().cast();
        let mut stage_count = 1;
        if let Some(name) = &fs_name {
            stages[1].stage = vk::ShaderStageFlags::FRAGMENT;
            stages[1].module = module;
            stages[1].p_name = name.as_ptr().cast();
            stage_count = 2;
        }
        let (vertex_buffers, targets, depth_stencil, primitive) = (
            desc.vertex_buffers,
            desc.targets,
            desc.depth_stencil,
            desc.primitive,
        );
        let mut bindings: Vec<vk::VertexInputBindingDescription> =
            Vec::with_capacity(vertex_buffers.len());
        let mut attributes: Vec<vk::VertexInputAttributeDescription> = Vec::new();
        for (binding, b) in vertex_buffers.iter().enumerate() {
            bindings.push(vk::VertexInputBindingDescription {
                binding: binding as u32,
                stride: b.array_stride as u32,
                input_rate: b.step_mode,
            });
            for a in b.attributes.iter().filter(|a| {
                read.is_none_or(|m| a.shader_location < 64 && m & (1 << a.shader_location) != 0)
            }) {
                attributes.push(vk::VertexInputAttributeDescription {
                    location: a.shader_location,
                    binding: binding as u32,
                    format: a.format,
                    offset: a.offset as u32,
                });
            }
        }
        let mut vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        vertex_input.vertex_binding_description_count = bindings.len() as u32;
        vertex_input.p_vertex_binding_descriptions = bindings.as_ptr();
        vertex_input.vertex_attribute_description_count = attributes.len() as u32;
        vertex_input.p_vertex_attribute_descriptions = attributes.as_ptr();

        let mut input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default();
        input_assembly.topology = primitive.topology;

        let mut viewport = vk::PipelineViewportStateCreateInfo::default();
        viewport.viewport_count = 1;
        viewport.scissor_count = 1;

        let mut raster = vk::PipelineRasterizationStateCreateInfo::default();
        raster.polygon_mode = vk::PolygonMode::FILL;
        raster.cull_mode = primitive.cull_mode;
        raster.front_face = primitive.front_face;
        raster.line_width = 1.0;
        if let Some(ds) = &depth_stencil
            && (ds.bias.constant != 0 || ds.bias.slope_scale != 0.0)
        {
            raster.depth_bias_enable = vk::TRUE;
            raster.depth_bias_constant_factor = ds.bias.constant as f32;
            raster.depth_bias_slope_factor = ds.bias.slope_scale;
        }

        let mut multisample = vk::PipelineMultisampleStateCreateInfo::default();
        multisample.rasterization_samples = vk::SampleCountFlags::TYPE_1;

        let mut depth = vk::PipelineDepthStencilStateCreateInfo::default();
        if let Some(ds) = &depth_stencil {
            depth.depth_test_enable = vk::TRUE;
            depth.depth_write_enable = vk::Bool32::from(ds.depth_write_enabled);
            depth.depth_compare_op = ds.depth_compare;
        }

        // `independentBlend` is off: every attachment state must be identical, an empty slot included (its format is
        // `UNDEFINED`, so it never writes anyway).
        let shared = targets
            .iter()
            .flatten()
            .next()
            .map(blend_attachment)
            .unwrap_or_default();
        let attachments: Vec<vk::PipelineColorBlendAttachmentState> = targets
            .iter()
            .map(|t| t.as_ref().map_or(shared, blend_attachment))
            .collect();
        let mut blend = vk::PipelineColorBlendStateCreateInfo::default();
        blend.attachment_count = attachments.len() as u32;
        blend.p_attachments = attachments.as_ptr();

        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let mut dynamic = vk::PipelineDynamicStateCreateInfo::default();
        dynamic.dynamic_state_count = 2;
        dynamic.p_dynamic_states = dynamic_states.as_ptr();

        let color_formats: Vec<vk::Format> = targets
            .iter()
            .map(|t| t.map_or(vk::Format::UNDEFINED, |t| conv::format(t.format)))
            .collect();
        let mut rendering = vk::PipelineRenderingCreateInfo::default();
        rendering.color_attachment_count = color_formats.len() as u32;
        rendering.p_color_attachment_formats = color_formats.as_ptr();
        rendering.depth_attachment_format =
            depth_stencil.map_or(vk::Format::UNDEFINED, |ds| conv::format(ds.format));

        let mut info = vk::GraphicsPipelineCreateInfo::default();
        info.p_next = (&raw const rendering).cast();
        info.stage_count = stage_count;
        info.p_stages = stages.as_ptr();
        info.p_vertex_input_state = &vertex_input;
        info.p_input_assembly_state = &input_assembly;
        info.p_viewport_state = &viewport;
        info.p_rasterization_state = &raster;
        info.p_multisample_state = &multisample;
        info.p_depth_stencil_state = if depth_stencil.is_some() {
            &depth
        } else {
            null()
        };
        info.p_color_blend_state = &blend;
        info.p_dynamic_state = &dynamic;
        info.layout = d.bindless.layout;
        let mut pipeline = vk::Pipeline::NULL;
        // SAFETY: every pointer in the create info is to a local that outlives the call.
        let r = unsafe {
            (d.fns.create_graphics_pipelines)(
                d.handle,
                d.pipeline_cache,
                1,
                &info,
                null(),
                &mut pipeline,
            )
        };
        check(r, "vkCreateGraphicsPipelines");
        d.name(vk::ObjectType::PIPELINE, pipeline.0, desc.label);
        RenderPipeline(d.pipelines.insert(pipeline, ()))
    }

    /// A compute pipeline for `desc.entry`, a `[shader("compute")]` entry point of `desc.shader`.
    pub fn create_compute_pipeline(&self, desc: &ComputePipelineDescriptor<'_>) -> ComputePipeline {
        let d = self.0;
        debug_assert!(desc.shader.has_entry(desc.entry));
        let module = d.modules.lock().module(d, desc.shader);
        let name = entry_name(desc.entry);
        let mut stage = vk::PipelineShaderStageCreateInfo::default();
        stage.stage = vk::ShaderStageFlags::COMPUTE;
        stage.module = module;
        stage.p_name = name.as_ptr().cast();
        let mut info = vk::ComputePipelineCreateInfo::default();
        info.stage = stage;
        info.layout = d.bindless.layout;
        let mut pipeline = vk::Pipeline::NULL;
        // SAFETY: the create info points to locals that outlive the call.
        let r = unsafe {
            (d.fns.create_compute_pipelines)(
                d.handle,
                d.pipeline_cache,
                1,
                &info,
                null(),
                &mut pipeline,
            )
        };
        check(r, "vkCreateComputePipelines");
        d.name(vk::ObjectType::PIPELINE, pipeline.0, desc.label);
        ComputePipeline(d.pipelines.insert(pipeline, ()))
    }
}
