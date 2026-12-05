//! Graphics pipelines for dynamic rendering.
//!
//! Every pipeline uses the device's one pipeline layout (the bindless set plus the push-constant range, see
//! `bindless`). A `VkPipeline` takes its target formats from a `VkPipelineRenderingCreateInfo`, has dynamic viewport
//! and scissor, blend constants 0 and no depth bias clamp (the feature is off); both stages come from one SPIR-V
//! module (one `VkShaderModule`, which exists only while the pipeline is created).
//!
//! Drawers share vertex layouts between pipelines whose vertex shaders read different subsets (shadow casting
//! reads only the position of the world layout), so the pipeline keeps only the attributes at locations the
//! vertex entry point declares as inputs ([`vertex_inputs`]). Unread attributes cost nothing on the GPU, but
//! validation reports each one.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::ptr::null;

use anvil_vk as vk;

use super::conv;
use super::device::{Device, DeviceInner, check};
use super::resources::{RenderPipeline, RenderPipelineInner};
use super::types::{
    ColorTargetState, DepthStencilState, PrimitiveState, RenderPipelineDescriptor,
    VertexBufferLayout,
};

#[derive(Clone, Copy)]
struct ShaderStage<'a> {
    spirv: &'a [u32],
    entry: &'a str,
}

fn shader_module(d: &DeviceInner, stage: &ShaderStage<'_>) -> vk::ShaderModule {
    let mut info = vk::ShaderModuleCreateInfo::default();
    info.code_size = core::mem::size_of_val(stage.spirv);
    info.p_code = stage.spirv.as_ptr();
    let mut module = vk::ShaderModule::NULL;
    // SAFETY: valid create info (`spirv` outlives the call) and out pointer.
    check(
        unsafe { (d.fns.create_shader_module)(d.handle, &info, null(), &mut module) },
        "vkCreateShaderModule",
    );
    module
}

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
        let vertex = ShaderStage {
            spirv: desc.spirv,
            entry: desc.vertex_entry,
        };
        let fragment = desc.fragment_entry.map(|entry| ShaderStage {
            spirv: desc.spirv,
            entry,
        });
        let layout = self.0.bindless.layout;
        let pipeline = self.build_pipeline(
            layout,
            desc.label,
            &vertex,
            fragment.as_ref(),
            desc.vertex_buffers,
            desc.targets,
            desc.depth_stencil,
            desc.primitive,
        );
        RenderPipeline(Arc::new(RenderPipelineInner {
            dev: self.clone(),
            pipeline,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_pipeline(
        &self,
        layout: vk::PipelineLayout,
        label: Option<&str>,
        vertex: &ShaderStage<'_>,
        fragment: Option<&ShaderStage<'_>>,
        vertex_buffers: &[VertexBufferLayout<'_>],
        targets: &[Option<ColorTargetState>],
        depth_stencil: Option<DepthStencilState>,
        primitive: PrimitiveState,
    ) -> vk::Pipeline {
        let d = &*self.0;
        let vs = shader_module(d, vertex);
        let fs_shares = fragment.is_some_and(|f| core::ptr::eq(f.spirv, vertex.spirv));
        let fs = match fragment {
            Some(_) if fs_shares => Some(vs),
            Some(f) => Some(shader_module(d, f)),
            None => None,
        };
        let vs_name = entry_name(vertex.entry);
        let fs_name = fragment.map(|f| entry_name(f.entry));
        let mut stages = [vk::PipelineShaderStageCreateInfo::default(); 2];
        stages[0].stage = vk::ShaderStageFlags::VERTEX;
        stages[0].module = vs;
        stages[0].p_name = vs_name.as_ptr().cast();
        let mut stage_count = 1;
        if let (Some(module), Some(name)) = (fs, &fs_name) {
            stages[1].stage = vk::ShaderStageFlags::FRAGMENT;
            stages[1].module = module;
            stages[1].p_name = name.as_ptr().cast();
            stage_count = 2;
        }

        let read = vertex_inputs(vertex.spirv, vertex.entry);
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
        info.layout = layout;
        let mut pipeline = vk::Pipeline::NULL;
        // SAFETY: every pointer in the create info is to a local that outlives the call.
        let r = unsafe {
            (d.fns.create_graphics_pipelines)(
                d.handle,
                vk::PipelineCache::NULL,
                1,
                &info,
                null(),
                &mut pipeline,
            )
        };
        // SAFETY: the modules are only needed during pipeline creation.
        unsafe {
            (d.fns.destroy_shader_module)(d.handle, vs, null());
            if let Some(m) = fs
                && !fs_shares
            {
                (d.fns.destroy_shader_module)(d.handle, m, null());
            }
        }
        check(r, "vkCreateGraphicsPipelines");
        d.name(vk::ObjectType::PIPELINE, pipeline.0, label);
        pipeline
    }
}
