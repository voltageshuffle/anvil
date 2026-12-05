//! The pipeline helper the drawers share.

use super::device::GfxDevice;
use super::gpu;
use super::shader::Shader;

#[allow(clippy::too_many_arguments)]
pub fn create(
    gfx: &GfxDevice,
    label: &str,
    shader: &Shader,
    vertex_entry: &str,
    fragment_entry: Option<&str>,
    vertex_buffers: &[gpu::VertexBufferLayout<'_>],
    targets: &[Option<gpu::ColorTargetState>],
    depth_stencil: Option<gpu::DepthStencilState>,
    primitive: gpu::PrimitiveState,
) -> gpu::RenderPipeline {
    debug_assert!(
        shader.has_entry(vertex_entry) && fragment_entry.is_none_or(|e| shader.has_entry(e))
    );
    let spirv = shader.words();
    gfx.device
        .create_render_pipeline(&gpu::RenderPipelineDescriptor {
            label: Some(label),
            spirv: &spirv,
            vertex_entry,
            fragment_entry,
            vertex_buffers,
            targets,
            depth_stencil,
            primitive,
        })
}
