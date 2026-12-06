//! The UI pass on the gfx layer: the engine's quad batch drawn through its own pipelines over a
//! target the caller hands in.
//!
//! The CPU side (layout + extract → `ExtractedUi`, in `ui::pass`) is CPU-only; this module copies the extracted quads' vertices
//! and indices into the frame arena (built in place, one allocation) and records the batches into a caller-provided encoder + target view. Textures
//! are read through their bindless indices (`UiPush`), re-pushed per batch; the render targets the batches
//! sample are moved to the sampled layout by `draw` itself (`CommandEncoder::read_barrier`).
//!
//! Note: gamma-space blending (the engine's UNORM convention), raw texture sampling. The four
//! pipelines (over / additive / masked / gradient) match `shaders/ui.slang`; they draw straight
//! into the UNORM swapchain, so the hardware blends gamma bytes.

use alloc::vec::Vec;

use anvil_platform::collections::HashSet;
use anvil_scene::assets::AssetId;
use anvil_scene::image::Image;
use anvil_scene::math::{Rect, Vec2, Vec4};

use super::device::GfxDevice;
use super::gpu;
use super::pack;
use super::pipeline;
use super::texture::GpuTextures;
use crate::shader::Shader;
use crate::ui::pass::{ExtractedUi, QuadKind};

/// One vertex, 32 bytes (half a cache line). `color` and `bottom` are `R8G8B8A8_UNORM` (the vertex fetch widens
/// them to the shader's `float4`): the tint is clamped to [0, 1] and quantised to 8 bits (abs error <= 1/510, half a
/// step of the 8-bit swapchain it is blended into; a tint above 1 does not brighten the texture).
#[repr(C)]
#[derive(Copy, Clone, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct UiVertex {
    position: [f32; 2],
    uv: [f32; 2],
    mask_uv: [f32; 2],
    color: u32,
    bottom: u32,
}

/// The push constants of `ui.slang`: the physical viewport size (px) in `viewport.xy`, then the bindless
/// texture and mask indices (re-pushed per batch) and the sampler.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct UiPush {
    pub(super) viewport: [f32; 4],
    pub(super) tex: u32,
    pub(super) mask: u32,
    pub(super) smp: u32,
    pub(super) _pad: u32,
}

/// One draw: a run of indices with one texture, mask, pipeline kind and clip. `mask` is 0 for the pipelines
/// that do not read it.
struct UiBatch {
    range: core::ops::Range<u32>,
    tex: u32,
    kind: QuadKind,
    mask: u32,
    clip: Rect,
}

pub struct UiPipelines {
    pub over: gpu::RenderPipeline,
    pub additive: gpu::RenderPipeline,
    pub masked: gpu::RenderPipeline,
    pub gradient: gpu::RenderPipeline,
}

impl UiPipelines {
    pub fn new(gfx: &GfxDevice, shader: &Shader, format: gpu::TextureFormat) -> Self {
        let vertex_buffers = [gpu::VertexBufferLayout {
            array_stride: core::mem::size_of::<UiVertex>() as u64,
            step_mode: gpu::vk::VertexInputRate::VERTEX,
            attributes: &[
                gpu::VertexAttribute {
                    format: gpu::vk::Format::R32G32_SFLOAT,
                    offset: 0,
                    shader_location: 0,
                },
                gpu::VertexAttribute {
                    format: gpu::vk::Format::R32G32_SFLOAT,
                    offset: 8,
                    shader_location: 1,
                },
                gpu::VertexAttribute {
                    format: gpu::vk::Format::R32G32_SFLOAT,
                    offset: 16,
                    shader_location: 2,
                },
                gpu::VertexAttribute {
                    format: gpu::vk::Format::R8G8B8A8_UNORM,
                    offset: 24,
                    shader_location: 3,
                },
                gpu::VertexAttribute {
                    format: gpu::vk::Format::R8G8B8A8_UNORM,
                    offset: 28,
                    shader_location: 4,
                },
            ],
        }];
        let over_blend = gpu::BlendState {
            color: gpu::BlendComponent {
                src_factor: gpu::vk::BlendFactor::SRC_ALPHA,
                dst_factor: gpu::vk::BlendFactor::ONE_MINUS_SRC_ALPHA,
                operation: gpu::vk::BlendOp::ADD,
            },
            alpha: gpu::BlendComponent {
                src_factor: gpu::vk::BlendFactor::ZERO,
                dst_factor: gpu::vk::BlendFactor::ONE,
                operation: gpu::vk::BlendOp::ADD,
            },
        };
        let add_blend = gpu::BlendState {
            color: gpu::BlendComponent {
                src_factor: gpu::vk::BlendFactor::SRC_ALPHA,
                dst_factor: gpu::vk::BlendFactor::ONE,
                operation: gpu::vk::BlendOp::ADD,
            },
            alpha: over_blend.alpha,
        };
        let target = |blend: Option<gpu::BlendState>| {
            [Some(gpu::ColorTargetState {
                format,
                blend,
                write_mask: gpu::ColorWrites::ALL,
            })]
        };
        let primitive = gpu::PrimitiveState {
            topology: gpu::vk::PrimitiveTopology::TRIANGLE_LIST,
            ..Default::default()
        };
        let build = |label, entry: &str, blend| {
            pipeline::create(
                gfx,
                label,
                shader,
                "vertex",
                Some(entry),
                &vertex_buffers,
                &target(blend),
                None,
                primitive,
            )
        };
        Self {
            over: build("anvil_gfx_ui_over", "frag_over", Some(over_blend)),
            additive: build("anvil_gfx_ui_additive", "frag_over", Some(add_blend)),
            masked: build("anvil_gfx_ui_masked", "frag_masked", Some(over_blend)),
            gradient: build("anvil_gfx_ui_gradient", "frag_gradient", Some(over_blend)),
        }
    }
}

#[derive(Default)]
pub struct UiFrame {
    vertex_range: Option<gpu::BufferRange>,
    index_range: Option<gpu::BufferRange>,
    batches: Vec<UiBatch>,
    /// The images the batches sample that live in the state tracker (render targets), in first-use order: `draw`
    /// moves them to the sampled layout.
    tracked_reads: Vec<AssetId<Image>>,
    tracked_seen: HashSet<AssetId<Image>>,
}

/// A texture's bindless view index, size in texels, and whether the state tracker owns it (a render target).
type TexInfo = (u32, Vec2, bool);

/// `id`'s texture through `tex`, remembering the last lookup: consecutive quads mostly share a texture.
#[inline]
fn lookup(
    last: &mut Option<(AssetId<Image>, Option<TexInfo>)>,
    id: AssetId<Image>,
    tex: &mut impl FnMut(AssetId<Image>) -> Option<TexInfo>,
) -> Option<TexInfo> {
    match *last {
        Some((l, hit)) if l == id => hit,
        _ => {
            let hit = tex(id);
            *last = Some((id, hit));
            hit
        }
    }
}

/// The scissor rectangle `[x, y, width, height]` of `clip` in a `viewport`, `None` when it covers no pixel.
/// Each endpoint is clamped to the viewport on its own, then truncated to a pixel.
fn scissor(clip: Rect, viewport: [f32; 2]) -> Option<[u32; 4]> {
    let x0 = clip.min.x.max(0.0).min(viewport[0]) as u32;
    let y0 = clip.min.y.max(0.0).min(viewport[1]) as u32;
    let x1 = clip.max.x.max(0.0).min(viewport[0]) as u32;
    let y1 = clip.max.y.max(0.0).min(viewport[1]) as u32;
    (x1 > x0 && y1 > y0).then(|| [x0, y0, x1 - x0, y1 - y0])
}

impl UiFrame {
    /// Builds `quads` straight into the frame arena. `textures` must be the cache passed to [`Self::draw`], with
    /// no update in between: `draw` looks up the render targets recorded here.
    pub fn prepare(
        &mut self,
        arena: &mut gpu::FrameArena,
        quads: &ExtractedUi,
        textures: &GpuTextures,
    ) {
        self.batches.clear();
        self.tracked_reads.clear();
        self.tracked_seen.clear();
        self.vertex_range = None;
        self.index_range = None;
        let n = quads.draw.len();
        if n == 0 {
            return;
        }
        let vertex_bytes = n * 4 * size_of::<UiVertex>();
        let index_bytes = n * 6 * size_of::<u32>();
        let (bytes, range) = arena.alloc(vertex_bytes + index_bytes);
        let (vertices, indices) = bytes.split_at_mut(vertex_bytes);
        self.build(quads, vertices, indices, |id| {
            textures.get(id).map(|t| {
                (
                    t.view.index(),
                    t.size_2d().as_vec2(),
                    !t.texture.is_uploaded(),
                )
            })
        });
        if !self.batches.is_empty() {
            self.vertex_range = Some(range.range);
            self.index_range = Some(range.range.at(vertex_bytes as u64));
        }
    }

    /// The vertices and indices of `quads` in draw order, written into the two scratch spans (room for four
    /// vertices and six indices per quad), and their batches. `tex` names a texture's view index, size and
    /// whether it is tracked; a quad whose image has none, or whose required mask has none, is skipped.
    fn build(
        &mut self,
        quads: &ExtractedUi,
        vertex_bytes: &mut [u8],
        index_bytes: &mut [u8],
        mut tex: impl FnMut(AssetId<Image>) -> Option<TexInfo>,
    ) {
        debug_assert!(vertex_bytes.len() >= quads.draw.len() * 4 * size_of::<UiVertex>());
        debug_assert!(index_bytes.len() >= quads.draw.len() * 6 * size_of::<u32>());
        debug_assert!(vertex_bytes.as_ptr().cast::<UiVertex>().is_aligned());
        debug_assert!(index_bytes.as_ptr().cast::<u32>().is_aligned());
        let vp = vertex_bytes.as_mut_ptr().cast::<UiVertex>();
        let ip = index_bytes.as_mut_ptr().cast::<u32>();
        let (mut vertex_count, mut index_count) = (0u32, 0u32);
        let mut last_image = None;
        let mut last_mask = None;
        for &qi in &quads.draw {
            debug_assert!((qi as usize) < quads.quads.len());
            // SAFETY: `draw` holds indices into `quads` (`collect_ui` builds both).
            let q = unsafe { quads.quads.get_unchecked(qi as usize) };
            let (tex_index, uv, image_tracked) = match q.image {
                None => (0, q.uv, false),
                Some(id) => {
                    let Some((index, size, tracked)) = lookup(&mut last_image, id, &mut tex) else {
                        continue;
                    };
                    let r = q.uv;
                    if r.width() > 1.0 || r.height() > 1.0 {
                        let n = Vec4::new(r.min.x, r.min.y, r.max.x, r.max.y)
                            / Vec4::new(size.x, size.y, size.x, size.y);
                        // `size` is positive, so an ordered rect stays ordered (no `Rect::new` min/max).
                        (
                            index,
                            Rect {
                                min: Vec2::new(n.x, n.y),
                                max: Vec2::new(n.z, n.w),
                            },
                            tracked,
                        )
                    } else {
                        (index, r, tracked)
                    }
                }
            };
            // The mask is read by the masked pipeline only; a masked quad without one is not drawn.
            let (mask_index, mask_tracked) = if q.kind == QuadKind::Masked {
                let Some(id) = q.mask else { continue };
                let Some((index, _, tracked)) = lookup(&mut last_mask, id, &mut tex) else {
                    continue;
                };
                (index, tracked)
            } else {
                (0, false)
            };
            let mut muv = [[0.0; 2]; 4];
            if q.kind == QuadKind::Masked {
                let span = if q.mask_rect.width() > 0.0 && q.mask_rect.height() > 0.0 {
                    q.mask_rect
                } else {
                    Rect::new(
                        q.corners[0].x.min(q.corners[2].x),
                        q.corners[0].y.min(q.corners[2].y),
                        q.corners[0].x.max(q.corners[2].x),
                        q.corners[0].y.max(q.corners[2].y),
                    )
                };
                let size = span.size();
                for (m, pt) in muv.iter_mut().zip(q.corners) {
                    *m = ((pt - span.min) / size).to_array();
                }
            }
            let color = pack::unorm8x4(q.color);
            let bottom = pack::unorm8x4(q.bottom);
            let uvs = [
                [uv.min.x, uv.min.y],
                [uv.max.x, uv.min.y],
                [uv.max.x, uv.max.y],
                [uv.min.x, uv.max.y],
            ];
            // Writing in place avoids building the vertices on the stack (the wide copy out of it stalls on
            // store forwarding).
            for i in 0..4 {
                // SAFETY: the spans hold four vertices and six indices for every quad of `draw`, and a quad
                // reaches here at most once.
                unsafe {
                    vp.add(vertex_count as usize + i).write(UiVertex {
                        position: q.corners[i].to_array(),
                        uv: uvs[i],
                        mask_uv: muv[i],
                        color,
                        bottom,
                    });
                }
            }
            for (i, v) in [0, 1, 2, 0, 2, 3].into_iter().enumerate() {
                // SAFETY: as above.
                unsafe { ip.add(index_count as usize + i).write(vertex_count + v) };
            }
            let start = index_count;
            vertex_count += 4;
            index_count += 6;
            let end = index_count;
            let merge = self.batches.last().is_some_and(|last| {
                last.tex == tex_index
                    && last.mask == mask_index
                    && last.kind == q.kind
                    && last.clip == q.clip
            });
            if merge {
                self.batches.last_mut().unwrap().range.end = end;
            } else {
                self.batches.push(UiBatch {
                    range: start..end,
                    tex: tex_index,
                    kind: q.kind,
                    mask: mask_index,
                    clip: q.clip,
                });
                if q.kind != QuadKind::Gradient {
                    if let (Some(id), true) = (q.image, image_tracked) {
                        self.track(id);
                    }
                    if let (Some(id), true) = (q.mask, mask_tracked) {
                        self.track(id);
                    }
                }
            }
        }
    }

    fn track(&mut self, id: AssetId<Image>) {
        if self.tracked_seen.insert(id) {
            self.tracked_reads.push(id);
        }
    }

    /// Record the UI batches over `target` (LoadOp::Load — draws over the finished frame).
    pub fn draw(
        &self,
        encoder: &mut gpu::CommandEncoder,
        target: &gpu::TextureView,
        p: &UiPipelines,
        viewport: [f32; 2],
        textures: &GpuTextures,
    ) {
        let (Some(vb), Some(ib)) = (self.vertex_range, self.index_range) else {
            return;
        };
        if self.batches.is_empty() {
            return;
        }
        encoder.read_barrier(self.tracked_reads.iter().map(|&id| {
            &textures
                .get(id)
                .expect("prepared UI texture is still cached")
                .texture
        }));
        let mut pass = encoder.begin_rendering(&gpu::Rendering {
            reads: &[],
            colors: &[gpu::Attachment {
                view: target,
                load: gpu::Load::Load,
                store: true,
            }],
            depth: None,
        });
        pass.set_vertex_buffer(0, vb);
        pass.set_index_buffer(ib, gpu::vk::IndexType::UINT32);
        let mut push = UiPush {
            viewport: [viewport[0], viewport[1], 0.0, 0.0],
            tex: 0,
            mask: 0,
            smp: gpu::SAMPLER_LINEAR_CLAMP,
            _pad: 0,
        };
        let mut pushed = false;
        let mut last_scissor: Option<[u32; 4]> = None;
        for batch in &self.batches {
            let Some(r) = scissor(batch.clip, viewport) else {
                continue;
            };
            let mask = batch.mask;
            let pipeline = match batch.kind {
                QuadKind::Over => &p.over,
                QuadKind::Additive => &p.additive,
                QuadKind::Masked => &p.masked,
                QuadKind::Gradient => &p.gradient,
            };
            pass.set_pipeline(pipeline);
            if pushed {
                if push.tex != batch.tex || push.mask != mask {
                    push.tex = batch.tex;
                    push.mask = mask;
                    pass.push(
                        core::mem::offset_of!(UiPush, tex) as u32,
                        &[push.tex, push.mask],
                    );
                }
            } else {
                push.tex = batch.tex;
                push.mask = mask;
                pass.push(0, &push);
                pushed = true;
            }
            if last_scissor != Some(r) {
                pass.set_scissor_rect(r[0], r[1], r[2], r[3]);
                last_scissor = Some(r);
            }
            pass.draw_indexed(batch.range.clone(), 0, 0..1);
        }
    }
}
