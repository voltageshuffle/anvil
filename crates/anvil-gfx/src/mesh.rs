//! The gfx GPU mesh cache: `Mesh` (CPU) → interleaved vertex buffer + index buffer (plus a position+uv0 stream
//! for depth-only passes), keyed by asset id.
//!
//! A mesh's typed per-attribute vecs (position / normal / uv0 / uv1 / tangent / color / joints / weights) are packed
//! into one interleaved buffer with a fixed vertex layout (the engine shader's `MeshVertex`); an empty vec is an absent
//! attribute and uploads its default. A mesh without indices is not drawable and has no GPU entry. A changed mesh
//! whose new content fits its buffers is written in place through the queue; one that outgrows them gets
//! power-of-two buffers, so a dynamic FX mesh settles on a fixed pair of buffers and static meshes upload once at
//! exact size. Reverse winding is already applied by the CPU mesh builders.

use alloc::vec::Vec;
use core::mem::offset_of;

use anvil_platform::collections::{HashMap, HashSet};
use anvil_scene::assets::{AssetEvent, AssetId, Assets};
use anvil_scene::mesh::{Indices, Mesh, MeshAabbs};
use anvil_scene::primitives::Aabb;

use super::device::GfxDevice;
use super::gpu;
use super::pack;

/// The fixed vertex stride: pos f32x3 (12), normal snorm16x4 (8, w unused), uv0 f32x2 (8), uv1 f32x2 (8),
/// tangent snorm16x4 (8), color f16x4 (8), joints u16x4 (8), weights unorm16x4 (8) = 68. The shaders read
/// float inputs, so the hardware widens the packed attributes. The MeshTag rides in a per-draw uniform, not the
/// vertex buffer.
///
/// Precision against the CPU mesh's `f32` (the packing is a documented trade for 29% less vertex bandwidth):
/// normals and tangents are rounded to 16-bit snorm (abs error <= 1/65534 per component, exact for 0 and +-1; a
/// non-unit normal is clamped to [-1, 1] per component), colors to half floats (relative error <= 2^-11, range up
/// to 65504), joint weights to 16-bit unorm (abs error <= 1/131070 per weight, so a weight sum is within 3e-5 of
/// 1, and the packed lanes of a normalized tuple sum to exactly 65535, see [`pack::weights16x4`]; weights outside [0, 1]
/// clamp). Positions and uvs stay `f32`.
pub const VERTEX_STRIDE: u64 = 68;

/// One packed vertex, the layout [`vertex_layout`] describes.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    position: [f32; 3],
    normal: [i16; 4],
    uv0: [f32; 2],
    uv1: [f32; 2],
    tangent: [i16; 4],
    color: [u16; 4],
    joints: [u16; 4],
    weights: [u16; 4],
}

const _: () = assert!(size_of::<Vertex>() as u64 == VERTEX_STRIDE);

/// `mesh`'s attributes interleaved into `out` and the position + uv0 shadow stream into `shadow` (both cleared
/// first). An absent or short attribute packs its default.
fn pack_vertices(mesh: &Mesh, out: &mut Vec<Vertex>, shadow: &mut Vec<[f32; 5]>) {
    const NORMAL: [i16; 4] = [0; 4];
    const TANGENT: [i16; 4] = [0, 0, 0, 32767];
    const COLOR: [u16; 4] = [0x3C00; 4]; // 1.0 as a half
    const WEIGHTS: [u16; 4] = [0; 4];
    let n = mesh.positions.len();
    out.clear();
    out.reserve(n);
    shadow.clear();
    shadow.reserve(n);
    let dst = &mut out.spare_capacity_mut()[..n];
    let shadow_dst = &mut shadow.spare_capacity_mut()[..n];
    for (i, ((d, s), p)) in dst
        .iter_mut()
        .zip(shadow_dst.iter_mut())
        .zip(&mesh.positions)
        .enumerate()
    {
        let uv0 = mesh.uv0.get(i).copied().unwrap_or([0.0; 2]);
        let normal = mesh
            .normals
            .get(i)
            .map_or(NORMAL, |n| pack::snorm16x4([n[0], n[1], n[2], 0.0]));
        let tangent = mesh
            .tangents
            .get(i)
            .map_or(TANGENT, |&t| pack::snorm16x4(t));
        let color = mesh.colors.get(i).map_or(COLOR, |&c| pack::f16x4(c));
        let weights = mesh
            .weights
            .get(i)
            .map_or(WEIGHTS, |&w| pack::weights16x4(w));
        d.write(Vertex {
            position: *p,
            normal,
            uv0,
            uv1: mesh.uv1.get(i).copied().unwrap_or([0.0; 2]),
            tangent,
            color,
            joints: mesh.joints.get(i).copied().unwrap_or([0; 4]),
            weights,
        });
        s.write([p[0], p[1], p[2], uv0[0], uv0[1]]);
    }
    // SAFETY: the first `n` elements of both vectors were just written.
    unsafe {
        out.set_len(n);
        shadow.set_len(n);
    }
}

pub struct GpuMesh {
    pub vertex_buffer: gpu::Buffer,
    /// Position + uv0 only (`SHADOW_VERTEX_STRIDE`), for depth-only passes.
    pub shadow_buffer: gpu::Buffer,
    pub index_buffer: gpu::Buffer,
    pub index_count: u32,
    pub index_format: gpu::vk::IndexType,
    /// The mesh carries a real tangent attribute (the drawer's VERTEX_TANGENTS variant);
    /// missing tangents upload as the zero default, not a usable frame.
    pub has_tangents: bool,
    pub bounds: Option<Aabb>,
}

#[derive(Default)]
pub struct GpuMeshes {
    entries: HashMap<AssetId<Mesh>, GpuMesh>,
    initialized: bool,
    changed: HashSet<AssetId<Mesh>>,
    vertices: Vec<Vertex>,
    shadow_vertices: Vec<[f32; 5]>,
    index_padding: Vec<u8>,
}

impl GpuMeshes {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, id: AssetId<Mesh>) -> Option<&GpuMesh> {
        self.entries.get(&id)
    }

    /// Bootstrap from all meshes, then upload only assets reported as changed.
    ///
    /// `bounds` is the scene world's [`MeshAabbs`] cache, refreshed after
    /// `VisibilitySystems::CalculateBounds`; uploaded meshes take their [`GpuMesh::bounds`] from it (positions are
    /// never rescanned here).
    ///
    /// Pass all mesh asset events since the last call, including across skipped renders. Changed
    /// meshes are queued through `Device::write_buffer`: they land before this frame's commands.
    pub fn update<'a>(
        &mut self,
        gfx: &GfxDevice,
        meshes: &Assets<Mesh>,
        bounds: &MeshAabbs,
        events: impl IntoIterator<Item = &'a AssetEvent<Mesh>>,
    ) {
        let Self {
            entries,
            initialized,
            changed,
            vertices,
            shadow_vertices,
            index_padding,
        } = self;
        if !*initialized {
            for (id, mesh) in meshes.iter() {
                if let Some(gpu) = upload_mesh(
                    gfx,
                    mesh,
                    bounds.get(id),
                    None,
                    vertices,
                    shadow_vertices,
                    index_padding,
                ) {
                    entries.insert(id, gpu);
                }
            }
            *initialized = true;
            return;
        }

        changed.clear();
        for event in events {
            changed.insert(event.id());
        }
        for id in changed.drain() {
            let old = entries.remove(&id);
            if let Some(mesh) = meshes.get(id)
                && let Some(gpu) = upload_mesh(
                    gfx,
                    mesh,
                    bounds.get(id),
                    old,
                    vertices,
                    shadow_vertices,
                    index_padding,
                )
            {
                entries.insert(id, gpu);
            }
        }
    }
}

fn write_aligned(gfx: &GfxDevice, buffer: &gpu::Buffer, bytes: &[u8], padding: &mut Vec<u8>) {
    let remainder = bytes.len() % 4;
    if remainder == 0 {
        gfx.device.write_buffer(buffer, 0, bytes);
    } else {
        padding.clear();
        padding.extend_from_slice(bytes);
        padding.resize(bytes.len() + 4 - remainder, 0);
        gfx.device.write_buffer(buffer, 0, padding);
    }
}

/// A buffer holding `bytes`. A first upload is sized exactly; a replacement keeps `old` when it is
/// large enough and otherwise grows to a power of two.
fn fill_buffer(
    gfx: &GfxDevice,
    old: Option<gpu::Buffer>,
    label: &'static str,
    usage: gpu::BufferUsages,
    bytes: &[u8],
    padding: &mut Vec<u8>,
) -> gpu::Buffer {
    let padded = (bytes.len() as u64).next_multiple_of(4);
    match old {
        None => gfx.device.create_buffer_init(&gpu::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage,
        }),
        Some(buffer) => {
            let buffer = if buffer.size() >= padded {
                buffer
            } else {
                gfx.device.create_buffer(&gpu::BufferDescriptor {
                    label: Some(label),
                    size: padded.next_power_of_two(),
                    usage,
                })
            };
            write_aligned(gfx, &buffer, bytes, padding);
            buffer
        }
    }
}

fn upload_mesh(
    gfx: &GfxDevice,
    mesh: &Mesh,
    bounds: Option<Aabb>,
    old: Option<GpuMesh>,
    vertices: &mut Vec<Vertex>,
    shadow: &mut Vec<[f32; 5]>,
    padding: &mut Vec<u8>,
) -> Option<GpuMesh> {
    if mesh.indices.is_empty() {
        return None;
    }
    pack_vertices(mesh, vertices, shadow);
    let (old_vertices, old_shadow, old_indices) = match old {
        Some(old) => (
            Some(old.vertex_buffer),
            Some(old.shadow_buffer),
            Some(old.index_buffer),
        ),
        None => (None, None, None),
    };
    let vertex_buffer = fill_buffer(
        gfx,
        old_vertices,
        "anvil_gfx_mesh_vertices",
        gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
        bytemuck::cast_slice(vertices),
        padding,
    );
    let shadow_buffer = fill_buffer(
        gfx,
        old_shadow,
        "anvil_gfx_mesh_shadow",
        gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
        bytemuck::cast_slice(shadow),
        padding,
    );
    let (index_bytes, index_format): (&[u8], _) = match &mesh.indices {
        Indices::U16(v) => (bytemuck::cast_slice(v), gpu::vk::IndexType::UINT16),
        Indices::U32(v) => (bytemuck::cast_slice(v), gpu::vk::IndexType::UINT32),
    };
    let index_buffer = fill_buffer(
        gfx,
        old_indices,
        "anvil_gfx_mesh_indices",
        gpu::BufferUsages::INDEX | gpu::BufferUsages::COPY_DST,
        index_bytes,
        padding,
    );
    Some(GpuMesh {
        vertex_buffer,
        shadow_buffer,
        index_buffer,
        index_count: mesh.indices.len() as u32,
        index_format,
        has_tangents: !mesh.tangents.is_empty(),
        bounds,
    })
}

pub fn vertex_layout() -> gpu::VertexBufferLayout<'static> {
    use gpu::vk::Format as F;
    const fn attr(format: F, offset: usize, shader_location: u32) -> gpu::VertexAttribute {
        gpu::VertexAttribute {
            format,
            offset: offset as u64,
            shader_location,
        }
    }
    const ATTRIBUTES: [gpu::VertexAttribute; 8] = [
        attr(F::R32G32B32_SFLOAT, offset_of!(Vertex, position), 0),
        attr(F::R16G16B16A16_SNORM, offset_of!(Vertex, normal), 1),
        attr(F::R32G32_SFLOAT, offset_of!(Vertex, uv0), 2),
        attr(F::R32G32_SFLOAT, offset_of!(Vertex, uv1), 3),
        attr(F::R16G16B16A16_SNORM, offset_of!(Vertex, tangent), 4),
        attr(F::R16G16B16A16_SFLOAT, offset_of!(Vertex, color), 5),
        attr(F::R16G16B16A16_UINT, offset_of!(Vertex, joints), 6),
        attr(F::R16G16B16A16_UNORM, offset_of!(Vertex, weights), 7),
    ];
    gpu::VertexBufferLayout {
        array_stride: VERTEX_STRIDE,
        step_mode: gpu::vk::VertexInputRate::VERTEX,
        attributes: &ATTRIBUTES,
    }
}

/// The shadow stream's stride: position f32x3 + uv0 f32x2.
pub const SHADOW_VERTEX_STRIDE: u64 = 20;

/// The layout of [`GpuMesh::shadow_buffer`]: location 0 position, location 2 uv0 (the same locations as
/// [`vertex_layout`], so a depth-only shader reads either stream).
pub fn shadow_vertex_layout() -> gpu::VertexBufferLayout<'static> {
    use gpu::vk::Format as F;
    const ATTRIBUTES: [gpu::VertexAttribute; 2] = [
        gpu::VertexAttribute {
            format: F::R32G32B32_SFLOAT,
            offset: 0,
            shader_location: 0,
        },
        gpu::VertexAttribute {
            format: F::R32G32_SFLOAT,
            offset: 12,
            shader_location: 2,
        },
    ];
    gpu::VertexBufferLayout {
        array_stride: SHADOW_VERTEX_STRIDE,
        step_mode: gpu::vk::VertexInputRate::VERTEX,
        attributes: &ATTRIBUTES,
    }
}
