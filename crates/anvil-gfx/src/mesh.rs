//! The gfx GPU mesh cache: `Mesh` (CPU) → interleaved vertex buffer + index buffer (plus a position+uv0 stream
//! for depth-only passes: the mesh's welded [`anvil_scene::mesh::ShadowGeometry`] with its own index lists when it
//! has one, else every vertex's position + uv0 over the mesh's indices), keyed by asset id.
//!
//! A mesh's typed per-attribute vecs (position / normal / uv0 / uv1 / tangent / color / joints / weights) are packed
//! into one interleaved buffer with a fixed vertex layout (the engine shader's `MeshVertex`); an empty vec is an absent
//! attribute and uploads its default. A mesh without indices is not drawable and has no GPU entry. A changed mesh
//! whose new content fits its buffers is written in place through the queue; one that outgrows them gets
//! power-of-two buffers, so a dynamic FX mesh settles on a fixed pair of buffers and static meshes upload once at
//! exact size. Reverse winding is already applied by the CPU mesh builders.
//!
//! Feature `packed-vertex` shrinks the vertex stream from 68 to 56 bytes, keeping the shader input types
//! (the hardware widens the formats, so no shader changes): normal and tangent become `A2B10G10R10_SNORM_PACK32`
//! (10-bit snorm xyz, abs error <= 1/1022 per component, exact for 0 and +-1; the tangent's 2-bit w holds the
//! handedness, +1 or -1, a negative w packs as -1) and the skin weights `R8G8B8A8_UNORM` (abs error <= 1/510
//! per weight, the packed lanes of a normalized tuple sum to exactly 255, see `pack::weights8x4`). The vertex
//! stream's normal w reads 0 and the tangent w +-1, as in the default layout. Left as they are because no range
//! is guaranteed for them: uv0 / uv1 stay `f32` (tiling coordinates far from 0 lose too much in halves), colors
//! stay half floats (effect meshes may carry values above 1), joints stay `u16` (a skeleton's bone count is
//! not bounded by 256), positions stay `f32`; so does the 20-byte shadow stream. The format is not mandatory
//! for vertex buffers in Vulkan; the desktop GPUs this engine targets support it.

use anvil_platform::slice::SliceSort as _;
use anvil_platform::vec::Vec;
use core::mem::offset_of;

use anvil_scene::assets::{AssetEvent, AssetId, AssetTable, Assets};
use anvil_scene::mesh::{Indices, Mesh, MeshAabbs};
use anvil_scene::primitives::Aabb;

use super::gpu;
use super::pack;

/// The fixed vertex stride: pos f32x3 (12), normal snorm16x4 (8, w unused), uv0 f32x2 (8), uv1 f32x2 (8),
/// tangent snorm16x4 (8), color f16x4 (8), joints u16x4 (8), weights unorm16x4 (8) = 68; the shaders read float
/// inputs, so the hardware widens them. The MeshTag rides in a per-draw record, not the vertex buffer.
///
/// Precision against the CPU mesh's `f32`: normals and tangents 16-bit snorm (abs error <= 1/65534, a non-unit
/// normal clamps per component), colors half floats (relative error <= 2^-11, up to 65504), joint weights 16-bit
/// unorm (abs error <= 1/131070; a normalized tuple's lanes sum to exactly 65535, see [`pack::weights16x4`]; weights
/// outside [0, 1] clamp). Positions and uvs stay `f32`. With `packed-vertex`: 56 bytes (module doc).
#[cfg(not(feature = "packed-vertex"))]
const VERTEX_STRIDE: u64 = 68;
#[cfg(feature = "packed-vertex")]
const VERTEX_STRIDE: u64 = 56;

/// The packed normal / tangent and weights fields.
#[cfg(not(feature = "packed-vertex"))]
type Dir = [i16; 4];
#[cfg(feature = "packed-vertex")]
type Dir = u32;
#[cfg(not(feature = "packed-vertex"))]
type Weights = [u16; 4];
#[cfg(feature = "packed-vertex")]
type Weights = u32;

#[cfg(not(feature = "packed-vertex"))]
const NORMAL: Dir = [0; 4];
#[cfg(feature = "packed-vertex")]
const NORMAL: Dir = 0;
#[cfg(not(feature = "packed-vertex"))]
const TANGENT: Dir = [0, 0, 0, 32767];
#[cfg(feature = "packed-vertex")]
const TANGENT: Dir = 1 << 30;
#[cfg(not(feature = "packed-vertex"))]
const WEIGHTS: Weights = [0; 4];
#[cfg(feature = "packed-vertex")]
const WEIGHTS: Weights = 0;

#[inline(always)]
fn pack_normal(n: &[f32; 3]) -> Dir {
    #[cfg(not(feature = "packed-vertex"))]
    return pack::snorm16x4([n[0], n[1], n[2], 0.0]);
    #[cfg(feature = "packed-vertex")]
    return pack::snorm10x3_2(*n, 0);
}

#[inline(always)]
fn pack_tangent(t: &[f32; 4]) -> Dir {
    #[cfg(not(feature = "packed-vertex"))]
    return pack::snorm16x4(*t);
    #[cfg(feature = "packed-vertex")]
    return pack::snorm10x3_2([t[0], t[1], t[2]], if t[3] < 0.0 { 3 } else { 1 });
}

#[inline(always)]
fn pack_weights(w: &[f32; 4]) -> Weights {
    #[cfg(not(feature = "packed-vertex"))]
    return pack::weights16x4(*w);
    #[cfg(feature = "packed-vertex")]
    return pack::weights8x4(*w);
}

/// One packed vertex, the layout [`vertex_layout`] describes.
#[repr(C)]
#[derive(Copy, Clone)]
struct Vertex {
    position: [f32; 3],
    normal: Dir,
    uv0: [f32; 2],
    uv1: [f32; 2],
    tangent: Dir,
    color: [u16; 4],
    joints: [u16; 4],
    weights: Weights,
}

anvil_platform::unsafe_pod!(Vertex);

const _: () = assert!(size_of::<Vertex>() as u64 == VERTEX_STRIDE);

/// `mesh`'s attributes interleaved into `out` and the position + uv0 shadow stream into `shadow` (both cleared
/// first; `shadow` stays empty when the mesh carries its welded shadow geometry). An absent or short attribute
/// packs its default.
fn pack_vertices(mesh: &Mesh, out: &mut Vec<Vertex>, shadow: &mut Vec<[f32; 5]>) {
    const COLOR: [u16; 4] = [0x3C00; 4]; // 1.0 as a half
    let n = mesh.positions.len();
    out.clear();
    out.reserve(n);
    shadow.clear();
    let shadow_n = if mesh.shadow.is_empty() { n } else { 0 };
    shadow.reserve(shadow_n);
    let dst = &mut out.spare_capacity_mut()[..n];
    let shadow_dst = &mut shadow.spare_capacity_mut()[..shadow_n];
    for (s, (p, uv0)) in shadow_dst.iter_mut().zip(
        mesh.positions
            .iter()
            .zip(mesh.uv0.iter().copied().chain(core::iter::repeat([0.0; 2]))),
    ) {
        s.write([p[0], p[1], p[2], uv0[0], uv0[1]]);
    }
    for (i, (d, p)) in dst.iter_mut().zip(&mesh.positions).enumerate() {
        let uv0 = mesh.uv0.get(i).copied().unwrap_or([0.0; 2]);
        let normal = mesh.normals.get(i).map_or(NORMAL, pack_normal);
        let tangent = mesh.tangents.get(i).map_or(TANGENT, pack_tangent);
        let color = mesh.colors.get(i).map_or(COLOR, |&c| pack::f16x4(c));
        let weights = mesh.weights.get(i).map_or(WEIGHTS, pack_weights);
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
    }
    // SAFETY: the first `n` / `shadow_n` elements were just written.
    unsafe {
        out.set_len(n);
        shadow.set_len(shadow_n);
    }
}

pub struct GpuMesh {
    pub vertex_buffer: gpu::Buffer,
    /// Position + uv0 only (`SHADOW_VERTEX_STRIDE`), for depth-only passes: the mesh's welded shadow vertices,
    /// else every vertex's.
    pub shadow_buffer: gpu::Buffer,
    /// The depth passes' index buffer and format: the welded shadow geometry's index lists, else (unwelded)
    /// [`Self::index_buffer`] itself (then not a buffer of its own).
    pub shadow_index_buffer: gpu::Buffer,
    pub shadow_index_format: gpu::vk::IndexType,
    /// The depth passes' index ranges into [`Self::shadow_index_buffer`]: `0..shadow_cut_end` for the passes that
    /// read uv0 (alpha test, dissolve), `shadow_solid` (start, end) for the rest (the cut range when the mesh
    /// has no position-only list).
    pub shadow_cut_end: u32,
    pub shadow_solid: (u32, u32),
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
    entries: AssetTable<Mesh, GpuMesh>,
    initialized: bool,
    changed: Vec<AssetId<Mesh>>,
    vertices: Vec<Vertex>,
    shadow_vertices: Vec<[f32; 5]>,
}

impl GpuMeshes {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, id: AssetId<Mesh>) -> Option<&GpuMesh> {
        self.entries.get(id)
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
        gfx: &gpu::Device,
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
        } = self;
        if !*initialized {
            for (id, mesh) in meshes.iter() {
                if let Some(gpu) =
                    upload_mesh(gfx, mesh, bounds.get(id), None, vertices, shadow_vertices)
                {
                    entries.insert(id, gpu);
                }
            }
            *initialized = true;
            return;
        }

        changed.clear();
        changed.extend(events.into_iter().map(|event| event.id()));
        // Index order, oldest generation first: a slot's removal lands before its successor's upload.
        changed.unstable_sort();
        changed.dedup();
        for &id in changed.iter() {
            let old = entries.remove(id);
            match meshes.get(id) {
                Some(mesh) => {
                    if let Some(gpu) =
                        upload_mesh(gfx, mesh, bounds.get(id), old, vertices, shadow_vertices)
                    {
                        entries.insert(id, gpu);
                    }
                }
                None => {
                    if let Some(old) = old {
                        destroy_mesh(gfx, &old);
                    }
                }
            }
        }
    }
}

fn destroy_mesh(gfx: &gpu::Device, mesh: &GpuMesh) {
    gfx.destroy_buffer(mesh.vertex_buffer);
    gfx.destroy_buffer(mesh.shadow_buffer);
    if mesh.shadow_index_buffer != mesh.index_buffer {
        gfx.destroy_buffer(mesh.shadow_index_buffer);
    }
    gfx.destroy_buffer(mesh.index_buffer);
}

/// A buffer holding `bytes`. A first upload is sized exactly; a replacement keeps `old` when it is
/// large enough and otherwise grows to a power of two.
fn fill_buffer(
    gfx: &gpu::Device,
    old: Option<gpu::Buffer>,
    label: &'static str,
    usage: gpu::BufferUsages,
    bytes: &[u8],
) -> gpu::Buffer {
    let padded = (bytes.len() as u64).next_multiple_of(4);
    match old {
        None => gfx.create_buffer_init(&gpu::BufferInitDescriptor {
            label: Some(label),
            contents: bytes,
            usage,
        }),
        Some(buffer) => {
            let buffer = if gfx.buffer_size(buffer) >= padded {
                buffer
            } else {
                gfx.destroy_buffer(buffer);
                gfx.create_buffer(&gpu::BufferDescriptor {
                    label: Some(label),
                    size: padded.next_power_of_two(),
                    usage,
                })
            };
            gfx.write_buffer_padded(buffer, bytes);
            buffer
        }
    }
}

fn upload_mesh(
    gfx: &gpu::Device,
    mesh: &Mesh,
    bounds: Option<Aabb>,
    old: Option<GpuMesh>,
    vertices: &mut Vec<Vertex>,
    shadow: &mut Vec<[f32; 5]>,
) -> Option<GpuMesh> {
    if mesh.indices.is_empty() {
        if let Some(old) = old {
            destroy_mesh(gfx, &old);
        }
        return None;
    }
    pack_vertices(mesh, vertices, shadow);
    let (old_vertices, old_shadow, old_indices, old_shadow_indices) = match old {
        Some(old) => (
            Some(old.vertex_buffer),
            Some(old.shadow_buffer),
            Some(old.index_buffer),
            (old.shadow_index_buffer != old.index_buffer).then_some(old.shadow_index_buffer),
        ),
        None => (None, None, None, None),
    };
    let welded = &mesh.shadow;
    let shadow_bytes: &[u8] = if welded.is_empty() {
        anvil_platform::pod::cast_slice(shadow)
    } else {
        anvil_platform::pod::cast_slice(&welded.vertices)
    };
    let index_count = mesh.indices.len() as u32;
    let (index_bytes, index_format): (&[u8], _) = match &mesh.indices {
        Indices::U16(v) => (
            anvil_platform::pod::cast_slice(v),
            gpu::vk::IndexType::UINT16,
        ),
        Indices::U32(v) => (
            anvil_platform::pod::cast_slice(v),
            gpu::vk::IndexType::UINT32,
        ),
    };
    let index_buffer = fill_buffer(
        gfx,
        old_indices,
        "anvil_gfx_mesh_indices",
        gpu::BufferUsages::INDEX | gpu::BufferUsages::COPY_DST,
        index_bytes,
    );
    let (shadow_index_buffer, shadow_index_format, shadow_cut_end, shadow_solid) =
        if welded.is_empty() {
            if let Some(old) = old_shadow_indices {
                gfx.destroy_buffer(old);
            }
            (index_buffer, index_format, index_count, (0, index_count))
        } else {
            let (bytes, format): (&[u8], _) = match &welded.indices {
                Indices::U16(v) => (
                    anvil_platform::pod::cast_slice(v),
                    gpu::vk::IndexType::UINT16,
                ),
                Indices::U32(v) => (
                    anvil_platform::pod::cast_slice(v),
                    gpu::vk::IndexType::UINT32,
                ),
            };
            let buffer = fill_buffer(
                gfx,
                old_shadow_indices,
                "anvil_gfx_mesh_shadow_indices",
                gpu::BufferUsages::INDEX | gpu::BufferUsages::COPY_DST,
                bytes,
            );
            let cut = welded.cut_len;
            let len = welded.indices.len() as u32;
            // `cut == len`: the cut list is also the solid list (`ShadowGeometry::indices`).
            let solid = if cut == len { (0, cut) } else { (cut, len) };
            (buffer, format, cut, solid)
        };
    let vertex_buffer = fill_buffer(
        gfx,
        old_vertices,
        "anvil_gfx_mesh_vertices",
        gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
        anvil_platform::pod::cast_slice(vertices),
    );
    let shadow_buffer = fill_buffer(
        gfx,
        old_shadow,
        "anvil_gfx_mesh_shadow",
        gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
        shadow_bytes,
    );
    Some(GpuMesh {
        vertex_buffer,
        shadow_buffer,
        shadow_index_buffer,
        shadow_index_format,
        shadow_cut_end,
        shadow_solid,
        index_buffer,
        index_count,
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
    #[cfg(not(feature = "packed-vertex"))]
    const DIR: F = F::R16G16B16A16_SNORM;
    #[cfg(feature = "packed-vertex")]
    const DIR: F = F::A2B10G10R10_SNORM_PACK32;
    #[cfg(not(feature = "packed-vertex"))]
    const WEIGHTS: F = F::R16G16B16A16_UNORM;
    #[cfg(feature = "packed-vertex")]
    const WEIGHTS: F = F::R8G8B8A8_UNORM;
    const ATTRIBUTES: [gpu::VertexAttribute; 8] = [
        attr(F::R32G32B32_SFLOAT, offset_of!(Vertex, position), 0),
        attr(DIR, offset_of!(Vertex, normal), 1),
        attr(F::R32G32_SFLOAT, offset_of!(Vertex, uv0), 2),
        attr(F::R32G32_SFLOAT, offset_of!(Vertex, uv1), 3),
        attr(DIR, offset_of!(Vertex, tangent), 4),
        attr(F::R16G16B16A16_SFLOAT, offset_of!(Vertex, color), 5),
        attr(F::R16G16B16A16_UINT, offset_of!(Vertex, joints), 6),
        attr(WEIGHTS, offset_of!(Vertex, weights), 7),
    ];
    gpu::VertexBufferLayout {
        array_stride: VERTEX_STRIDE,
        step_mode: gpu::vk::VertexInputRate::VERTEX,
        attributes: &ATTRIBUTES,
    }
}

/// The shadow stream's stride: position f32x3 + uv0 f32x2.
const SHADOW_VERTEX_STRIDE: u64 = 20;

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
