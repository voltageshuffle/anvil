//! The gfx GPU mesh cache: `Mesh` (CPU) → interleaved vertex buffer + index buffer, keyed by asset
//! id.
//!
//! A mesh's typed per-attribute vecs (position / normal / uv0 / uv1 / tangent / color / joints / weights) are packed
//! into one interleaved buffer with a fixed vertex layout (the engine shader's `MeshVertex`); an empty vec is an absent
//! attribute and uploads its default. A mesh without indices is not drawable and has no GPU entry. A changed mesh
//! whose new content fits its buffers is written in place through the queue; one that outgrows them gets
//! power-of-two buffers, so a dynamic FX mesh settles on a fixed pair of buffers and static meshes upload once at
//! exact size. Reverse winding is already applied by the CPU mesh builders.

use alloc::vec::Vec;

use anvil_platform::collections::{HashMap, HashSet};
use anvil_scene::assets::{AssetEvent, AssetId, Assets};
use anvil_scene::mesh::{Indices, Mesh};
use anvil_scene::primitives::Aabb;

use super::device::GfxDevice;
use super::gpu;

/// The fixed vertex stride (16-aligned): pos(12) normal(12) uv0(8) uv1(8) tangent(16) color(16)
/// joints u16x4(8) weights(16) = 96. The MeshTag rides in a per-draw uniform, not the vertex buffer.
pub const VERTEX_STRIDE: u64 = 96;

pub struct GpuMesh {
    pub vertex_buffer: gpu::Buffer,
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
    vertex_bytes: Vec<u8>,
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
    /// Pass all mesh asset events since the last call, including across skipped renders. Changed
    /// meshes are queued through `GfxDevice::write_buffer`: they land before this frame's commands.
    pub fn update<'a>(
        &mut self,
        gfx: &GfxDevice,
        meshes: &Assets<Mesh>,
        events: impl IntoIterator<Item = &'a AssetEvent<Mesh>>,
    ) {
        let Self {
            entries,
            initialized,
            changed,
            vertex_bytes,
            index_padding,
        } = self;
        if !*initialized {
            for (id, mesh) in meshes.iter() {
                if let Some(gpu) = upload_mesh(gfx, mesh, None, vertex_bytes, index_padding) {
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
                && let Some(gpu) = upload_mesh(gfx, mesh, old, vertex_bytes, index_padding)
            {
                entries.insert(id, gpu);
            }
        }
    }
}

fn write_aligned(gfx: &GfxDevice, buffer: &gpu::Buffer, bytes: &[u8], padding: &mut Vec<u8>) {
    let remainder = bytes.len() % 4;
    if remainder == 0 {
        gfx.write_buffer(buffer, 0, bytes);
    } else {
        padding.clear();
        padding.extend_from_slice(bytes);
        padding.resize(bytes.len() + 4 - remainder, 0);
        gfx.write_buffer(buffer, 0, padding);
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
    old: Option<GpuMesh>,
    bytes: &mut Vec<u8>,
    padding: &mut Vec<u8>,
) -> Option<GpuMesh> {
    if mesh.indices.is_empty() {
        return None;
    }
    let n = mesh.positions.len();
    bytes.clear();
    bytes.reserve(n * VERTEX_STRIDE as usize);
    for (i, p) in mesh.positions.iter().enumerate() {
        let normal = mesh.normals.get(i).copied().unwrap_or([0.0; 3]);
        let uv0 = mesh.uv0.get(i).copied().unwrap_or([0.0; 2]);
        let uv1 = mesh.uv1.get(i).copied().unwrap_or([0.0; 2]);
        let tangent = mesh
            .tangents
            .get(i)
            .copied()
            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let color = mesh.colors.get(i).copied().unwrap_or([1.0; 4]);
        let joints = mesh.joints.get(i).copied().unwrap_or([0; 4]);
        let weights = mesh.weights.get(i).copied().unwrap_or([0.0; 4]);
        bytes.extend_from_slice(bytemuck::cast_slice(p));
        bytes.extend_from_slice(bytemuck::cast_slice(&normal));
        bytes.extend_from_slice(bytemuck::cast_slice(&uv0));
        bytes.extend_from_slice(bytemuck::cast_slice(&uv1));
        bytes.extend_from_slice(bytemuck::cast_slice(&tangent));
        bytes.extend_from_slice(bytemuck::cast_slice(&color));
        bytes.extend_from_slice(bytemuck::cast_slice(&joints));
        bytes.extend_from_slice(bytemuck::cast_slice(&weights));
    }
    let (old_vertices, old_indices) = match old {
        Some(old) => (Some(old.vertex_buffer), Some(old.index_buffer)),
        None => (None, None),
    };
    let vertex_buffer = fill_buffer(
        gfx,
        old_vertices,
        "anvil_gfx_mesh_vertices",
        gpu::BufferUsages::VERTEX | gpu::BufferUsages::COPY_DST,
        bytes,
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
        index_buffer,
        index_count: mesh.indices.len() as u32,
        index_format,
        has_tangents: !mesh.tangents.is_empty(),
        bounds: mesh.aabb(),
    })
}

pub fn vertex_layout() -> gpu::VertexBufferLayout<'static> {
    gpu::VertexBufferLayout {
        array_stride: VERTEX_STRIDE,
        step_mode: gpu::vk::VertexInputRate::VERTEX,
        attributes: &[
            gpu::VertexAttribute {
                format: gpu::vk::Format::R32G32B32_SFLOAT,
                offset: 0,
                shader_location: 0,
            },
            gpu::VertexAttribute {
                format: gpu::vk::Format::R32G32B32_SFLOAT,
                offset: 12,
                shader_location: 1,
            },
            gpu::VertexAttribute {
                format: gpu::vk::Format::R32G32_SFLOAT,
                offset: 24,
                shader_location: 2,
            },
            gpu::VertexAttribute {
                format: gpu::vk::Format::R32G32_SFLOAT,
                offset: 32,
                shader_location: 3,
            },
            gpu::VertexAttribute {
                format: gpu::vk::Format::R32G32B32A32_SFLOAT,
                offset: 40,
                shader_location: 4,
            },
            gpu::VertexAttribute {
                format: gpu::vk::Format::R32G32B32A32_SFLOAT,
                offset: 56,
                shader_location: 5,
            },
            gpu::VertexAttribute {
                format: gpu::vk::Format::R16G16B16A16_UINT,
                offset: 72,
                shader_location: 6,
            },
            gpu::VertexAttribute {
                format: gpu::vk::Format::R32G32B32A32_SFLOAT,
                offset: 80,
                shader_location: 7,
            },
        ],
    }
}
