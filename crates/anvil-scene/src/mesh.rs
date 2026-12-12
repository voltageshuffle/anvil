//! The mesh asset: one fixed vertex layout, triangle lists only.
//!
//! A [`Mesh`] holds typed per-attribute arrays: position, normal, two UV sets, tangent (xyz + handedness),
//! vertex colour, four joint indices and four joint weights per vertex. An empty array is an absent
//! attribute (the drawer fills the stride's zero / default); a non-empty one has exactly one entry per
//! position. Indices are `u16` (model parts, terrain chunks) or `u32` (everything dynamic). There are no
//! attribute maps, no other topologies and no GPU-usage flags: the gfx layer uploads every mesh the same way.
//!
//! [`Mesh3d`] is the entity's handle, [`MeshTag`] the per-draw `u32` the shaders read (grass wind bits, decal
//! alpha). Winding is the builders' business: the layer applies none.

use alloc::vec::Vec;

use crate::math::{Vec3, Vec3A};
use anvil_ecs::component::Component;
use anvil_ecs::prelude::{Res, ResMut, Resource};

use crate::assets::{AssetEvent, AssetId, AssetTable, Assets, Handle};
use crate::primitives::Aabb;
use crate::transform::Transform;
use crate::visibility::Visibility;

#[derive(Clone, Debug, PartialEq)]
pub enum Indices {
    U16(Vec<u16>),
    U32(Vec<u32>),
}

impl Default for Indices {
    fn default() -> Self {
        Self::U32(Vec::new())
    }
}

impl Indices {
    pub fn len(&self) -> usize {
        match self {
            Self::U16(v) => v.len(),
            Self::U32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        let (short, long) = match self {
            Self::U16(v) => (Some(v), None),
            Self::U32(v) => (None, Some(v)),
        };
        short
            .into_iter()
            .flatten()
            .map(|&i| usize::from(i))
            .chain(long.into_iter().flatten().map(|&i| i as usize))
    }
}

/// The box of the vertices one joint influences, in the mesh's bind space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JointBounds {
    pub joint: u16,
    pub aabb: Aabb,
}

/// The [`Aabb`] of every live [`Mesh`], computed once per asset revision by `refresh_mesh_aabbs` (after the asset
/// flush, before [`crate::visibility::VisibilitySystems::CheckVisibility`]). Drawers that need a mesh's bounds
/// (the gfx upload) read it instead of rescanning positions. `None` is an empty mesh.
#[derive(Resource, Default)]
pub struct MeshAabbs {
    bounds: AssetTable<Mesh, Aabb>,
    changed: AssetTable<Mesh, ()>,
    /// The ids set in `changed`, to clear it without a sweep.
    changed_ids: Vec<AssetId<Mesh>>,
    initialized: bool,
}

impl MeshAabbs {
    #[inline]
    pub fn get(&self, id: AssetId<Mesh>) -> Option<Aabb> {
        self.bounds.get(id).copied()
    }

    /// Whether the latest refresh saw `id` added, modified or removed.
    #[inline]
    pub(crate) fn changed(&self, id: AssetId<Mesh>) -> bool {
        self.changed.get(id).is_some()
    }

    pub(crate) fn has_changes(&self) -> bool {
        !self.changed_ids.is_empty()
    }

    fn mark(&mut self, id: AssetId<Mesh>) {
        self.changed.insert(id, ());
        self.changed_ids.push(id);
    }

    fn set(&mut self, id: AssetId<Mesh>, aabb: Option<Aabb>) {
        match aabb {
            Some(aabb) => self.bounds.insert(id, aabb),
            None => {
                self.bounds.remove(id);
            }
        }
    }
}

/// Brings [`MeshAabbs`] up to date with the latest asset events.
pub(crate) fn refresh_mesh_aabbs(meshes: Res<Assets<Mesh>>, mut cache: ResMut<MeshAabbs>) {
    let cache = &mut *cache;
    for id in cache.changed_ids.drain(..) {
        cache.changed.remove(id);
    }
    if !cache.initialized {
        cache.initialized = true;
        for (id, mesh) in meshes.iter() {
            cache.set(id, mesh.aabb());
            cache.mark(id);
        }
        return;
    }
    for event in meshes.events() {
        let id = event.id();
        cache.mark(id);
        match event {
            AssetEvent::Added { .. } | AssetEvent::Modified { .. } => {
                if let Some(mesh) = meshes.get(id) {
                    cache.set(id, mesh.aabb());
                }
            }
            AssetEvent::Removed { .. } => {
                cache.bounds.remove(id);
            }
        }
    }
}

/// Reusable working memory for [`Mesh::generate_skin_bounds`]; keep one per loader, not one per mesh.
#[derive(Default)]
pub struct SkinBoundsScratch {
    boxes: Vec<(Vec3A, Vec3A)>,
}

/// A triangle-list mesh with the engine's fixed vertex layout (module doc).
#[derive(Clone, Debug, Default)]
pub struct Mesh {
    pub positions: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    pub uv0: Vec<[f32; 2]>,
    pub uv1: Vec<[f32; 2]>,
    pub tangents: Vec<[f32; 4]>,
    pub colors: Vec<[f32; 4]>,
    pub joints: Vec<[u16; 4]>,
    pub weights: Vec<[f32; 4]>,
    pub indices: Indices,
    /// Per-joint bounds ([`Mesh::generate_skin_bounds`]); what [`crate::skin::DynamicSkinnedMeshBounds`] poses.
    pub skin_bounds: Vec<JointBounds>,
}

impl Mesh {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn aabb(&self) -> Option<Aabb> {
        Aabb::from_positions(&self.positions)
    }

    /// Fills [`Mesh::skin_bounds`] from the joints' weighted vertices. Returns `false` (bounds left empty)
    /// when the mesh has no joints / weights for every vertex or an index points past the vertices.
    /// `scratch` is the caller's, reused across meshes.
    pub fn generate_skin_bounds(&mut self, scratch: &mut SkinBoundsScratch) -> bool {
        self.skin_bounds.clear();
        let n = self.positions.len();
        if n == 0 || self.joints.len() != n || self.weights.len() != n {
            return false;
        }
        // Max reductions over the whole index / joint arrays vectorise; `any` / `all` would stop early and not.
        let past = match &self.indices {
            Indices::U16(v) => v.iter().copied().max().is_some_and(|m| usize::from(m) >= n),
            Indices::U32(v) => v.iter().copied().max().is_some_and(|m| m as usize >= n),
        };
        if past {
            return false;
        }
        // Only lanes that contribute (`weight > 0`) size the table: padding lanes carry arbitrary joints.
        let slots = self
            .joints
            .iter()
            .zip(&self.weights)
            .map(|(joints, weights)| {
                joints
                    .iter()
                    .zip(weights)
                    .map(|(&j, &w)| if w <= 0.0 { 0 } else { usize::from(j) + 1 })
                    .max()
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0);
        // An untouched box is (MAX, MIN): `lo > hi`.
        let boxes = &mut scratch.boxes;
        boxes.clear();
        boxes.resize(slots, (Vec3A::MAX, Vec3A::MIN));
        for ((p, joints), weights) in self.positions.iter().zip(&self.joints).zip(&self.weights) {
            let p = Vec3A::from(Vec3::from_array(*p));
            for (&joint, &weight) in joints.iter().zip(weights) {
                if weight <= 0.0 {
                    continue;
                }
                // SAFETY: `slots` is one past the largest contributing joint index.
                let b = unsafe { boxes.get_unchecked_mut(usize::from(joint)) };
                b.0 = b.0.min(p);
                b.1 = b.1.max(p);
            }
        }
        self.skin_bounds.extend(
            boxes
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, (lo, hi))| lo.all_le(*hi))
                .map(|(joint, (lo, hi))| JointBounds {
                    joint: joint as u16,
                    aabb: Aabb::from_min_max(lo.into(), hi.into()),
                }),
        );
        true
    }

    /// A `size_x` × `size_z` quad in the XZ plane centred on the origin, facing +Y, UV (0,0) at (−x, −z).
    pub fn plane(size_x: f32, size_z: f32) -> Self {
        let (hx, hz) = (size_x * 0.5, size_z * 0.5);
        Self {
            positions: alloc::vec![
                [-hx, 0.0, -hz],
                [hx, 0.0, -hz],
                [-hx, 0.0, hz],
                [hx, 0.0, hz]
            ],
            normals: alloc::vec![[0.0, 1.0, 0.0]; 4],
            uv0: alloc::vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            indices: Indices::U32(alloc::vec![3, 1, 2, 0, 2, 1]),
            ..Self::default()
        }
    }

    /// A `width` × `height` quad in the XY plane centred on the origin, facing +Z, UV (0,0) at (-x, +y), (1,1) at (+x, -y).
    pub fn rectangle(width: f32, height: f32) -> Self {
        let (hw, hh) = (width * 0.5, height * 0.5);
        Self {
            positions: alloc::vec![
                [hw, hh, 0.0],
                [-hw, hh, 0.0],
                [-hw, -hh, 0.0],
                [hw, -hh, 0.0]
            ],
            normals: alloc::vec![[0.0, 0.0, 1.0]; 4],
            uv0: alloc::vec![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            indices: Indices::U32(alloc::vec![0, 1, 2, 0, 2, 3]),
            ..Self::default()
        }
    }
}

#[derive(Component, Clone, Debug, Default, PartialEq, Eq)]
#[require(Transform, Visibility)]
pub struct Mesh3d(pub Handle<Mesh>);

impl core::ops::Deref for Mesh3d {
    type Target = Handle<Mesh>;
    #[inline]
    fn deref(&self) -> &Handle<Mesh> {
        &self.0
    }
}

impl core::ops::DerefMut for Mesh3d {
    #[inline]
    fn deref_mut(&mut self) -> &mut Handle<Mesh> {
        &mut self.0
    }
}

impl From<Handle<Mesh>> for Mesh3d {
    fn from(handle: Handle<Mesh>) -> Self {
        Self(handle)
    }
}

impl From<&Mesh3d> for AssetId<Mesh> {
    fn from(mesh: &Mesh3d) -> Self {
        mesh.0.id()
    }
}

/// The per-draw `u32` the shaders read next to the mesh (module doc).
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshTag {
    pub value: u32,
}

impl core::ops::Deref for MeshTag {
    type Target = u32;
    #[inline]
    fn deref(&self) -> &u32 {
        &self.value
    }
}

impl core::ops::DerefMut for MeshTag {
    #[inline]
    fn deref_mut(&mut self) -> &mut u32 {
        &mut self.value
    }
}

impl MeshTag {
    pub const fn new(value: u32) -> Self {
        Self { value }
    }
}
