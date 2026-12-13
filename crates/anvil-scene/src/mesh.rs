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
//!
//! A mesh may carry its depth-only geometry ([`ShadowGeometry`], [`Mesh::generate_shadow`]): asset meshes split
//! vertices on every normal / tangent / colour seam, which a depth pass does not read. Welded by position (+ uv0
//! for the alpha-tested casters) and Tipsify-ordered, a depth pass shades a fraction of the vertices per triangle.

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

/// A mesh's depth-only geometry ([`Mesh::generate_shadow`]): its position + uv0 pairs welded bit-exactly and two
/// cache-ordered lists of the mesh's triangles into them, the same triangles with the same corner order (so the
/// same winding and coverage). Empty: none (a depth pass draws the full geometry).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ShadowGeometry {
    /// Position xyz, uv0 xy.
    pub vertices: Vec<[f32; 5]>,
    /// `cut_len` indices welded by position + uv0 (for passes that read uv0: alpha test, dissolve), then the same
    /// triangles welded by position only (each corner at its position's first welded vertex; for the rest).
    /// `cut_len == indices.len()`: no two vertices share a position, the cut list is also the solid list.
    pub indices: Indices,
    pub cut_len: u32,
}

impl ShadowGeometry {
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }
}

/// Reusable working memory for [`Mesh::generate_shadow`]; keep one per loader, not one per mesh.
#[derive(Default)]
pub struct ShadowScratch {
    by_uv: anvil_platform::collections::HashMap<[u32; 5], u32>,
    by_pos: anvil_platform::collections::HashMap<[u32; 3], u32>,
    /// Source vertex → welded vertex; welded vertex → its position's first welded vertex.
    to_uv: Vec<u32>,
    to_pos: Vec<u32>,
    /// The welded vertices, copied exact-size into [`ShadowGeometry::vertices`].
    vertices: Vec<[f32; 5]>,
    corners: Vec<u32>,
    out: Vec<u32>,
    tipsify: Tipsify,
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
    /// The depth-only geometry ([`Mesh::generate_shadow`]); empty when not built.
    pub shadow: ShadowGeometry,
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

    /// Builds [`Mesh::shadow`] from the positions, uv0 and indices (module doc). Indices must be in range (the
    /// builders' invariant). `scratch` is the caller's, reused across meshes. Load-time work: call it where the
    /// mesh is built, off the main thread.
    pub fn generate_shadow(&mut self, scratch: &mut ShadowScratch) {
        let ShadowScratch {
            by_uv,
            by_pos,
            to_uv,
            to_pos,
            vertices,
            corners,
            out,
            tipsify,
        } = scratch;
        vertices.clear();
        by_uv.clear();
        by_pos.clear();
        to_uv.clear();
        to_pos.clear();
        let mut weld = |p: &[f32; 3], t: [f32; 2]| {
            let key = [
                p[0].to_bits(),
                p[1].to_bits(),
                p[2].to_bits(),
                t[0].to_bits(),
                t[1].to_bits(),
            ];
            let next = vertices.len() as u32;
            let w = *by_uv.entry(key).or_insert(next);
            if w == next {
                vertices.push([p[0], p[1], p[2], t[0], t[1]]);
                to_pos.push(*by_pos.entry([key[0], key[1], key[2]]).or_insert(next));
            }
            to_uv.push(w);
        };
        if self.uv0.is_empty() {
            for p in &self.positions {
                weld(p, [0.0; 2]);
            }
        } else {
            debug_assert_eq!(self.uv0.len(), self.positions.len(), "uv0 per position");
            for (p, &t) in self.positions.iter().zip(&self.uv0) {
                weld(p, t);
            }
        }
        let n = vertices.len();
        let shadow = &mut self.shadow;
        shadow.vertices.clear();
        shadow.vertices.reserve_exact(n);
        shadow.vertices.extend_from_slice(vertices);
        corners.clear();
        corners.reserve(self.indices.len());
        // SAFETY (both arms): indices are in range (the builders' invariant), `to_uv` has one entry per vertex.
        match &self.indices {
            Indices::U16(v) => corners.extend(v.iter().map(|&i| {
                debug_assert!(usize::from(i) < to_uv.len(), "index past the vertices");
                unsafe { *to_uv.get_unchecked(usize::from(i)) }
            })),
            Indices::U32(v) => corners.extend(v.iter().map(|&i| {
                debug_assert!((i as usize) < to_uv.len(), "index past the vertices");
                unsafe { *to_uv.get_unchecked(i as usize) }
            })),
        }
        out.clear();
        tipsify.order(corners, n, out);
        shadow.cut_len = out.len() as u32;
        // No two welded vertices share a position: the solid list would equal the cut list, so it is not stored.
        if by_pos.len() != n {
            for c in corners.iter_mut() {
                // SAFETY: `c` is a welded vertex, `to_pos` has one entry per welded vertex.
                *c = unsafe { *to_pos.get_unchecked(*c as usize) };
            }
            tipsify.order(corners, n, out);
        }
        shadow.indices = if n <= usize::from(u16::MAX) + 1 {
            let mut v = Vec::new();
            v.reserve_exact(out.len());
            v.extend(out.iter().map(|&i| i as u16));
            Indices::U16(v)
        } else {
            Indices::U32(out.as_slice().into())
        };
    }

    /// Reorders the triangles for a post-transform vertex cache (Tipsify), keeping each one's corner order. Only
    /// for meshes whose triangle order does not matter (no blending within the mesh). `scratch` as in
    /// [`Self::generate_shadow`].
    pub fn optimize_vertex_cache(&mut self, scratch: &mut ShadowScratch) {
        let ShadowScratch {
            corners,
            out,
            tipsify,
            ..
        } = scratch;
        out.clear();
        match &self.indices {
            Indices::U16(idx) => {
                corners.clear();
                corners.reserve(idx.len());
                for &i in idx {
                    corners.push(u32::from(i));
                }
                tipsify.order(corners, self.positions.len(), out);
            }
            Indices::U32(idx) => tipsify.order(idx, self.positions.len(), out),
        }
        match &mut self.indices {
            Indices::U16(idx) => {
                for (i, &o) in idx.iter_mut().zip(out.iter()) {
                    *i = o as u16;
                }
            }
            Indices::U32(idx) => idx.copy_from_slice(out),
        }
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

/// Tipsify (Sander, Nehab, Barczak 2007): a triangle order for a post-transform vertex cache, linear time. Keeps
/// each triangle's corner order.
#[derive(Default)]
struct Tipsify {
    /// Per vertex, its triangles: `adj[offsets[v]..offsets[v + 1]]`.
    offsets: Vec<u32>,
    adj: Vec<u32>,
    live: Vec<i32>,
    stamp: Vec<i32>,
    emitted: Vec<bool>,
    dead: Vec<u32>,
    candidates: Vec<u32>,
}

/// The cache size Tipsify orders for.
const TIPSIFY_CACHE: i32 = 16;

impl Tipsify {
    /// Append `idx`'s triangles (corners < `nv`) to `out` in cache order.
    fn order(&mut self, idx: &[u32], nv: usize, out: &mut Vec<u32>) {
        let k = TIPSIFY_CACHE;
        let nt = idx.len() / 3;
        if nv == 0 || nt == 0 {
            return;
        }
        self.offsets.clear();
        self.offsets.resize(nv + 1, 0);
        for &v in idx {
            self.offsets[v as usize + 1] += 1;
        }
        for i in 0..nv {
            self.offsets[i + 1] += self.offsets[i];
        }
        self.live.clear();
        self.live
            .extend(self.offsets.windows(2).map(|w| (w[1] - w[0]) as i32));
        // Fill each vertex's range back to front, `live` counting down as the cursor.
        self.adj.clear();
        self.adj.resize(idx.len(), 0);
        for (c, &v) in idx.iter().enumerate() {
            let v = v as usize;
            self.live[v] -= 1;
            self.adj[(self.offsets[v] as i32 + self.live[v]) as usize] = (c / 3) as u32;
        }
        for (l, w) in self.live.iter_mut().zip(self.offsets.windows(2)) {
            *l = (w[1] - w[0]) as i32;
        }
        self.stamp.clear();
        self.stamp.resize(nv, 0);
        self.emitted.clear();
        self.emitted.resize(nt, false);
        self.dead.clear();
        let (mut fan, mut time, mut cursor) = (Some(0usize), k + 1, 1usize);
        while let Some(f) = fan {
            self.candidates.clear();
            for a in self.offsets[f]..self.offsets[f + 1] {
                let t = self.adj[a as usize] as usize;
                if self.emitted[t] {
                    continue;
                }
                self.emitted[t] = true;
                for &v in &idx[t * 3..t * 3 + 3] {
                    out.push(v);
                    self.dead.push(v);
                    self.candidates.push(v);
                    self.live[v as usize] -= 1;
                    if time - self.stamp[v as usize] > k {
                        self.stamp[v as usize] = time;
                        time += 1;
                    }
                }
            }
            // The next fan: the live candidate that stays in the cache longest, else a dead-end vertex, else the
            // next live vertex in input order.
            let mut best = None;
            let mut best_priority = -1;
            for &v in &self.candidates {
                let v = v as usize;
                if self.live[v] > 0 {
                    let age = time - self.stamp[v];
                    let priority = if age + 2 * self.live[v] <= k { age } else { 0 };
                    if priority > best_priority {
                        best_priority = priority;
                        best = Some(v);
                    }
                }
            }
            if best.is_none() {
                while let Some(v) = self.dead.pop() {
                    if self.live[v as usize] > 0 {
                        best = Some(v as usize);
                        break;
                    }
                }
            }
            if best.is_none() {
                while cursor < nv && self.live[cursor] == 0 {
                    cursor += 1;
                }
                best = (cursor < nv).then_some(cursor);
            }
            fan = best;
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
