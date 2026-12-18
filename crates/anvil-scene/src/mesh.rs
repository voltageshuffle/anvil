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
//! Load-time passes (the builders call them where the mesh is made, off the main thread; one [`MeshScratch`] per
//! loader):
//! - [`Mesh::optimize`], lossless: welds the vertices identical in every attribute (bit-exact), drops the triangles
//!   left with two equal corners (zero area whatever the vertex stage computes from the attributes), orders the
//!   triangles for a 16-entry post-transform vertex cache (Tipsify; only meshes whose triangle order is free, i.e. no
//!   blending within the mesh) and renumbers the vertices in first-use order of the final list, so the vertex fetch
//!   walks the buffer forward (the unreferenced vertices drop out).
//! - [`Mesh::generate_shadow`]: the depth-only geometry ([`ShadowGeometry`]). Asset meshes split vertices on every
//!   normal / tangent / colour seam, which a depth pass does not read: welded by position + uv0 (alpha-tested
//!   casters) and by position alone (the rest), Tipsify-ordered and fetch-ordered, a depth pass shades a fraction of
//!   the vertices per triangle. The position-only list may be simplified within a geometric bound (`Simplify`).
//!
//! `Simplify` is an edge collapse under the quadric error metric (Garland and Heckbert 1997) on the position-only
//! list. Each collapse moves a vertex onto a neighbour (no new vertices, so the list keeps indexing the shared
//! stream) when the target stays within `max_error` of every original triangle plane the two vertices have gathered:
//! the planes are unweighted unit planes, so the quadric's value (their summed squared distances) bounds each one.
//! Open borders and folds (an edge whose two triangles face away from each other by more than 120°, where the two
//! planes nearly coincide and would not hold the edge) add, per triangle, the plane through the edge perpendicular
//! to it, and their vertices only slide along their border line, so outlines move by at most the bound too.
//! Non-manifold edges (more than one triangle per direction), vertices on more than one border line or with more than
//! one triangle fan, and the ends of border lines are locked. A collapse is refused when it breaks the link
//! condition (the two vertices' common neighbours are exactly the edge's opposite corners) or turns a remaining
//! triangle's normal by more than about 75°. Collapses run in passes over an independent set (each collapse locks
//! its one-ring for the pass), cheapest first, until a pass finds none.
//!
//! The passes are deterministic (no hash-map iteration, no randomness), so their result is a function of the mesh
//! and the parameters: [`Mesh::prepare`] runs them and records the result as a cache entry that [`Mesh::replay`]
//! applies bit-identically for a fraction of the cost (the `cache` submodule has the format and the key). Any
//! change to what the passes output (the weld rules, Tipsify, the fetch order, `Simplify`, the shadow lists) MUST
//! bump [`ALGO_VERSION`], or caches written by the old code replay the old result.

mod cache;

pub use cache::{ALGO_VERSION, KeyHasher, Prepare};

use anvil_platform::slice::SliceSort as _;
use anvil_platform::vec::Vec;

use crate::math::{Vec3, Vec3A};
use anvil_ecs::prelude::{Res, ResMut};
use anvil_platform::collections::{InsertMap, InsertSet};

use crate::assets::{AssetEvent, AssetId, AssetTable, Assets, Handle};
use crate::primitives::Aabb;
use crate::transform::Transform;
use crate::visibility::Visibility;

#[derive(Clone, PartialEq)]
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
}

/// The box of the vertices one joint influences, in the mesh's bind space.
#[derive(Clone, Copy, PartialEq)]
pub struct JointBounds {
    pub joint: u16,
    pub aabb: Aabb,
}

/// The [`Aabb`] of every live [`Mesh`], computed once per asset revision by `refresh_mesh_aabbs` (after the asset
/// flush, before [`crate::visibility::VisibilitySystems::CheckVisibility`]). Drawers that need a mesh's bounds
/// (the gfx upload) read it instead of rescanning positions. `None` is an empty mesh.
#[derive(Default)]
pub struct MeshAabbs {
    bounds: AssetTable<Mesh, Aabb>,
    changed: AssetTable<Mesh, ()>,
    /// The ids set in `changed`, to clear it without a sweep.
    changed_ids: Vec<AssetId<Mesh>>,
    initialized: bool,
}
anvil_ecs::resources!(MeshAabbs);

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
/// cache-ordered lists of the mesh's triangles into them, each triangle with its corner order (so its winding).
/// Empty: none (a depth pass draws the full geometry).
#[derive(Clone, Default, PartialEq)]
pub struct ShadowGeometry {
    /// Position xyz, uv0 xy: the solid list's vertices in its first-use order, then the cut list's others in its.
    pub vertices: Vec<[f32; 5]>,
    /// `cut_len` indices welded by position + uv0 (the cut list, for passes that read uv0: alpha test, dissolve),
    /// then the solid list welded by position only (each corner at its position's first welded vertex; for the
    /// rest). Both drop the triangles with two equal corners and the repeats of a triangle (same corners in the same
    /// rotation): a depth-only draw covers the same texels at the same depth without them. The solid list may be
    /// simplified ([`Mesh::generate_shadow`]'s `solid_error`). `cut_len == indices.len()`: the cut list is also the
    /// solid list.
    pub indices: Indices,
    pub cut_len: u32,
}

impl ShadowGeometry {
    pub fn is_empty(&self) -> bool {
        self.vertices.is_empty()
    }
}

/// Words of a vertex's weld key ([`Mesh::vertex_key`]): every attribute's bits.
const VERTEX_WORDS: usize = 24;

/// Reusable working memory for the load-time passes ([`Mesh::optimize`], [`Mesh::generate_shadow`]); keep one per
/// loader, not one per mesh.
#[derive(Default)]
pub struct MeshScratch {
    // The weld maps and the triangle set: cleared and reserved per mesh, one entry per vertex or triangle
    // (hundreds to thousands), so window-probed tables.
    by_vertex: InsertMap<[u32; VERTEX_WORDS], u32>,
    by_uv: InsertMap<[u32; 5], u32>,
    by_pos: InsertMap<[u32; 3], u32>,
    /// The triangles kept so far, each rotated to its smallest corner first ([`keep_triangle`]).
    triangles: InsertSet<[u32; 3]>,
    /// Source vertex → welded vertex, then vertex → its index in fetch order.
    remap: Vec<u32>,
    /// Welded vertex → its position's first welded vertex.
    to_pos: Vec<u32>,
    /// The welded shadow vertices, copied exact-size in fetch order into [`ShadowGeometry::vertices`].
    vertices: Vec<[f32; 5]>,
    /// Welded shadow vertex → the mesh vertex it was first seen at (what a cache entry stores instead of its value).
    sources: Vec<u32>,
    corners: Vec<u32>,
    out: Vec<u32>,
    solid: Vec<u32>,
    /// Fetch order: new vertex → old.
    order: Vec<u32>,
    /// A copy of the attribute being permuted ([`gather_in_place`]).
    words: Vec<u32>,
    tipsify: Tipsify,
    simplify: Simplify,
}

/// A triangle-list mesh with the engine's fixed vertex layout (module doc).
#[derive(Clone, Default)]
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

    /// The bits of every attribute of vertex `v` (an absent attribute's words stay 0; an attribute is present for
    /// every vertex or none): equal keys are vertices no vertex stage can tell apart.
    fn vertex_key(&self, v: usize) -> [u32; VERTEX_WORDS] {
        fn put(dst: &mut [u32], src: &[f32]) {
            for (d, s) in dst.iter_mut().zip(src) {
                *d = s.to_bits();
            }
        }
        let mut k = [0u32; VERTEX_WORDS];
        put(&mut k[0..3], &self.positions[v]);
        if let Some(x) = self.normals.get(v) {
            put(&mut k[3..6], x);
        }
        if let Some(x) = self.uv0.get(v) {
            put(&mut k[6..8], x);
        }
        if let Some(x) = self.uv1.get(v) {
            put(&mut k[8..10], x);
        }
        if let Some(x) = self.tangents.get(v) {
            put(&mut k[10..14], x);
        }
        if let Some(x) = self.colors.get(v) {
            put(&mut k[14..18], x);
        }
        if let Some(x) = self.weights.get(v) {
            put(&mut k[18..22], x);
        }
        if let Some(j) = self.joints.get(v) {
            k[22] = u32::from(j[0]) | u32::from(j[1]) << 16;
            k[23] = u32::from(j[2]) | u32::from(j[3]) << 16;
        }
        k
    }

    /// The lossless load-time pass (module doc): welds the vertices identical in every attribute, drops the
    /// triangles left with two equal corners, orders the triangles for the post-transform vertex cache when
    /// `order_free` (no blending within the mesh; each triangle keeps its corner order), then renumbers the vertices
    /// in first-use order, dropping the unused ones. Indices must be in range (the builders' invariant). `scratch`
    /// is the caller's, reused across meshes; it keeps the fetch order (new vertex → old) for [`Mesh::prepare`].
    /// A change to the output bumps [`ALGO_VERSION`].
    pub fn optimize(&mut self, order_free: bool, scratch: &mut MeshScratch) {
        let MeshScratch {
            by_vertex,
            remap,
            corners,
            out,
            order,
            words,
            tipsify,
            ..
        } = scratch;
        let n = self.positions.len();
        by_vertex.clear();
        by_vertex.reserve(n);
        remap.clear();
        remap.reserve(n);
        for v in 0..n {
            remap.push(*by_vertex.entry(self.vertex_key(v)).or_insert(v as u32));
        }
        corners.clear();
        corners.reserve(self.indices.len());
        for_triangles(&self.indices, |t| {
            debug_assert!(t.iter().all(|&i| (i as usize) < n));
            // SAFETY: indices are in range (the builders' invariant), `remap` has one entry per vertex.
            let t = t.map(|i| unsafe { *remap.get_unchecked(i as usize) });
            if t[0] != t[1] && t[1] != t[2] && t[2] != t[0] {
                corners.extend_from_slice(&t);
            }
        });
        out.clear();
        if order_free {
            tipsify.order(corners, n, out);
        } else {
            core::mem::swap(corners, out);
        }
        remap.clear();
        remap.resize(n, u32::MAX);
        order.clear();
        first_use(out, remap, order);
        for i in out.iter_mut() {
            *i = remap[*i as usize];
        }
        self.reorder(order, words);
        self.set_indices(out);
    }

    /// Every attribute's vertex `i` becomes its vertex `order[i]`, cut to `order.len()` vertices (`order` holds
    /// indices below the vertex count); `words` is scratch. An identity `order` leaves the arrays as they are.
    fn reorder(&mut self, order: &[u32], words: &mut Vec<u32>) {
        if order.len() == self.positions.len()
            && order.iter().enumerate().all(|(i, &o)| o as usize == i)
        {
            return;
        }
        gather_in_place(&mut self.positions, order, words);
        gather_in_place(&mut self.normals, order, words);
        gather_in_place(&mut self.uv0, order, words);
        gather_in_place(&mut self.uv1, order, words);
        gather_in_place(&mut self.tangents, order, words);
        gather_in_place(&mut self.colors, order, words);
        gather_in_place(&mut self.joints, order, words);
        gather_in_place(&mut self.weights, order, words);
    }

    /// Replaces the indices with `list`, keeping their width (`list` fits it).
    fn set_indices(&mut self, list: &[u32]) {
        match &mut self.indices {
            Indices::U16(v) => {
                v.clear();
                v.extend(list.iter().map(|&i| i as u16));
                v.shrink_to_fit();
            }
            Indices::U32(v) => {
                v.clear();
                v.extend_from_slice(list);
                v.shrink_to_fit();
            }
        }
    }

    /// Builds [`Mesh::shadow`] from the positions, uv0 and indices (module doc). With `solid_error` > 0 the solid
    /// list is simplified so that no surface or outline moves by more than about `solid_error` (object-space units;
    /// the module doc's `Simplify`); 0 keeps it whole. Indices must be in range (the builders' invariant). `scratch`
    /// is the caller's, reused across meshes; it keeps each shadow vertex's mesh vertex for [`Mesh::prepare`].
    /// Load-time work: call it where the mesh is built, off the main thread. A change to the output bumps
    /// [`ALGO_VERSION`].
    pub fn generate_shadow(&mut self, solid_error: f32, scratch: &mut MeshScratch) {
        let MeshScratch {
            by_uv,
            by_pos,
            triangles,
            remap,
            to_pos,
            vertices,
            sources,
            corners,
            out,
            solid,
            order,
            tipsify,
            simplify,
            ..
        } = scratch;
        vertices.clear();
        sources.clear();
        by_uv.clear();
        by_uv.reserve(self.positions.len());
        by_pos.clear();
        remap.clear();
        remap.reserve(self.positions.len());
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
                // `remap` holds one entry per vertex welded so far: its length is this vertex's index.
                sources.push(remap.len() as u32);
                to_pos.push(*by_pos.entry([key[0], key[1], key[2]]).or_insert(next));
            }
            remap.push(w);
        };
        if self.uv0.is_empty() {
            for p in &self.positions {
                weld(p, [0.0; 2]);
            }
        } else {
            debug_assert!(self.uv0.len() == self.positions.len());
            for (p, &t) in self.positions.iter().zip(&self.uv0) {
                weld(p, t);
            }
        }
        let n = vertices.len();
        // The cut list: the triangles through the weld, in cache order.
        triangles.clear();
        corners.clear();
        corners.reserve(self.indices.len());
        for_triangles(&self.indices, |t| {
            debug_assert!(t.iter().all(|&i| (i as usize) < remap.len()));
            // SAFETY: indices are in range (the builders' invariant), `remap` has one entry per vertex.
            let t = t.map(|i| unsafe { *remap.get_unchecked(i as usize) });
            keep_triangle(t, triangles, corners);
        });
        out.clear();
        tipsify.order(corners, n, out);
        // The solid list: each corner at its position's first welded vertex.
        triangles.clear();
        solid.clear();
        for t in out.as_chunks::<3>().0 {
            // SAFETY: the corners are welded vertices, `to_pos` has one entry per welded vertex.
            let t = t.map(|i| unsafe { *to_pos.get_unchecked(i as usize) });
            keep_triangle(t, triangles, solid);
        }
        let mut same = *solid == *out;
        if solid_error > 0.0 && simplify.run(solid, vertices, solid_error) {
            same = false;
        }
        if !same {
            corners.clear();
            tipsify.order(solid, n, corners);
            core::mem::swap(solid, corners);
        }
        // Fetch order: the solid list's vertices first (the opaque casters, most of the draws), then the cut list's.
        remap.clear();
        remap.resize(n, u32::MAX);
        order.clear();
        first_use(solid, remap, order);
        first_use(out, remap, order);
        let shadow = &mut self.shadow;
        shadow.vertices.clear();
        shadow.vertices.reserve_exact(order.len());
        shadow
            .vertices
            .extend(order.iter().map(|&o| vertices[o as usize]));
        shadow.cut_len = out.len() as u32;
        let solid: &[u32] = if same { &[] } else { solid };
        let len = out.len() + solid.len();
        let lists = out.iter().chain(solid).map(|&i| remap[i as usize]);
        shadow.indices = if order.len() <= usize::from(u16::MAX) + 1 {
            let mut v = Vec::new();
            v.reserve_exact(len);
            v.extend(lists.map(|i| i as u16));
            Indices::U16(v)
        } else {
            let mut v = Vec::new();
            v.reserve_exact(len);
            v.extend(lists);
            Indices::U32(v)
        };
    }

    /// A `size_x` × `size_z` quad in the XZ plane centred on the origin, facing +Y, UV (0,0) at (−x, −z).
    pub fn plane(size_x: f32, size_z: f32) -> Self {
        let (hx, hz) = (size_x * 0.5, size_z * 0.5);
        Self {
            positions: anvil_platform::vec![
                [-hx, 0.0, -hz],
                [hx, 0.0, -hz],
                [-hx, 0.0, hz],
                [hx, 0.0, hz]
            ],
            normals: anvil_platform::vec![[0.0, 1.0, 0.0]; 4],
            uv0: anvil_platform::vec![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            indices: Indices::U32(anvil_platform::vec![3, 1, 2, 0, 2, 1]),
            ..Self::default()
        }
    }

    /// A `width` × `height` quad in the XY plane centred on the origin, facing +Z, UV (0,0) at (-x, +y), (1,1) at (+x, -y).
    pub fn rectangle(width: f32, height: f32) -> Self {
        let (hw, hh) = (width * 0.5, height * 0.5);
        Self {
            positions: anvil_platform::vec![
                [hw, hh, 0.0],
                [-hw, hh, 0.0],
                [-hw, -hh, 0.0],
                [hw, -hh, 0.0]
            ],
            normals: anvil_platform::vec![[0.0, 0.0, 1.0]; 4],
            uv0: anvil_platform::vec![[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            indices: Indices::U32(anvil_platform::vec![0, 1, 2, 0, 2, 3]),
            ..Self::default()
        }
    }
}

/// Tipsify (Sander, Nehab, Barczak 2007): a triangle order for a post-transform vertex cache, linear time. Keeps
/// each triangle's corner order. A change to the order it outputs bumps [`ALGO_VERSION`].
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

/// Calls `f` with each triangle of `indices`.
#[inline]
fn for_triangles(indices: &Indices, mut f: impl FnMut([u32; 3])) {
    match indices {
        Indices::U16(v) => {
            for t in v.as_chunks::<3>().0 {
                f(t.map(u32::from));
            }
        }
        Indices::U32(v) => {
            for t in v.as_chunks::<3>().0 {
                f(*t);
            }
        }
    }
}

/// Appends triangle `t` to `list` unless two of its corners are equal or `seen` (the kept triangles, each rotated
/// to its smallest corner first) holds it in the same rotation (the same winding).
#[inline]
fn keep_triangle(t: [u32; 3], seen: &mut InsertSet<[u32; 3]>, list: &mut Vec<u32>) {
    if t[0] == t[1] || t[1] == t[2] || t[2] == t[0] {
        return;
    }
    let r = if t[0] < t[1] && t[0] < t[2] {
        t
    } else if t[1] < t[2] {
        [t[1], t[2], t[0]]
    } else {
        [t[2], t[0], t[1]]
    };
    if seen.insert(r) {
        list.extend_from_slice(&t);
    }
}

/// Numbers the vertices of `idx` that `remap` does not number yet (`u32::MAX`) in first-use order, appending each
/// one's old index to `order`.
fn first_use(idx: &[u32], remap: &mut [u32], order: &mut Vec<u32>) {
    for &i in idx {
        let r = &mut remap[i as usize];
        if *r == u32::MAX {
            *r = order.len() as u32;
            order.push(i);
        }
    }
}

/// `v[i] = v[order[i]]` for each `i < order.len()`, then `v` cut to exactly `order.len()` (`order` holds distinct
/// indices into `v`); `words` is scratch. An empty `v` (an absent attribute) stays empty.
fn gather_in_place<T: Copy>(v: &mut Vec<T>, order: &[u32], words: &mut Vec<u32>) {
    const { assert!(align_of::<T>() <= 4 && size_of::<T>() % 4 == 0) };
    if v.is_empty() {
        return;
    }
    let len = v.len() * (size_of::<T>() / 4);
    words.clear();
    words.reserve(len);
    // SAFETY: `T` is plain data, a multiple of 4 bytes and aligned to at most 4: `words` holds a bitwise copy of `v`
    // and is read back as `v.len()` values of `T`.
    let src = unsafe {
        core::ptr::copy_nonoverlapping(v.as_ptr().cast::<u32>(), words.as_mut_ptr(), len);
        words.set_len(len);
        core::slice::from_raw_parts(words.as_ptr().cast::<T>(), v.len())
    };
    v.truncate(order.len());
    for (d, &o) in v.iter_mut().zip(order) {
        *d = src[o as usize];
    }
    v.shrink_to_fit();
}

/// How a vertex may move in [`Simplify`].
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Kind {
    /// Inside one manifold fan: onto any neighbour.
    #[default]
    Free,
    /// On one border or fold line: only onto its two neighbours along it.
    Line,
    Locked,
}

/// Two triangles across an edge whose unit normals' dot is below this: a fold, held like a border (module doc).
const FOLD_DOT: f64 = -0.5;
/// A collapse may turn a remaining triangle's normal while the dot of the old and new normals stays at least this
/// fraction of their lengths' product (about 75°).
const FLIP_DOT: f64 = 0.25;
/// Collapse passes at most.
const SIMPLIFY_PASSES: u32 = 64;

/// The upper triangle of a symmetric 4 × 4 quadric: a1² a1b1 a1c1 a1d1 b1² b1c1 b1d1 c1² c1d1 d1², summed over
/// planes.
type Quadric = [f64; 10];

#[inline]
fn plane_quadric(n: [f64; 3], d: f64) -> Quadric {
    let [a, b, c] = n;
    [
        a * a,
        a * b,
        a * c,
        a * d,
        b * b,
        b * c,
        b * d,
        c * c,
        c * d,
        d * d,
    ]
}

#[inline]
fn add_quadric(q: &mut Quadric, r: &Quadric) {
    for (a, b) in q.iter_mut().zip(r) {
        *a += b;
    }
}

/// The summed squared distance of `p` to the quadric's planes.
#[inline]
fn eval_quadric(q: &Quadric, p: [f64; 3]) -> f64 {
    let [x, y, z] = p;
    q[0] * x * x
        + q[4] * y * y
        + q[7] * z * z
        + 2.0 * (q[1] * x * y + q[2] * x * z + q[5] * y * z + q[3] * x + q[6] * y + q[8] * z)
        + q[9]
}

#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `a` at unit length; zero for a zero vector.
#[inline]
fn unit(a: [f64; 3]) -> [f64; 3] {
    let l = anvil_platform::math::Float::sqrt(dot(a, a));
    if l > 0.0 { a.map(|x| x / l) } else { [0.0; 3] }
}

#[inline]
fn pos(vertices: &[[f32; 5]], v: u32) -> [f64; 3] {
    let p = &vertices[v as usize];
    [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
}

/// The corners after and before `v` in triangle `t` (one of its corners), in winding order.
#[inline]
fn others(t: [u32; 3], v: u32) -> (u32, u32) {
    if t[0] == v {
        (t[1], t[2])
    } else if t[1] == v {
        (t[2], t[0])
    } else {
        (t[0], t[1])
    }
}

/// Whether triangle `t` has the directed edge `a → b`.
#[inline]
fn has_edge(t: [u32; 3], a: u32, b: u32) -> bool {
    (t[0] == a && t[1] == b) || (t[1] == a && t[2] == b) || (t[2] == a && t[0] == b)
}

/// The error-bounded edge collapse of a position-only triangle list (module doc). A change to its output (the
/// constants above included) bumps [`ALGO_VERSION`].
#[derive(Default)]
struct Simplify {
    /// Per vertex: the planes it must stay near.
    quadrics: Vec<Quadric>,
    /// Per triangle: its unit normal (zero when degenerate), rebuilt each pass.
    normals: Vec<[f64; 3]>,
    /// Per vertex, its triangles: `adj[offsets[v]..offsets[v + 1]]`, rebuilt each pass.
    offsets: Vec<u32>,
    adj: Vec<u32>,
    kind: Vec<Kind>,
    /// Per [`Kind::Line`] vertex: its two neighbours along the line.
    line: Vec<[u32; 2]>,
    /// The vertices to classify and evaluate this pass; during the collapses, those a collapse of this pass moved
    /// or whose triangles it changed, and the sources of the collapses deferred for that.
    dirty: Vec<bool>,
    /// (cost, vertex, target) of this pass, cheapest first.
    candidates: Vec<(f64, u32, u32)>,
    ring: Vec<u32>,
    common: Vec<u32>,
}

impl Simplify {
    /// Collapses the edges of `idx` (corners index `vertices`; no two used vertices share a position) within
    /// `max_error`, each remaining triangle keeping its corner order; returns whether any collapsed.
    fn run(&mut self, idx: &mut Vec<u32>, vertices: &[[f32; 5]], max_error: f32) -> bool {
        let nv = vertices.len();
        let limit = f64::from(max_error) * f64::from(max_error);
        self.rebuild(idx, vertices);
        self.quadrics.clear();
        self.quadrics.resize(nv, [0.0; 10]);
        for (t, &n) in idx.as_chunks::<3>().0.iter().zip(&self.normals) {
            if n == [0.0; 3] {
                continue;
            }
            let q = plane_quadric(n, -dot(n, pos(vertices, t[0])));
            for &c in t {
                add_quadric(&mut self.quadrics[c as usize], &q);
            }
            // Each held edge (border or fold): the plane through it perpendicular to this triangle.
            for e in 0..3 {
                let (a, b) = (t[e], t[(e + 1) % 3]);
                let (_, back, back_tri) = self.edge(idx, a, a, b);
                if back == 1 && dot(n, self.normals[back_tri as usize]) >= FOLD_DOT {
                    continue;
                }
                let pa = pos(vertices, a);
                let m = unit(cross(sub(pos(vertices, b), pa), n));
                let q = plane_quadric(m, -dot(m, pa));
                add_quadric(&mut self.quadrics[a as usize], &q);
                add_quadric(&mut self.quadrics[b as usize], &q);
            }
        }
        let mut changed = false;
        // Only a vertex a collapse touched (or one whose collapse a touch deferred) can change kind or find a new
        // collapse: an untouched vertex keeps its triangles, and the only quadrics that grow are the targets', which
        // makes collapses onto them dearer.
        self.dirty.clear();
        self.dirty.resize(nv, true);
        self.kind.clear();
        self.kind.resize(nv, Kind::Locked);
        self.line.clear();
        self.line.resize(nv, [u32::MAX; 2]);
        for _ in 0..SIMPLIFY_PASSES {
            self.classify(idx, nv);
            self.candidates.clear();
            for v in 0..nv as u32 {
                let kind = self.kind[v as usize];
                if kind == Kind::Locked || !self.dirty[v as usize] {
                    continue;
                }
                let qv = &self.quadrics[v as usize];
                let mut best = (f64::INFINITY, u32::MAX);
                for k in self.offsets[v as usize]..self.offsets[v as usize + 1] {
                    let t = self.tri(idx, self.adj[k as usize]);
                    let (x, y) = others(t, v);
                    for u in [x, y] {
                        if kind == Kind::Line && !self.line[v as usize].contains(&u) {
                            continue;
                        }
                        let pu = pos(vertices, u);
                        let cost =
                            eval_quadric(qv, pu) + eval_quadric(&self.quadrics[u as usize], pu);
                        if cost < best.0 {
                            best = (cost, u);
                        }
                    }
                }
                if best.0 <= limit {
                    self.candidates.push((best.0, v, best.1));
                }
            }
            if self.candidates.is_empty() {
                break;
            }
            // One candidate per source vertex: the key is a total order, so the result is the sort's only one.
            self.candidates
                .unstable_sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            // `dirty` becomes the next pass's: the touched vertices and the deferred collapses' sources.
            self.dirty.fill(false);
            let mut collapsed = false;
            for i in 0..self.candidates.len() {
                let (_, a, b) = self.candidates[i];
                if self.dirty[a as usize] || self.dirty[b as usize] {
                    self.dirty[a as usize] = true;
                    continue;
                }
                if !self.link(idx, a, b) || self.flips(idx, vertices, a, b) {
                    continue;
                }
                // Untouched so far: `a`'s triangle list is current. The triangles on the edge go (marked dead, all
                // corners `u32::MAX`); the rest move their `a` corner onto `b`.
                for k in self.offsets[a as usize]..self.offsets[a as usize + 1] {
                    let t = self.adj[k as usize] as usize * 3;
                    let c = &mut idx[t..t + 3];
                    for &x in c.iter() {
                        self.dirty[x as usize] = true;
                    }
                    if c.contains(&b) {
                        c.fill(u32::MAX);
                    } else {
                        for x in c.iter_mut() {
                            if *x == a {
                                *x = b;
                            }
                        }
                    }
                }
                let qa = self.quadrics[a as usize];
                add_quadric(&mut self.quadrics[b as usize], &qa);
                collapsed = true;
            }
            if !collapsed {
                break;
            }
            changed = true;
            let mut w = 0;
            for r in (0..idx.len()).step_by(3) {
                if idx[r] != u32::MAX {
                    idx.copy_within(r..r + 3, w);
                    w += 3;
                }
            }
            idx.truncate(w);
            self.rebuild(idx, vertices);
        }
        changed
    }

    #[inline]
    fn tri(&self, idx: &[u32], t: u32) -> [u32; 3] {
        let t = t as usize * 3;
        [idx[t], idx[t + 1], idx[t + 2]]
    }

    /// The triangle normals and the vertex → triangles lists of `idx`.
    fn rebuild(&mut self, idx: &[u32], vertices: &[[f32; 5]]) {
        let nv = vertices.len();
        self.normals.clear();
        self.normals.extend(idx.as_chunks::<3>().0.iter().map(|t| {
            let p0 = pos(vertices, t[0]);
            unit(cross(
                sub(pos(vertices, t[1]), p0),
                sub(pos(vertices, t[2]), p0),
            ))
        }));
        self.offsets.clear();
        self.offsets.resize(nv + 1, 0);
        for &v in idx {
            self.offsets[v as usize + 1] += 1;
        }
        for i in 0..nv {
            self.offsets[i + 1] += self.offsets[i];
        }
        self.adj.clear();
        self.adj.resize(idx.len(), 0);
        // `ring` as the per-vertex fill cursor.
        self.ring.clear();
        self.ring.extend_from_slice(&self.offsets[..nv]);
        for (c, &v) in idx.iter().enumerate() {
            let at = &mut self.ring[v as usize];
            self.adj[*at as usize] = (c / 3) as u32;
            *at += 1;
        }
    }

    /// (triangles with `a → b`, triangles with `b → a`, the last of the latter) among the triangles of `at` (`a`
    /// or `b`).
    fn edge(&self, idx: &[u32], at: u32, a: u32, b: u32) -> (u32, u32, u32) {
        let (mut fwd, mut back, mut back_tri) = (0, 0, u32::MAX);
        for k in self.offsets[at as usize]..self.offsets[at as usize + 1] {
            let ti = self.adj[k as usize];
            let t = self.tri(idx, ti);
            if has_edge(t, a, b) {
                fwd += 1;
            } else if has_edge(t, b, a) {
                back += 1;
                back_tri = ti;
            }
        }
        (fwd, back, back_tri)
    }

    /// The [`Kind`] (and line neighbours) of each dirty vertex in the current list.
    fn classify(&mut self, idx: &[u32], nv: usize) {
        for v in 0..nv as u32 {
            if !self.dirty[v as usize] {
                continue;
            }
            let (lo, hi) = (self.offsets[v as usize], self.offsets[v as usize + 1]);
            if lo == hi {
                self.kind[v as usize] = Kind::Locked;
                continue;
            }
            let mut lines = 0;
            let mut locked = false;
            'tris: for k in lo..hi {
                let ti = self.adj[k as usize];
                let (x, y) = others(self.tri(idx, ti), v);
                // The triangle's two edges at `v`: `v → x` and `y → v`.
                for (a, b, other) in [(v, x, x), (y, v, y)] {
                    let (fwd, back, back_tri) = self.edge(idx, v, a, b);
                    if fwd != 1 || back > 1 {
                        locked = true;
                        break 'tris;
                    }
                    let held = back == 0
                        || dot(self.normals[ti as usize], self.normals[back_tri as usize])
                            < FOLD_DOT;
                    let line = &mut self.line[v as usize];
                    if held && !line[..lines].contains(&other) {
                        if lines == 2 {
                            locked = true;
                            break 'tris;
                        }
                        line[lines] = other;
                        lines += 1;
                    }
                }
            }
            let kind = if locked || lines == 1 || !self.one_fan(idx, v) {
                Kind::Locked
            } else if lines == 2 {
                Kind::Line
            } else {
                Kind::Free
            };
            self.kind[v as usize] = kind;
        }
    }

    /// Whether `v`'s triangles form one fan (one cycle, or one chain from a border) through their shared edges.
    /// Each of `v`'s directed edges is in one triangle (checked by [`Self::classify`] first), so the walk is unique.
    fn one_fan(&self, idx: &[u32], v: u32) -> bool {
        let range = self.offsets[v as usize] as usize..self.offsets[v as usize + 1] as usize;
        let around = |k: usize| others(self.tri(idx, self.adj[k]), v);
        // A triangle (v, x, y) continues into the one starting at its y; a chain starts where no triangle ends at x.
        let start = range
            .clone()
            .find(|&k| {
                let x = around(k).0;
                !range.clone().any(|j| around(j).1 == x)
            })
            .unwrap_or(range.start);
        let (mut cur, mut steps) = (start, 1);
        while let Some(next) = range.clone().find(|&j| around(j).0 == around(cur).1) {
            if next == start {
                break;
            }
            cur = next;
            steps += 1;
        }
        steps == range.len()
    }

    /// The link condition of collapsing `a` onto `b`: their common neighbours are exactly the opposite corners of
    /// the triangles on the edge.
    fn link(&mut self, idx: &[u32], a: u32, b: u32) -> bool {
        self.ring.clear();
        let mut shared = 0;
        for k in self.offsets[a as usize]..self.offsets[a as usize + 1] {
            let t = self.tri(idx, self.adj[k as usize]);
            if t.contains(&b) {
                shared += 1;
            }
            self.ring.extend(t.iter().filter(|&&c| c != a && c != b));
        }
        self.ring.unstable_sort();
        self.ring.dedup();
        self.common.clear();
        for k in self.offsets[b as usize]..self.offsets[b as usize + 1] {
            let t = self.tri(idx, self.adj[k as usize]);
            self.common.extend(
                t.iter()
                    .filter(|&&c| c != a && c != b && self.ring.search(&c).is_ok()),
            );
        }
        self.common.unstable_sort();
        self.common.dedup();
        self.common.len() == shared
    }

    /// Whether moving `a` onto `b` turns one of `a`'s triangles that stay by more than [`FLIP_DOT`] allows.
    fn flips(&self, idx: &[u32], vertices: &[[f32; 5]], a: u32, b: u32) -> bool {
        let pb = pos(vertices, b);
        for k in self.offsets[a as usize]..self.offsets[a as usize + 1] {
            let t = self.tri(idx, self.adj[k as usize]);
            if t.contains(&b) {
                continue;
            }
            let p = t.map(|c| pos(vertices, c));
            let q = t.map(|c| if c == a { pb } else { pos(vertices, c) });
            let n0 = cross(sub(p[1], p[0]), sub(p[2], p[0]));
            let n1 = cross(sub(q[1], q[0]), sub(q[2], q[0]));
            let d = dot(n0, n1);
            if d < FLIP_DOT * anvil_platform::math::Float::sqrt(dot(n0, n0) * dot(n1, n1)) {
                return true;
            }
        }
        false
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
pub struct Mesh3d(pub Handle<Mesh>);
impl anvil_ecs::component::Component for Mesh3d {
    const HAS_SUMMARY_TICK: bool = true;
    fn register_required_components(
        _requiree: anvil_ecs::component::ComponentId,
        r: &mut anvil_ecs::component::RequiredComponentsRegistrator,
    ) {
        r.register_required::<Transform>(<Transform as ::core::default::Default>::default);
        r.register_required::<Visibility>(<Visibility as ::core::default::Default>::default);
    }
}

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
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshTag {
    pub value: u32,
}
impl anvil_ecs::component::Component for MeshTag {
    const HAS_SUMMARY_TICK: bool = true;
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
