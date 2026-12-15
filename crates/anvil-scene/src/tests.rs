//! Probes for the scene data: hierarchy systems against a flat oracle, camera maths against plain geometry,
//! asset slot lifecycles, skin bounds and mesh / image layout invariants.

use crate::ScenePlugin;
use crate::assets::{AssetEvent, Assets, Handle, Tracking};
use crate::camera::{Camera, Projection, ViewportConversionError};
use crate::image::{Image, TextureFormat};
use crate::math::{Affine3A, Mat4, Quat, UVec2, Vec2, Vec3, Vec3A};
use crate::mesh::{Indices, Mesh, Mesh3d};
use crate::primitives::Aabb;
use crate::skin::{DynamicSkinnedMeshBounds, SkinnedMesh, SkinnedMeshInverseBindposes};
use crate::transform::{
    GlobalTransform, StaticTransform, Transform, TransformPlugin, TransformSystems,
};
use crate::visibility::{InheritedVisibility, Visibility};
use alloc::vec::Vec;
use anvil_appcore::{App, PostUpdate, TaskPoolPlugin};
use anvil_ecs::prelude::*;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn below(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }

    /// Uniform in `[-1, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next() >> 7) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0
    }

    fn transform(&mut self) -> Transform {
        Transform {
            translation: Vec3::new(self.unit(), self.unit(), self.unit()) * 10.0,
            rotation: Quat::from_rotation_x(self.unit() * 3.0)
                * Quat::from_rotation_y(self.unit() * 3.0)
                * Quat::from_rotation_z(self.unit() * 3.0),
            scale: Vec3::new(self.unit(), self.unit(), self.unit()) * 0.4 + Vec3::splat(1.0),
        }
    }

    fn visibility(&mut self) -> Visibility {
        match self.below(5) {
            0 => Visibility::Hidden,
            1 => Visibility::Visible,
            _ => Visibility::Inherited,
        }
    }
}

struct Node {
    parent: Option<usize>,
    local: Transform,
    visibility: Visibility,
    fixed: bool,
}

/// Scale, then rotate, then translate, spelled out (not `Transform::to_matrix`).
fn local_matrix(t: &Transform) -> Mat4 {
    Mat4::from_translation(t.translation) * Mat4::from_quat(t.rotation) * Mat4::from_scale(t.scale)
}

fn world_matrix(nodes: &[Node], i: usize) -> Mat4 {
    let local = local_matrix(&nodes[i].local);
    nodes[i]
        .parent
        .map_or(local, |p| world_matrix(nodes, p) * local)
}

fn inherited(nodes: &[Node], i: usize) -> bool {
    match nodes[i].visibility {
        Visibility::Visible => true,
        Visibility::Hidden => false,
        Visibility::Inherited => nodes[i].parent.is_none_or(|p| inherited(nodes, p)),
    }
}

fn max_abs(m: &Mat4) -> f32 {
    m.to_cols_array().iter().fold(0.0, |a, v| a.max(v.abs()))
}

/// The entities whose `GlobalTransform` the propagation wrote this frame.
#[derive(Resource, Default)]
struct Placed(Vec<Entity>);

fn record_placed(changed: Query<Entity, Changed<GlobalTransform>>, mut placed: ResMut<Placed>) {
    placed.0.clear();
    placed.0.extend(&changed);
}

/// A random forest (chains, static scenery, mirrored scales, several roots) edited over many frames by moving,
/// reparenting, orphaning and re-hiding nodes. After every frame each `GlobalTransform` must equal the product of
/// the local matrices down its chain, `InheritedVisibility` must equal the nearest non-`Inherited` ancestor (a root
/// is visible), and the propagation must have written exactly the changed nodes and what hangs below them.
#[test]
fn hierarchy_systems_match_a_flat_oracle_over_random_edits() {
    const NODES: usize = 56;
    let mut rng = Rng(0x5EED);
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin, TransformPlugin, ScenePlugin));
    app.init_resource::<Placed>();
    app.add_systems(PostUpdate, record_placed.after(TransformSystems::Propagate));

    let mut nodes: Vec<Node> = Vec::new();
    let mut ents: Vec<Entity> = Vec::new();
    for i in 0..NODES {
        let parent = match i {
            0 => None,
            _ if rng.below(9) == 0 => None,
            _ if rng.below(2) == 0 => Some(i - 1),
            _ => Some(rng.below(i)),
        };
        nodes.push(Node {
            parent,
            local: rng.transform(),
            visibility: rng.visibility(),
            fixed: i > 0 && rng.below(5) == 0,
        });
        let node = &nodes[i];
        let world = app.world_mut();
        let mut entity = world.spawn((node.local, node.visibility));
        if let Some(p) = parent {
            entity.insert(ChildOf(ents[p]));
        }
        if node.fixed {
            // The spawner places a static entity itself.
            entity.insert((
                StaticTransform,
                GlobalTransform::from(world_matrix(&nodes, i)),
            ));
        }
        ents.push(entity.id());
    }

    for frame in 0..60 {
        let mut moved = [false; NODES];
        for _ in 0..rng.below(4) {
            let i = rng.below(NODES);
            match rng.below(4) {
                0 if !nodes[i].fixed => {
                    nodes[i].local = rng.transform();
                    *app.world_mut().get_mut::<Transform>(ents[i]).unwrap() = nodes[i].local;
                    moved[i] = true;
                }
                1 if !nodes[i].fixed && i > 0 => {
                    let new_parent = rng.below(i);
                    nodes[i].parent = Some(new_parent);
                    app.world_mut()
                        .entity_mut(ents[i])
                        .insert(ChildOf(ents[new_parent]));
                    moved[i] = true;
                }
                2 if !nodes[i].fixed && nodes[i].parent.is_some() => {
                    nodes[i].parent = None;
                    app.world_mut().entity_mut(ents[i]).remove::<ChildOf>();
                    moved[i] = true;
                }
                3 => {
                    nodes[i].visibility = rng.visibility();
                    *app.world_mut().get_mut::<Visibility>(ents[i]).unwrap() = nodes[i].visibility;
                }
                _ => {}
            }
        }
        app.update();

        for i in 0..NODES {
            let got = app
                .world()
                .get::<GlobalTransform>(ents[i])
                .unwrap()
                .to_matrix();
            let want = world_matrix(&nodes, i);
            assert!(
                got.abs_diff_eq(want, 1e-4 * (1.0 + max_abs(&want))),
                "frame {frame}: node {i} (static: {}) is not at the product of its chain",
                nodes[i].fixed
            );
            let seen = app
                .world()
                .get::<InheritedVisibility>(ents[i])
                .unwrap()
                .get();
            assert_eq!(
                seen,
                inherited(&nodes, i),
                "frame {frame}: node {i} visibility"
            );
        }
        if frame > 0 {
            let mut below_moved = [false; NODES];
            for i in 0..NODES {
                below_moved[i] = moved[i] || nodes[i].parent.is_some_and(|p| below_moved[p]);
            }
            let mut written: Vec<usize> = app
                .world()
                .resource::<Placed>()
                .0
                .iter()
                .map(|e| ents.iter().position(|x| x == e).unwrap())
                .collect();
            written.sort_unstable();
            let expected: Vec<usize> = (0..NODES).filter(|&i| below_moved[i]).collect();
            assert_eq!(
                written, expected,
                "frame {frame}: the nodes the propagation wrote"
            );
        }
    }
}

/// The planes `from_clip_from_world` extracts, checked box by box against the camera's own geometry (view-space
/// depth and the tangent of the half fields of view), including rotated and non-uniformly scaled boxes; then the
/// window conversions: a world point's viewport position is the textbook one, and the ray under that position
/// passes through the point (HiDPI scale and a rotated, offset camera included).
#[test]
fn camera_frustum_viewport_and_look_at_match_plain_geometry() {
    let proj = Projection {
        fov: 1.1,
        aspect_ratio: 16.0 / 9.0,
        near: 0.5,
        far: 60.0,
    };
    let eye = Transform::from_xyz(3.0, -2.0, 5.0).looking_at(Vec3::new(-4.0, 1.0, -8.0), Vec3::Y);
    let cam = GlobalTransform::from(eye);
    let view_from_world = cam.affine().inverse();
    let ty = (proj.fov * 0.5).tan();
    let tx = ty * proj.aspect_ratio;
    let frustum = proj.compute_frustum(&cam);

    let mut rng = Rng(7);
    let (mut inside, mut outside) = (0, 0);
    for _ in 0..4000 {
        let world_from_local = Affine3A::from_scale_rotation_translation(
            Vec3::new(
                rng.unit() * 0.9 + 1.0,
                rng.unit() * 0.9 + 1.0,
                rng.unit() * 0.9 + 1.0,
            ),
            rng.transform().rotation,
            Vec3::new(rng.unit(), rng.unit(), rng.unit()) * 45.0 + Vec3::new(-2.0, 0.0, -20.0),
        );
        let aabb = Aabb {
            center: Vec3A::new(0.2, -0.1, 0.3),
            half_extents: Vec3A::new(
                rng.unit().abs() + 0.1,
                rng.unit().abs() + 0.1,
                rng.unit().abs() + 0.1,
            ) * 1.5,
        };
        // Per plane: the signed distance of the best (innermost) corner.
        let mut best = [f32::NEG_INFINITY; 6];
        for corner in 0..8 {
            let sign = Vec3A::new(
                if corner & 1 == 0 { -1.0 } else { 1.0 },
                if corner & 2 == 0 { -1.0 } else { 1.0 },
                if corner & 4 == 0 { -1.0 } else { 1.0 },
            );
            let v = view_from_world.transform_point3(
                world_from_local
                    .transform_point3(Vec3::from(aabb.center + sign * aabb.half_extents)),
            );
            let d = -v.z;
            let planes = [
                d * tx + v.x,
                d * tx - v.x,
                d * ty + v.y,
                d * ty - v.y,
                d - proj.near,
                proj.far - d,
            ];
            for (b, p) in best.iter_mut().zip(planes) {
                *b = b.max(p);
            }
        }
        let got = frustum.intersects_obb(&aabb, &world_from_local, true, true);
        // The near plane is left out of the "must be culled" side (the next test covers it).
        let some_plane_excludes_all = [0, 1, 2, 3, 5].iter().any(|&k| best[k] < -1e-2);
        if some_plane_excludes_all {
            outside += 1;
            assert!(!got, "a box entirely outside plane {best:?} was kept");
        } else if best.iter().all(|&b| b > 1e-2) {
            inside += 1;
            assert!(
                got,
                "a box with a corner inside every plane was culled: {best:?}"
            );
        }
    }
    assert!(
        inside > 200 && outside > 200,
        "the sample did not cover both outcomes: {inside} in, {outside} out"
    );

    let mut camera = Camera::default();
    assert_eq!(
        camera.screen_projection(&cam).world_to_viewport(Vec3::ZERO),
        Err(ViewportConversionError::NoTargetSize)
    );
    camera.target_size = UVec2::new(1280, 720);
    camera.target_scale = 2.0;
    camera.clip_from_view = proj.get_clip_from_view();
    let screen = camera.screen_projection(&cam);
    let logical = Vec2::new(640.0, 360.0);
    for _ in 0..200 {
        let depth = 1.0 + (rng.unit() + 1.0) * 20.0;
        let (x, y) = (
            rng.unit() * 0.95 * depth * tx,
            rng.unit() * 0.95 * depth * ty,
        );
        let world = cam.affine().transform_point3(Vec3::new(x, y, -depth));
        let at = screen.world_to_viewport(world).unwrap();
        let want = Vec2::new(
            (x / (depth * tx) + 1.0) * 0.5 * logical.x,
            (1.0 - y / (depth * ty)) * 0.5 * logical.y,
        );
        assert!(
            at.abs_diff_eq(want, 2e-2),
            "viewport position {at:?} instead of {want:?}"
        );

        let ray = screen.viewport_to_world(at).unwrap();
        let to_point = world - ray.origin;
        assert!(
            to_point.dot(*ray.direction) > 0.0,
            "the ray points away from the point"
        );
        let miss = (to_point - *ray.direction * to_point.dot(*ray.direction)).length();
        assert!(miss < 2e-3 * depth, "the ray misses the point by {miss}");
        let origin_depth = -view_from_world.transform_point3(ray.origin).z;
        assert!(
            (origin_depth - proj.near).abs() < 1e-3,
            "the ray starts at depth {origin_depth}, not on the near plane"
        );
    }
    let behind = cam.affine().transform_point3(Vec3::new(0.0, 0.0, 3.0));
    let too_close = cam
        .affine()
        .transform_point3(Vec3::new(0.0, 0.0, -proj.near * 0.5));
    assert_eq!(
        screen.world_to_viewport(behind),
        Err(ViewportConversionError::OutOfView)
    );
    assert_eq!(
        screen.world_to_viewport(too_close),
        Err(ViewportConversionError::OutOfView)
    );

    // `looking_at`: forward is the aim, the basis is right-handed, and degenerate aims stay finite.
    let mut rng = Rng(11);
    for _ in 0..200 {
        let eye = Vec3::new(rng.unit(), rng.unit(), rng.unit()) * 20.0;
        let target = Vec3::new(rng.unit(), rng.unit(), rng.unit()) * 20.0;
        let up = Vec3::new(rng.unit(), rng.unit(), rng.unit()).normalize();
        let want = (target - eye).normalize();
        let t = Transform::from_translation(eye).looking_at(target, up);
        assert!(t.rotation.is_normalized());
        assert!(
            t.forward().abs_diff_eq(want, 1e-4),
            "forward {:?} instead of {want:?}",
            *t.forward()
        );
        assert!(
            t.right().cross(*t.up()).abs_diff_eq(*t.back(), 1e-4),
            "the basis is not right-handed"
        );
        if want.cross(up).length() > 0.05 {
            assert!(t.up().dot(up) > 0.0, "the camera is upside down");
        }
    }
    // The aim parallel to `up`, anti-parallel, and no aim at all: finite, normalised, and still on target.
    let from = Transform::IDENTITY;
    for (target, up) in [
        (Vec3::Y * 5.0, Vec3::Y),
        (Vec3::NEG_Y * 5.0, Vec3::Y),
        (Vec3::ZERO, Vec3::Y),
    ] {
        let t = from.looking_at(target, up);
        assert!(t.rotation.is_finite() && t.rotation.is_normalized());
        if target != Vec3::ZERO {
            assert!(t.forward().abs_diff_eq(target.normalize(), 1e-4));
        } else {
            assert!(t.forward().abs_diff_eq(Vec3::NEG_Z, 1e-4));
        }
    }
    // A mirror shows as a negative X scale, and only then.
    let mirrored = GlobalTransform::from(
        Transform::from_scale(Vec3::new(1.5, 2.0, -0.5)).with_rotation(Quat::from_rotation_y(0.7)),
    );
    let plain = GlobalTransform::from(
        Transform::from_scale(Vec3::new(1.5, 2.0, 0.5)).with_rotation(Quat::from_rotation_y(0.7)),
    );
    assert!(mirrored.scale().x < 0.0 && mirrored.scale().y > 0.0 && mirrored.scale().z > 0.0);
    assert!(plain.scale().abs_diff_eq(Vec3::new(1.5, 2.0, 0.5), 1e-5));
}

/// A box that lies between the camera and the near plane is outside the near plane. The extracted near plane is
/// `row3 - row2` of the clip matrix, which for the reverse-Z infinite projection is `z_view <= -near`.
#[test]
fn frustum_near_plane_culls_what_is_closer_than_near() {
    let proj = Projection {
        fov: 1.1,
        aspect_ratio: 1.5,
        near: 0.5,
        far: 60.0,
    };
    let frustum = proj.compute_frustum(&GlobalTransform::IDENTITY);
    let speck = |z: f32| Aabb {
        center: Vec3A::new(0.0, 0.0, z),
        half_extents: Vec3A::splat(0.01),
    };
    assert!(frustum.intersects_obb(&speck(-0.6), &Affine3A::IDENTITY, true, true));
    assert!(!frustum.intersects_obb(&speck(-0.25), &Affine3A::IDENTITY, true, true));
    assert!(frustum.intersects_obb(&speck(-0.25), &Affine3A::IDENTITY, false, true));
}

/// Handles keep assets alive, ids carry the slot's generation, and a tracked type reports each interval's edits
/// once: the mesh bounds refresh on `Modified`, so a `Modified` that never comes again after the first would leave
/// a stale `Aabb` forever.
#[test]
fn assets_recycle_slots_without_reviving_ids_and_report_each_edit_once() {
    let mut assets: Assets<u32> = Assets::new(Tracking::All);
    let a = assets.add(1u32);
    let a_id = a.id();
    *assets.get_mut(&a).unwrap() += 1;
    assets.flush();
    assert_eq!(
        assets.events(),
        [AssetEvent::Added { id: a_id }],
        "an edit in the interval of the add is part of the Added"
    );
    for round in 0..3 {
        *assets.get_mut(&a).unwrap() += 1;
        *assets.get_mut(&a).unwrap() += 1;
        assets.flush();
        assert_eq!(
            assets.events(),
            [AssetEvent::Modified { id: a_id }],
            "interval {round}: one Modified per interval"
        );
    }
    assets.flush();
    assert!(assets.events().is_empty());

    let a2 = a.clone();
    drop(a);
    assets.flush();
    assert!(
        assets.contains(a_id),
        "freed while a clone of the handle lives"
    );
    drop(a2);
    assert!(assets.contains(a_id), "freed before the flush");
    assets.flush();
    assert_eq!(assets.events(), [AssetEvent::Removed { id: a_id }]);
    assert!(!assets.contains(a_id) && assets.get_mut(a_id).is_none() && assets.is_empty());

    let b = assets.add(7u32);
    let b_id = b.id();
    assert_ne!(b_id, a_id, "a recycled slot must name a new asset");
    assert!(
        assets.get(a_id).is_none(),
        "a stale id reached the asset that took its slot"
    );
    assert_eq!(assets.get(b_id), Some(&7));
    let c = assets.add(8u32);
    let c_id = c.id();
    drop(c);
    assets.flush();
    assert_eq!(
        assets.events(),
        [
            AssetEvent::Added { id: b_id },
            AssetEvent::Added { id: c_id },
            AssetEvent::Removed { id: c_id }
        ]
    );
    assert_eq!(assets.len(), 1);
    *assets.get_mut(&b).unwrap() = 9;
    assets.flush();
    assert_eq!(
        assets.events(),
        [AssetEvent::Modified { id: b_id }],
        "the edit after the slot churn was not reported"
    );

    // An asset whose value owns handles to its own type: freeing it queues the inner ids, which go at the next flush.
    struct Link(Option<Handle<Link>>);
    let mut links: Assets<Link> = Assets::new(Tracking::Removed);
    let tail = links.add(Link(None));
    let tail_id = tail.id();
    let head = links.add(Link(Some(tail)));
    assert!(links.get(&head).unwrap().0.is_some());
    drop(head);
    links.flush();
    assert!(links.contains(tail_id) && links.len() == 1);
    links.flush();
    assert!(links.is_empty());
}

fn image_byte_len_follows_block_and_mip_rules() {
    use TextureFormat::*;
    let size = |w, h, layers, mips, format| {
        crate::image::checked_image_byte_len(w, h, layers, mips, format).unwrap()
    };
    assert_eq!(
        size(5, 3, 1, 3, Rgba8Unorm),
        60 + 8 + 4,
        "mips round down to at least 1x1"
    );
    assert_eq!(
        size(5, 3, 6, 3, Rgba8Unorm),
        6 * 72,
        "layers are whole mip chains"
    );
    assert_eq!(
        crate::image::checked_image_byte_len(5, 3, 1, 0, Rgba8Unorm),
        None,
        "zero levels"
    );
    assert_eq!(
        size(6, 6, 1, 3, Bc1RgbaUnorm),
        32 + 8 + 8,
        "blocks round up; a 1x1 mip is one block"
    );
    assert_eq!(size(7, 5, 1, 1, Bc3RgbaUnorm), 4 * 16);
    assert_eq!(size(1, 1, 1, 1, Bc2RgbaUnorm), 16);
    assert_eq!(size(3, 3, 1, 2, Rg16Float), 36 + 4);
    assert_eq!(size(2, 2, 1, 1, Rgba16Float), 32);
    assert_eq!(size(4, 4, 1, 1, Depth16Unorm), 32);
    assert_eq!(
        Image::new(4, 4, Bc1RgbaUnorm, alloc::vec![0; 8]).byte_len(),
        8
    );

    let mut img = Image::fill(3, 2, 2, Rgba8Unorm, &[1, 2, 3, 4]);
    assert_eq!(img.data.as_ref().unwrap().len(), img.byte_len());
    assert!(
        img.data
            .as_ref()
            .unwrap()
            .chunks(4)
            .all(|t| t == [1, 2, 3, 4])
    );
    img.mip_levels = 2;
    img.resize(2, 2);
    assert_eq!(
        img.data.as_ref().unwrap().len(),
        img.byte_len(),
        "resize must leave data exactly one chain per layer"
    );
}

/// For a block-compressed format a "texel" of `fill` is a block, but the repeat count is `width * height`.
#[test]
fn image_fill_of_a_block_format_matches_byte_len() {
    let img = Image::fill(8, 8, 1, TextureFormat::Bc1RgbaUnorm, &[0; 8]);
    assert_eq!(img.data.as_ref().unwrap().len(), img.byte_len());
}

/// Builders: equal attribute lengths, indices in range, CCW winding agreeing with the stored normals, the
/// documented plane UVs. Skin bounds: padding slots (joint 0, weight 0) must not inflate joint 0's box, gaps in the
/// joint ids stay gaps, and meshes that cannot be bounded say so.
fn mesh_builders_are_consistent_and_skin_bounds_ignore_zero_weights() {
    let quad_checks = |mesh: &Mesh| {
        let n = mesh.positions.len();
        assert!(mesh.normals.len() == n && mesh.uv0.len() == n);
        let Indices::U32(idx) = &mesh.indices else {
            panic!("quads index with u32")
        };
        assert!(idx.len() % 3 == 0 && idx.iter().all(|&i| (i as usize) < n));
        for tri in idx.chunks(3) {
            let p = |k: usize| Vec3::from_array(mesh.positions[tri[k] as usize]);
            let face = (p(1) - p(0)).cross(p(2) - p(0));
            let normal = Vec3::from_array(mesh.normals[tri[0] as usize]);
            assert!(
                face.dot(normal) > 0.0,
                "a triangle winds against its normal"
            );
        }
    };
    let plane = Mesh::plane(2.0, 4.0);
    quad_checks(&plane);
    for (p, uv) in plane.positions.iter().zip(&plane.uv0) {
        assert!(
            Vec2::new(p[0] / 2.0 + 0.5, p[2] / 4.0 + 0.5).abs_diff_eq(Vec2::from_array(*uv), 1e-6),
            "plane uv"
        );
    }
    quad_checks(&Mesh::rectangle(2.0, 4.0));

    let mut mesh = Mesh {
        positions: alloc::vec![
            [0.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [4.0, 1.0, 0.0],
            [9.0, 9.0, 9.0]
        ],
        joints: alloc::vec![[0, 1, 0, 0], [1, 2, 0, 0], [2, 0, 0, 0], [7, 0, 0, 0]],
        weights: alloc::vec![
            [0.5, 0.5, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0]
        ],
        indices: Indices::U16(alloc::vec![0, 1, 2, 2, 3, 0]),
        ..Mesh::default()
    };
    assert!(mesh.generate_skin_bounds(&mut crate::mesh::SkinBoundsScratch::default()));
    let boxes: Vec<(u16, Vec3, Vec3)> = mesh
        .skin_bounds
        .iter()
        .map(|b| {
            (
                b.joint,
                Vec3::from(b.aabb.center),
                Vec3::from(b.aabb.half_extents),
            )
        })
        .collect();
    assert_eq!(
        boxes,
        [
            (0, Vec3::ZERO, Vec3::ZERO),
            (1, Vec3::new(1.0, 0.0, 0.0), Vec3::new(1.0, 0.0, 0.0)),
            (2, Vec3::new(4.0, 1.0, 0.0), Vec3::ZERO),
            (7, Vec3::splat(9.0), Vec3::ZERO),
        ]
    );
    mesh.indices = Indices::U16(alloc::vec![0, 1, 4]);
    assert!(
        !mesh.generate_skin_bounds(&mut crate::mesh::SkinBoundsScratch::default())
            && mesh.skin_bounds.is_empty(),
        "an index past the vertices"
    );
    mesh.indices = Indices::U32(alloc::vec![0, 1, 2]);
    mesh.weights.pop();
    assert!(
        !mesh.generate_skin_bounds(&mut crate::mesh::SkinBoundsScratch::default())
            && mesh.skin_bounds.is_empty(),
        "a weight array shorter than the positions"
    );
}

/// Mesh and image data layout invariants (the two helpers above).
#[test]
fn mesh_and_image_layouts_are_consistent() {
    image_byte_len_follows_block_and_mip_rules();
    mesh_builders_are_consistent_and_skin_bounds_ignore_zero_weights();
}

/// A skinned entity's dynamic box is the union of each joint's bind-space box carried by
/// `joint_world * inverse_bindpose[joint]` (the documented palette order, with non-commuting transforms), then
/// re-expressed in the entity's own space; it follows a joint that moves and an entity that moves.
#[test]
fn dynamic_skin_bounds_pose_joint_boxes_by_world_times_inverse_bind() {
    let mut app = App::new();
    app.add_plugins((TaskPoolPlugin, TransformPlugin, ScenePlugin));
    let mesh = {
        let mut m = Mesh {
            positions: alloc::vec![
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0],
                [2.0, 0.0, 0.0],
                [3.0, 2.0, 1.0]
            ],
            joints: alloc::vec![[0, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]],
            weights: alloc::vec![[1.0, 0.0, 0.0, 0.0]; 4],
            indices: Indices::U16(alloc::vec![0, 1, 2, 2, 3, 0]),
            ..Mesh::default()
        };
        assert!(m.generate_skin_bounds(&mut crate::mesh::SkinBoundsScratch::default()));
        m
    };
    let bind_boxes = [
        (Vec3::ZERO, Vec3::ONE),
        (Vec3::new(2.0, 0.0, 0.0), Vec3::new(3.0, 2.0, 1.0)),
    ];
    let inverse_bind = alloc::vec![
        Mat4::from_rotation_z(0.4) * Mat4::from_translation(Vec3::new(-1.0, 0.0, 0.5)),
        Mat4::from_translation(Vec3::new(0.0, 2.0, 0.0)) * Mat4::from_rotation_x(-0.7),
    ];
    let mesh = app.world_mut().resource_mut::<Assets<Mesh>>().add(mesh);
    let bindposes = app
        .world_mut()
        .resource_mut::<Assets<SkinnedMeshInverseBindposes>>()
        .add(SkinnedMeshInverseBindposes::from(inverse_bind.clone()));
    let mut joint_world = [
        Mat4::from_translation(Vec3::new(4.0, 1.0, -2.0)) * Mat4::from_rotation_y(0.9),
        Mat4::from_rotation_z(-0.5) * Mat4::from_translation(Vec3::new(0.0, 3.0, 1.0)),
    ];
    let joints: Vec<Entity> = joint_world
        .iter()
        .map(|m| app.world_mut().spawn(GlobalTransform::from(*m)).id())
        .collect();
    let entity_transform =
        Transform::from_xyz(5.0, -1.0, 2.0).with_rotation(Quat::from_rotation_x(0.3));
    let entity = app
        .world_mut()
        .spawn((
            Mesh3d(mesh),
            SkinnedMesh {
                inverse_bindposes: bindposes,
                joints: joints.clone(),
            },
            DynamicSkinnedMeshBounds,
            entity_transform,
        ))
        .id();

    // The box corner `corner` (bit k set: `on`'s axis k, else `off`'s).
    let pick = |corner: u32, on: Vec3, off: Vec3| {
        Vec3::new(
            if corner & 1 != 0 { on.x } else { off.x },
            if corner & 2 != 0 { on.y } else { off.y },
            if corner & 4 != 0 { on.z } else { off.z },
        )
    };
    let expected = |joint_world: &[Mat4; 2], entity_world: Mat4| {
        let (mut lo, mut hi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for (j, &(min, max)) in bind_boxes.iter().enumerate() {
            for corner in 0..8u32 {
                let c = pick(corner, max, min);
                let w = (joint_world[j] * inverse_bind[j]).transform_point3(c);
                (lo, hi) = (lo.min(w), hi.max(w));
            }
        }
        // The world box, then the box of its corners in the entity's space.
        let to_local = entity_world.inverse();
        let (mut llo, mut lhi) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
        for corner in 0..8u32 {
            let c = pick(corner, hi, lo);
            let l = to_local.transform_point3(c);
            (llo, lhi) = (llo.min(l), lhi.max(l));
        }
        (llo, lhi)
    };
    let check = |app: &App, joint_world: &[Mat4; 2], entity_world: Mat4, what: &str| {
        let aabb = *app
            .world()
            .get::<Aabb>(entity)
            .expect("the entity has a box");
        let (lo, hi) = expected(joint_world, entity_world);
        assert!(
            Vec3::from(aabb.min()).abs_diff_eq(lo, 1e-3)
                && Vec3::from(aabb.max()).abs_diff_eq(hi, 1e-3),
            "{what}: box {:?}..{:?} instead of {lo:?}..{hi:?}",
            aabb.min(),
            aabb.max()
        );
    };
    app.update();
    app.update();
    check(
        &app,
        &joint_world,
        entity_transform.to_matrix(),
        "first pose",
    );

    joint_world[1] = Mat4::from_translation(Vec3::new(6.0, -2.0, 1.0)) * Mat4::from_rotation_y(2.0);
    *app.world_mut()
        .get_mut::<GlobalTransform>(joints[1])
        .unwrap() = GlobalTransform::from(joint_world[1]);
    app.update();
    check(
        &app,
        &joint_world,
        entity_transform.to_matrix(),
        "after a joint moved",
    );

    let moved = Transform::from_xyz(-3.0, 2.0, 0.0).with_rotation(Quat::from_rotation_z(1.1));
    *app.world_mut().get_mut::<Transform>(entity).unwrap() = moved;
    app.update();
    check(
        &app,
        &joint_world,
        moved.to_matrix(),
        "after the entity moved",
    );
}
