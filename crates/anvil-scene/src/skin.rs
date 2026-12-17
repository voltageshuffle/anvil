//! Skinning data: the joint transforms a skinned mesh entity follows and the bind-pose inverses it blends with.
//!
//! A skeleton is its root entity carrying [`JointPoses`] (world-space, index = joint index); joints are not
//! entities. [`SkinnedMesh`] names that root; joint `j`'s palette entry is `poses[j] × inverse_bindposes[j]`. A
//! skinned entity keeps its spawn [`Aabb`] unless [`DynamicSkinnedMeshBounds`] re-derives it from
//! [`Mesh::skin_bounds`] and the poses whenever they change.

use anvil_platform::vec::Vec;

use crate::math::{Affine3A, Mat4, Vec3A};
use anvil_ecs::batching::BatchingStrategy;
use anvil_ecs::prelude::*;

use crate::assets::{AssetId, Assets, Handle};
use crate::mesh::{Mesh, Mesh3d, MeshAabbs};
use crate::primitives::Aabb;
use crate::transform::GlobalTransform;
use anvil_platform::collections::HashSet;

/// World-space joint transforms of a skeleton, on its root entity; index = joint index.
pub struct JointPoses(pub Vec<Affine3A>);
anvil_ecs::components!(JointPoses);

/// The skeleton a skinned mesh entity follows: `skeleton` is the root entity holding its [`JointPoses`].
#[derive(Clone)]
pub struct SkinnedMesh {
    pub inverse_bindposes: Handle<SkinnedMeshInverseBindposes>,
    pub skeleton: Entity,
}
anvil_ecs::components!(SkinnedMesh);

/// The inverse bind pose of each joint: joint space ← bind (mesh) space. Derefs to the matrices; the same poses
/// as affines ([`Self::affines`]) are baked once for the dynamic bounds.
pub struct SkinnedMeshInverseBindposes {
    matrices: Vec<Mat4>,
    affines: Vec<Affine3A>,
}

impl SkinnedMeshInverseBindposes {
    /// The inverse bind poses as affines (`Affine3A::from_mat4` of each matrix).
    #[inline]
    pub fn affines(&self) -> &[Affine3A] {
        &self.affines
    }
}

impl core::ops::Deref for SkinnedMeshInverseBindposes {
    type Target = [Mat4];
    #[inline]
    fn deref(&self) -> &[Mat4] {
        &self.matrices
    }
}

impl From<Vec<Mat4>> for SkinnedMeshInverseBindposes {
    fn from(value: Vec<Mat4>) -> Self {
        let affines = value.iter().map(|&m| Affine3A::from_mat4(m)).collect();
        Self {
            matrices: value,
            affines,
        }
    }
}

/// Marks a skinned entity whose [`Aabb`] follows the pose (module doc).
#[derive(Clone, Copy, Default)]
pub struct DynamicSkinnedMeshBounds;
anvil_ecs::components!(DynamicSkinnedMeshBounds);

/// `aabb` carried by `transform`: the box of its transformed corners.
fn transformed(aabb: &Aabb, transform: &Affine3A) -> Aabb {
    let h = aabb.half_extents;
    let m = &transform.matrix3;
    Aabb {
        center: transform.transform_point3a(aabb.center),
        half_extents: m.z_axis.abs().mul_add(
            Vec3A::splat(h.z),
            m.y_axis
                .abs()
                .mul_add(Vec3A::splat(h.y), m.x_axis.abs() * Vec3A::splat(h.x)),
        ),
    }
}

/// Re-derives the [`Aabb`] of every [`DynamicSkinnedMeshBounds`] entity whose inputs changed (its components,
/// the mesh or bind-pose asset, its skeleton's [`JointPoses`], or the loss of its own world transform); an entity
/// whose mesh, bind poses or skeleton poses are not all there keeps its box.
pub(crate) fn update_skinned_bounds(
    bindposes: Res<Assets<SkinnedMeshInverseBindposes>>,
    meshes: Res<Assets<Mesh>>,
    mesh_changes: Res<MeshAabbs>,
    mut skinned: Query<(
        Entity,
        &mut Aabb,
        Ref<Mesh3d>,
        Ref<SkinnedMesh>,
        Ref<DynamicSkinnedMeshBounds>,
        Option<Ref<GlobalTransform>>,
    )>,
    skeletons: Query<Ref<JointPoses>>,
    mut removed_world: RemovedComponents<GlobalTransform>,
    mut removed: Local<anvil_platform::collections::IdSet<Entity>>,
    mut edited_bindposes: Local<HashSet<AssetId<SkinnedMeshInverseBindposes>>>,
) {
    removed.clear();
    removed.extend(removed_world.read());
    edited_bindposes.clear();
    edited_bindposes.extend(bindposes.events().iter().map(|event| event.id()));
    let (removed, edited_bindposes) = (&*removed, &*edited_bindposes);
    skinned
        .par_iter_mut()
        .batching_strategy(BatchingStrategy::new().min_batch_size(32))
        .for_each(
            |(entity, mut aabb, mesh3d, skin, dynamic, world_from_entity)| {
                let (Some(mesh), Some(ibp)) = (
                    meshes.get(&mesh3d.0),
                    bindposes.get(&skin.inverse_bindposes).map(|b| b.affines()),
                ) else {
                    return;
                };
                let Ok(poses) = skeletons.get(skin.skeleton) else {
                    return;
                };
                let dirty = aabb.is_added()
                    || poses.is_changed()
                    || mesh3d.is_changed()
                    || skin.is_changed()
                    || dynamic.is_changed()
                    || world_from_entity.as_ref().is_some_and(|gt| gt.is_changed())
                    || (!removed.is_empty() && removed.contains(&entity))
                    || mesh_changes.changed(mesh3d.0.id())
                    || (!edited_bindposes.is_empty()
                        && edited_bindposes.contains(&skin.inverse_bindposes.id()));
                if !dirty {
                    return;
                }
                let mut lo = Vec3A::MAX;
                let mut hi = Vec3A::MIN;
                for bounds in &mesh.skin_bounds {
                    let slot = usize::from(bounds.joint);
                    let (Some(joint), Some(ib)) = (poses.0.get(slot), ibp.get(slot)) else {
                        return;
                    };
                    let world = transformed(&bounds.aabb, &(*joint * *ib));
                    lo = lo.min(world.min());
                    hi = hi.max(world.max());
                }
                if lo.any_gt(hi) {
                    return;
                }
                let world = Aabb {
                    center: (lo + hi) * 0.5,
                    half_extents: (hi - lo) * 0.5,
                };
                aabb.set_if_neq(match world_from_entity {
                    Some(gt) => transformed(&world, &gt.affine().inverse()),
                    None => world,
                });
            },
        );
}
