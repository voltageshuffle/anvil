//! Skinning data: the joint list a skinned mesh entity follows and the bind-pose inverses it blends with.
//!
//! [`SkinnedMesh`] lists one joint entity per palette slot; the palette of joint `j` is
//! `joint_world × inverse_bindposes[j]` (the gfx drawers build it). A skinned entity keeps the [`Aabb`] it
//! was spawned with; [`DynamicSkinnedMeshBounds`] opts it into a box re-derived every frame from the mesh's
//! per-joint bounds ([`Mesh::skin_bounds`]) and the joints' world transforms.

use alloc::boxed::Box;
use alloc::vec::Vec;

use crate::math::{Affine3A, Mat4, Vec3A};
use anvil_ecs::batching::BatchingStrategy;
use anvil_ecs::prelude::*;

use crate::assets::{AssetId, Assets, Handle};
use crate::mesh::{Mesh, Mesh3d, MeshAabbs};
use crate::primitives::Aabb;
use crate::transform::GlobalTransform;
use anvil_platform::collections::HashSet;

/// The joints a skinned mesh entity follows.
#[derive(Component, Clone, Debug)]
pub struct SkinnedMesh {
    pub inverse_bindposes: Handle<SkinnedMeshInverseBindposes>,
    pub joints: Vec<Entity>,
}

/// The inverse bind pose of each joint: joint space ← bind (mesh) space. Derefs to the matrices; the same poses
/// as affines ([`Self::affines`]) are baked once for the dynamic bounds.
#[derive(Debug)]
pub struct SkinnedMeshInverseBindposes {
    matrices: Box<[Mat4]>,
    affines: Box<[Affine3A]>,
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
            matrices: value.into_boxed_slice(),
            affines,
        }
    }
}

/// Marks a skinned entity whose [`Aabb`] follows the pose (module doc).
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct DynamicSkinnedMeshBounds;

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
/// the mesh or bind-pose asset, a contributing joint's world transform, or the loss of its own); an entity
/// whose mesh, bind poses or joints are not all there keeps its box.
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
    joints: Query<Ref<GlobalTransform>>,
    mut removed_world: RemovedComponents<GlobalTransform>,
    mut removed: Local<HashSet<Entity>>,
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
                let dirty = aabb.is_added()
                    || mesh3d.is_changed()
                    || skin.is_changed()
                    || dynamic.is_changed()
                    || world_from_entity.as_ref().is_some_and(|gt| gt.is_changed())
                    || (!removed.is_empty() && removed.contains(&entity))
                    || mesh_changes.changed(mesh3d.0.id())
                    || (!edited_bindposes.is_empty()
                        && edited_bindposes.contains(&skin.inverse_bindposes.id()));
                if !dirty
                    && !mesh.skin_bounds.iter().any(|bounds| {
                        skin.joints
                            .get(usize::from(bounds.joint))
                            .and_then(|&joint| joints.get(joint).ok())
                            .is_some_and(|joint| joint.is_changed())
                    })
                {
                    return;
                }
                let mut lo = Vec3A::MAX;
                let mut hi = Vec3A::MIN;
                for bounds in &mesh.skin_bounds {
                    let slot = usize::from(bounds.joint);
                    let (Some(&joint), Some(ib)) = (skin.joints.get(slot), ibp.get(slot)) else {
                        return;
                    };
                    let Ok(joint) = joints.get(joint) else {
                        return;
                    };
                    let world = transformed(&bounds.aabb, &(joint.affine() * *ib));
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
