use anvil_platform::vec::Vec;

use crate::math::Affine3A;
use anvil_appcore::{App, Plugin, PostStartup, PostUpdate};
use anvil_ecs::batching::BatchingStrategy;
use anvil_ecs::prelude::*;
use anvil_platform::sync::PerThread;

use super::{GlobalTransform, StaticTransform, Transform};

#[derive(Clone, Eq, Hash, PartialEq)]
pub enum TransformSystems {
    Propagate,
}
anvil_ecs::system_sets!(TransformSystems { Propagate });

/// Runs the propagation in `PostStartup` (the first frame starts placed) and `PostUpdate`, in
/// [`TransformSystems::Propagate`].
#[derive(Default)]
pub struct TransformPlugin;

impl Plugin for TransformPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(PostStartup, propagate.in_set(TransformSystems::Propagate))
            .add_systems(PostUpdate, propagate.in_set(TransformSystems::Propagate));
    }
}

type Nodes<'w, 's> = Query<
    'w,
    's,
    (
        Ref<'static, Transform>,
        &'static mut GlobalTransform,
        Option<Ref<'static, ChildOf>>,
        Has<StaticTransform>,
    ),
>;

/// Places every entity whose [`Transform`] or `ChildOf` changed since the last run, and what hangs below it.
///
/// One parallel scan finds the changed entities (plus those that lost their `ChildOf`). Each is placed from its
/// parent's current [`GlobalTransform`] (a root from its own [`Transform`]) and its whole subtree after it, unless
/// an ancestor changed too: that ancestor's subtree pass covers it. An entity below an ancestor without a
/// [`Transform`] or [`GlobalTransform`] is never placed. Entities that did not change and have no changed
/// ancestor cost nothing beyond the scan, so a level's static scenery under one root is not visited; entities
/// marked [`StaticTransform`] are not in the scan at all.
fn propagate(
    scan: Query<
        Entity,
        (
            With<Transform>,
            Without<StaticTransform>,
            Or<(Changed<Transform>, Changed<ChildOf>)>,
        ),
    >,
    mut orphaned: RemovedComponents<ChildOf>,
    mut nodes: Nodes,
    children: Query<&Children>,
    mut dirty: Local<Vec<Entity>>,
    mut found: Local<PerThread<Vec<Entity>>>,
    mut removed_roots: Local<anvil_platform::collections::IdSet<Entity>>,
) {
    dirty.clear();
    let shared = &*found;
    scan.par_iter()
        .batching_strategy(BatchingStrategy::new().min_batch_size(8192))
        // SAFETY: the accumulator is created inside a task and used only by that task's synchronous fold, never
        // across an await or return; no callback reenters the slot; merging below happens after the scope joins.
        .for_each_init(
            || unsafe { shared.get_or_init_ptr(Vec::new) },
            |local, entity| unsafe { (**local).push(entity) },
        );
    for local in found.iter_mut() {
        dirty.extend_from_slice(local);
        local.clear();
    }
    removed_roots.clear();
    for entity in orphaned.read() {
        if nodes
            .get(entity)
            .is_ok_and(|(_, _, parent, fixed)| parent.is_none() && !fixed)
            && removed_roots.insert(entity)
            && !scan.contains(entity)
        {
            dirty.push(entity);
        }
    }
    for &entity in dirty.iter() {
        place(&mut nodes, &children, entity, &removed_roots);
    }
}

/// Places `entity` if it is the topmost changed entity of its chain, then everything below it.
fn place(
    nodes: &mut Nodes,
    children: &Query<&Children>,
    entity: Entity,
    removed_roots: &anvil_platform::collections::IdSet<Entity>,
) {
    let Ok((transform, mut global, parent, _)) = nodes.get_mut(entity) else {
        return;
    };
    let parent = match parent {
        Some(parent) => parent.parent(),
        None => {
            let world = transform.compute_affine();
            global.set_if_neq(GlobalTransform::from(world));
            descend(nodes, children, entity, world);
            return;
        }
    };
    let Some(above) = settled_world(nodes, parent, removed_roots) else {
        return;
    };
    let Ok((transform, mut global, _, _)) = nodes.get_mut(entity) else {
        return;
    };
    let world = above * transform.compute_affine();
    global.set_if_neq(GlobalTransform::from(world));
    descend(nodes, children, entity, world);
}

/// The world transform of `parent`, if it is up to date: the chain from it to its root has [`Transform`]s and
/// [`GlobalTransform`]s all through and nothing in it changed (a changed link, or a root that lost its `ChildOf`,
/// is placed by its own entry, which places the whole subtree under it). A [`StaticTransform`] link's own changes
/// do not count, but the chain above it is still checked: a moving ancestor places the subtree through it.
fn settled_world(
    nodes: &Nodes,
    parent: Entity,
    removed_roots: &anvil_platform::collections::IdSet<Entity>,
) -> Option<Affine3A> {
    let mut world = None;
    let mut link = parent;
    loop {
        let (transform, global, up, fixed) = nodes.get(link).ok()?;
        if world.is_none() {
            world = Some(global.affine());
        }
        if !removed_roots.is_empty() && removed_roots.contains(&link) {
            return None;
        }
        if !fixed && (transform.is_changed() || up.as_ref().is_some_and(|up| up.is_changed())) {
            return None;
        }
        match up {
            Some(up) => link = up.parent(),
            None => return world,
        }
    }
}

/// Recomputes the [`GlobalTransform`] of every descendant of `entity` that has a [`Transform`], from `world`.
/// Children without a [`Transform`] (posed by a system) are left alone, with their subtrees.
fn descend(nodes: &mut Nodes, children: &Query<&Children>, entity: Entity, world: Affine3A) {
    let Ok(kids) = children.get(entity) else {
        return;
    };
    let kids: &[Entity] = kids;
    for &kid in kids {
        let Ok((transform, mut global, _, _)) = nodes.get_mut(kid) else {
            continue;
        };
        let world = world * transform.compute_affine();
        global.set_if_neq(GlobalTransform::from(world));
        descend(nodes, children, kid, world);
    }
}
