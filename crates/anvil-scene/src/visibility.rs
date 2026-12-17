//! Who is shown, and the boxes that cull it.
//!
//! [`Visibility`] is what the game sets; [`InheritedVisibility`] is what it resolves to through `ChildOf`
//! (`Inherited` takes the parent's, a root is visible). The gfx drawers cull every draw themselves (against
//! their own views' frusta, each from the entity's [`Aabb`]), so there is no per-view
//! visible-entity list. [`ViewVisibility`] is an opt-in: only entities that carry it are tested against the
//! active cameras, once a frame, for systems that skip work on what nobody saw last frame.
//!
//! [`RenderLayers`] is a 32-bit mask: cameras and drawables meet where their masks share a layer; no mask is
//! layer 0. [`NoFrustumCulling`] / [`NoAutoAabb`] keep `calculate_bounds` away from an entity whose box the
//! game manages (or that must never be culled).

use anvil_platform::vec::Vec;

use anvil_ecs::batching::BatchingStrategy;
use anvil_ecs::prelude::*;

use crate::camera::Camera;
use crate::mesh::{Mesh3d, MeshAabbs};
use crate::primitives::{Aabb, Frustum};
use crate::skin::SkinnedMesh;
use crate::transform::GlobalTransform;

/// The system sets of the visibility pass in `PostUpdate`, in this order: `UpdateFrusta`,
/// `CalculateBounds`, `VisibilityPropagate` (all after transform propagation), then `CheckVisibility`.
#[derive(Clone, Eq, Hash, PartialEq)]
pub enum VisibilitySystems {
    UpdateFrusta,
    CalculateBounds,
    VisibilityPropagate,
    CheckVisibility,
}
anvil_ecs::system_sets!(VisibilitySystems {
    UpdateFrusta,
    CalculateBounds,
    VisibilityPropagate,
    CheckVisibility
});

#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub enum Visibility {
    /// Visible when the parent is (a root is visible).
    #[default]
    Inherited,
    Hidden,
    Visible,
}
impl anvil_ecs::component::Component for Visibility {
    const HAS_SUMMARY_TICK: bool = true;
    fn register_required_components(
        _requiree: anvil_ecs::component::ComponentId,
        r: &mut anvil_ecs::component::RequiredComponentsRegistrator,
    ) {
        r.register_required::<InheritedVisibility>(
            <InheritedVisibility as ::core::default::Default>::default,
        );
    }
}

/// [`Visibility`] resolved through the hierarchy; read it, never write it.
#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub struct InheritedVisibility(bool);
impl anvil_ecs::component::Component for InheritedVisibility {
    const HAS_SUMMARY_TICK: bool = true;
}

impl InheritedVisibility {
    pub fn get(self) -> bool {
        self.0
    }
}

/// Whether an active camera's frustum and layers reached the entity at the last [`VisibilitySystems::CheckVisibility`].
/// Not required by anything: add it to the entities that want it.
#[derive(Clone, Copy, Default, Eq, PartialEq)]
pub struct ViewVisibility(bool);
anvil_ecs::components!(ViewVisibility);

impl ViewVisibility {
    pub fn get(self) -> bool {
        self.0
    }
}

/// The entity is never culled and gets no automatic [`Aabb`].
#[derive(Clone, Copy, Default)]
pub struct NoFrustumCulling;
impl anvil_ecs::component::Component for NoFrustumCulling {
    const HAS_SUMMARY_TICK: bool = true;
}

/// The entity's [`Aabb`] is the game's own: `calculate_bounds` neither adds nor refreshes it.
#[derive(Clone, Copy, Default)]
pub struct NoAutoAabb;
anvil_ecs::components!(NoAutoAabb);

/// A 32-bit layer mask (module doc).
#[derive(Clone, Copy, Eq, PartialEq)]
pub struct RenderLayers(u32);
impl anvil_ecs::component::Component for RenderLayers {
    const HAS_SUMMARY_TICK: bool = true;
}

impl Default for RenderLayers {
    fn default() -> Self {
        Self::layer(0)
    }
}

impl RenderLayers {
    pub const fn layer(layer: usize) -> Self {
        assert!(layer < 32);
        Self(1 << layer)
    }

    pub const fn with(self, layer: usize) -> Self {
        Self(self.0 | Self::layer(layer).0)
    }

    pub const fn without(self, layer: usize) -> Self {
        Self(self.0 & !Self::layer(layer).0)
    }

    pub const fn intersects(&self, other: &Self) -> bool {
        self.0 & other.0 != 0
    }
}

/// Marks a box [`calculate_bounds`] derived from the mesh asset (and so keeps current); an authored box lacks it.
pub(crate) struct AutoAabb;
anvil_ecs::components!(AutoAabb);

/// Adds the [`Aabb`] of every mesh entity that has none, and refreshes it when the entity's mesh handle changes
/// or its mesh asset was edited ([`Assets::get_mut`](crate::assets::Assets::get_mut); a skinned entity keeps its own box: see [`crate::skin`]).
/// Boxes come from the [`MeshAabbs`] cache, one computation per asset revision.
pub(crate) fn calculate_bounds(
    mut commands: Commands,
    cache: Res<MeshAabbs>,
    missing: Query<
        (Entity, &Mesh3d),
        (
            Without<Aabb>,
            Without<NoFrustumCulling>,
            Without<NoAutoAabb>,
        ),
    >,
    mut stale: ParamSet<(
        Query<
            (Entity, &Mesh3d, &mut Aabb),
            (
                Changed<Mesh3d>,
                With<AutoAabb>,
                Without<NoFrustumCulling>,
                Without<NoAutoAabb>,
                Without<SkinnedMesh>,
            ),
        >,
        Query<
            (Entity, Ref<Mesh3d>, &mut Aabb),
            (
                With<AutoAabb>,
                Without<NoFrustumCulling>,
                Without<NoAutoAabb>,
                Without<SkinnedMesh>,
            ),
        >,
    )>,
) {
    for (entity, mesh) in &missing {
        if let Some(aabb) = cache.get(mesh.0.id()) {
            commands.entity(entity).try_insert((aabb, AutoAabb));
        }
    }
    for (entity, mesh, mut old) in &mut stale.p0() {
        match cache.get(mesh.0.id()) {
            Some(aabb) => {
                old.set_if_neq(aabb);
            }
            None => {
                commands.entity(entity).try_remove::<(Aabb, AutoAabb)>();
            }
        }
    }
    if !cache.has_changes() {
        return;
    }
    for (entity, mesh, mut old) in &mut stale.p1() {
        if mesh.is_changed() || !cache.changed(mesh.0.id()) {
            continue;
        }
        match cache.get(mesh.0.id()) {
            Some(aabb) => {
                old.set_if_neq(aabb);
            }
            None => {
                commands.entity(entity).try_remove::<(Aabb, AutoAabb)>();
            }
        }
    }
}

/// Resolves [`InheritedVisibility`] where [`Visibility`] or the parent changed, down to the descendants.
pub(crate) fn propagate_visibility(
    changed: Query<
        (Entity, Ref<Visibility>, Option<&ChildOf>),
        (
            With<InheritedVisibility>,
            Or<(Changed<Visibility>, Changed<ChildOf>)>,
        ),
    >,
    mut resolved: Query<(&Visibility, &mut InheritedVisibility)>,
    children: Query<&Children>,
    parents: Query<&ChildOf>,
    mut orphaned: RemovedComponents<ChildOf>,
    mut lost_visibility: RemovedComponents<Visibility>,
) {
    for (entity, visibility, parent) in &changed {
        let visible = match *visibility {
            Visibility::Visible => true,
            Visibility::Hidden => false,
            Visibility::Inherited => parent
                .and_then(|p| resolved.get(p.parent()).ok())
                .is_none_or(|(_, inherited)| inherited.get()),
        };
        set_and_descend(
            visible,
            visibility.is_added(),
            entity,
            &mut resolved,
            &children,
        );
    }
    for entity in orphaned.read() {
        if parents.contains(entity) {
            continue;
        }
        let Ok((visibility, _)) = resolved.get(entity) else {
            continue;
        };
        let visible = *visibility != Visibility::Hidden;
        set_and_descend(visible, false, entity, &mut resolved, &children);
    }
    for entity in lost_visibility.read() {
        if resolved.contains(entity) {
            continue;
        }
        for &child in children.get(entity).into_iter().flatten() {
            let Ok((visibility, _)) = resolved.get(child) else {
                continue;
            };
            let visible = *visibility != Visibility::Hidden;
            set_and_descend(visible, false, child, &mut resolved, &children);
        }
    }
}

fn set_and_descend(
    visible: bool,
    force_children: bool,
    entity: Entity,
    resolved: &mut Query<(&Visibility, &mut InheritedVisibility)>,
    children: &Query<&Children>,
) {
    let Ok((_, mut inherited)) = resolved.get_mut(entity) else {
        return;
    };
    if inherited.get() == visible {
        if !force_children {
            return;
        }
    } else {
        inherited.0 = visible;
    }
    for &child in children.get(entity).into_iter().flatten() {
        let Ok((visibility, _)) = resolved.get(child) else {
            continue;
        };
        let visible = match visibility {
            Visibility::Visible => true,
            Visibility::Hidden => false,
            Visibility::Inherited => visible,
        };
        set_and_descend(visible, false, child, resolved, children);
    }
}

/// An active camera as [`check_view_visibility`] tests against it, gathered once per run.
pub(crate) struct View {
    layers: RenderLayers,
    frustum: Frustum,
}

/// Sets [`ViewVisibility`]: the entity is inherited-visible and some active camera shares a layer and, unless
/// the entity is unculled or has no box, sees the box inside its frustum (near plane included, far not).
pub(crate) fn check_view_visibility(
    cameras: Query<(&Camera, &Frustum, Option<&RenderLayers>)>,
    mut seen: Query<(
        &InheritedVisibility,
        &mut ViewVisibility,
        Option<&RenderLayers>,
        Option<&Aabb>,
        &GlobalTransform,
        Has<NoFrustumCulling>,
    )>,
    mut views: Local<Vec<View>>,
) {
    views.clear();
    views.extend(cameras.iter().filter(|(camera, ..)| camera.is_active).map(
        |(_, frustum, layers)| View {
            layers: layers.copied().unwrap_or_default(),
            frustum: *frustum,
        },
    ));
    let views = &views[..];
    seen.par_iter_mut()
        .batching_strategy(BatchingStrategy::new().min_batch_size(1024))
        .for_each(|(inherited, mut view, layers, aabb, gt, unculled)| {
            let layers = layers.copied().unwrap_or_default();
            let affine = gt.affine();
            let visible = inherited.get()
                && views.iter().any(|view| {
                    view.layers.intersects(&layers)
                        && (unculled
                            || aabb.is_none_or(|aabb| {
                                view.frustum.intersects_obb(aabb, &affine, true, false)
                            }))
                });
            view.set_if_neq(ViewVisibility(visible));
        });
}
