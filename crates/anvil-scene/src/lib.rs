//! Scene data: asset containers ([`assets`]), transforms ([`transform`]), meshes ([`mesh`]), images ([`image`]),
//! cameras ([`camera`]), lights ([`light`]), skinning ([`skin`]), visibility and culling volumes ([`visibility`],
//! [`primitives`]), plus the maths and colour types every crate shares ([`math`], [`color`]).
//!
//! Assumes: one fixed vertex layout and triangle lists, 2D / array / cube textures with a linear
//! sampler, one reverse-Z perspective camera, point lights as data. Each module's doc states its assumptions.
//! [`ScenePlugin`] registers the assets and the systems that keep the derived components current; everything a
//! drawer needs to cull itself (frusta, boxes, visibility) is a plain component. It depends only on the
//! ECS stack and `anvil-platform`.
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

pub mod assets;
pub mod camera;
pub mod color;
pub mod image;
pub mod light;
pub mod math;
pub mod mesh;
pub mod primitives;
pub mod skin;
pub mod transform;
pub mod visibility;
pub mod window;

use anvil_appcore::{App, Plugin, PostUpdate, PreUpdate};
use anvil_ecs::schedule::IntoScheduleConfigs;

use crate::assets::{AssetApp, AssetFlushSystems, Tracking};
use crate::image::Image;
use crate::mesh::{Mesh, MeshAabbs};
use crate::skin::SkinnedMeshInverseBindposes;
use crate::transform::TransformSystems;
use crate::visibility::VisibilitySystems;

pub mod prelude {
    pub use crate::assets::{Asset, AssetApp, AssetEvent, AssetId, Assets, Handle, WeakHandle};
    pub use crate::camera::{Camera, Projection, ScreenProjection};
    pub use crate::image::Image;
    pub use crate::light::{DirectionalLight, PointLight};
    pub use crate::mesh::{Mesh, Mesh3d};
    pub use crate::visibility::{InheritedVisibility, ViewVisibility, Visibility};
}

/// The scene's assets and derived components. [`TransformPlugin`](crate::transform::TransformPlugin) is its own plugin
/// (the headless harness adds it alone).
///
/// `PreUpdate`: the window cameras' target and projection. `PostUpdate` after transform propagation, in
/// [`VisibilitySystems`] order: camera frusta, mesh / skinned bounds, inherited visibility, view visibility.
pub struct ScenePlugin;

impl Plugin for ScenePlugin {
    fn build(&self, app: &mut App) {
        use VisibilitySystems::{
            CalculateBounds, CheckVisibility, UpdateFrusta, VisibilityPropagate,
        };
        app.init_assets_tracked::<Mesh>(Tracking::All)
            .init_assets_tracked::<Image>(Tracking::All)
            .init_assets_tracked::<SkinnedMeshInverseBindposes>(Tracking::All)
            .init_resource::<MeshAabbs>()
            .configure_sets(
                PostUpdate,
                (UpdateFrusta, VisibilityPropagate)
                    .before(CheckVisibility)
                    .after(TransformSystems::Propagate),
            )
            .configure_sets(
                PostUpdate,
                CalculateBounds
                    .before(CheckVisibility)
                    .after(TransformSystems::Propagate)
                    .after(AssetFlushSystems),
            )
            .add_systems(PreUpdate, camera::update_window_cameras)
            .add_systems(
                PostUpdate,
                (
                    camera::update_frusta.in_set(UpdateFrusta),
                    (
                        mesh::refresh_mesh_aabbs,
                        visibility::calculate_bounds,
                        skin::update_skinned_bounds,
                    )
                        .chain()
                        .in_set(CalculateBounds),
                    visibility::propagate_visibility.in_set(VisibilityPropagate),
                    visibility::check_view_visibility.in_set(CheckVisibility),
                ),
            );
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
anvil_platform::test_entry!();
