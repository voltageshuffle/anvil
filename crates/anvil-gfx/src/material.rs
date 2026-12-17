//! [`MeshMaterial3d`], the component that points a mesh at its material asset. There is no
//! `Material` trait: the bound is just `Asset`, and each drawer owns its shaders and material records.

use anvil_ecs::component::Component;
use anvil_scene::assets::{Asset, Handle};

#[derive(Clone)]
pub struct MeshMaterial3d<M: Asset>(pub Handle<M>);

impl<M: Asset> Component for MeshMaterial3d<M> {
    const HAS_SUMMARY_TICK: bool = true;
}

impl<M: Asset> core::ops::Deref for MeshMaterial3d<M> {
    type Target = Handle<M>;
    #[inline]
    fn deref(&self) -> &Handle<M> {
        &self.0
    }
}

impl<M: Asset> core::ops::DerefMut for MeshMaterial3d<M> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Handle<M> {
        &mut self.0
    }
}
