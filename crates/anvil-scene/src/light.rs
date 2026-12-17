//! Light data. The deferred renderer reads these components as plain data (its own light buffer and shadow
//! maps), so a light is only colour, strength and reach; whether it shadows is the renderer's business.

use crate::color::Color;

use crate::transform::Transform;
use crate::visibility::Visibility;

#[derive(Clone, Copy, PartialEq)]
pub struct PointLight {
    pub color: Color,
    pub intensity: f32,
    pub range: f32,
}
impl anvil_ecs::component::Component for PointLight {
    fn register_required_components(
        _requiree: anvil_ecs::component::ComponentId,
        r: &mut anvil_ecs::component::RequiredComponentsRegistrator,
    ) {
        r.register_required::<Transform>(<Transform as ::core::default::Default>::default);
        r.register_required::<Visibility>(<Visibility as ::core::default::Default>::default);
    }
}

impl Default for PointLight {
    fn default() -> Self {
        Self {
            color: Color::WHITE,
            intensity: 1_000_000.0,
            range: 20.0,
        }
    }
}

/// The sun: shining along its entity's −Z.
#[derive(Clone, Copy, PartialEq)]
pub struct DirectionalLight {
    pub color: Color,
    pub illuminance: f32,
}
impl anvil_ecs::component::Component for DirectionalLight {
    fn register_required_components(
        _requiree: anvil_ecs::component::ComponentId,
        r: &mut anvil_ecs::component::RequiredComponentsRegistrator,
    ) {
        r.register_required::<Transform>(<Transform as ::core::default::Default>::default);
        r.register_required::<Visibility>(<Visibility as ::core::default::Default>::default);
    }
}

impl Default for DirectionalLight {
    fn default() -> Self {
        Self {
            color: Color::WHITE,
            illuminance: 10_000.0,
        }
    }
}

/// The mesh is left out of the shadow maps.
#[derive(Clone, Copy, Default)]
pub struct NotShadowCaster;
impl anvil_ecs::component::Component for NotShadowCaster {
    const HAS_SUMMARY_TICK: bool = true;
}
