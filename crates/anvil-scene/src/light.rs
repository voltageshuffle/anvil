//! Light data. The deferred renderer reads these components as plain data (its own light buffer and shadow
//! maps), so a light is only colour, strength and reach; whether it shadows is the renderer's business.

use crate::color::Color;
use anvil_ecs::component::Component;

use crate::transform::Transform;
use crate::visibility::Visibility;

#[derive(Component, Clone, Copy, Debug, PartialEq)]
#[require(Transform, Visibility)]
pub struct PointLight {
    pub color: Color,
    pub intensity: f32,
    pub range: f32,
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
#[derive(Component, Clone, Copy, Debug, PartialEq)]
#[require(Transform, Visibility)]
pub struct DirectionalLight {
    pub color: Color,
    pub illuminance: f32,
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
#[derive(Component, Clone, Copy, Debug, Default)]
#[component(summary_tick)]
pub struct NotShadowCaster;
