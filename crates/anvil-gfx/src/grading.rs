//! The doll light-rig carrier: a per-camera grading component the offscreen drawer packs into the
//! view uniform (`gfx/view.rs`'s `ColorGradingUniform::from_parts`).
//!
//! The rig rides in the sections (gain = light colour, lift = sky, gamma = ground, contrast = direction to the light);
//! `global.exposure` marks the doll views.

use anvil_ecs::component::Component;
use core::ops::Range;

#[derive(Component, Debug, Default, Clone, PartialEq)]
pub struct ColorGrading {
    pub global: ColorGradingGlobal,
    pub shadows: ColorGradingSection,
    pub midtones: ColorGradingSection,
    pub highlights: ColorGradingSection,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ColorGradingGlobal {
    pub exposure: f32,
    pub hue: f32,
    /// Saturation adjustment applied after tonemapping (0 = grayscale, above 1 = more saturated).
    pub post_saturation: f32,
    /// The luminance range considered "midtones"; the sections blend smoothly across it.
    pub midtones_range: Range<f32>,
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub struct ColorGradingSection {
    /// 0 = grayscale, above 1 = more saturated.
    pub saturation: f32,
    /// 1 = no change; below 1 moves colors toward gray, above 1 spreads them out.
    pub contrast: f32,
    /// The *n* exponent in `out = (i × s + o)ⁿ`.
    pub gamma: f32,
    /// The *s* factor in `out = (i × s + o)ⁿ`.
    pub gain: f32,
    /// The *o* term in `out = (i × s + o)ⁿ`.
    pub lift: f32,
}

impl Default for ColorGradingGlobal {
    fn default() -> Self {
        Self {
            exposure: 0.0,
            hue: 0.0,
            post_saturation: 1.0,
            midtones_range: 0.2..0.7,
        }
    }
}

impl Default for ColorGradingSection {
    fn default() -> Self {
        Self {
            saturation: 1.0,
            contrast: 1.0,
            gamma: 1.0,
            gain: 1.0,
            lift: 0.0,
        }
    }
}
