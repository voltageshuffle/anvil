//! Colours: [`Color`] is either gamma-encoded [`Srgba`] (what the UI and the data files hold) or [`LinearRgba`]
//! (what lighting works in); every channel is an `f32`. Converting between the two applies the sRGB transfer
//! function (libm's `powf`, so results match between platforms); alpha is never converted.
#[cfg_attr(test, allow(unused_imports))]
use anvil_platform::math::Float as _;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Color {
    Srgba(Srgba),
    LinearRgba(LinearRgba),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Srgba {
    pub red: f32,
    pub green: f32,
    pub blue: f32,
    pub alpha: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LinearRgba {
    pub red: f32,
    pub green: f32,
    pub blue: f32,
    pub alpha: f32,
}

impl Default for Color {
    #[inline]
    fn default() -> Self {
        Self::WHITE
    }
}

impl Color {
    pub const WHITE: Self = Self::linear_rgb(1.0, 1.0, 1.0);
    pub const BLACK: Self = Self::linear_rgb(0.0, 0.0, 0.0);
    pub const NONE: Self = Self::linear_rgba(0.0, 0.0, 0.0, 0.0);

    #[inline]
    pub const fn srgba(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self::Srgba(Srgba {
            red,
            green,
            blue,
            alpha,
        })
    }

    #[inline]
    pub const fn srgb(red: f32, green: f32, blue: f32) -> Self {
        Self::srgba(red, green, blue, 1.0)
    }

    #[inline]
    pub const fn srgb_u8(red: u8, green: u8, blue: u8) -> Self {
        Self::srgb(
            red as f32 / 255.0,
            green as f32 / 255.0,
            blue as f32 / 255.0,
        )
    }

    #[inline]
    pub const fn linear_rgba(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self::LinearRgba(LinearRgba {
            red,
            green,
            blue,
            alpha,
        })
    }

    #[inline]
    pub const fn linear_rgb(red: f32, green: f32, blue: f32) -> Self {
        Self::linear_rgba(red, green, blue, 1.0)
    }

    #[inline]
    pub fn to_linear(self) -> LinearRgba {
        match self {
            Self::Srgba(c) => c.into(),
            Self::LinearRgba(c) => c,
        }
    }

    #[inline]
    pub fn to_srgba(self) -> Srgba {
        match self {
            Self::Srgba(c) => c,
            Self::LinearRgba(c) => c.into(),
        }
    }

    #[inline]
    pub const fn alpha(&self) -> f32 {
        match self {
            Self::Srgba(c) => c.alpha,
            Self::LinearRgba(c) => c.alpha,
        }
    }

    #[inline]
    pub const fn set_alpha(&mut self, alpha: f32) {
        match self {
            Self::Srgba(c) => c.alpha = alpha,
            Self::LinearRgba(c) => c.alpha = alpha,
        }
    }

    #[inline]
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f32) -> Self {
        self.set_alpha(alpha);
        self
    }

    /// `self` at `1 - factor` plus `other` at `factor`, blended in `self`'s space.
    pub fn mix(&self, other: &Self, factor: f32) -> Self {
        let n = 1.0 - factor;
        match self {
            Self::Srgba(a) => {
                let b = other.to_srgba();
                Self::Srgba(Srgba {
                    red: a.red * n + b.red * factor,
                    green: a.green * n + b.green * factor,
                    blue: a.blue * n + b.blue * factor,
                    alpha: a.alpha * n + b.alpha * factor,
                })
            }
            Self::LinearRgba(a) => {
                let b = other.to_linear();
                Self::LinearRgba(LinearRgba {
                    red: a.red * n + b.red * factor,
                    green: a.green * n + b.green * factor,
                    blue: a.blue * n + b.blue * factor,
                    alpha: a.alpha * n + b.alpha * factor,
                })
            }
        }
    }
}

impl Srgba {
    #[inline]
    pub const fn new(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self {
            red,
            green,
            blue,
            alpha,
        }
    }

    #[inline]
    pub const fn to_f32_array(self) -> [f32; 4] {
        [self.red, self.green, self.blue, self.alpha]
    }
}

impl LinearRgba {
    pub const NONE: Self = Self::new(0.0, 0.0, 0.0, 0.0);

    #[inline]
    pub const fn new(red: f32, green: f32, blue: f32, alpha: f32) -> Self {
        Self {
            red,
            green,
            blue,
            alpha,
        }
    }

    #[inline]
    pub const fn rgb(red: f32, green: f32, blue: f32) -> Self {
        Self::new(red, green, blue, 1.0)
    }

    #[inline]
    #[must_use]
    pub const fn with_alpha(mut self, alpha: f32) -> Self {
        self.alpha = alpha;
        self
    }

    #[inline]
    pub const fn to_f32_array(self) -> [f32; 4] {
        [self.red, self.green, self.blue, self.alpha]
    }
}

impl From<Srgba> for Color {
    #[inline]
    fn from(c: Srgba) -> Self {
        Self::Srgba(c)
    }
}

impl From<LinearRgba> for Color {
    #[inline]
    fn from(c: LinearRgba) -> Self {
        Self::LinearRgba(c)
    }
}

impl From<Srgba> for LinearRgba {
    #[inline]
    fn from(c: Srgba) -> Self {
        Self {
            red: srgb_to_linear(c.red),
            green: srgb_to_linear(c.green),
            blue: srgb_to_linear(c.blue),
            alpha: c.alpha,
        }
    }
}

impl From<LinearRgba> for Srgba {
    #[inline]
    fn from(c: LinearRgba) -> Self {
        Self {
            red: linear_to_srgb(c.red),
            green: linear_to_srgb(c.green),
            blue: linear_to_srgb(c.blue),
            alpha: c.alpha,
        }
    }
}

fn srgb_to_linear(value: f32) -> f32 {
    if value <= 0.0 {
        value
    } else if value <= 0.04045 {
        value / 12.92
    } else {
        ((value + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb(value: f32) -> f32 {
    if value <= 0.0 {
        value
    } else if value <= 0.0031308 {
        value * 12.92
    } else {
        1.055 * value.powf(1.0 / 2.4) - 0.055
    }
}
