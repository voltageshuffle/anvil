//! The one window: its state ([`Window`]), the monitors ([`Monitors`]) and the window messages.
//!
//! The window shell (`anvil_app::shell`) owns the OS window. It writes the size, scale factor, focus and pointer
//! position into [`Window`] from the OS events, and after every update applies what the game changed (title,
//! mode, present mode, size, pointer position, pointer visibility) back to the OS window. Sizes are physical
//! pixels; the logical size is the physical size over the scale factor.
use crate::math::{DVec2, IVec2, UVec2, Vec2};
use anvil_platform::string::String;
use anvil_platform::vec::Vec;

#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum WindowMode {
    #[default]
    Windowed,
    /// Fullscreen at the monitor's size without a mode switch.
    Borderless,
    /// Fullscreen in the monitor's current video mode.
    Fullscreen,
}

/// The swapchain's presentation: vsync on (`AutoVsync`) or off.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum PresentMode {
    #[default]
    AutoVsync,
    AutoNoVsync,
}

pub struct Window {
    title: String,
    title_generation: u32,
    /// The app id the window layer registers the window under (see `anvil_window::Config::app_id`).
    pub app_id: &'static str,
    pub mode: WindowMode,
    pub present_mode: PresentMode,
    /// Whether the OS pointer is drawn.
    pub cursor_visible: bool,
    pub focused: bool,
    size: UVec2,
    scale_factor: f32,
    /// The pointer in physical pixels, as the OS reported it.
    cursor: Option<DVec2>,
}
anvil_ecs::resources!(Window);

impl Window {
    /// A focused, windowed window of `physical_size` at scale factor 1; the shell sets the real scale factor
    /// once the OS window exists.
    pub fn new(
        title: String,
        app_id: &'static str,
        physical_size: UVec2,
        present_mode: PresentMode,
    ) -> Self {
        Self {
            title,
            title_generation: 0,
            app_id,
            mode: WindowMode::Windowed,
            present_mode,
            cursor_visible: true,
            focused: true,
            size: physical_size,
            scale_factor: 1.0,
            cursor: None,
        }
    }

    #[inline]
    pub fn title(&self) -> &str {
        &self.title
    }

    /// Bumped by every [`Self::set_title`]; the shell re-applies the title only when it moves.
    #[inline]
    pub fn title_generation(&self) -> u32 {
        self.title_generation
    }

    pub fn set_title(&mut self, title: String) {
        self.title = title;
        self.title_generation = self.title_generation.wrapping_add(1);
    }

    #[inline]
    pub fn physical_size(&self) -> UVec2 {
        self.size
    }

    #[inline]
    pub fn width(&self) -> f32 {
        self.size.x as f32 / self.scale_factor
    }

    #[inline]
    pub fn height(&self) -> f32 {
        self.size.y as f32 / self.scale_factor
    }

    #[inline]
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    #[inline]
    pub fn size(&self) -> Vec2 {
        Vec2::new(self.width(), self.height())
    }

    pub fn set_physical_size(&mut self, size: UVec2) {
        self.size = size;
    }

    pub fn set_scale_factor(&mut self, scale_factor: f32) {
        self.scale_factor = scale_factor;
    }

    /// The pointer in logical pixels; `None` while it is outside the window.
    #[inline]
    pub fn cursor_position(&self) -> Option<Vec2> {
        self.physical_cursor_position()
            .map(|p| (p.as_dvec2() / f64::from(self.scale_factor)).as_vec2())
    }

    /// The pointer in physical pixels; `None` while it is outside the window.
    #[inline]
    pub fn physical_cursor_position(&self) -> Option<Vec2> {
        let p = self.cursor?;
        (p.x >= 0.0 && p.y >= 0.0 && p.x < f64::from(self.size.x) && p.y < f64::from(self.size.y))
            .then_some(p.as_vec2())
    }

    /// Moves the pointer (the shell warps the OS pointer to it after the update).
    pub fn set_cursor_position(&mut self, position: Option<Vec2>) {
        self.cursor = position.map(|p| p.as_dvec2() * f64::from(self.scale_factor));
    }

    /// Sets the pointer in physical pixels (the shell's pointer events, the dev scripts).
    pub fn set_physical_cursor_position(&mut self, position: Option<DVec2>) {
        self.cursor = position;
    }
}

pub struct VideoMode {
    pub physical_size: UVec2,
    pub refresh_rate_millihertz: u32,
}

pub struct Monitor {
    pub physical_size: UVec2,
    pub physical_position: IVec2,
    /// The OS marks it as the system's primary monitor.
    pub primary: bool,
    pub video_modes: Vec<VideoMode>,
}

#[derive(Default)]
pub struct Monitors(pub Vec<Monitor>);
anvil_ecs::resources!(Monitors);

impl Monitors {
    /// The effective primary monitor: the one the OS marks, else the top-left-most (then the first found).
    /// Note: Wayland reports no primary monitor.
    pub fn primary(&self) -> Option<&Monitor> {
        self.0.iter().find(|m| m.primary).or_else(|| {
            self.0
                .iter()
                .min_by_key(|m| (m.physical_position.x, m.physical_position.y))
        })
    }
}

/// The window gained or lost the focus.
#[derive(Clone, Copy)]
pub struct WindowFocused {
    pub focused: bool,
}
anvil_ecs::messages!(WindowFocused);

/// The player asked the OS to close the window.
#[derive(Clone, Copy)]
pub struct WindowCloseRequested;
anvil_ecs::messages!(WindowCloseRequested);
