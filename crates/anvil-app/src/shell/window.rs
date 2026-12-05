//! The primary window: the [`Config`] from the [`Window`] resource, the monitors, and the later resource
//! changes written back to the OS window.
//!
//! Applied: title, mode (windowed / borderless / fullscreen), physical size, the pointer position
//! (`set_cursor_position`), the OS pointer's visibility and the [`WantedCursor`] image. Everything else is fixed
//! at creation (resizable, 180 x 120 minimum). The window layer's resize / scale-factor / focus /
//! pointer events are written back into the resource by the `on_*` methods.
use super::cursor::{CursorImage, WantedCursor};
use crate::prelude::*;
use crate::window_handles::WindowHandles;
use alloc::sync::Arc;
use anvil_scene::math::{DVec2, IVec2, UVec2};
use anvil_scene::window::{Monitor, Monitors, VideoMode, WindowMode};
use anvil_window::{Config, CursorId, Mode, Platform};

fn mode_of(mode: WindowMode) -> Mode {
    match mode {
        WindowMode::Windowed => Mode::Windowed,
        WindowMode::Borderless => Mode::Borderless,
        WindowMode::Fullscreen => Mode::Fullscreen,
    }
}

pub fn config(world: &World) -> Config {
    let window = world.resource::<Window>();
    Config {
        title: window.title.clone(),
        app_id: window.app_id,
        logical_size: (
            window.width().round() as u32,
            window.height().round() as u32,
        ),
        mode: mode_of(window.mode),
        cursor_visible: window.cursor_visible,
    }
}

/// Rebuilds the [`Monitors`] from the window layer's list, writing only if something differs (the options
/// window reads the resource's change flag).
pub fn refresh_monitors(platform: &Platform, world: &mut World) {
    let fresh: Vec<Monitor> = platform
        .monitors()
        .iter()
        .map(|m| Monitor {
            physical_size: UVec2::new(m.size.0, m.size.1),
            physical_position: IVec2::new(m.position.0, m.position.1),
            primary: m.primary,
            video_modes: m
                .modes
                .iter()
                .map(|&(w, h, mhz)| VideoMode {
                    physical_size: UVec2::new(w, h),
                    refresh_rate_millihertz: mhz,
                })
                .collect(),
        })
        .collect();
    let same = {
        let old = &world.resource::<Monitors>().0;
        old.len() == fresh.len()
            && old.iter().zip(&fresh).all(|(a, b)| {
                a.physical_size == b.physical_size
                    && a.physical_position == b.physical_position
                    && a.primary == b.primary
                    && a.video_modes.len() == b.video_modes.len()
                    && a.video_modes.iter().zip(&b.video_modes).all(|(x, y)| {
                        x.physical_size == y.physical_size
                            && x.refresh_rate_millihertz == y.refresh_rate_millihertz
                    })
            })
    };
    if !same {
        world.resource_mut::<Monitors>().0 = fresh;
    }
}

struct Applied {
    title: String,
    mode: WindowMode,
    size: UVec2,
    cursor: Option<Vec2>,
    visible: bool,
}

pub struct MainWindow {
    applied: Applied,
    shown: Option<Arc<CursorImage>>,
    cursors: Vec<(Arc<CursorImage>, CursorId)>,
}

impl MainWindow {
    /// Reads the opened window's scale and size into the [`Window`] resource and hands its raw handles to the
    /// gfx layer as [`WindowHandles`].
    pub fn create(platform: &Platform, world: &mut World) -> Self {
        let mut window = world.resource_mut::<Window>();
        window.set_scale_factor(platform.scale_factor() as f32);
        let (w, h) = platform.inner_size();
        if w > 0 && h > 0 {
            window.set_physical_size(UVec2::new(w, h));
        } else {
            let scale = window.scale_factor();
            let size = window.physical_size();
            window.set_physical_size(UVec2::new(
                (size.x as f32 * scale) as u32,
                (size.y as f32 * scale) as u32,
            ));
        }
        let applied = Applied {
            title: window.title.clone(),
            mode: window.mode,
            size: window.physical_size(),
            cursor: window.physical_cursor_position(),
            visible: window.cursor_visible,
        };
        world.insert_resource(WindowHandles(platform.raw()));
        Self {
            applied,
            shown: None,
            cursors: Vec::new(),
        }
    }

    pub fn apply(&mut self, platform: &mut Platform, world: &mut World) {
        let wanted = &world.resource::<WantedCursor>().0;
        let window = world.resource::<Window>();
        let applied = &mut self.applied;
        if window.title != applied.title {
            platform.set_title(&window.title);
            applied.title.clone_from(&window.title);
        }
        if window.mode != applied.mode {
            applied.mode = window.mode;
            platform.set_mode(mode_of(window.mode));
        }
        let mut resized = None;
        let size = window.physical_size();
        if size != applied.size {
            applied.size = size;
            resized = platform
                .request_size((size.x, size.y))
                .map(|(w, h)| UVec2::new(w, h));
        }
        let cursor = window.physical_cursor_position();
        if cursor != applied.cursor {
            applied.cursor = cursor;
            if let Some(p) = cursor
                && let Err(e) = platform.set_cursor_position(f64::from(p.x), f64::from(p.y))
            {
                error!("cursor position: {e}");
            }
        }
        if window.cursor_visible != applied.visible {
            applied.visible = window.cursor_visible;
            platform.set_cursor_visible(window.cursor_visible);
        }
        let same = match (wanted, &self.shown) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        if !same {
            if let Some(image) = wanted {
                let at = match self.cursors.iter().position(|(i, _)| Arc::ptr_eq(i, image)) {
                    Some(at) => Some(at),
                    None => match platform.create_cursor(
                        &image.rgba,
                        u32::from(image.width),
                        u32::from(image.height),
                    ) {
                        Some(id) => {
                            self.cursors.push((image.clone(), id));
                            Some(self.cursors.len() - 1)
                        }
                        None => {
                            warn!("cursor image rejected");
                            None
                        }
                    },
                };
                if let Some(at) = at {
                    platform.set_cursor(self.cursors[at].1);
                }
            }
            self.shown = wanted.clone();
        }
        if let Some(done) = resized {
            self.on_resized(world, done);
        }
    }

    pub fn on_resized(&mut self, world: &mut World, size: UVec2) {
        world.resource_mut::<Window>().set_physical_size(size);
        self.applied.size = size;
    }

    pub fn on_scale_factor(&mut self, world: &mut World, scale_factor: f64) {
        world
            .resource_mut::<Window>()
            .set_scale_factor(scale_factor as f32);
    }

    pub fn on_focused(&mut self, world: &mut World, focused: bool) {
        world.resource_mut::<Window>().focused = focused;
    }

    pub fn on_pointer(&mut self, world: &mut World, position: Option<DVec2>) {
        let mut window = world.resource_mut::<Window>();
        window.set_physical_cursor_position(position);
        self.applied.cursor = window.physical_cursor_position();
    }
}
