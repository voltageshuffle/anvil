//! The primary window: the [`Config`] from the [`Window`] resource, the monitors, and the later resource
//! changes written back to the OS window.
//!
//! Applied: title, mode (windowed / borderless / fullscreen), physical size, the pointer position
//! (`set_cursor_position`), the OS pointer's visibility and the [`WantedCursor`] image. Everything else is fixed
//! at creation (resizable, 180 x 120 minimum). The window layer's resize / scale-factor / focus /
//! pointer events are written back into the resource by the `on_*` methods.
use super::cursor::{CursorImages, WantedCursor};
use crate::prelude::*;
use crate::window_handles::WindowHandles;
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
        title: window.title().into(),
        app_id: window.app_id,
        logical_size: (
            window.width().round() as u32,
            window.height().round() as u32,
        ),
        mode: mode_of(window.mode),
        cursor_visible: window.cursor_visible,
    }
}

fn same_modes(old: &[VideoMode], new: &[(u32, u32, u32)]) -> bool {
    old.len() == new.len()
        && old.iter().zip(new).all(|(a, &(w, h, mhz))| {
            a.physical_size == UVec2::new(w, h) && a.refresh_rate_millihertz == mhz
        })
}

fn video_mode((w, h, mhz): (u32, u32, u32)) -> VideoMode {
    VideoMode {
        physical_size: UVec2::new(w, h),
        refresh_rate_millihertz: mhz,
    }
}

/// Brings the [`Monitors`] in line with the window layer's list, writing only if something differs (the options
/// window reads the resource's change flag); existing entries and their mode lists are updated in place.
pub fn refresh_monitors(platform: &Platform, world: &mut World) {
    let fresh = platform.monitors();
    let same = {
        let old = &world.resource::<Monitors>().0;
        old.len() == fresh.len()
            && old.iter().zip(fresh).all(|(a, b)| {
                a.physical_size == UVec2::new(b.size.0, b.size.1)
                    && a.physical_position == IVec2::new(b.position.0, b.position.1)
                    && a.primary == b.primary
                    && same_modes(&a.video_modes, &b.modes)
            })
    };
    if same {
        return;
    }
    let mut monitors = world.resource_mut::<Monitors>();
    let old = &mut monitors.0;
    old.truncate(fresh.len());
    for (i, m) in fresh.iter().enumerate() {
        if let Some(e) = old.get_mut(i) {
            e.physical_size = UVec2::new(m.size.0, m.size.1);
            e.physical_position = IVec2::new(m.position.0, m.position.1);
            e.primary = m.primary;
            if !same_modes(&e.video_modes, &m.modes) {
                e.video_modes.clear();
                e.video_modes
                    .extend(m.modes.iter().copied().map(video_mode));
            }
        } else {
            let mut video_modes = Vec::with_capacity(m.modes.len());
            video_modes.extend(m.modes.iter().copied().map(video_mode));
            old.push(Monitor {
                physical_size: UVec2::new(m.size.0, m.size.1),
                physical_position: IVec2::new(m.position.0, m.position.1),
                primary: m.primary,
                video_modes,
            });
        }
    }
}

struct Applied {
    title_generation: u32,
    mode: WindowMode,
    size: UVec2,
    cursor: Option<Vec2>,
    visible: bool,
}

pub struct MainWindow {
    applied: Applied,
    /// The cursor index last handed to the window (`None` outside: nothing applied yet, or the images were
    /// replaced).
    shown: Option<Option<u32>>,
    /// The window cursor of each `CursorImages` index, made the first time it is shown.
    cursors: Vec<Option<CursorId>>,
    cursor_generation: u32,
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
            title_generation: window.title_generation(),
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
            cursor_generation: 0,
        }
    }

    pub fn apply(&mut self, platform: &mut Platform, world: &mut World) {
        let wanted = world.resource::<WantedCursor>().0;
        let images = world.resource::<CursorImages>();
        let window = world.resource::<Window>();
        let applied = &mut self.applied;
        if window.title_generation() != applied.title_generation {
            applied.title_generation = window.title_generation();
            platform.set_title(window.title());
        }
        if window.mode != applied.mode {
            applied.mode = window.mode;
            platform.set_mode(mode_of(window.mode));
        }
        let mut resized = None;
        let size = window.physical_size();
        if size != applied.size {
            // `applied.size` stays the last confirmed client extent: what the backend reports, never the request.
            let (w, h) = platform
                .request_size((size.x, size.y))
                .unwrap_or_else(|| platform.inner_size());
            let confirmed = UVec2::new(w, h);
            applied.size = confirmed;
            if confirmed != size {
                resized = Some(confirmed);
            }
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
        if images.generation() != self.cursor_generation {
            self.cursor_generation = images.generation();
            self.cursors.clear();
            self.shown = None;
        }
        if self.shown != Some(wanted) {
            let cursor = wanted.and_then(|index| {
                let index = index as usize;
                if self.cursors.len() <= index {
                    self.cursors.resize(index + 1, None);
                }
                if self.cursors[index].is_none() {
                    let image = images.image(index as u32);
                    self.cursors[index] = platform.create_cursor(
                        &image.rgba,
                        u32::from(image.width),
                        u32::from(image.height),
                    );
                    if self.cursors[index].is_none() {
                        warn!("cursor image rejected");
                    }
                }
                self.cursors[index]
            });
            platform.set_cursor(cursor);
            self.shown = Some(wanted);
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
