//! The window shell: the app runner over `anvil_window`, for the one primary window (Linux Wayland / X11,
//! Windows).
//!
//! [`ShellPlugin`] inserts the [`Window`] resource, replaces the app's runner and, once the runner starts,
//! opens the OS window from the resource and gives the gfx layer its raw handles (`WindowHandles`, which gfx
//! removes once the surface exists). The window layer's events become the messages the game and
//! `crate::input` read: keyboard (with the pressed keys released when focus is lost), mouse buttons /
//! wheel / motion, `WindowFocused`, `WindowCloseRequested`; resize, scale-factor and pointer position are
//! written into the `Window` resource. After every update the resource changes are applied back (`window`).
//! The `Monitors` are refreshed when the window moves, rescales, gains focus or the display layout changes.
//!
//! Closing the window writes `WindowCloseRequested`; a game saves in the same update by reading it (e.g.
//! a save system), and the shell exits one update later. Ctrl-C (`anvil_platform::signal`)
//! exits like `AppExit::Success`.
//!
//! Frame cadence: focused, one update per loop iteration (the window layer is only drained, the frame limiter
//! paces in `Last`); unfocused, an update on window events and at 60 Hz otherwise. On Windows the modal
//! move / resize loop keeps updating through `Event::ModalTick`. The loop ends on `AppExit`; the world is cleared
//! before the window drops, so the renderer's surface never outlives it.
//!
//! Note: not supported: touch, gestures, IME, file drops, theme, cursor grab, multi-window.
mod cursor;
mod keys;
#[cfg(feature = "logger")]
pub mod logger;
mod window;

pub use cursor::{CursorImage, CursorImages, WantedCursor};

use crate::input::{
    Button, ButtonState, Key, KeyCode, KeyboardFocusLost, KeyboardInput, MouseButtonInput,
    MouseMotion, MouseScrollUnit, MouseWheel,
};
use crate::prelude::*;
use anvil_appcore::AppExit;
use anvil_platform::time::Instant;
use anvil_scene::math::{DVec2, UVec2, Vec2};
use anvil_scene::window::{Monitors, PresentMode, Window, WindowCloseRequested, WindowFocused};
use anvil_window::{Event, ModState, Platform};
use core::time::Duration;
use window::MainWindow;

const UNFOCUSED_TICK: Duration = Duration::from_micros(16_667);

pub struct ShellPlugin {
    pub title: &'static str,
    /// See `anvil_window::Config::app_id`.
    pub app_id: &'static str,
    pub size: UVec2,
    pub present_mode: PresentMode,
}

impl Plugin for ShellPlugin {
    fn build(&self, app: &mut App) {
        app.insert_resource(Window::new(
            self.title.to_owned(),
            self.app_id,
            self.size,
            self.present_mode,
        ))
        .init_default::<Monitors>()
        .init_default::<WantedCursor>()
        .init_default::<CursorImages>()
        .set_runner(run)
        .add_systems(Last, exit_after_close);
        app.add_frame_message::<WindowFocused>();
        app.add_frame_message::<WindowCloseRequested>();
    }
}

/// A close request lets the update that read it and the next one finish (so the game can react), then exits.
fn exit_after_close(
    mut requests: MessageReader<WindowCloseRequested>,
    mut closing: Local<bool>,
    mut exit: MessageWriter<AppExit>,
) {
    if *closing {
        exit.write(AppExit::Success);
    }
    if requests.read().count() > 0 {
        *closing = true;
    }
}

fn run(mut app: App) -> AppExit {
    let mut platform = match Platform::open(&window::config(app.world())) {
        Ok(platform) => platform,
        Err(e) => {
            error!("window: {e}");
            return AppExit::error();
        }
    };
    anvil_platform::signal::install_interrupt();
    let main = MainWindow::create(&platform, app.world_mut());
    window::refresh_monitors(&platform, app.world_mut());
    let focused = app.world().resource::<Window>().focused;
    let mut shell = Shell {
        app,
        exit: None,
        main,
        focused,
        monitors_stale: false,
        pressed: 0,
        modifiers: None,
        event_received: false,
        next_tick: Instant::now(),
    };
    while shell.exit.is_none() {
        let timeout = if shell.focused {
            Duration::ZERO
        } else {
            shell.next_tick.duration_since(Instant::now())
        };
        platform.pump(Some(timeout), &mut |event| shell.event(event));
        if shell.focused || shell.event_received || Instant::now() >= shell.next_tick {
            shell.update(&mut platform);
            shell.event_received = false;
        }
    }
    // The world goes first: the renderer's surface must not outlive the window.
    shell.app.world_mut().clear_all();
    drop(platform);
    shell.exit.unwrap_or_else(AppExit::error)
}

struct Shell {
    app: App,
    exit: Option<AppExit>,
    main: MainWindow,
    /// `Window::focused`, which only `Event::Focused` writes.
    focused: bool,
    monitors_stale: bool,
    /// Held keys, one bit per `KeyCode` discriminant (the table has at most 128).
    pressed: u128,
    /// The latest modifier state (shift, control, alt, super), reconciled with `pressed` before the next
    /// update.
    modifiers: Option<[ModState; 4]>,
    event_received: bool,
    next_tick: Instant,
}

impl Shell {
    fn update(&mut self, platform: &mut Platform) {
        if self.monitors_stale {
            self.monitors_stale = false;
            window::refresh_monitors(platform, self.app.world_mut());
        }
        self.step();
        self.main.apply(platform, self.app.world_mut());
    }

    fn step(&mut self) {
        if anvil_platform::signal::interrupted() {
            self.app.world_mut().write_message(AppExit::Success);
        }
        self.reconcile_modifiers();
        self.app.update();
        self.next_tick = Instant::now() + UNFOCUSED_TICK;
        if let Some(exit) = self.app.should_exit() {
            self.exit = Some(exit);
        }
    }

    fn event(&mut self, event: Event) {
        if !matches!(event, Event::ModalTick) {
            self.event_received = true;
        }
        match event {
            Event::CloseRequested => {
                self.app.world_mut().write_message(WindowCloseRequested);
            }
            Event::Resized { width, height } => {
                self.main
                    .on_resized(self.app.world_mut(), UVec2::new(width, height));
            }
            Event::ScaleFactor(scale_factor) => {
                self.main
                    .on_scale_factor(self.app.world_mut(), scale_factor);
                self.monitors_stale = true;
            }
            Event::Moved | Event::MonitorsChanged => self.monitors_stale = true,
            Event::Focused(focused) => {
                self.focused = focused;
                self.main.on_focused(self.app.world_mut(), focused);
                self.app
                    .world_mut()
                    .write_message(WindowFocused { focused });
                if focused {
                    self.monitors_stale = true;
                } else {
                    // A modifier snapshot taken before the loss must not resurrect a released modifier.
                    self.modifiers = None;
                    self.release_keys();
                }
            }
            Event::Key {
                code,
                logical,
                pressed,
                repeat,
            } => self.key(KeyboardInput {
                key_code: keys::key_code(code),
                logical_key: keys::logical_key(logical),
                state: if pressed {
                    ButtonState::Pressed
                } else {
                    ButtonState::Released
                },
                repeat,
            }),
            Event::Modifiers {
                shift,
                control,
                alt,
                super_,
            } => {
                if self.focused {
                    self.modifiers = Some([shift, control, alt, super_]);
                }
            }
            Event::PointerMoved { x, y } => {
                self.main
                    .on_pointer(self.app.world_mut(), Some(DVec2::new(x, y)));
            }
            Event::PointerLeft => self.main.on_pointer(self.app.world_mut(), None),
            Event::MouseButton { button, pressed } => {
                self.app.world_mut().write_message(MouseButtonInput {
                    button: keys::mouse_button(button),
                    state: if pressed {
                        ButtonState::Pressed
                    } else {
                        ButtonState::Released
                    },
                });
            }
            Event::Wheel { lines, x, y } => {
                let unit = if lines {
                    MouseScrollUnit::Line
                } else {
                    MouseScrollUnit::Pixel
                };
                self.app
                    .world_mut()
                    .write_message(MouseWheel { unit, x, y });
            }
            Event::MouseMotion { dx, dy } => {
                self.app.world_mut().write_message(MouseMotion {
                    delta: Vec2::new(dx as f32, dy as f32),
                });
            }
            // Windows keeps the message loop inside its modal move / resize: update from here.
            Event::ModalTick => {
                if self.exit.is_none() {
                    self.step();
                }
            }
        }
    }

    fn key(&mut self, event: KeyboardInput) {
        let bit = 1u128 << event.key_code as u32;
        match event.state {
            ButtonState::Pressed => self.pressed |= bit,
            ButtonState::Released => self.pressed &= !bit,
        }
        self.app.world_mut().write_message(event);
    }

    fn synthesized_key(&mut self, code: KeyCode, state: ButtonState) {
        self.key(KeyboardInput {
            key_code: code,
            logical_key: Key::Unidentified,
            state,
            repeat: false,
        });
    }

    fn release_keys(&mut self) {
        let mut held = core::mem::take(&mut self.pressed);
        while held != 0 {
            let index = held.trailing_zeros() as usize;
            held &= held - 1;
            self.synthesized_key(KeyCode::ALL[index], ButtonState::Released);
        }
        self.app.world_mut().write_message(KeyboardFocusLost);
    }

    /// Modifier keys pressed or released while no key event reached the window (another window had the
    /// focus) are synthesized from the latest modifier state.
    fn reconcile_modifiers(&mut self) {
        let Some([shift, control, alt, super_]) = self.modifiers.take() else {
            return;
        };
        // Each side is `true` when the window layer knows it is down.
        let groups = [
            (
                [
                    (KeyCode::SuperLeft, super_.left),
                    (KeyCode::SuperRight, super_.right),
                ],
                super_.held,
            ),
            (
                [
                    (KeyCode::ControlLeft, control.left),
                    (KeyCode::ControlRight, control.right),
                ],
                control.held,
            ),
            (
                [(KeyCode::AltLeft, alt.left), (KeyCode::AltRight, alt.right)],
                alt.held,
            ),
            (
                [
                    (KeyCode::ShiftLeft, shift.left),
                    (KeyCode::ShiftRight, shift.right),
                ],
                shift.held,
            ),
        ];
        for (sides, group_held) in groups {
            let any_down = sides.iter().any(|&(_, down)| down);
            for (code, down) in sides {
                let held = self.pressed & (1u128 << code as u32) != 0;
                let released = !group_held || (!down && any_down);
                if down && !held {
                    self.synthesized_key(code, ButtonState::Pressed);
                } else if held && released {
                    self.synthesized_key(code, ButtonState::Released);
                }
            }
        }
    }
}
