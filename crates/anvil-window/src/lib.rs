//! One window on Wayland, X11 or Win32 and the input events it produces: raw keyboard and mouse, monitors,
//! custom cursors. The Linux backends are the cargo features `wayland` and `x11`; without either, only the
//! types build (no [`Platform`]), which is what headless crates get.
//!
//! `no_std`. Every system library is opened at runtime through `anvil_platform::dylib`, so nothing links
//! at build time and a missing optional library degrades a feature instead of failing the start:
//! `libwayland-client`, `libxcb` (+ `-randr`, `-xinput`, `-render`, `-xkb`), `libxkbcommon` (+ `-x11`).
//! Win32 uses hand-written declarations (`user32`, `kernel32`, `gdi32`).
//!
//! Backend choice ([`Platform::open`]): Windows → Win32. Linux → Wayland when `WAYLAND_DISPLAY` is set, the
//! library loads and `xdg_wm_base` is advertised; otherwise X11 through `DISPLAY`; otherwise
//! [`Error::NoDisplay`].
//!
//! Key codes are Linux evdev `KEY_*` codes on every platform (X11 keycode − 8, Wayland as sent, Win32 scancode
//! through a const table), so the shell has one key table.
//!
//! Behaviour notes:
//! - one window, no event-loop object: [`Platform::pump`] blocks up to a timeout and hands events to a sink;
//! - no client-side decorations: Wayland never draws a title bar or asks for server-side ones;
//! - Wayland pointer warping is unsupported ([`Platform::set_cursor_position`] returns an error).
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

use anvil_platform::string::String;
#[cfg(any(windows, feature = "wayland", feature = "x11"))]
use anvil_platform::time::Duration;
use anvil_platform::vec::Vec;
use core::ffi::CStr;
#[cfg(any(windows, feature = "wayland", feature = "x11"))]
use core::ffi::c_void;
#[cfg(any(windows, feature = "wayland", feature = "x11"))]
use core::ptr::NonNull;

#[cfg(all(unix, feature = "wayland"))]
mod wayland;
#[cfg(windows)]
mod win32;
#[cfg(all(unix, feature = "x11"))]
mod x11;
#[cfg(all(unix, any(feature = "wayland", feature = "x11")))]
#[cfg_attr(
    not(all(feature = "wayland", feature = "x11")),
    allow(dead_code, reason = "each backend uses its half of the xkb wrapper")
)]
mod xkb;

pub struct Config {
    pub title: String,
    /// The application id: Wayland `app_id`, X11 `WM_CLASS`, the Win32 window class name.
    pub app_id: &'static str,
    pub logical_size: (u32, u32),
    pub mode: Mode,
    pub cursor_visible: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Windowed,
    Borderless,
    /// Fullscreen at the monitor's current video mode.
    Fullscreen,
}

#[derive(Clone, Copy)]
pub enum RawWindow {
    #[cfg(all(unix, feature = "wayland"))]
    Wayland {
        display: NonNull<c_void>,
        surface: NonNull<c_void>,
    },
    #[cfg(all(unix, feature = "x11"))]
    Xcb {
        connection: NonNull<c_void>,
        window: u32,
    },
    #[cfg(windows)]
    Win32 {
        hinstance: NonNull<c_void>,
        hwnd: NonNull<c_void>,
    },
}

/// One modifier: `held` is the effective state, `left` / `right` are known only where the platform says which
/// side is down (Win32 key events); elsewhere they stay false.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct ModState {
    pub held: bool,
    pub left: bool,
    pub right: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum NamedKey {
    Space,
    Enter,
    Escape,
    Tab,
    Backspace,
    Delete,
    ArrowLeft,
    ArrowRight,
    Home,
    End,
}

/// UTF-8 text of one key press, without allocation.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct TextBuf {
    bytes: [u8; 16],
    len: u8,
}

impl TextBuf {
    pub const EMPTY: TextBuf = TextBuf {
        bytes: [0; 16],
        len: 0,
    };

    /// Copies `s` (cut at 16 bytes on a char boundary).
    pub fn new(s: &str) -> TextBuf {
        let mut n = s.len().min(16);
        while !s.is_char_boundary(n) {
            n -= 1;
        }
        let mut bytes = [0; 16];
        bytes[..n].copy_from_slice(&s.as_bytes()[..n]);
        TextBuf {
            bytes,
            len: n as u8,
        }
    }

    pub fn as_str(&self) -> &str {
        // SAFETY: only `new` writes the bytes, from a `&str` cut on a char boundary.
        unsafe { anvil_platform::utf8::unchecked(self.bytes.get_unchecked(..self.len as usize)) }
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Logical {
    /// Printable text (already shift / layout applied).
    Text(TextBuf),
    Named(NamedKey),
    None,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Button {
    Left,
    Right,
    Middle,
    Back,
    Forward,
    /// Buttons past the five standard ones (1-based X11 / evdev numbering from 6).
    Other(u16),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Event {
    CloseRequested,
    /// The client area changed; physical pixels.
    Resized {
        width: u32,
        height: u32,
    },
    ScaleFactor(f64),
    Moved,
    Focused(bool),
    Key {
        code: u16,
        logical: Logical,
        pressed: bool,
        repeat: bool,
    },
    Modifiers {
        shift: ModState,
        control: ModState,
        alt: ModState,
        super_: ModState,
    },
    /// Pointer position in physical pixels from the client area's top-left.
    PointerMoved {
        x: f64,
        y: f64,
    },
    PointerLeft,
    MouseButton {
        button: Button,
        pressed: bool,
    },
    /// `lines` true = line steps, false = pixels.
    Wheel {
        lines: bool,
        x: f32,
        y: f32,
    },
    /// Unaccelerated relative motion.
    MouseMotion {
        dx: f64,
        dy: f64,
    },
    MonitorsChanged,
    /// Win32 only: a timer tick inside the modal move / resize loop, so the caller can keep updating.
    ModalTick,
}

#[derive(Clone, PartialEq)]
pub struct MonitorInfo {
    pub size: (u32, u32),
    pub position: (i32, i32),
    pub primary: bool,
    /// (width, height, refresh in mHz), without duplicates.
    pub modes: Vec<(u32, u32, u32)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CursorId(pub u32);

pub enum Error {
    NoDisplay,
    Library(&'static CStr),
    Protocol(&'static str),
    Os(i32),
}

impl anvil_platform::fmt::Fmt for Error {
    fn fmt<S: anvil_platform::fmt::Sink + ?Sized>(&self, out: &mut S) {
        match *self {
            Error::NoDisplay => out.put("no display server (set WAYLAND_DISPLAY or DISPLAY)"),
            Error::Library(name) => {
                anvil_platform::fmt!(out, "missing system library ", name.to_str().unwrap_or("?"))
            }
            Error::Protocol(what) => anvil_platform::fmt!(out, "window system error: ", what),
            Error::Os(code) => anvil_platform::fmt!(out, "OS error ", code),
        }
    }
}

#[cfg(any(windows, feature = "wayland", feature = "x11"))]
pub struct Platform {
    inner: Backend,
}

#[cfg(any(windows, feature = "wayland", feature = "x11"))]
enum Backend {
    #[cfg(all(unix, feature = "wayland"))]
    Wayland(wayland::Window),
    #[cfg(all(unix, feature = "x11"))]
    X11(x11::Window),
    #[cfg(windows)]
    Win32(win32::Window),
}

#[cfg(any(windows, feature = "wayland", feature = "x11"))]
macro_rules! dispatch {
    ($self:ident, $w:ident => $body:expr) => {
        match &$self.inner {
            #[cfg(all(unix, feature = "wayland"))]
            Backend::Wayland($w) => $body,
            #[cfg(all(unix, feature = "x11"))]
            Backend::X11($w) => $body,
            #[cfg(windows)]
            Backend::Win32($w) => $body,
        }
    };
    (mut $self:ident, $w:ident => $body:expr) => {
        match &mut $self.inner {
            #[cfg(all(unix, feature = "wayland"))]
            Backend::Wayland($w) => $body,
            #[cfg(all(unix, feature = "x11"))]
            Backend::X11($w) => $body,
            #[cfg(windows)]
            Backend::Win32($w) => $body,
        }
    };
}

#[cfg(any(windows, feature = "wayland", feature = "x11"))]
impl Platform {
    /// Opens the window. See the crate docs for the backend order.
    pub fn open(config: &Config) -> Result<Platform, Error> {
        #[cfg(windows)]
        {
            Ok(Platform {
                inner: Backend::Win32(win32::Window::open(config)?),
            })
        }
        #[cfg(unix)]
        {
            #[cfg(feature = "wayland")]
            if anvil_platform::env::var(c"WAYLAND_DISPLAY").is_some() {
                match wayland::Window::open(config) {
                    Ok(w) => {
                        return Ok(Platform {
                            inner: Backend::Wayland(w),
                        });
                    }
                    // Fall through to X11 only when there is something to fall back to.
                    #[cfg(feature = "x11")]
                    Err(e) if anvil_platform::env::var(c"DISPLAY").is_none() => return Err(e),
                    #[cfg(feature = "x11")]
                    Err(_) => {}
                    #[cfg(not(feature = "x11"))]
                    Err(e) => return Err(e),
                }
            }
            #[cfg(feature = "x11")]
            if anvil_platform::env::var(c"DISPLAY").is_some() {
                return Ok(Platform {
                    inner: Backend::X11(x11::Window::open(config)?),
                });
            }
            Err(Error::NoDisplay)
        }
    }

    pub fn raw(&self) -> RawWindow {
        dispatch!(self, w => w.raw())
    }

    /// Waits up to `timeout` for events (`None` waits indefinitely, `Some(ZERO)` only drains), handing each to
    /// `sink`. A pending key repeat or the interrupt signal shortens the wait.
    pub fn pump(&mut self, timeout: Option<Duration>, sink: &mut impl FnMut(Event)) {
        dispatch!(mut self, w => w.pump(timeout, sink))
    }

    pub fn inner_size(&self) -> (u32, u32) {
        dispatch!(self, w => w.inner_size())
    }

    pub fn scale_factor(&self) -> f64 {
        dispatch!(self, w => w.scale_factor())
    }

    pub fn monitors(&self) -> &[MonitorInfo] {
        dispatch!(self, w => w.monitors())
    }

    pub fn set_title(&mut self, title: &str) {
        dispatch!(mut self, w => w.set_title(title))
    }

    pub fn set_mode(&mut self, mode: Mode) {
        dispatch!(mut self, w => w.set_mode(mode))
    }

    /// Asks for a client area of `physical` pixels. `Some(size)` is an observed or synchronously established size,
    /// never the unconfirmed request; `None` means the confirmed size arrives later as `Resized` (or not at all).
    pub fn request_size(&mut self, physical: (u32, u32)) -> Option<(u32, u32)> {
        dispatch!(mut self, w => w.request_size(physical))
    }

    /// Moves the pointer inside the client area (physical pixels). Unsupported on Wayland.
    pub fn set_cursor_position(&mut self, x: f64, y: f64) -> Result<(), Error> {
        dispatch!(mut self, w => w.set_cursor_position(x, y))
    }

    pub fn set_cursor_visible(&mut self, visible: bool) {
        dispatch!(mut self, w => w.set_cursor_visible(visible))
    }

    pub fn create_cursor(&mut self, rgba: &[u8], width: u32, height: u32) -> Option<CursorId> {
        dispatch!(mut self, w => w.create_cursor(rgba, width, height))
    }

    pub fn set_cursor(&mut self, cursor: Option<CursorId>) {
        dispatch!(mut self, w => w.set_cursor(cursor))
    }
}

#[cfg(test)]
anvil_platform::test_entry!();
