//! `wl_interface` tables of the extension protocols (xdg-shell, fractional-scale, viewporter,
//! relative-pointer, cursor-shape), written from the protocol XML in `wayland-protocols`: names, signatures and
//! since-versions are the XML's. Opcodes are the request / event order there.
//!
//! The `types` arrays name the new objects (and extension objects) of each message. Object arguments of core
//! interfaces (`wl_surface`, `wl_seat`, ...) are null: those live in libwayland-client and are only resolved at
//! runtime, and the library never reads the type of an object argument of an outgoing request (the interface of a
//! created object is passed to `wl_proxy_marshal_flags`). No incoming event of these interfaces carries an object.
//! `xdg_positioner` and `xdg_popup` are never used, so their messages leave the types null and have no tables.

use super::ffi::{WlInterface, WlMessage};
use core::ffi::c_int;
use core::ptr::null;

/// A table the library only reads: sharing it between threads is fine.
#[repr(transparent)]
pub struct Iface(pub WlInterface);
// SAFETY: immutable data with 'static pointers.
unsafe impl Sync for Iface {}

macro_rules! types {
    () => { null() };
    ($($t:expr),+) => {{ const T: &[*const WlInterface] = &[$($t),+]; T.as_ptr() }};
}

macro_rules! interface {
    ($ident:ident, $name:literal, $version:literal,
     methods [$(($mn:literal, $ms:literal, [$($mt:expr),*])),* $(,)?],
     events [$(($en:literal, $es:literal, [$($et:expr),*])),* $(,)?]) => {
        pub static $ident: Iface = Iface({
            const METHODS: &[WlMessage] = &[$(WlMessage {
                name: concat!($mn, "\0").as_ptr().cast(),
                signature: concat!($ms, "\0").as_ptr().cast(),
                types: types!($($mt),*),
            }),*];
            const EVENTS: &[WlMessage] = &[$(WlMessage {
                name: concat!($en, "\0").as_ptr().cast(),
                signature: concat!($es, "\0").as_ptr().cast(),
                types: types!($($et),*),
            }),*];
            WlInterface {
                name: concat!($name, "\0").as_ptr().cast(),
                version: $version,
                method_count: METHODS.len() as c_int,
                methods: if METHODS.is_empty() { null() } else { METHODS.as_ptr() },
                event_count: EVENTS.len() as c_int,
                events: if EVENTS.is_empty() { null() } else { EVENTS.as_ptr() },
            }
        });
    };
}

macro_rules! iface {
    ($i:path) => {
        &$i.0 as *const $crate::wayland::ffi::WlInterface
    };
}
pub(super) use iface;

const N: *const WlInterface = null();

interface!(XDG_WM_BASE, "xdg_wm_base", 7,
    methods [
        ("destroy", "", []),
        ("create_positioner", "n", [N]),
        ("get_xdg_surface", "no", [iface!(XDG_SURFACE), N]),
        ("pong", "u", [N]),
    ],
    events [("ping", "u", [N])]);

interface!(XDG_SURFACE, "xdg_surface", 7,
    methods [
        ("destroy", "", []),
        ("get_toplevel", "n", [iface!(XDG_TOPLEVEL)]),
        ("get_popup", "n?oo", [N, N, N]),
        ("set_window_geometry", "iiii", [N, N, N, N]),
        ("ack_configure", "u", [N]),
    ],
    events [("configure", "u", [N])]);

interface!(XDG_TOPLEVEL, "xdg_toplevel", 7,
methods [
    ("destroy", "", []),
    ("set_parent", "?o", [iface!(XDG_TOPLEVEL)]),
    ("set_title", "s", [N]),
    ("set_app_id", "s", [N]),
    ("show_window_menu", "ouii", [N, N, N, N]),
    ("move", "ou", [N, N]),
    ("resize", "ouu", [N, N, N]),
    ("set_max_size", "ii", [N, N]),
    ("set_min_size", "ii", [N, N]),
    ("set_maximized", "", []),
    ("unset_maximized", "", []),
    ("set_fullscreen", "?o", [N]),
    ("unset_fullscreen", "", []),
    ("set_minimized", "", []),
],
events [
    ("configure", "iia", [N, N, N]),
    ("close", "", []),
    ("configure_bounds", "4ii", [N, N]),
    ("wm_capabilities", "5a", [N]),
]);

interface!(WP_FRACTIONAL_SCALE_MANAGER_V1, "wp_fractional_scale_manager_v1", 1,
    methods [
        ("destroy", "", []),
        ("get_fractional_scale", "no", [iface!(WP_FRACTIONAL_SCALE_V1), N]),
    ],
    events []);

interface!(
    WP_FRACTIONAL_SCALE_V1,
    "wp_fractional_scale_v1",
    1,
    methods[("destroy", "", [])],
    events[("preferred_scale", "u", [N])]
);

interface!(WP_VIEWPORTER, "wp_viewporter", 1,
    methods [
        ("destroy", "", []),
        ("get_viewport", "no", [iface!(WP_VIEWPORT), N]),
    ],
    events []);

interface!(WP_VIEWPORT, "wp_viewport", 1,
    methods [
        ("destroy", "", []),
        ("set_source", "ffff", [N, N, N, N]),
        ("set_destination", "ii", [N, N]),
    ],
    events []);

interface!(ZWP_RELATIVE_POINTER_MANAGER_V1, "zwp_relative_pointer_manager_v1", 1,
    methods [
        ("destroy", "", []),
        ("get_relative_pointer", "no", [iface!(ZWP_RELATIVE_POINTER_V1), N]),
    ],
    events []);

interface!(
    ZWP_RELATIVE_POINTER_V1,
    "zwp_relative_pointer_v1",
    1,
    methods[("destroy", "", [])],
    events[("relative_motion", "uuffff", [N, N, N, N, N, N])]
);

interface!(WP_CURSOR_SHAPE_MANAGER_V1, "wp_cursor_shape_manager_v1", 2,
    methods [
        ("destroy", "", []),
        ("get_pointer", "no", [iface!(WP_CURSOR_SHAPE_DEVICE_V1), N]),
        ("get_tablet_tool_v2", "no", [iface!(WP_CURSOR_SHAPE_DEVICE_V1), N]),
    ],
    events []);

interface!(WP_CURSOR_SHAPE_DEVICE_V1, "wp_cursor_shape_device_v1", 2,
    methods [
        ("destroy", "", []),
        ("set_shape", "uu", [N, N]),
    ],
    events []);
