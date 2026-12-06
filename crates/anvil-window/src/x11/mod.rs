//! The X11 backend over libxcb (opened at runtime, with its extension libraries) and the shared xkb layer.
//!
//! - Keys: XKB `DetectableAutoRepeat` makes a held key arrive as repeated presses without releases, so a press of
//!   a key already down is `repeat: true`. The keymap and state come from libxkbcommon-x11 and follow the
//!   server's XKB `NewKeyboard` / `Map` / `State` notifications.
//! - `MouseMotion` is XInput2 `RawMotion` on the root window (raw, unaccelerated valuators 0 and 1); without
//!   libxcb-xinput or XI 2.0 it is the delta between consecutive pointer positions.
//! - Monitors come from RandR 1.5 `GetMonitors` plus the outputs' mode lists; without RandR the root screen is one
//!   monitor. The scale is `Xft.dpi / 96` from the root's `RESOURCE_MANAGER` property.
//! - Cursors: hidden is an empty 1 × 1 core cursor; custom ones are ARGB32 RENDER cursors (none without
//!   libxcb-render).
//! - Fullscreen and Borderless are the `_NET_WM_STATE_FULLSCREEN` state; Fullscreen also asks the compositor to
//!   step aside (`_NET_WM_BYPASS_COMPOSITOR`).

mod sys;

use crate::xkb::{EVDEV_OFFSET, Keymap, State, Xkb};
use crate::{
    Button, Config, CursorId, Error, Event, Logical, ModState, Mode, MonitorInfo, RawWindow,
};
use alloc::boxed::Box;
use alloc::vec::Vec;
use anvil_platform::time::Instant;
use core::ffi::{c_int, c_void};
use core::ptr::{NonNull, null, null_mut};
use core::time::Duration;
use sys::{Blob, Conn, Cookie, Core, Input, Randr, Render, XkbExt};

/// The window never shrinks below this (logical pixels).
const MIN_SIZE: (u32, u32) = (180, 120);

// Predefined atoms.
const ATOM_ATOM: u32 = 4;
const ATOM_CARDINAL: u32 = 6;
const ATOM_RESOURCE_MANAGER: u32 = 23;
const ATOM_STRING: u32 = 31;
const ATOM_WM_NAME: u32 = 39;
const ATOM_WM_NORMAL_HINTS: u32 = 40;
const ATOM_WM_SIZE_HINTS: u32 = 41;
const ATOM_WM_CLASS: u32 = 67;

// Event masks.
const KEY_PRESS: u32 = 1 << 0;
const KEY_RELEASE: u32 = 1 << 1;
const BUTTON_PRESS: u32 = 1 << 2;
const BUTTON_RELEASE: u32 = 1 << 3;
const LEAVE_WINDOW: u32 = 1 << 5;
const POINTER_MOTION: u32 = 1 << 6;
const EXPOSURE: u32 = 1 << 15;
const STRUCTURE_NOTIFY: u32 = 1 << 17;
const SUBSTRUCTURE_NOTIFY: u32 = 1 << 19;
const SUBSTRUCTURE_REDIRECT: u32 = 1 << 20;
const FOCUS_CHANGE: u32 = 1 << 21;
const PROPERTY_CHANGE: u32 = 1 << 22;

// Window attribute bits.
const CW_BACK_PIXEL: u32 = 1 << 1;
const CW_EVENT_MASK: u32 = 1 << 11;
const CW_CURSOR: u32 = 1 << 14;

// Event types.
const EV_KEY_PRESS: u8 = 2;
const EV_KEY_RELEASE: u8 = 3;
const EV_BUTTON_PRESS: u8 = 4;
const EV_BUTTON_RELEASE: u8 = 5;
const EV_MOTION: u8 = 6;
const EV_LEAVE: u8 = 8;
const EV_FOCUS_IN: u8 = 9;
const EV_FOCUS_OUT: u8 = 10;
const EV_EXPOSE: u8 = 12;
const EV_CONFIGURE: u8 = 22;
const EV_PROPERTY: u8 = 28;
const EV_CLIENT_MESSAGE: u8 = 33;
const EV_GENERIC: u8 = 35;

/// XI2 `XI_RawMotion`.
const XI_RAW_MOTION: u16 = 17;

/// `xcb_xkb_device_spec_t` meaning the core keyboard.
const XKB_USE_CORE_KBD: u16 = 0x100;
/// NewKeyboardNotify | MapNotify | StateNotify.
const XKB_EVENTS: u16 = 1 | 2 | 4;

#[derive(Clone, Copy, Default)]
struct Atoms {
    wm_protocols: u32,
    wm_delete: u32,
    net_wm_name: u32,
    utf8: u32,
    net_wm_pid: u32,
    net_wm_state: u32,
    net_wm_fullscreen: u32,
    bypass: u32,
}

const ATOM_NAMES: [&str; 8] = [
    "WM_PROTOCOLS",
    "WM_DELETE_WINDOW",
    "_NET_WM_NAME",
    "UTF8_STRING",
    "_NET_WM_PID",
    "_NET_WM_STATE",
    "_NET_WM_STATE_FULLSCREEN",
    "_NET_WM_BYPASS_COMPOSITOR",
];

struct Inner {
    window: u32,
    root: u32,
    black_pixel: u32,
    screen_size: (u32, u32),
    msb_first: bool,
    atoms: Atoms,
    size: (u32, u32),
    position: (i16, i16),
    scale: f64,
    fullscreen: bool,
    exposed: bool,
    dead: bool,
    /// The window has the input focus (from the focus events and the startup query).
    focused: bool,
    /// Events seen while mapping, delivered by the first `pump`.
    startup_events: Vec<Event>,
    monitors: Vec<MonitorInfo>,
    monitors_dirty: bool,
    // Keyboard.
    kbd_device: i32,
    xkb_base: u8,
    keymap: Option<Keymap>,
    state: Option<State>,
    keymap_dirty: bool,
    mods: [ModState; 4],
    /// Keycodes currently down (bit per X keycode).
    down: [u64; 4],
    // Pointer.
    xi_opcode: Option<u8>,
    last_pointer: Option<(f64, f64)>,
    // Cursors.
    cursors: Vec<u32>,
    hidden_cursor: u32,
    current_cursor: u32,
    cursor_visible: bool,
    argb_format: u32,
    randr_base: Option<u8>,
    randr: Option<Randr>,
    render: Option<Render>,
    // Keep the extension libraries loaded for the window's life.
    _xkb_ext: Option<XkbExt>,
    _input: Option<Input>,
    xkb: Xkb,
    conn: NonNull<c_void>,
    core: Core,
}

pub struct Window(Box<Inner>);

impl Window {
    pub fn open(config: &Config) -> Result<Window, Error> {
        Inner::open(config).map(|i| Window(Box::new(i)))
    }
    pub fn raw(&self) -> RawWindow {
        self.0.raw()
    }
    pub fn pump(&mut self, timeout: Option<Duration>, sink: &mut impl FnMut(Event)) {
        self.0.pump(timeout, sink);
    }
    pub fn inner_size(&self) -> (u32, u32) {
        self.0.size
    }
    pub fn scale_factor(&self) -> f64 {
        self.0.scale
    }
    pub fn monitors(&self) -> &[MonitorInfo] {
        &self.0.monitors
    }
    pub fn set_title(&mut self, title: &str) {
        self.0.set_title(title);
    }
    pub fn set_mode(&mut self, mode: Mode) {
        self.0.set_mode(mode);
    }
    pub fn request_size(&mut self, physical: (u32, u32)) -> Option<(u32, u32)> {
        self.0.request_size(physical)
    }
    pub fn set_cursor_position(&mut self, x: f64, y: f64) -> Result<(), Error> {
        self.0.set_cursor_position(x, y)
    }
    pub fn set_cursor_visible(&mut self, visible: bool) {
        self.0.set_cursor_visible(visible);
    }
    pub fn create_cursor(&mut self, rgba: &[u8], width: u32, height: u32) -> Option<CursorId> {
        self.0.create_cursor(rgba, width, height)
    }
    pub fn set_cursor(&mut self, cursor: Option<CursorId>) {
        self.0.set_cursor(cursor);
    }
}

/// Runs a core / extension function with the connection as first argument.
macro_rules! xc {
    ($s:expr, $t:ident . $f:ident ( $($a:expr),* )) => {
        // SAFETY: the connection is live until `Drop`; each argument list matches the C signature.
        unsafe { ($t.$f)($s.conn.as_ptr() $(, $a)*) }
    };
    ($s:expr, $f:ident ( $($a:expr),* )) => {
        // SAFETY: the connection is live until `Drop`; each argument list matches the C signature.
        unsafe { ($s.core.$f)($s.conn.as_ptr() $(, $a)*) }
    };
}

fn reply(
    conn: NonNull<c_void>,
    f: unsafe extern "C" fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
    cookie: Cookie,
) -> Option<Blob> {
    // SAFETY: a live connection and the cookie of a request made on it; a null error pointer discards errors.
    let p = unsafe { f(conn.as_ptr(), cookie, null_mut()) };
    // SAFETY: a reply libxcb allocated for us.
    unsafe { Blob::reply(p) }
}

fn physical(logical: u32, scale: f64) -> u32 {
    ((f64::from(logical) * scale + 0.5) as u32).max(1)
}

fn refresh_mhz(dot_clock: u32, htotal: u16, vtotal: u16, flags: u32) -> u32 {
    let mut v = u64::from(vtotal);
    if flags & 0x20 != 0 {
        v *= 2;
    }
    if flags & 0x10 != 0 {
        v /= 2;
    }
    let d = u64::from(htotal) * v;
    (u64::from(dot_clock) * 1000 + d / 2)
        .checked_div(d)
        .map_or(0, |v| v as u32)
}

impl Inner {
    fn open(config: &Config) -> Result<Inner, Error> {
        let xkb = Xkb::open(true)?;
        let core = Core::load(&[c"libxcb.so.1"]).ok_or(Error::Library(c"libxcb.so.1"))?;
        let mut screen_num: c_int = 0;
        // SAFETY: a null display name means `DISPLAY`; the screen number is an out parameter.
        let conn = unsafe { (core.xcb_connect)(null(), &mut screen_num) };
        let conn = NonNull::new(conn).ok_or(Error::NoDisplay)?;
        // SAFETY: a connection returned by xcb_connect (possibly in the error state).
        let failed = unsafe { (core.xcb_connection_has_error)(conn.as_ptr()) } != 0;
        let mut w = Inner {
            window: 0,
            root: 0,
            black_pixel: 0,
            screen_size: (0, 0),
            msb_first: false,
            atoms: Atoms::default(),
            size: (0, 0),
            position: (0, 0),
            scale: 1.0,
            fullscreen: false,
            exposed: false,
            dead: false,
            focused: false,
            startup_events: Vec::new(),
            monitors: Vec::new(),
            monitors_dirty: false,
            kbd_device: 0,
            xkb_base: 0,
            keymap: None,
            state: None,
            keymap_dirty: false,
            mods: [ModState::default(); 4],
            down: [0; 4],
            xi_opcode: None,
            last_pointer: None,
            cursors: Vec::new(),
            hidden_cursor: 0,
            current_cursor: 0,
            cursor_visible: config.cursor_visible,
            argb_format: 0,
            randr_base: None,
            randr: None,
            render: None,
            _xkb_ext: None,
            _input: None,
            xkb,
            conn,
            core,
        };
        if failed {
            return Err(Error::NoDisplay);
        }
        w.find_screen(screen_num)?;
        w.scale = w.read_scale().unwrap_or(1.0);
        w.intern_atoms()?;
        w.setup_keyboard()?;
        w.setup_randr();
        w.setup_input();
        w.setup_render();
        w.create_window(config)?;
        w.monitors = w.query_monitors().unwrap_or_else(|| w.root_monitor());
        w.map_and_wait();
        if !config.cursor_visible {
            w.apply_cursor();
        }
        Ok(w)
    }

    fn find_screen(&mut self, number: c_int) -> Result<(), Error> {
        // SAFETY: a live connection; the setup lives as long as it does.
        let setup = unsafe { (self.core.xcb_get_setup)(self.conn.as_ptr()) };
        if setup.is_null() {
            return Err(Error::Protocol("no X setup"));
        }
        // SAFETY: the setup block is at least 6 bytes (image byte order at 5).
        self.msb_first = unsafe { *setup.add(5) } != 0;
        // SAFETY: a valid setup block.
        let mut it = unsafe { (self.core.xcb_setup_roots_iterator)(setup) };
        for _ in 0..number {
            if it.rem <= 1 {
                break;
            }
            // SAFETY: the iterator is live and has more screens.
            unsafe { (self.core.xcb_screen_next)(&mut it) };
        }
        if it.rem <= 0 || it.data.is_null() {
            return Err(Error::Protocol("no X screen"));
        }
        // SAFETY: the iterator points at a screen inside the setup block.
        let screen = unsafe { &*it.data };
        self.root = screen.root;
        self.black_pixel = screen.black_pixel;
        self.screen_size = (
            u32::from(screen.width_in_pixels),
            u32::from(screen.height_in_pixels),
        );
        Ok(())
    }

    fn intern_atoms(&mut self) -> Result<(), Error> {
        let cookies: Vec<Cookie> = ATOM_NAMES
            .iter()
            .map(|n| xc!(self, xcb_intern_atom(0, n.len() as u16, n.as_ptr().cast())))
            .collect();
        let mut ids = [0u32; 8];
        for (id, cookie) in ids.iter_mut().zip(cookies) {
            *id = reply(self.conn, self.core.xcb_intern_atom_reply, cookie).map_or(0, |r| r.u32(8));
        }
        if ids.contains(&0) {
            return Err(Error::Protocol("atom lookup failed"));
        }
        self.atoms = Atoms {
            wm_protocols: ids[0],
            wm_delete: ids[1],
            net_wm_name: ids[2],
            utf8: ids[3],
            net_wm_pid: ids[4],
            net_wm_state: ids[5],
            net_wm_fullscreen: ids[6],
            bypass: ids[7],
        };
        Ok(())
    }

    /// The extension's first event number, when the server has it.
    fn ext_first_event(&self, id: Option<NonNull<c_void>>) -> Option<(u8, u8)> {
        let id = id?;
        // SAFETY: `id` is an `xcb_extension_t` exported by the extension's library.
        let data = unsafe { (self.core.xcb_get_extension_data)(self.conn.as_ptr(), id.as_ptr()) };
        // SAFETY: a non-null result points at libxcb's cached reply.
        let data = unsafe { data.as_ref() }?;
        (data.present != 0).then_some((data.major_opcode, data.first_event))
    }

    fn setup_keyboard(&mut self) -> Result<(), Error> {
        let ext = XkbExt::load(&[c"libxcb-xkb.so.1"]).ok_or(Error::Library(c"libxcb-xkb.so.1"))?;
        self.kbd_device = self
            .xkb
            .x11_setup(self.conn)
            .ok_or(Error::Protocol("the XKB extension is unavailable"))?;
        let (_, first) = self
            .ext_first_event(ext.extension(c"xcb_xkb_id"))
            .ok_or(Error::Protocol("the XKB extension is unavailable"))?;
        self.xkb_base = first;
        // DetectableAutoRepeat (1): a held key repeats as presses without releases.
        let cookie = xc!(
            self,
            ext.xcb_xkb_per_client_flags(XKB_USE_CORE_KBD, 1, 1, 0, 0, 0)
        );
        let _supported = reply(self.conn, ext.xcb_xkb_per_client_flags_reply, cookie);
        // All details of the three events, and every map part for MapNotify.
        xc!(
            self,
            ext.xcb_xkb_select_events(
                XKB_USE_CORE_KBD,
                XKB_EVENTS,
                0,
                XKB_EVENTS,
                0xff,
                0xff,
                null()
            )
        );
        self._xkb_ext = Some(ext);
        self.load_keymap();
        if self.keymap.is_none() || self.state.is_none() {
            return Err(Error::Protocol("no XKB keymap"));
        }
        Ok(())
    }

    /// Replaces the keymap and state with the server's current ones.
    fn load_keymap(&mut self) {
        let keymap = self.xkb.x11_keymap(self.conn, self.kbd_device);
        let state = keymap
            .as_ref()
            .and_then(|k| self.xkb.x11_state(k, self.conn, self.kbd_device));
        match (keymap, state) {
            (Some(k), Some(s)) => {
                if let Some(old) = self.keymap.replace(k) {
                    old.release(&self.xkb);
                }
                if let Some(old) = self.state.replace(s) {
                    old.release(&self.xkb);
                }
            }
            (Some(k), None) => k.release(&self.xkb),
            _ => {}
        }
    }

    fn setup_randr(&mut self) {
        let Some(randr) = Randr::load(&[c"libxcb-randr.so.0"]) else {
            return;
        };
        let Some((_, first)) = self.ext_first_event(randr.extension(c"xcb_randr_id")) else {
            return;
        };
        let cookie = xc!(self, randr.xcb_randr_query_version(1, 5));
        let Some(v) = reply(self.conn, randr.xcb_randr_query_version_reply, cookie) else {
            return;
        };
        // GetMonitors needs 1.5.
        if (v.u32(8), v.u32(12)) < (1, 5) {
            return;
        }
        // ScreenChange | CrtcChange | OutputChange.
        xc!(self, randr.xcb_randr_select_input(self.root, 1 | 2 | 4));
        self.randr_base = Some(first);
        self.randr = Some(randr);
    }

    fn setup_input(&mut self) {
        let Some(input) = Input::load(&[c"libxcb-xinput.so.0"]) else {
            return;
        };
        let Some((opcode, _)) = self.ext_first_event(input.extension(c"xcb_input_id")) else {
            return;
        };
        let cookie = xc!(self, input.xcb_input_xi_query_version(2, 0));
        let Some(v) = reply(self.conn, input.xcb_input_xi_query_version_reply, cookie) else {
            return;
        };
        if v.u16(8) < 2 {
            return;
        }
        #[repr(C)]
        struct EventMask {
            device_id: u16,
            mask_len: u16,
            mask: u32,
        }
        // XIAllMasterDevices = 1; the mask is one 32-bit word.
        let mask = EventMask {
            device_id: 1,
            mask_len: 1,
            mask: 1 << XI_RAW_MOTION,
        };
        xc!(
            self,
            input.xcb_input_xi_select_events(self.root, 1, (&raw const mask).cast())
        );
        self.xi_opcode = Some(opcode);
        self._input = Some(input);
    }

    fn setup_render(&mut self) {
        let Some(render) = Render::load(&[c"libxcb-render.so.0"]) else {
            return;
        };
        let cookie = xc!(self, render.xcb_render_query_version(0, 11));
        if reply(self.conn, render.xcb_render_query_version_reply, cookie).is_none() {
            return;
        }
        let cookie = xc!(self, render.xcb_render_query_pict_formats());
        let Some(formats) = reply(
            self.conn,
            render.xcb_render_query_pict_formats_reply,
            cookie,
        ) else {
            return;
        };
        let count = formats.u32(8) as usize;
        for i in 0..count {
            let o = 32 + i * 28;
            // Direct (1) depth 32 with alpha in bits 24..32 and BGR below: ARGB32.
            let argb = formats.u8(o + 4) == 1
                && formats.u8(o + 5) == 32
                && (formats.u16(o + 8), formats.u16(o + 10)) == (16, 0xff)
                && (formats.u16(o + 12), formats.u16(o + 14)) == (8, 0xff)
                && (formats.u16(o + 16), formats.u16(o + 18)) == (0, 0xff)
                && (formats.u16(o + 20), formats.u16(o + 22)) == (24, 0xff);
            if argb {
                self.argb_format = formats.u32(o);
                break;
            }
        }
        if self.argb_format != 0 {
            self.render = Some(render);
        }
    }

    fn change_prop(
        &self,
        window: u32,
        property: u32,
        ty: u32,
        format: u8,
        count: usize,
        data: *const c_void,
    ) {
        xc!(
            self,
            xcb_change_property(0, window, property, ty, format, count as u32, data)
        );
    }

    fn prop32(&self, property: u32, ty: u32, values: &[u32]) {
        self.change_prop(
            self.window,
            property,
            ty,
            32,
            values.len(),
            values.as_ptr().cast(),
        );
    }

    fn write_title(&self, title: &str) {
        self.change_prop(
            self.window,
            self.atoms.net_wm_name,
            self.atoms.utf8,
            8,
            title.len(),
            title.as_ptr().cast(),
        );
        self.change_prop(
            self.window,
            ATOM_WM_NAME,
            self.atoms.utf8,
            8,
            title.len(),
            title.as_ptr().cast(),
        );
    }

    fn create_window(&mut self, config: &Config) -> Result<(), Error> {
        self.window = xc!(self, xcb_generate_id());
        let (w, h) = (
            physical(config.logical_size.0, self.scale),
            physical(config.logical_size.1, self.scale),
        );
        let events = EXPOSURE
            | STRUCTURE_NOTIFY
            | FOCUS_CHANGE
            | KEY_PRESS
            | KEY_RELEASE
            | BUTTON_PRESS
            | BUTTON_RELEASE
            | POINTER_MOTION
            | LEAVE_WINDOW
            | PROPERTY_CHANGE;
        let values = [self.black_pixel, events];
        xc!(
            self,
            xcb_create_window(
                0,
                self.window,
                self.root,
                0,
                0,
                w.min(u32::from(u16::MAX)) as u16,
                h.min(u32::from(u16::MAX)) as u16,
                0,
                1,
                0,
                CW_BACK_PIXEL | CW_EVENT_MASK,
                values.as_ptr().cast()
            )
        );
        self.size = (w, h);

        self.write_title(&config.title);
        self.prop32(self.atoms.wm_protocols, ATOM_ATOM, &[self.atoms.wm_delete]);
        // WM_CLASS: instance and class name.
        let class = alloc::format!("{0}\0{0}\0", config.app_id);
        let class = class.as_bytes();
        self.change_prop(
            self.window,
            ATOM_WM_CLASS,
            ATOM_STRING,
            8,
            class.len(),
            class.as_ptr().cast(),
        );
        // SAFETY: getpid has no preconditions.
        let pid = unsafe { libc::getpid() } as u32;
        self.prop32(self.atoms.net_wm_pid, ATOM_CARDINAL, &[pid]);
        // XSizeHints: flags (PMinSize), four obsolete words, then min width / height.
        let mut hints = [0u32; 18];
        hints[0] = 1 << 4;
        hints[5] = physical(MIN_SIZE.0, self.scale);
        hints[6] = physical(MIN_SIZE.1, self.scale);
        self.prop32(ATOM_WM_NORMAL_HINTS, ATOM_WM_SIZE_HINTS, &hints);

        // A window mapped with `_NET_WM_STATE` set starts in that state.
        if config.mode != Mode::Windowed {
            self.prop32(
                self.atoms.net_wm_state,
                ATOM_ATOM,
                &[self.atoms.net_wm_fullscreen],
            );
            self.fullscreen = true;
        }
        self.prop32(
            self.atoms.bypass,
            ATOM_CARDINAL,
            &[u32::from(config.mode == Mode::Fullscreen)],
        );

        // The root's property changes tell us when `Xft.dpi` changes.
        xc!(
            self,
            xcb_change_window_attributes(
                self.root,
                CW_EVENT_MASK,
                [PROPERTY_CHANGE].as_ptr().cast()
            )
        );
        Ok(())
    }

    fn map_and_wait(&mut self) {
        xc!(self, xcb_map_window(self.window));
        xc!(self, xcb_flush());
        let start = Instant::now();
        let limit = Duration::from_secs(2);
        let mut batch = alloc::vec![Event::Focused(false)];
        while !self.exposed {
            self.drain(&mut |event| batch.push(event));
            let left = limit.saturating_sub(start.elapsed());
            if self.exposed || left.is_zero() || self.dead {
                break;
            }
            self.wait_fd(Some(left));
        }
        let cookie = xc!(self, xcb_get_geometry(self.window));
        if let Some(g) = reply(self.conn, self.core.xcb_get_geometry_reply, cookie) {
            // xcb_get_geometry_reply_t: depth, root, x, y, width, height.
            let size = (u32::from(g.u16(16)), u32::from(g.u16(18)));
            if size != self.size {
                self.size = size;
                batch.push(Event::Resized {
                    width: size.0,
                    height: size.1,
                });
            }
        }
        // The focus events may predate the mapping (or never come on an unfocused launch): ask the server.
        let cookie = xc!(self, xcb_get_input_focus());
        if let Some(f) = reply(self.conn, self.core.xcb_get_input_focus_reply, cookie) {
            // xcb_get_input_focus_reply_t: revert_to, sequence, length, focus.
            let focused = f.u32(8) == self.window;
            if focused != self.focused {
                self.focused = focused;
                if !focused {
                    self.down = [0; 4];
                }
                batch.push(Event::Focused(focused));
            }
        }
        self.startup_events = batch;
    }

    pub fn raw(&self) -> RawWindow {
        RawWindow::Xcb {
            connection: self.conn,
            window: self.window,
        }
    }

    pub fn set_title(&mut self, title: &str) {
        self.write_title(title);
        xc!(self, xcb_flush());
    }

    pub fn set_mode(&mut self, mode: Mode) {
        let fullscreen = mode != Mode::Windowed;
        self.prop32(
            self.atoms.bypass,
            ATOM_CARDINAL,
            &[u32::from(mode == Mode::Fullscreen)],
        );
        // ClientMessage `_NET_WM_STATE` (remove 0 / add 1, the state, no second state, source: application).
        let mut msg = [0u32; 8];
        msg[0] = u32::from(EV_CLIENT_MESSAGE) | (32 << 8);
        msg[1] = self.window;
        msg[2] = self.atoms.net_wm_state;
        msg[3] = u32::from(fullscreen);
        msg[4] = self.atoms.net_wm_fullscreen;
        msg[6] = 1;
        xc!(
            self,
            xcb_send_event(
                0,
                self.root,
                SUBSTRUCTURE_REDIRECT | SUBSTRUCTURE_NOTIFY,
                msg.as_ptr().cast()
            )
        );
        self.fullscreen = fullscreen;
        xc!(self, xcb_flush());
    }

    pub fn request_size(&mut self, physical: (u32, u32)) -> Option<(u32, u32)> {
        if self.fullscreen {
            return None;
        }
        // `self.size` stays what the server confirmed (`ConfigureNotify`); the request may be clamped or refused.
        let values = [physical.0.max(1), physical.1.max(1)];
        xc!(
            self,
            xcb_configure_window(self.window, 0x0c, values.as_ptr().cast())
        );
        xc!(self, xcb_flush());
        None
    }

    pub fn set_cursor_position(&mut self, x: f64, y: f64) -> Result<(), Error> {
        xc!(
            self,
            xcb_warp_pointer(0, self.window, 0, 0, 0, 0, x as i16, y as i16)
        );
        xc!(self, xcb_flush());
        Ok(())
    }

    pub fn set_cursor_visible(&mut self, visible: bool) {
        self.cursor_visible = visible;
        self.apply_cursor();
    }

    pub fn create_cursor(&mut self, rgba: &[u8], width: u32, height: u32) -> Option<CursorId> {
        if self.render.is_none() || width == 0 || height == 0 || width > 512 || height > 512 {
            return None;
        }
        if rgba.len() != width as usize * height as usize * 4 {
            return None;
        }
        // Premultiplied ARGB32 in the server's byte order.
        let mut data = Vec::with_capacity(rgba.len());
        for px in rgba.as_chunks::<4>().0 {
            let a = u32::from(px[3]);
            let pm = |c: u8| ((u32::from(c) * a + 127) / 255) as u8;
            let (r, g, b) = (pm(px[0]), pm(px[1]), pm(px[2]));
            if self.msb_first {
                data.extend_from_slice(&[px[3], r, g, b]);
            } else {
                data.extend_from_slice(&[b, g, r, px[3]]);
            }
        }
        let pixmap = xc!(self, xcb_generate_id());
        let gc = xc!(self, xcb_generate_id());
        let picture = xc!(self, xcb_generate_id());
        let cursor = xc!(self, xcb_generate_id());
        xc!(
            self,
            xcb_create_pixmap(32, pixmap, self.window, width as u16, height as u16)
        );
        xc!(self, xcb_create_gc(gc, pixmap, 0, null()));
        // ZPixmap (2), depth 32.
        xc!(
            self,
            xcb_put_image(
                2,
                pixmap,
                gc,
                width as u16,
                height as u16,
                0,
                0,
                0,
                32,
                data.len() as u32,
                data.as_ptr()
            )
        );
        let render = self.render.as_ref()?;
        xc!(
            self,
            render.xcb_render_create_picture(picture, pixmap, self.argb_format, 0, null())
        );
        xc!(self, render.xcb_render_create_cursor(cursor, picture, 0, 0));
        xc!(self, render.xcb_render_free_picture(picture));
        xc!(self, xcb_free_gc(gc));
        xc!(self, xcb_free_pixmap(pixmap));
        xc!(self, xcb_flush());
        self.cursors.push(cursor);
        Some(CursorId(cursor))
    }

    /// `None` returns to the inherited (default) cursor.
    pub fn set_cursor(&mut self, cursor: Option<CursorId>) {
        match cursor {
            None => {
                self.current_cursor = 0;
                self.apply_cursor();
            }
            Some(cursor) => {
                if self.cursors.contains(&cursor.0) {
                    self.current_cursor = cursor.0;
                    self.apply_cursor();
                }
            }
        }
    }

    /// An empty 1 × 1 core cursor.
    fn make_hidden_cursor(&mut self) {
        let pixmap = xc!(self, xcb_generate_id());
        let gc = xc!(self, xcb_generate_id());
        let cursor = xc!(self, xcb_generate_id());
        xc!(self, xcb_create_pixmap(1, pixmap, self.window, 1, 1));
        xc!(self, xcb_create_gc(gc, pixmap, 0, null()));
        // Bitmap (0) of one zero row, padded to 4 bytes.
        let zero = [0u8; 4];
        xc!(
            self,
            xcb_put_image(0, pixmap, gc, 1, 1, 0, 0, 0, 1, 4, zero.as_ptr())
        );
        xc!(
            self,
            xcb_create_cursor(cursor, pixmap, pixmap, 0, 0, 0, 0, 0, 0, 0, 0)
        );
        xc!(self, xcb_free_gc(gc));
        xc!(self, xcb_free_pixmap(pixmap));
        self.hidden_cursor = cursor;
    }

    fn apply_cursor(&mut self) {
        if !self.cursor_visible && self.hidden_cursor == 0 {
            self.make_hidden_cursor();
        }
        let id = if self.cursor_visible || self.hidden_cursor == 0 {
            self.current_cursor
        } else {
            self.hidden_cursor
        };
        xc!(
            self,
            xcb_change_window_attributes(self.window, CW_CURSOR, (&raw const id).cast())
        );
        xc!(self, xcb_flush());
    }

    /// `Xft.dpi / 96` from the root's `RESOURCE_MANAGER`.
    fn read_scale(&self) -> Option<f64> {
        let cookie = xc!(
            self,
            xcb_get_property(0, self.root, ATOM_RESOURCE_MANAGER, ATOM_STRING, 0, 8192)
        );
        let r = reply(self.conn, self.core.xcb_get_property_reply, cookie)?;
        let len = r.u32(16) as usize;
        let text = core::str::from_utf8(r.bytes().get(32..32 + len)?).ok()?;
        let dpi = text
            .lines()
            .find_map(|l| l.strip_prefix("Xft.dpi:"))?
            .trim()
            .parse::<f64>()
            .ok()?;
        (dpi > 0.0).then_some(dpi / 96.0)
    }

    fn root_monitor(&self) -> Vec<MonitorInfo> {
        let size = self.screen_size;
        alloc::vec![MonitorInfo {
            size,
            position: (0, 0),
            primary: true,
            modes: alloc::vec![(size.0, size.1, 0)]
        }]
    }

    /// RandR monitors with their output modes; `None` without RandR or on a failed query.
    fn query_monitors(&self) -> Option<Vec<MonitorInfo>> {
        let randr = self.randr.as_ref()?;
        let c_monitors = xc!(self, randr.xcb_randr_get_monitors(self.root, 1));
        let c_resources = xc!(
            self,
            randr.xcb_randr_get_screen_resources_current(self.root)
        );
        let monitors = reply(self.conn, randr.xcb_randr_get_monitors_reply, c_monitors)?;
        let resources = reply(
            self.conn,
            randr.xcb_randr_get_screen_resources_current_reply,
            c_resources,
        )?;

        struct Raw {
            info: MonitorInfo,
            outputs: Vec<u32>,
        }
        let mut raw: Vec<Raw> = Vec::new();
        let mut off = 32;
        for _ in 0..monitors.u32(12) {
            if off + 24 > monitors.bytes().len() {
                break;
            }
            // xcb_randr_monitor_info_t: name, primary, automatic, nOutput, x, y, width, height, mm sizes, outputs.
            let outputs: Vec<u32> = (0..usize::from(monitors.u16(off + 6)))
                .map(|i| monitors.u32(off + 24 + 4 * i))
                .collect();
            raw.push(Raw {
                info: MonitorInfo {
                    size: (
                        u32::from(monitors.u16(off + 12)),
                        u32::from(monitors.u16(off + 14)),
                    ),
                    position: (
                        i32::from(monitors.i16(off + 8)),
                        i32::from(monitors.i16(off + 10)),
                    ),
                    primary: monitors.u8(off + 4) != 0,
                    modes: Vec::new(),
                },
                outputs,
            });
            off += 24 + 4 * usize::from(monitors.u16(off + 6));
        }
        if raw.is_empty() {
            return None;
        }

        // Every output's mode ids, requested together.
        let config_timestamp = resources.u32(12);
        let mut wanted: Vec<u32> = raw.iter().flat_map(|m| m.outputs.iter().copied()).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let cookies: Vec<(u32, Cookie)> = wanted
            .iter()
            .map(|&o| {
                (
                    o,
                    xc!(self, randr.xcb_randr_get_output_info(o, config_timestamp)),
                )
            })
            .collect();
        let mut output_modes: Vec<(u32, Vec<u32>)> = Vec::new();
        for (output, cookie) in cookies {
            if let Some(info) = reply(self.conn, randr.xcb_randr_get_output_info_reply, cookie) {
                let first = 36 + 4 * usize::from(info.u16(26));
                let ids = (0..usize::from(info.u16(28)))
                    .map(|i| info.u32(first + 4 * i))
                    .collect();
                output_modes.push((output, ids));
            }
        }

        // Mode ids to (width, height, mHz).
        let n_crtcs = usize::from(resources.u16(16));
        let n_outputs = usize::from(resources.u16(18));
        let n_modes = usize::from(resources.u16(20));
        let modes_off = 32 + 4 * (n_crtcs + n_outputs);
        let mode_of = |id: u32| {
            (0..n_modes)
                .map(|i| modes_off + 32 * i)
                .find(|&o| resources.u32(o) == id)
                .map(|o| {
                    let (dot_clock, htotal, vtotal, flags) = (
                        resources.u32(o + 8),
                        resources.u16(o + 16),
                        resources.u16(o + 24),
                        resources.u32(o + 28),
                    );
                    (
                        u32::from(resources.u16(o + 4)),
                        u32::from(resources.u16(o + 6)),
                        refresh_mhz(dot_clock, htotal, vtotal, flags),
                    )
                })
        };

        let mut out = Vec::with_capacity(raw.len());
        for m in raw {
            let mut info = m.info;
            for output in &m.outputs {
                let Some((_, ids)) = output_modes.iter().find(|(o, _)| o == output) else {
                    continue;
                };
                for mode in ids.iter().filter_map(|&id| mode_of(id)) {
                    if !info.modes.contains(&mode) {
                        info.modes.push(mode);
                    }
                }
            }
            if info.modes.is_empty() {
                info.modes.push((info.size.0, info.size.1, 0));
            }
            out.push(info);
        }
        if !out.iter().any(|m| m.primary) {
            out[0].primary = true;
        }
        Some(out)
    }

    fn wait_fd(&self, timeout: Option<Duration>) {
        let mut pfd = libc::pollfd {
            fd: xc!(self, xcb_get_file_descriptor()),
            events: libc::POLLIN,
            revents: 0,
        };
        let ms = match timeout {
            None => -1,
            Some(d) => i32::try_from(d.as_millis() + u128::from(d.subsec_nanos() % 1_000_000 != 0))
                .unwrap_or(i32::MAX),
        };
        // SAFETY: one valid pollfd; an EINTR return just ends the wait early.
        unsafe { libc::poll(&mut pfd, 1, ms) };
    }

    pub fn pump(&mut self, timeout: Option<Duration>, sink: &mut impl FnMut(Event)) {
        if !self.startup_events.is_empty() {
            for event in core::mem::take(&mut self.startup_events) {
                sink(event);
            }
            if !self.dead {
                xc!(self, xcb_flush());
                self.drain(sink);
            }
            return;
        }
        if self.dead {
            return;
        }
        xc!(self, xcb_flush());
        if self.drain(sink) || timeout == Some(Duration::ZERO) || self.dead {
            return;
        }
        self.wait_fd(timeout);
        self.drain(sink);
    }

    fn drain(&mut self, sink: &mut impl FnMut(Event)) -> bool {
        let mut any = false;
        loop {
            let p = xc!(self, xcb_poll_for_event());
            // SAFETY: an event libxcb allocated for us (Blob frees it).
            let Some(ev) = (unsafe { Blob::event(p) }) else {
                break;
            };
            any = true;
            self.handle(&ev, sink);
        }
        if self.keymap_dirty {
            self.refresh_keymap(sink);
        }
        if self.monitors_dirty {
            self.monitors_dirty = false;
            self.monitors = self.query_monitors().unwrap_or_else(|| self.root_monitor());
            sink(Event::MonitorsChanged);
        }
        if !self.dead && xc!(self, xcb_connection_has_error()) != 0 {
            self.dead = true;
            sink(Event::CloseRequested);
        }
        any
    }

    fn refresh_keymap(&mut self, sink: &mut impl FnMut(Event)) {
        self.keymap_dirty = false;
        self.load_keymap();
        self.emit_modifiers(sink);
    }

    fn emit_modifiers(&mut self, sink: &mut impl FnMut(Event)) {
        let Some(state) = &self.state else { return };
        let mods = self.xkb.modifiers(state);
        if mods != self.mods {
            self.mods = mods;
            sink(Event::Modifiers {
                shift: mods[0],
                control: mods[1],
                alt: mods[2],
                super_: mods[3],
            });
        }
    }

    fn handle(&mut self, ev: &Blob, sink: &mut impl FnMut(Event)) {
        let kind = ev.u8(0) & 0x7f;
        match kind {
            EV_KEY_PRESS | EV_KEY_RELEASE => self.handle_key(ev.u8(1), kind == EV_KEY_PRESS, sink),
            EV_BUTTON_PRESS | EV_BUTTON_RELEASE => {
                let pressed = kind == EV_BUTTON_PRESS;
                let n = ev.u8(1);
                let wheel = |x: f32, y: f32| Event::Wheel { lines: true, x, y };
                match n {
                    4..=7 => {
                        if pressed {
                            sink(match n {
                                4 => wheel(0.0, 1.0),
                                5 => wheel(0.0, -1.0),
                                6 => wheel(-1.0, 0.0),
                                _ => wheel(1.0, 0.0),
                            });
                        }
                    }
                    _ => {
                        let button = match n {
                            1 => Button::Left,
                            2 => Button::Middle,
                            3 => Button::Right,
                            8 => Button::Back,
                            9 => Button::Forward,
                            // X buttons 10 and up are the sixth button and on.
                            n => Button::Other(u16::from(n).saturating_sub(4)),
                        };
                        sink(Event::MouseButton { button, pressed });
                    }
                }
            }
            EV_MOTION => {
                let (x, y) = (f64::from(ev.i16(24)), f64::from(ev.i16(26)));
                if self.xi_opcode.is_none()
                    && let Some((px, py)) = self.last_pointer
                    && (px, py) != (x, y)
                {
                    sink(Event::MouseMotion {
                        dx: x - px,
                        dy: y - py,
                    });
                }
                self.last_pointer = Some((x, y));
                sink(Event::PointerMoved { x, y });
            }
            EV_LEAVE => {
                // Mode Normal; grabs and ungrabs also send leave events.
                if ev.u8(30) == 0 {
                    self.last_pointer = None;
                    sink(Event::PointerLeft);
                }
            }
            EV_FOCUS_IN | EV_FOCUS_OUT => {
                // Mode Normal (0) or WhileGrabbed (3); detail up to Nonlinear (4), not the pointer / root / none.
                let (detail, mode) = (ev.u8(1), ev.u8(8));
                if matches!(mode, 0 | 3) && detail <= 4 {
                    let focused = kind == EV_FOCUS_IN;
                    self.focused = focused;
                    if !focused {
                        self.down = [0; 4];
                    }
                    sink(Event::Focused(focused));
                }
            }
            EV_EXPOSE => self.exposed = true,
            EV_CONFIGURE => {
                self.exposed = true;
                let (x, y) = (ev.i16(16), ev.i16(18));
                let size = (u32::from(ev.u16(20)), u32::from(ev.u16(22)));
                if size != self.size {
                    self.size = size;
                    sink(Event::Resized {
                        width: size.0,
                        height: size.1,
                    });
                }
                if (x, y) != self.position {
                    self.position = (x, y);
                    sink(Event::Moved);
                }
            }
            EV_PROPERTY => {
                if ev.u32(4) == self.root && ev.u32(8) == ATOM_RESOURCE_MANAGER {
                    let scale = self.read_scale().unwrap_or(1.0);
                    if (scale - self.scale).abs() > 1e-9 {
                        self.scale = scale;
                        sink(Event::ScaleFactor(scale));
                    }
                }
            }
            EV_CLIENT_MESSAGE => {
                if ev.u32(8) == self.atoms.wm_protocols && ev.u32(12) == self.atoms.wm_delete {
                    sink(Event::CloseRequested);
                }
            }
            EV_GENERIC => {
                if self.focused
                    && Some(ev.u8(1)) == self.xi_opcode
                    && ev.u16(8) == XI_RAW_MOTION
                    && let Some((dx, dy)) = raw_motion(ev)
                    && (dx != 0.0 || dy != 0.0)
                {
                    sink(Event::MouseMotion { dx, dy });
                }
            }
            k if self.randr_base.is_some_and(|b| k == b || k == b + 1) => {
                self.monitors_dirty = true
            }
            k if k == self.xkb_base && i32::from(ev.u8(8)) == self.kbd_device => match ev.u8(1) {
                0 | 1 => self.keymap_dirty = true,
                2 => {
                    if let Some(state) = &self.state {
                        // base / latched / locked modifiers, and the effective group as the locked layout.
                        self.xkb.update_mask(
                            state,
                            u32::from(ev.u8(10)),
                            u32::from(ev.u8(11)),
                            u32::from(ev.u8(12)),
                            u32::from(ev.u8(13)),
                        );
                    }
                    self.emit_modifiers(sink);
                }
                _ => {}
            },
            _ => {}
        }
    }

    fn handle_key(&mut self, detail: u8, pressed: bool, sink: &mut impl FnMut(Event)) {
        if u32::from(detail) < EVDEV_OFFSET {
            return;
        }
        if self.keymap_dirty {
            self.refresh_keymap(sink);
        }
        let code = u16::from(detail) - EVDEV_OFFSET as u16;
        let (word, bit) = (usize::from(detail / 64), 1u64 << (detail % 64));
        let was_down = self.down[word] & bit != 0;
        if pressed {
            self.down[word] |= bit;
        } else {
            self.down[word] &= !bit;
        }
        let logical = self
            .state
            .as_ref()
            .map_or(Logical::None, |s| self.xkb.logical(s, code));
        sink(Event::Key {
            code,
            logical,
            pressed,
            repeat: pressed && was_down,
        });
    }
}

/// The unaccelerated (raw) valuators 0 and 1 of an XI2 raw event: header, valuator mask, then the transformed
/// values and the raw values, each a 32.32 fixed-point number per set mask bit.
fn raw_motion(ev: &Blob) -> Option<(f64, f64)> {
    let mask_off = 36;
    let vals = mask_off + 4 * usize::from(ev.u16(22));
    let mask = ev.bytes().get(mask_off..vals)?;
    let set = |k: usize| mask.get(k / 8).is_some_and(|b| (b >> (k % 8)) & 1 == 1);
    let count: usize = mask.iter().map(|b| b.count_ones() as usize).sum();
    let raw = vals + 8 * count;
    if raw + 8 * count > ev.bytes().len() {
        return None;
    }
    let value = |k: usize| {
        if !set(k) {
            return 0.0;
        }
        let at = raw + 8 * (0..k).filter(|&j| set(j)).count();
        f64::from(ev.i32(at)) + f64::from(ev.u32(at + 4)) / 4_294_967_296.0
    };
    Some((value(0), value(1)))
}

impl Drop for Inner {
    fn drop(&mut self) {
        for cursor in core::mem::take(&mut self.cursors) {
            xc!(self, xcb_free_cursor(cursor));
        }
        if self.hidden_cursor != 0 {
            xc!(self, xcb_free_cursor(self.hidden_cursor));
        }
        if self.window != 0 {
            xc!(self, xcb_destroy_window(self.window));
        }
        xc!(self, xcb_flush());
        if let Some(k) = self.keymap.take() {
            k.release(&self.xkb);
        }
        if let Some(s) = self.state.take() {
            s.release(&self.xkb);
        }
        // SAFETY: the connection is live and not used again.
        unsafe { (self.core.xcb_disconnect)(self.conn.as_ptr()) };
    }
}
