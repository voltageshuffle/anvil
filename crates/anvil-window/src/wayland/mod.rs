//! The Wayland backend: libwayland-client through `dlopen` (`ffi`), the extension protocol tables
//! (`protocols`) and the event listeners (`listeners`).
//!
//! Everything lives in one heap-allocated [`Inner`] whose address is the user data of every listener. libwayland
//! calls the listeners only from inside `wl_display_dispatch_pending` / `roundtrip`; they push [`Event`]s into
//! `Inner::events`, and [`Window::pump`] hands them to the sink in order afterwards. While a dispatch runs, the
//! caller holds only the raw pointer, never a reference into `Inner`.
//!
//! The renderer's swapchain owns the main surface's buffers. We only attach buffers to our own cursor surface, and
//! commit the main surface without one for scale and size limits.
//!
//! Note: no window decorations: the compositor decides whether the window gets a frame (no xdg-decoration).
//!
//! Scale: `wp_fractional_scale_v1` with `wp_viewport` when both exist (the renderer's buffer is physical, the
//! viewport destination is the logical size); otherwise the integer scale from `wl_surface.preferred_buffer_scale`
//! (v6) or the entered outputs, applied with `set_buffer_scale`.

mod ffi;
mod listeners;
mod protocols;

use crate::xkb::{Keymap, State as XkbState, Xkb};
use crate::{Config, CursorId, Error, Event, Logical, Mode, MonitorInfo, RawWindow};
use alloc::boxed::Box;
use alloc::ffi::CString;
use alloc::vec::Vec;
use anvil_platform::dylib::Library;
use anvil_platform::time::Instant;
use core::ffi::{c_int, c_void};
use core::ptr::{NonNull, null, null_mut};
use core::time::Duration;
use ffi::{Core, Fns, Proxy, create, send};
use protocols::iface;

const NULL: *const c_void = null();
const MIN_LOGICAL: (u32, u32) = (180, 120);
/// `wp_cursor_shape_device_v1.shape.default`.
const SHAPE_DEFAULT: u32 = 1;
/// Key repeat before the compositor says otherwise (keys per second, delay in ms).
const DEFAULT_REPEAT: (i32, i32) = (25, 600);

struct Output {
    /// The registry name, to match `global_remove`.
    name: u32,
    proxy: Proxy,
    position: (i32, i32),
    size: (u32, u32),
    scale: i32,
    modes: Vec<(u32, u32, u32)>,
}

/// What the last `xdg_toplevel.configure` said, applied at `xdg_surface.configure`.
#[derive(Default)]
struct Pending {
    size: (i32, i32),
    fullscreen: bool,
    maximized: bool,
    tiled: bool,
}

/// Pointer axis events of one `wl_pointer.frame`.
#[derive(Default)]
struct Axis {
    pixels: [f64; 2],
    value120: [i32; 2],
    discrete: [i32; 2],
    seen: bool,
}

struct Inner {
    fns: Fns,
    core: Core,
    xkb: Xkb,
    keymap: Option<Keymap>,
    kstate: Option<XkbState>,
    display: Proxy,
    registry: Proxy,

    compositor: Proxy,
    wm_base: Proxy,
    seat: Proxy,
    seat_version: u32,
    shm: Proxy,
    frac_mgr: Proxy,
    viewporter: Proxy,
    relptr_mgr: Proxy,
    shape_mgr: Proxy,

    surface: Proxy,
    xdg_surface: Proxy,
    toplevel: Proxy,
    frac: Proxy,
    viewport: Proxy,
    pointer: Proxy,
    keyboard: Proxy,
    relptr: Proxy,
    shape_dev: Proxy,

    outputs: Vec<Output>,
    monitors: Vec<MonitorInfo>,
    /// Outputs the main surface is on (for the integer scale).
    entered: Vec<Proxy>,
    events: Vec<Event>,
    dead: bool,
    close_sent: bool,

    logical: (u32, u32),
    /// The size a floating window returns to when the compositor lets the client choose.
    restore: (u32, u32),
    scale: f64,
    frac_scale: Option<f64>,
    surface_scale: Option<i32>,
    buffer_scale: i32,
    last_sent: Option<(u32, u32)>,
    pending: Pending,
    configured: bool,
    fullscreen: bool,
    maximized: bool,
    tiled: bool,

    pointer_in: bool,
    keyboard_focused: bool,
    enter_serial: u32,
    pointer_pos: (f64, f64),
    axis: Axis,

    repeat_key: Option<u16>,
    repeat_next: Option<Instant>,
    repeat_rate: i32,
    repeat_delay: i32,

    cursors: Vec<Proxy>,
    cursor_sizes: Vec<(u32, u32)>,
    cursor_surface: Proxy,
    cursor_choice: Option<usize>,
    /// Lazily baked SHM arrow for the default cursor when `wp_cursor_shape_v1` is missing, at
    /// `default_arrow_scale` times 16 pixels a side.
    default_arrow: Proxy,
    default_arrow_scale: u32,
    cursor_visible: bool,

    _lib: Library,
}

pub struct Window {
    p: *mut Inner,
}

/// `f64::round` for non-negative values (`core` has no float rounding).
fn round(v: f64) -> u32 {
    (v + 0.5) as u32
}

fn fixed(v: i32) -> f64 {
    f64::from(v) / 256.0
}

impl Inner {
    fn push(&mut self, e: Event) {
        self.events.push(e);
    }

    fn physical(&self, logical: (u32, u32)) -> (u32, u32) {
        let f = |v: u32| round(f64::from(v) * self.scale).max(1);
        (f(logical.0), f(logical.1))
    }

    fn listen<L>(&self, proxy: Proxy, listener: &'static L) {
        // SAFETY: a live proxy; `listener` is a 'static table of the interface's event callbacks; `self` is the
        // boxed state that outlives every proxy (they are destroyed in `Window::drop`).
        unsafe {
            (self.fns.add_listener)(
                proxy,
                core::ptr::from_ref(listener).cast(),
                core::ptr::from_ref(self).cast_mut().cast(),
            )
        };
    }

    fn flush(&self) {
        // SAFETY: the live display; EAGAIN is retried by `pump`.
        unsafe { (self.fns.flush)(self.display) };
    }

    fn frac_active(&self) -> bool {
        !self.frac.is_null() && !self.viewport.is_null()
    }

    fn compute_scale(&self) -> f64 {
        if self.frac_active() {
            return self.frac_scale.unwrap_or(1.0);
        }
        let from_outputs = || {
            self.entered
                .iter()
                .filter_map(|e| self.outputs.iter().find(|o| o.proxy == *e))
                .map(|o| o.scale)
                .max()
        };
        // Before the surface enters an output: the first output's scale is the best guess.
        let first = || self.outputs.first().map(|o| o.scale);
        f64::from(
            self.surface_scale
                .or_else(from_outputs)
                .or_else(first)
                .unwrap_or(1)
                .max(1),
        )
    }

    fn refresh_scale(&mut self) {
        let new = self.compute_scale();
        if (new - self.scale).abs() > 1e-9 {
            self.scale = new;
            self.push(Event::ScaleFactor(new));
            self.sync_surface();
            self.push_size();
            if self.pointer_in {
                self.push_pointer();
            }
            // The SHM arrow is baked at an integer scale: rebake it when that changed.
            if self.cursor_visible
                && self.cursor_choice.is_none()
                && self.shape_dev.is_null()
                && self.default_arrow_scale != round(new).max(1)
            {
                self.apply_cursor();
            }
        }
    }

    fn push_pointer(&mut self) {
        let (x, y) = self.pointer_pos;
        self.push(Event::PointerMoved {
            x: x * self.scale,
            y: y * self.scale,
        });
    }

    fn stop_repeat(&mut self) {
        self.repeat_key = None;
        self.repeat_next = None;
    }

    fn lose_keyboard_focus(&mut self) {
        self.stop_repeat();
        if core::mem::take(&mut self.keyboard_focused) {
            self.push(Event::Focused(false));
        }
    }

    fn lose_pointer(&mut self) {
        self.axis = Axis::default();
        if core::mem::take(&mut self.pointer_in) {
            self.push(Event::PointerLeft);
        }
    }

    /// Bakes the default arrow (16 x 16 base pixels, black outline, white fill, hotspot (0, 0)) at the current
    /// integer scale unless that is cached. Returns the replaced buffer, to destroy once the new one is attached.
    fn bake_default_arrow(&mut self) -> Proxy {
        let scale = round(self.scale).max(1);
        if !self.default_arrow.is_null() && self.default_arrow_scale == scale {
            return null_mut();
        }
        let side = 16 * scale;
        let inside = |x: i32, y: i32| {
            (0..16).contains(&x)
                && (0..16).contains(&y)
                && ((x <= y / 2 && y < 13) || ((3..=4).contains(&x) && (9..=14).contains(&y)))
        };
        let buffer = self.shm_buffer(side, side, |px| {
            for (i, dst) in px.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let x = (i as u32 % side / scale) as i32;
                let y = (i as u32 / side / scale) as i32;
                *dst = if !inside(x, y) {
                    [0; 4]
                } else if !inside(x - 1, y)
                    || !inside(x + 1, y)
                    || !inside(x, y - 1)
                    || !inside(x, y + 1)
                {
                    [0, 0, 0, 255]
                } else {
                    [255; 4]
                };
            }
        });
        match buffer {
            Some(b) => {
                self.default_arrow_scale = scale;
                core::mem::replace(&mut self.default_arrow, b)
            }
            None => null_mut(),
        }
    }

    fn push_size(&mut self) {
        let phys = self.physical(self.logical);
        if self.last_sent != Some(phys) {
            self.last_sent = Some(phys);
            self.push(Event::Resized {
                width: phys.0,
                height: phys.1,
            });
        }
    }

    /// Pushes size, scale and limits to the compositor and commits the main surface.
    fn sync_surface(&mut self) {
        if self.surface.is_null() {
            return;
        }
        let f = self.fns;
        let (w, h) = self.logical;
        if self.frac_active() {
            send!(f, self.viewport, 2, w as i32, h as i32);
        } else {
            let s = round(self.scale).max(1) as i32;
            if s != self.buffer_scale {
                self.buffer_scale = s;
                send!(f, self.surface, 8, s);
            }
        }
        send!(
            f,
            self.toplevel,
            8,
            MIN_LOGICAL.0 as i32,
            MIN_LOGICAL.1 as i32
        );
        send!(f, self.surface, 6);
        self.flush();
    }

    /// A `wl_shm` ARGB8888 buffer of `w` x `h` pixels, filled by `fill` (premultiplied BGRA bytes).
    fn shm_buffer(&self, w: u32, h: u32, fill: impl FnOnce(&mut [u8])) -> Option<Proxy> {
        let size = w as usize * h as usize * 4;
        if size == 0 || self.shm.is_null() {
            return None;
        }
        // SAFETY: plain libc calls; the mapping is `size` bytes of the memfd, unmapped before returning.
        unsafe {
            let fd = libc::memfd_create(c"anvil-window".as_ptr(), libc::MFD_CLOEXEC);
            if fd < 0 {
                return None;
            }
            if libc::ftruncate(fd, size as libc::off_t) != 0 {
                libc::close(fd);
                return None;
            }
            let map = libc::mmap(
                null_mut(),
                size,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            if map == libc::MAP_FAILED {
                libc::close(fd);
                return None;
            }
            fill(core::slice::from_raw_parts_mut(map.cast::<u8>(), size));
            let f = self.fns;
            let pool = create!(
                f,
                self.shm,
                0,
                self.core.shm_pool,
                f.version(self.shm),
                NULL,
                fd as c_int,
                size as i32
            );
            let buffer = if pool.is_null() {
                null_mut()
            } else {
                // Format 0 = ARGB8888.
                let b = create!(
                    f,
                    pool,
                    0,
                    self.core.buffer,
                    f.version(pool),
                    NULL,
                    0i32,
                    w as i32,
                    h as i32,
                    w as i32 * 4,
                    0u32
                );
                f.destroy(pool, 1);
                b
            };
            libc::munmap(map, size);
            libc::close(fd);
            (!buffer.is_null()).then_some(buffer)
        }
    }

    /// Applies the cursor the pointer should show over the window. Needs the last enter serial.
    fn apply_cursor(&mut self) {
        if self.pointer.is_null() || !self.pointer_in {
            return;
        }
        let f = self.fns;
        let serial = self.enter_serial;
        if !self.cursor_visible {
            send!(f, self.pointer, 0, serial, NULL, 0i32, 0i32);
            return;
        }
        let custom = self.cursor_choice.filter(|i| *i < self.cursors.len());
        if custom.is_none() && !self.shape_dev.is_null() {
            send!(f, self.shape_dev, 1, serial, SHAPE_DEFAULT);
            self.flush();
            return;
        }
        if self.cursor_surface.is_null() {
            self.cursor_surface = create!(
                f,
                self.compositor,
                0,
                self.core.surface,
                f.version(self.compositor),
                NULL
            );
        }
        let cs = self.cursor_surface;
        if cs.is_null() {
            return;
        }
        let mut stale = null_mut();
        let (buffer, w, h, scale) = match custom {
            Some(i) => {
                let (w, h) = self.cursor_sizes[i];
                (self.cursors[i], w, h, round(self.scale).max(1))
            }
            None => {
                stale = self.bake_default_arrow();
                if self.default_arrow.is_null() {
                    // No arrow to show: do not leave a previous custom surface selected.
                    send!(f, self.pointer, 0, serial, NULL, 0i32, 0i32);
                    self.flush();
                    return;
                }
                let s = self.default_arrow_scale;
                (self.default_arrow, 16 * s, 16 * s, s)
            }
        };
        send!(f, cs, 8, scale as i32);
        send!(f, cs, 1, buffer, 0i32, 0i32);
        send!(f, cs, 9, 0i32, 0i32, w as i32, h as i32);
        send!(f, cs, 6);
        send!(f, self.pointer, 0, serial, cs, 0i32, 0i32);
        f.destroy(stale, 0);
        self.flush();
    }

    fn rebuild_monitors(&mut self) {
        self.monitors = self
            .outputs
            .iter()
            .enumerate()
            .filter(|(_, o)| o.size.0 > 0 && o.size.1 > 0)
            .map(|(i, o)| MonitorInfo {
                size: o.size,
                position: o.position,
                primary: i == 0,
                modes: o.modes.clone(),
            })
            .collect();
    }

    fn logical_of(&self, code: u16) -> Logical {
        match &self.kstate {
            Some(s) => self.xkb.logical(s, code),
            None => Logical::None,
        }
    }

    fn emit_repeats(&mut self) {
        let (Some(code), Some(mut next)) = (self.repeat_key, self.repeat_next) else {
            return;
        };
        let now = Instant::now();
        if next > now {
            return;
        }
        debug_assert!(self.repeat_rate > 0);
        let interval = Duration::from_micros((1_000_000 / self.repeat_rate as u64).max(1));
        let logical = self.logical_of(code);
        let mut n = 0;
        while next <= now && n < 16 {
            self.push(Event::Key {
                code,
                logical,
                pressed: true,
                repeat: true,
            });
            next += interval;
            n += 1;
        }
        if next <= now {
            next = now + interval;
        }
        self.repeat_next = Some(next);
    }

    fn on_configure(&mut self, serial: u32) {
        let p = &self.pending;
        (self.fullscreen, self.maximized, self.tiled) = (p.fullscreen, p.maximized, p.tiled);
        let free = !(self.fullscreen || self.maximized || self.tiled);
        let (pw, ph) = self.pending.size;
        debug_assert!(pw >= 0 && ph >= 0);
        // Each axis is resolved alone: zero means "client's choice" on that axis only. A floating window
        // keeps the minimum; a constrained one takes the compositor's exact size.
        let fallback = if free { self.restore } else { self.logical };
        let resolve = |suggested: i32, fallback: u32, min: u32| {
            if suggested == 0 {
                fallback.max(min)
            } else if free {
                (suggested as u32).max(min)
            } else {
                suggested as u32
            }
        };
        let logical = (
            resolve(pw, fallback.0, MIN_LOGICAL.0),
            resolve(ph, fallback.1, MIN_LOGICAL.1),
        );
        if free {
            self.restore = logical;
        }
        self.logical = logical;
        send!(self.fns, self.xdg_surface, 4, serial);
        self.configured = true;
        self.sync_surface();
        self.push_size();
    }

    fn flush_axis(&mut self) {
        let a = core::mem::take(&mut self.axis);
        if !a.seen {
            return;
        }
        let lines = a.value120.iter().chain(&a.discrete).any(|v| *v != 0);
        let (x, y) = if lines {
            let per = |a120: i32, d: i32| {
                if a120 != 0 {
                    a120 as f32 / 120.0
                } else {
                    d as f32
                }
            };
            (
                per(a.value120[1], a.discrete[1]),
                -per(a.value120[0], a.discrete[0]),
            )
        } else {
            (
                (a.pixels[1] * self.scale) as f32,
                -((a.pixels[0] * self.scale) as f32),
            )
        };
        self.push(Event::Wheel { lines, x, y });
    }
}

impl Window {
    pub fn open(config: &Config) -> Result<Window, Error> {
        let loaded = ffi::load()?;
        let xkb = Xkb::open(false)?;
        let fns = loaded.fns;
        // SAFETY: a null name makes libwayland read WAYLAND_DISPLAY.
        let display = unsafe { (fns.connect)(core::ptr::null()) };
        if display.is_null() {
            return Err(Error::Protocol("wayland connection failed"));
        }
        let inner = Box::new(Inner {
            fns,
            core: loaded.core,
            xkb,
            keymap: None,
            kstate: None,
            display,
            registry: null_mut(),
            compositor: null_mut(),
            wm_base: null_mut(),
            seat: null_mut(),
            seat_version: 0,
            shm: null_mut(),
            frac_mgr: null_mut(),
            viewporter: null_mut(),
            relptr_mgr: null_mut(),
            shape_mgr: null_mut(),
            surface: null_mut(),
            xdg_surface: null_mut(),
            toplevel: null_mut(),
            frac: null_mut(),
            viewport: null_mut(),
            pointer: null_mut(),
            keyboard: null_mut(),
            relptr: null_mut(),
            shape_dev: null_mut(),
            outputs: Vec::new(),
            monitors: Vec::new(),
            entered: Vec::new(),
            events: Vec::new(),
            dead: false,
            close_sent: false,
            logical: MIN_LOGICAL,
            restore: MIN_LOGICAL,
            scale: 1.0,
            frac_scale: None,
            surface_scale: None,
            buffer_scale: 1,
            last_sent: None,
            pending: Pending::default(),
            configured: false,
            fullscreen: false,
            maximized: false,
            tiled: false,
            pointer_in: false,
            keyboard_focused: false,
            enter_serial: 0,
            pointer_pos: (0.0, 0.0),
            axis: Axis::default(),
            repeat_key: None,
            repeat_next: None,
            repeat_rate: DEFAULT_REPEAT.0,
            repeat_delay: DEFAULT_REPEAT.1,
            cursors: Vec::new(),
            cursor_sizes: Vec::new(),
            cursor_surface: null_mut(),
            cursor_choice: None,
            default_arrow: null_mut(),
            default_arrow_scale: 0,
            cursor_visible: config.cursor_visible,
            _lib: loaded.lib,
        });
        // From here `Drop` tears down whatever exists, so `?` is safe.
        let mut window = Window {
            p: Box::into_raw(inner),
        };
        window.setup(config)?;
        Ok(window)
    }

    fn inner(&mut self) -> &mut Inner {
        // SAFETY: `p` is the live box made in `open`; callers hold no other reference (no dispatch is running).
        unsafe { &mut *self.p }
    }

    fn roundtrip(&mut self) -> Result<(), Error> {
        let (f, d) = {
            let i = self.inner();
            (i.fns, i.display)
        };
        // SAFETY: the live display; listeners reach `Inner` through their data pointer while this runs, and no
        // reference into it is held here.
        if unsafe { (f.roundtrip)(d) } < 0 {
            Err(Error::Protocol("wayland roundtrip failed"))
        } else {
            Ok(())
        }
    }

    fn setup(&mut self, config: &Config) -> Result<(), Error> {
        let (f, core, display) = {
            let i = self.inner();
            (i.fns, i.core, i.display)
        };
        let registry = create!(f, display, 1, core.registry, f.version(display), NULL);
        if registry.is_null() {
            return Err(Error::Protocol("wl_display.get_registry failed"));
        }
        {
            let i = self.inner();
            i.registry = registry;
            i.listen(registry, &listeners::REGISTRY);
        }
        self.roundtrip()?;
        let i = self.inner();
        if i.compositor.is_null() {
            return Err(Error::Protocol("wl_compositor missing"));
        }
        if i.wm_base.is_null() {
            return Err(Error::Protocol("xdg_wm_base missing"));
        }
        if i.shm.is_null() {
            return Err(Error::Protocol("wl_shm missing"));
        }
        i.listen(i.wm_base, &listeners::WM_BASE);
        i.logical = (
            config.logical_size.0.max(MIN_LOGICAL.0),
            config.logical_size.1.max(MIN_LOGICAL.1),
        );
        i.restore = i.logical;

        i.surface = create!(
            f,
            i.compositor,
            0,
            core.surface,
            f.version(i.compositor),
            NULL
        );
        if i.surface.is_null() {
            return Err(Error::Protocol("wl_compositor.create_surface failed"));
        }
        i.listen(i.surface, &listeners::SURFACE);
        i.xdg_surface = create!(
            f,
            i.wm_base,
            2,
            iface!(protocols::XDG_SURFACE),
            f.version(i.wm_base),
            NULL,
            i.surface
        );
        i.listen(i.xdg_surface, &listeners::XDG_SURFACE);
        i.toplevel = create!(
            f,
            i.xdg_surface,
            1,
            iface!(protocols::XDG_TOPLEVEL),
            f.version(i.xdg_surface),
            NULL
        );
        i.listen(i.toplevel, &listeners::TOPLEVEL);

        let title: Vec<u8> = config.title.bytes().filter(|b| *b != 0).collect();
        let title = CString::new(title).unwrap_or_default();
        send!(f, i.toplevel, 2, title.as_ptr());
        let app_id = CString::new(config.app_id).unwrap_or_default();
        send!(f, i.toplevel, 3, app_id.as_ptr());
        if !i.frac_mgr.is_null() && !i.viewporter.is_null() {
            i.frac = create!(
                f,
                i.frac_mgr,
                1,
                iface!(protocols::WP_FRACTIONAL_SCALE_V1),
                f.version(i.frac_mgr),
                NULL,
                i.surface
            );
            i.listen(i.frac, &listeners::FRACTIONAL_SCALE);
            i.viewport = create!(
                f,
                i.viewporter,
                1,
                iface!(protocols::WP_VIEWPORT),
                f.version(i.viewporter),
                NULL,
                i.surface
            );
        }
        i.cursor_visible = config.cursor_visible;
        match config.mode {
            Mode::Windowed => {}
            Mode::Borderless | Mode::Fullscreen => send!(f, i.toplevel, 11, NULL),
        }
        let scale = i.scale;
        i.push(Event::ScaleFactor(scale));
        i.sync_surface();

        for _ in 0..8 {
            self.roundtrip()?;
            if self.inner().configured {
                break;
            }
        }
        if !self.inner().configured {
            return Err(Error::Protocol("no initial configure"));
        }
        // The seat's capabilities, then the keyboard's keymap and the outputs' modes.
        self.roundtrip()?;
        self.roundtrip()?;
        self.inner().refresh_scale();
        Ok(())
    }

    pub fn raw(&self) -> RawWindow {
        // SAFETY: `p` is live.
        let i = unsafe { &*self.p };
        match (NonNull::new(i.display), NonNull::new(i.surface)) {
            (Some(display), Some(surface)) => RawWindow::Wayland { display, surface },
            _ => unreachable!("a window exists only after its surface was created"),
        }
    }

    pub fn pump(&mut self, timeout: Option<Duration>, sink: &mut impl FnMut(Event)) {
        let p = self.p;
        // SAFETY: `p` is live. Between the dispatch calls only short-lived references are taken; during them the
        // listeners own `Inner` through their data pointer.
        unsafe {
            dispatch(p);
            if !(*p).dead {
                wait(p, timeout);
                (*p).emit_repeats();
            }
            (*p).flush();
            if (*p).dead && !(*p).close_sent {
                (*p).close_sent = true;
                (*p).push(Event::CloseRequested);
            }
            let mut batch = core::mem::take(&mut (*p).events);
            for e in batch.drain(..) {
                sink(e);
            }
            // Keep the allocation; nothing was pushed while the sink ran.
            (*p).events = batch;
        }
    }

    pub fn inner_size(&self) -> (u32, u32) {
        // SAFETY: `p` is live.
        let i = unsafe { &*self.p };
        i.physical(i.logical)
    }

    pub fn scale_factor(&self) -> f64 {
        // SAFETY: `p` is live.
        unsafe { (*self.p).scale }
    }

    pub fn monitors(&self) -> &[MonitorInfo] {
        // SAFETY: `p` is live; the slice is invalidated only by the next `pump`, which takes `&mut self`.
        unsafe { &(*self.p).monitors }
    }

    pub fn set_title(&mut self, title: &str) {
        let i = self.inner();
        let title: Vec<u8> = title.bytes().filter(|b| *b != 0).collect();
        let title = CString::new(title).unwrap_or_default();
        send!(i.fns, i.toplevel, 2, title.as_ptr());
        i.flush();
    }

    pub fn set_mode(&mut self, mode: Mode) {
        let i = self.inner();
        match mode {
            Mode::Windowed => send!(i.fns, i.toplevel, 12),
            Mode::Borderless | Mode::Fullscreen => send!(i.fns, i.toplevel, 11, NULL),
        }
        i.flush();
    }

    /// A Wayland client cannot force its size, but a floating window's size is the client's choice: record it,
    /// resize the surface state and announce it. `None` while the compositor constrains the size (fullscreen,
    /// maximized, tiled).
    pub fn request_size(&mut self, physical: (u32, u32)) -> Option<(u32, u32)> {
        let i = self.inner();
        if i.fullscreen || i.maximized || i.tiled {
            return None;
        }
        let logical = |v: u32| round(f64::from(v) / i.scale).max(1);
        let logical = (
            logical(physical.0).max(MIN_LOGICAL.0),
            logical(physical.1).max(MIN_LOGICAL.1),
        );
        if logical != i.logical {
            i.logical = logical;
            i.restore = logical;
            i.sync_surface();
            i.push_size();
        }
        // The client-chosen buffer extent; the compositor decides when it shows.
        Some(i.physical(i.logical))
    }

    pub fn set_cursor_position(&mut self, _: f64, _: f64) -> Result<(), Error> {
        Err(Error::Protocol("unsupported"))
    }

    pub fn set_cursor_visible(&mut self, visible: bool) {
        let i = self.inner();
        i.cursor_visible = visible;
        i.apply_cursor();
    }

    pub fn create_cursor(&mut self, rgba: &[u8], width: u32, height: u32) -> Option<CursorId> {
        if width == 0 || height == 0 || rgba.len() != width as usize * height as usize * 4 {
            return None;
        }
        let i = self.inner();
        let buffer = i.shm_buffer(width, height, |px| {
            for (dst, src) in px
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(rgba.as_chunks::<4>().0)
            {
                let a = u32::from(src[3]);
                let premul = |c: u8| ((u32::from(c) * a + 127) / 255) as u8;
                *dst = [premul(src[2]), premul(src[1]), premul(src[0]), src[3]];
            }
        })?;
        i.cursors.push(buffer);
        i.cursor_sizes.push((width, height));
        Some(CursorId(i.cursors.len() as u32 - 1))
    }

    pub fn set_cursor(&mut self, cursor: Option<CursorId>) {
        let i = self.inner();
        i.cursor_choice = cursor.map(|c| c.0 as usize);
        i.apply_cursor();
    }
}

/// `wl_display_dispatch_pending`: runs the listeners for everything already read.
///
/// # Safety
/// `p` is the live state, with no reference into it held by the caller.
unsafe fn dispatch(p: *mut Inner) {
    // SAFETY: per the contract; the copies end before the call.
    let (f, d) = unsafe { ((*p).fns, (*p).display) };
    // SAFETY: the live display.
    if unsafe { (f.dispatch_pending)(d) } < 0 {
        // SAFETY: per the contract.
        unsafe { (*p).dead = true };
    }
}

/// One wait for events: flush, poll up to `timeout` (or the next key repeat), read, dispatch.
///
/// # Safety
/// As [`dispatch`].
unsafe fn wait(p: *mut Inner, timeout: Option<Duration>) {
    let (f, d) = unsafe { ((*p).fns, (*p).display) };
    // A read is only allowed with nothing pending. Dispatch before retrying the prepare.
    // SAFETY: the live display.
    while unsafe { (f.prepare_read)(d) } != 0 {
        // SAFETY: per the contract.
        unsafe { dispatch(p) };
        // SAFETY: per the contract.
        if unsafe { (*p).dead } {
            return;
        }
    }
    // SAFETY: the live display.
    let flushed = unsafe { (f.flush)(d) };
    // SAFETY: errno of the call above.
    let would_block = flushed < 0 && unsafe { *libc::__errno_location() } == libc::EAGAIN;
    if flushed < 0 && !would_block {
        // SAFETY: a read was prepared; per the contract for `dead`.
        unsafe {
            (f.cancel_read)(d);
            (*p).dead = true;
        }
        return;
    }
    // Queued events or a due repeat must not block delivery, but still poll the socket:
    // a key release in that read cancels the repeat before it is emitted.
    let (queued, repeat_at) = unsafe { (!(*p).events.is_empty(), (*p).repeat_next) };
    let limit = match (queued, repeat_at) {
        (true, _) => Some(Duration::ZERO),
        (false, Some(at)) => {
            let until = at.duration_since(Instant::now());
            Some(timeout.map_or(until, |t| t.min(until)))
        }
        (false, None) => timeout,
    };
    let ms: c_int = match limit {
        None => -1,
        Some(t) => t.as_nanos().div_ceil(1_000_000).min(i32::MAX as u128) as c_int,
    };
    let mut pfd = libc::pollfd {
        // SAFETY: the live display.
        fd: unsafe { (f.get_fd)(d) },
        events: libc::POLLIN | if would_block { libc::POLLOUT } else { 0 },
        revents: 0,
    };
    // SAFETY: one valid pollfd. A signal makes this return -1 (EINTR): the wait just ends early.
    let ready = unsafe { libc::poll(&mut pfd, 1, ms) };
    if ready > 0 && pfd.revents & libc::POLLIN != 0 {
        // SAFETY: a prepared read on the live display.
        if unsafe { (f.read_events)(d) } < 0 {
            // SAFETY: per the contract.
            unsafe { (*p).dead = true };
        }
    } else {
        // SAFETY: a prepared read on the live display.
        unsafe { (f.cancel_read)(d) };
        if ready > 0 && pfd.revents & (libc::POLLERR | libc::POLLHUP) != 0 {
            // SAFETY: per the contract.
            unsafe { (*p).dead = true };
        }
    }
    // SAFETY: per the contract.
    unsafe { dispatch(p) };
}

impl Drop for Window {
    fn drop(&mut self) {
        // SAFETY: `p` came from `Box::into_raw` in `open` and is freed once, here, after every proxy is gone.
        let mut inner = unsafe { Box::from_raw(self.p) };
        let f = inner.fns;
        // Children before parents.
        for b in inner.cursors.drain(..) {
            f.destroy(b, 0);
        }
        f.destroy(inner.default_arrow, 0);
        f.destroy(inner.cursor_surface, 0);
        f.destroy(inner.relptr, 0);
        f.destroy(inner.shape_dev, 0);
        // `release` (opcode 0 / 1) exists since wl_keyboard v3 / wl_pointer v3; older ones have none.
        for (proxy, opcode) in [(inner.keyboard, 0), (inner.pointer, 1)] {
            if !proxy.is_null() {
                if f.version(proxy) >= 3 {
                    f.destroy(proxy, opcode)
                } else {
                    f.forget(proxy)
                }
            }
        }
        f.destroy(inner.viewport, 0);
        f.destroy(inner.frac, 0);
        f.destroy(inner.toplevel, 0);
        f.destroy(inner.xdg_surface, 0);
        f.destroy(inner.surface, 0);
        for o in inner.outputs.drain(..) {
            if f.version(o.proxy) >= 3 {
                f.destroy(o.proxy, 0)
            } else {
                f.forget(o.proxy)
            }
        }
        f.destroy(inner.relptr_mgr, 0);
        f.destroy(inner.shape_mgr, 0);
        f.destroy(inner.frac_mgr, 0);
        f.destroy(inner.viewporter, 0);
        f.destroy(inner.wm_base, 0);
        if !inner.seat.is_null() {
            if inner.seat_version >= 5 {
                f.destroy(inner.seat, 3)
            } else {
                f.forget(inner.seat)
            }
        }
        f.forget(inner.shm);
        f.forget(inner.compositor);
        f.forget(inner.registry);
        // SAFETY: the live display; the requests above are flushed before the socket closes.
        unsafe {
            (f.flush)(inner.display);
            (f.disconnect)(inner.display);
        }
        if let Some(k) = inner.kstate.take() {
            k.release(&inner.xkb);
        }
        if let Some(k) = inner.keymap.take() {
            k.release(&inner.xkb);
        }
    }
}
