//! Event listeners: `#[repr(C)]` tables of `extern "C"` callbacks in the protocols' event order (from the XML),
//! registered with `wl_proxy_add_listener` and the boxed [`Inner`] as user data. They only update `Inner` and
//! queue [`Event`]s; libwayland calls them from inside dispatch.

use super::ffi::{Proxy, WlArray, WlInterface, create, send};
use super::protocols::{self, iface};
use super::{Inner, NULL, Output, fixed};
use crate::{Button, Event};
use anvil_platform::time::Instant;
use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr::null_mut;
use core::time::Duration;

/// # Safety
/// `data` is the `Inner` the listener was registered with, and no other reference to it is live (dispatch runs
/// with the caller holding only a raw pointer).
unsafe fn inner<'a>(data: *mut c_void) -> &'a mut Inner {
    // SAFETY: per the contract.
    unsafe { &mut *data.cast::<Inner>() }
}

type D = *mut c_void;

macro_rules! listener {
    ($(#[$m:meta])* $name:ident { $($field:ident : fn($($arg:ty),*)),* $(,)? } = $static:ident { $($f:ident : $callback:ident),* $(,)? }) => {
        #[repr(C)]
        pub struct $name { $($field: unsafe extern "C" fn(D, Proxy $(, $arg)*)),* }
        $(#[$m])*
        pub static $static: $name = $name { $($f: $callback),* };
    };
}

// ---- registry ----

listener!(RegistryListener { global: fn(u32, *const c_char, u32), global_remove: fn(u32) } =
    REGISTRY { global: registry_global, global_remove: registry_global_remove });

unsafe extern "C" fn registry_global(
    data: D,
    registry: Proxy,
    name: u32,
    interface: *const c_char,
    version: u32,
) {
    // SAFETY: libwayland passes the registered data and a NUL-terminated interface name.
    let (st, interface) = unsafe { (inner(data), CStr::from_ptr(interface)) };
    let f = st.fns;
    let bind = |ifc: *const WlInterface, version: u32| -> Proxy {
        // SAFETY: `ifc` is a live interface table (the library's or ours).
        let ifc_name = unsafe { (*ifc).name };
        create!(f, registry, 0, ifc, version, name, ifc_name, version, NULL)
    };
    let core = st.core;
    if interface == c"wl_compositor" {
        if version >= 4 {
            st.compositor = bind(core.compositor, version.min(6));
        }
    } else if interface == c"xdg_wm_base" {
        st.wm_base = bind(iface!(protocols::XDG_WM_BASE), version.min(7));
    } else if interface == c"wl_shm" {
        st.shm = bind(core.shm, version.min(1));
    } else if interface == c"wl_seat" {
        let v = version.min(8);
        st.seat = bind(core.seat, v);
        st.seat_version = v;
        st.listen(st.seat, &SEAT);
    } else if interface == c"wl_output" {
        if version >= 2 {
            let proxy = bind(core.output, version.min(4));
            st.outputs.push(Output {
                name,
                proxy,
                position: (0, 0),
                size: (0, 0),
                scale: 1,
                modes: alloc::vec::Vec::new(),
            });
            st.listen(proxy, &OUTPUT);
        }
    } else if interface == c"wp_fractional_scale_manager_v1" {
        st.frac_mgr = bind(iface!(protocols::WP_FRACTIONAL_SCALE_MANAGER_V1), 1);
    } else if interface == c"wp_viewporter" {
        st.viewporter = bind(iface!(protocols::WP_VIEWPORTER), 1);
    } else if interface == c"zwp_relative_pointer_manager_v1" {
        st.relptr_mgr = bind(iface!(protocols::ZWP_RELATIVE_POINTER_MANAGER_V1), 1);
    } else if interface == c"wp_cursor_shape_manager_v1" {
        st.shape_mgr = bind(
            iface!(protocols::WP_CURSOR_SHAPE_MANAGER_V1),
            version.min(2),
        );
    }
}

unsafe extern "C" fn registry_global_remove(data: D, _: Proxy, name: u32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    if let Some(at) = st.outputs.iter().position(|o| o.name == name) {
        let o = st.outputs.remove(at);
        st.entered.retain(|e| *e != o.proxy);
        if st.fns.version(o.proxy) >= 3 {
            st.fns.destroy(o.proxy, 0);
        } else {
            st.fns.forget(o.proxy);
        }
        st.rebuild_monitors();
        st.push(Event::MonitorsChanged);
        st.refresh_scale();
    }
}

// ---- xdg-shell ----

listener!(WmBaseListener { ping: fn(u32) } = WM_BASE { ping: wm_base_ping });

unsafe extern "C" fn wm_base_ping(data: D, wm_base: Proxy, serial: u32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    send!(st.fns, wm_base, 3, serial);
    st.flush();
}

listener!(XdgSurfaceListener { configure: fn(u32) } = XDG_SURFACE { configure: xdg_surface_configure });

unsafe extern "C" fn xdg_surface_configure(data: D, _: Proxy, serial: u32) {
    // SAFETY: the registered data.
    unsafe { inner(data) }.on_configure(serial);
}

listener!(ToplevelListener {
    configure: fn(i32, i32, *mut WlArray),
    close: fn(),
    configure_bounds: fn(i32, i32),
    wm_capabilities: fn(*mut WlArray),
} = TOPLEVEL {
    configure: toplevel_configure,
    close: toplevel_close,
    configure_bounds: toplevel_ignore_bounds,
    wm_capabilities: toplevel_ignore_capabilities,
});

unsafe extern "C" fn toplevel_configure(
    data: D,
    _: Proxy,
    width: i32,
    height: i32,
    states: *mut WlArray,
) {
    // SAFETY: the registered data; `states` is the event's array of `u32` states.
    let (st, states) = unsafe {
        let a = &*states;
        (
            inner(data),
            core::slice::from_raw_parts(a.data.cast::<u32>(), a.size / 4),
        )
    };
    let p = &mut st.pending;
    p.size = (width, height);
    p.maximized = states.contains(&1);
    p.fullscreen = states.contains(&2);
    // tiled_left / right / top / bottom.
    p.tiled = states.iter().any(|s| (5..=8).contains(s));
}

unsafe extern "C" fn toplevel_close(data: D, _: Proxy) {
    // SAFETY: the registered data.
    unsafe { inner(data) }.push(Event::CloseRequested);
}

unsafe extern "C" fn toplevel_ignore_bounds(_: D, _: Proxy, _: i32, _: i32) {}
unsafe extern "C" fn toplevel_ignore_capabilities(_: D, _: Proxy, _: *mut WlArray) {}

listener!(FractionalScaleListener { preferred_scale: fn(u32) } = FRACTIONAL_SCALE { preferred_scale: preferred_scale });

unsafe extern "C" fn preferred_scale(data: D, _: Proxy, scale: u32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    st.frac_scale = Some(f64::from(scale) / 120.0);
    st.refresh_scale();
}

// ---- wl_surface ----

listener!(SurfaceListener {
    enter: fn(Proxy),
    leave: fn(Proxy),
    preferred_buffer_scale: fn(i32),
    preferred_buffer_transform: fn(u32),
} = SURFACE {
    enter: surface_enter,
    leave: surface_leave,
    preferred_buffer_scale: surface_preferred_scale,
    preferred_buffer_transform: surface_ignore_transform,
});

unsafe extern "C" fn surface_enter(data: D, _: Proxy, output: Proxy) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    if st.outputs.iter().any(|o| o.proxy == output) && !st.entered.contains(&output) {
        st.entered.push(output);
        st.refresh_scale();
    }
}

unsafe extern "C" fn surface_leave(data: D, _: Proxy, output: Proxy) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    st.entered.retain(|e| *e != output);
    st.refresh_scale();
}

unsafe extern "C" fn surface_preferred_scale(data: D, _: Proxy, factor: i32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    st.surface_scale = Some(factor);
    st.refresh_scale();
}

unsafe extern "C" fn surface_ignore_transform(_: D, _: Proxy, _: u32) {}

// ---- wl_output ----

listener!(OutputListener {
    geometry: fn(i32, i32, i32, i32, i32, *const c_char, *const c_char, i32),
    mode: fn(u32, i32, i32, i32),
    done: fn(),
    scale: fn(i32),
    name: fn(*const c_char),
    description: fn(*const c_char),
} = OUTPUT {
    geometry: output_geometry,
    mode: output_mode,
    done: output_done,
    scale: output_scale,
    name: output_ignore_text,
    description: output_ignore_text,
});

fn output_of(st: &mut Inner, proxy: Proxy) -> Option<&mut Output> {
    st.outputs.iter_mut().find(|o| o.proxy == proxy)
}

unsafe extern "C" fn output_geometry(
    data: D,
    output: Proxy,
    x: i32,
    y: i32,
    _: i32,
    _: i32,
    _: i32,
    _: *const c_char,
    _: *const c_char,
    _: i32,
) {
    // SAFETY: the registered data.
    if let Some(o) = output_of(unsafe { inner(data) }, output) {
        o.position = (x, y);
    }
}

unsafe extern "C" fn output_mode(
    data: D,
    output: Proxy,
    flags: u32,
    width: i32,
    height: i32,
    refresh: i32,
) {
    // SAFETY: the registered data.
    let Some(o) = output_of(unsafe { inner(data) }, output) else {
        return;
    };
    let mode = (
        width.max(0) as u32,
        height.max(0) as u32,
        refresh.max(0) as u32,
    );
    if flags & 1 != 0 {
        o.size = (mode.0, mode.1);
    }
    if !o.modes.contains(&mode) {
        o.modes.push(mode);
    }
}

unsafe extern "C" fn output_done(data: D, _: Proxy) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    st.rebuild_monitors();
    st.push(Event::MonitorsChanged);
    st.refresh_scale();
}

unsafe extern "C" fn output_scale(data: D, output: Proxy, factor: i32) {
    // SAFETY: the registered data.
    if let Some(o) = output_of(unsafe { inner(data) }, output) {
        o.scale = factor;
    }
}

unsafe extern "C" fn output_ignore_text(_: D, _: Proxy, _: *const c_char) {}

// ---- wl_seat ----

listener!(SeatListener { capabilities: fn(u32), name: fn(*const c_char) } =
    SEAT { capabilities: seat_capabilities, name: seat_name });

unsafe extern "C" fn seat_name(_: D, _: Proxy, _: *const c_char) {}

unsafe extern "C" fn seat_capabilities(data: D, seat: Proxy, caps: u32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    let f = st.fns;
    let version = f.version(seat);
    // `wl_pointer.release` is opcode 1, `wl_keyboard.release` opcode 0 (both since v3).
    let release = |proxy: Proxy, opcode: u32| {
        if f.version(proxy) >= 3 {
            f.destroy(proxy, opcode);
        } else {
            f.forget(proxy);
        }
    };
    if caps & 1 != 0 && st.pointer.is_null() {
        st.pointer = create!(f, seat, 0, st.core.pointer, version, NULL);
        st.listen(st.pointer, &POINTER);
        if !st.relptr_mgr.is_null() {
            st.relptr = create!(
                f,
                st.relptr_mgr,
                1,
                iface!(protocols::ZWP_RELATIVE_POINTER_V1),
                f.version(st.relptr_mgr),
                NULL,
                st.pointer
            );
            st.listen(st.relptr, &RELATIVE_POINTER);
        }
        if !st.shape_mgr.is_null() {
            st.shape_dev = create!(
                f,
                st.shape_mgr,
                1,
                iface!(protocols::WP_CURSOR_SHAPE_DEVICE_V1),
                f.version(st.shape_mgr),
                NULL,
                st.pointer
            );
        }
    } else if caps & 1 == 0 && !st.pointer.is_null() {
        f.destroy(core::mem::replace(&mut st.relptr, null_mut()), 0);
        f.destroy(core::mem::replace(&mut st.shape_dev, null_mut()), 0);
        release(core::mem::replace(&mut st.pointer, null_mut()), 1);
        st.lose_pointer();
    }
    if caps & 2 != 0 && st.keyboard.is_null() {
        st.keyboard = create!(f, seat, 1, st.core.keyboard, version, NULL);
        st.listen(st.keyboard, &KEYBOARD);
    } else if caps & 2 == 0 && !st.keyboard.is_null() {
        release(core::mem::replace(&mut st.keyboard, null_mut()), 0);
        st.lose_keyboard_focus();
    }
    st.flush();
}

// ---- wl_pointer ----

listener!(PointerListener {
    enter: fn(u32, Proxy, i32, i32),
    leave: fn(u32, Proxy),
    motion: fn(u32, i32, i32),
    button: fn(u32, u32, u32, u32),
    axis: fn(u32, u32, i32),
    frame: fn(),
    axis_source: fn(u32),
    axis_stop: fn(u32, u32),
    axis_discrete: fn(u32, i32),
    axis_value120: fn(u32, i32),
} = POINTER {
    enter: pointer_enter,
    leave: pointer_leave,
    motion: pointer_motion,
    button: pointer_button,
    axis: pointer_axis,
    frame: pointer_frame,
    axis_source: pointer_ignore_source,
    axis_stop: pointer_ignore_stop,
    axis_discrete: pointer_axis_discrete,
    axis_value120: pointer_axis_value120,
});

unsafe extern "C" fn pointer_enter(data: D, _: Proxy, serial: u32, surface: Proxy, x: i32, y: i32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    st.enter_serial = serial;
    st.pointer_in = surface == st.surface;
    st.pointer_pos = (fixed(x), fixed(y));
    if st.pointer_in {
        st.push_pointer();
    }
    st.apply_cursor();
}

unsafe extern "C" fn pointer_leave(data: D, _: Proxy, _: u32, surface: Proxy) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    if surface == st.surface {
        st.lose_pointer();
    }
}

unsafe extern "C" fn pointer_motion(data: D, _: Proxy, _time: u32, x: i32, y: i32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    st.pointer_pos = (fixed(x), fixed(y));
    if st.pointer_in {
        st.push_pointer();
    }
}

fn button_of(code: u32) -> Button {
    match code {
        0x110 => Button::Left,
        0x111 => Button::Right,
        0x112 => Button::Middle,
        0x113 => Button::Back,
        0x114 => Button::Forward,
        c => Button::Other((c.saturating_sub(0x110) + 1).min(u32::from(u16::MAX)) as u16),
    }
}

unsafe extern "C" fn pointer_button(
    data: D,
    _: Proxy,
    _serial: u32,
    _time: u32,
    button: u32,
    state: u32,
) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    if st.pointer_in {
        st.push(Event::MouseButton {
            button: button_of(button),
            pressed: state == 1,
        });
    }
}

unsafe extern "C" fn pointer_axis(data: D, _: Proxy, _time: u32, axis: u32, value: i32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    if axis <= 1 {
        st.axis.pixels[axis as usize] += fixed(value);
        st.axis.seen = true;
        // Pointers older than v5 send no `frame`.
        if st.seat_version < 5 {
            flush_axis(st);
        }
    }
}

unsafe extern "C" fn pointer_axis_discrete(data: D, _: Proxy, axis: u32, discrete: i32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    if axis <= 1 {
        st.axis.discrete[axis as usize] += discrete;
        st.axis.seen = true;
    }
}

unsafe extern "C" fn pointer_axis_value120(data: D, _: Proxy, axis: u32, value120: i32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    if axis <= 1 {
        st.axis.value120[axis as usize] += value120;
        st.axis.seen = true;
    }
}

fn flush_axis(st: &mut Inner) {
    if st.pointer_in {
        st.flush_axis();
    } else {
        st.axis = Default::default();
    }
}

unsafe extern "C" fn pointer_frame(data: D, _: Proxy) {
    // SAFETY: the registered data.
    flush_axis(unsafe { inner(data) });
}

unsafe extern "C" fn pointer_ignore_source(_: D, _: Proxy, _: u32) {}
unsafe extern "C" fn pointer_ignore_stop(_: D, _: Proxy, _: u32, _: u32) {}

listener!(RelativePointerListener { relative_motion: fn(u32, u32, i32, i32, i32, i32) } =
    RELATIVE_POINTER { relative_motion: relative_motion });

unsafe extern "C" fn relative_motion(
    data: D,
    _: Proxy,
    _: u32,
    _: u32,
    _: i32,
    _: i32,
    dx_unaccel: i32,
    dy_unaccel: i32,
) {
    // SAFETY: the registered data.
    unsafe { inner(data) }.push(Event::MouseMotion {
        dx: fixed(dx_unaccel),
        dy: fixed(dy_unaccel),
    });
}

// ---- wl_keyboard ----

listener!(KeyboardListener {
    keymap: fn(u32, c_int, u32),
    enter: fn(u32, Proxy, *mut WlArray),
    leave: fn(u32, Proxy),
    key: fn(u32, u32, u32, u32),
    modifiers: fn(u32, u32, u32, u32, u32),
    repeat_info: fn(i32, i32),
} = KEYBOARD {
    keymap: keyboard_keymap,
    enter: keyboard_enter,
    leave: keyboard_leave,
    key: keyboard_key,
    modifiers: keyboard_modifiers,
    repeat_info: keyboard_repeat_info,
});

unsafe extern "C" fn keyboard_keymap(data: D, _: Proxy, format: u32, fd: c_int, size: u32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    // Format 1 = xkb_v1 text; the fd is ours to close either way.
    if format == 1 && size > 0 {
        // SAFETY: a read-only private mapping of the compositor's keymap file, unmapped right after parsing.
        unsafe {
            let map = libc::mmap(
                null_mut(),
                size as usize,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                fd,
                0,
            );
            if map != libc::MAP_FAILED {
                let bytes = core::slice::from_raw_parts(map.cast::<u8>(), size as usize);
                if let Ok(text) = CStr::from_bytes_until_nul(bytes)
                    && let Some(keymap) = st.xkb.keymap_from_string(text)
                    && let Some(state) = st.xkb.new_state(&keymap)
                {
                    if let Some(old) = st.kstate.replace(state) {
                        old.release(&st.xkb);
                    }
                    if let Some(old) = st.keymap.replace(keymap) {
                        old.release(&st.xkb);
                    }
                }
                libc::munmap(map, size as usize);
            }
        }
    }
    // SAFETY: the fd was handed to us with the event.
    unsafe { libc::close(fd) };
}

unsafe extern "C" fn keyboard_enter(data: D, _: Proxy, _: u32, surface: Proxy, _: *mut WlArray) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    if surface == st.surface && !core::mem::replace(&mut st.keyboard_focused, true) {
        st.push(Event::Focused(true));
    }
}

unsafe extern "C" fn keyboard_leave(data: D, _: Proxy, _: u32, surface: Proxy) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    if surface == st.surface {
        st.lose_keyboard_focus();
    }
}

unsafe extern "C" fn keyboard_key(
    data: D,
    _: Proxy,
    _serial: u32,
    _time: u32,
    key: u32,
    state: u32,
) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    let Ok(code) = u16::try_from(key) else { return };
    let pressed = state == 1;
    let logical = st.logical_of(code);
    if pressed {
        let repeats = st
            .keymap
            .as_ref()
            .is_some_and(|k| st.xkb.key_repeats(k, code))
            && st.repeat_rate > 0;
        if repeats {
            match Instant::now().checked_add(Duration::from_millis(st.repeat_delay.max(0) as u64)) {
                Some(at) => {
                    st.repeat_key = Some(code);
                    st.repeat_next = Some(at);
                }
                None => st.stop_repeat(),
            }
        }
    } else if st.repeat_key == Some(code) {
        st.stop_repeat();
    }
    st.push(Event::Key {
        code,
        logical,
        pressed,
        repeat: false,
    });
}

unsafe extern "C" fn keyboard_modifiers(
    data: D,
    _: Proxy,
    _serial: u32,
    depressed: u32,
    latched: u32,
    locked: u32,
    group: u32,
) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    let Some(state) = &st.kstate else { return };
    st.xkb.update_mask(state, depressed, latched, locked, group);
    let [shift, control, alt, super_] = st.xkb.modifiers(state);
    st.push(Event::Modifiers {
        shift,
        control,
        alt,
        super_,
    });
}

unsafe extern "C" fn keyboard_repeat_info(data: D, _: Proxy, rate: i32, delay: i32) {
    // SAFETY: the registered data.
    let st = unsafe { inner(data) };
    st.repeat_rate = rate;
    st.repeat_delay = delay;
    if rate <= 0 {
        st.stop_repeat();
    }
}
