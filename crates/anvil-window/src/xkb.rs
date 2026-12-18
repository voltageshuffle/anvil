//! libxkbcommon (+ libxkbcommon-x11) through `dlopen`: keymaps, key state, text and keysyms for both Linux
//! backends. A missing `libxkbcommon` is fatal ([`Error::Library`]); `libxkbcommon-x11` is only needed by X11.

use crate::{Error, Logical, ModState, NamedKey, TextBuf};
use anvil_platform::dylib::Library;
use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr::NonNull;

const KEYMAP_FORMAT_TEXT_V1: c_int = 1;
const STATE_MODS_EFFECTIVE: c_int = 1 << 3;
/// Evdev codes are offset by 8 in xkb (the X11 keycode).
pub const EVDEV_OFFSET: u32 = 8;

macro_rules! fns {
    ($($field:ident : $name:literal => fn($($arg:ty),*) $(-> $ret:ty)?,)*) => {
        #[allow(non_snake_case, reason = "C function names")]
        struct Fns { $($field: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)* }

        impl Fns {
            fn load(lib: &Library, lib_name: &'static CStr) -> Result<Fns, Error> {
                Ok(Fns { $($field: {
                    let p = lib.symbol($name).ok_or(Error::Library(lib_name))?;
                    // SAFETY: the symbol is the documented C function with this signature.
                    unsafe { core::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) $(-> $ret)?>(p.as_ptr()) }
                },)* })
            }
        }
    };
}

fns! {
    context_new: c"xkb_context_new" => fn(c_int) -> *mut c_void,
    context_unref: c"xkb_context_unref" => fn(*mut c_void),
    keymap_new_from_string: c"xkb_keymap_new_from_string" => fn(*mut c_void, *const c_char, c_int, c_int) -> *mut c_void,
    keymap_unref: c"xkb_keymap_unref" => fn(*mut c_void),
    keymap_key_repeats: c"xkb_keymap_key_repeats" => fn(*mut c_void, u32) -> c_int,
    state_new: c"xkb_state_new" => fn(*mut c_void) -> *mut c_void,
    state_unref: c"xkb_state_unref" => fn(*mut c_void),
    state_update_mask: c"xkb_state_update_mask" => fn(*mut c_void, u32, u32, u32, u32, u32, u32) -> c_int,
    state_key_get_utf8: c"xkb_state_key_get_utf8" => fn(*mut c_void, u32, *mut c_char, usize) -> c_int,
    state_key_get_one_sym: c"xkb_state_key_get_one_sym" => fn(*mut c_void, u32) -> u32,
    keymap_mod_get_index: c"xkb_keymap_mod_get_index" => fn(*mut c_void, *const c_char) -> u32,
    state_mod_index_is_active: c"xkb_state_mod_index_is_active" => fn(*mut c_void, u32, c_int) -> c_int,
}

type SetupXkbExtension = unsafe extern "C" fn(
    *mut c_void,
    u16,
    u16,
    c_int,
    *mut u16,
    *mut u16,
    *mut u8,
    *mut u8,
) -> c_int;
type CoreKeyboardDeviceId = unsafe extern "C" fn(*mut c_void) -> i32;
type KeymapNewFromDevice =
    unsafe extern "C" fn(*mut c_void, *mut c_void, i32, c_int) -> *mut c_void;
type StateNewFromDevice = unsafe extern "C" fn(*mut c_void, *mut c_void, i32) -> *mut c_void;

/// libxkbcommon-x11's functions (X11 backend only).
struct X11Fns {
    setup_xkb_extension: SetupXkbExtension,
    core_keyboard_device_id: CoreKeyboardDeviceId,
    keymap_new_from_device: KeymapNewFromDevice,
    state_new_from_device: StateNewFromDevice,
    _lib: Library,
}

pub struct Xkb {
    fns: Fns,
    ctx: NonNull<c_void>,
    x11: Option<X11Fns>,
    _lib: Library,
}

pub struct Keymap {
    ptr: NonNull<c_void>,
}

pub struct State {
    ptr: NonNull<c_void>,
    /// Keymap indices of Shift, Control, Mod1 (alt), Mod4 (super), resolved once at creation.
    mods: [u32; 4],
}

impl Xkb {
    /// Loads libxkbcommon; with `x11` also libxkbcommon-x11.
    pub fn open(x11: bool) -> Result<Xkb, Error> {
        let name = c"libxkbcommon.so.0";
        let lib = Library::open(&[name]).ok_or(Error::Library(name))?;
        let fns = Fns::load(&lib, name)?;
        // SAFETY: flags 0 = no environment defaults beyond the library's own.
        let ctx = NonNull::new(unsafe { (fns.context_new)(0) })
            .ok_or(Error::Protocol("xkb_context_new failed"))?;
        let x11 = if x11 {
            let n = c"libxkbcommon-x11.so.0";
            let l = Library::open(&[n]).ok_or(Error::Library(n))?;
            let sym = |s: &CStr| l.symbol(s).ok_or(Error::Library(n)).map(NonNull::as_ptr);
            // SAFETY: documented libxkbcommon-x11 signatures.
            Some(unsafe {
                X11Fns {
                    setup_xkb_extension: core::mem::transmute::<*mut c_void, SetupXkbExtension>(
                        sym(c"xkb_x11_setup_xkb_extension")?,
                    ),
                    core_keyboard_device_id: core::mem::transmute::<
                        *mut c_void,
                        CoreKeyboardDeviceId,
                    >(sym(
                        c"xkb_x11_get_core_keyboard_device_id",
                    )?),
                    keymap_new_from_device: core::mem::transmute::<*mut c_void, KeymapNewFromDevice>(
                        sym(c"xkb_x11_keymap_new_from_device")?,
                    ),
                    state_new_from_device: core::mem::transmute::<*mut c_void, StateNewFromDevice>(
                        sym(c"xkb_x11_state_new_from_device")?,
                    ),
                    _lib: l,
                }
            })
        } else {
            None
        };
        Ok(Xkb {
            fns,
            ctx,
            x11,
            _lib: lib,
        })
    }

    /// A keymap from the text a Wayland compositor sends (XKB text v1, NUL-terminated).
    pub fn keymap_from_string(&self, text: &CStr) -> Option<Keymap> {
        // SAFETY: `text` is NUL-terminated; ctx is live.
        NonNull::new(unsafe {
            (self.fns.keymap_new_from_string)(
                self.ctx.as_ptr(),
                text.as_ptr(),
                KEYMAP_FORMAT_TEXT_V1,
                0,
            )
        })
        .map(|ptr| Keymap { ptr })
    }

    /// Enables the XKB extension on `connection` (xcb_connection_t) and returns the core keyboard device id.
    pub fn x11_setup(&self, connection: NonNull<c_void>) -> Option<i32> {
        let x = self.x11.as_ref()?;
        // SAFETY: a live xcb connection; null out-pointers are allowed.
        let ok = unsafe {
            (x.setup_xkb_extension)(
                connection.as_ptr(),
                1,
                0,
                0,
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        if ok == 0 {
            return None;
        }
        // SAFETY: a live xcb connection.
        let id = unsafe { (x.core_keyboard_device_id)(connection.as_ptr()) };
        (id >= 0).then_some(id)
    }

    pub fn x11_keymap(&self, connection: NonNull<c_void>, device_id: i32) -> Option<Keymap> {
        let x = self.x11.as_ref()?;
        // SAFETY: a live xcb connection and context.
        NonNull::new(unsafe {
            (x.keymap_new_from_device)(self.ctx.as_ptr(), connection.as_ptr(), device_id, 0)
        })
        .map(|ptr| Keymap { ptr })
    }

    pub fn x11_state(
        &self,
        keymap: &Keymap,
        connection: NonNull<c_void>,
        device_id: i32,
    ) -> Option<State> {
        let x = self.x11.as_ref()?;
        // SAFETY: a live keymap and xcb connection.
        NonNull::new(unsafe {
            (x.state_new_from_device)(keymap.ptr.as_ptr(), connection.as_ptr(), device_id)
        })
        .map(|ptr| self.state_of(ptr, keymap))
    }

    /// Wraps a new state, resolving `keymap`'s modifier indices once.
    fn state_of(&self, ptr: NonNull<c_void>, keymap: &Keymap) -> State {
        let index = |name: &CStr| {
            // SAFETY: a live keymap, NUL-terminated name.
            unsafe { (self.fns.keymap_mod_get_index)(keymap.ptr.as_ptr(), name.as_ptr()) }
        };
        State {
            ptr,
            mods: [
                index(c"Shift"),
                index(c"Control"),
                index(c"Mod1"),
                index(c"Mod4"),
            ],
        }
    }

    pub fn new_state(&self, keymap: &Keymap) -> Option<State> {
        // SAFETY: a live keymap.
        NonNull::new(unsafe { (self.fns.state_new)(keymap.ptr.as_ptr()) })
            .map(|ptr| self.state_of(ptr, keymap))
    }

    pub fn key_repeats(&self, keymap: &Keymap, evdev_code: u16) -> bool {
        // SAFETY: a live keymap.
        unsafe {
            (self.fns.keymap_key_repeats)(keymap.ptr.as_ptr(), u32::from(evdev_code) + EVDEV_OFFSET)
                != 0
        }
    }

    pub fn update_mask(
        &self,
        state: &State,
        depressed: u32,
        latched: u32,
        locked: u32,
        group: u32,
    ) {
        // SAFETY: a live state.
        unsafe {
            (self.fns.state_update_mask)(
                state.ptr.as_ptr(),
                depressed,
                latched,
                locked,
                0,
                0,
                group,
            )
        };
    }

    pub fn logical(&self, state: &State, evdev_code: u16) -> Logical {
        let key = u32::from(evdev_code) + EVDEV_OFFSET;
        // SAFETY: a live state.
        let sym = unsafe { (self.fns.state_key_get_one_sym)(state.ptr.as_ptr(), key) };
        if let Some(named) = named_key(sym) {
            return Logical::Named(named);
        }
        let mut buf = [0u8; 16];
        // SAFETY: `buf` has room for the 16 bytes passed; the call NUL-terminates.
        let n = unsafe {
            (self.fns.state_key_get_utf8)(
                state.ptr.as_ptr(),
                key,
                buf.as_mut_ptr().cast(),
                buf.len(),
            )
        };
        if n <= 0 {
            return Logical::None;
        }
        // `n` is the full length; a longer string was cut to the 15 bytes before the NUL.
        let text = anvil_platform::utf8::str(&buf[..(n as usize).min(15)]).unwrap_or("");
        // Control characters (Ctrl+letter, Return as "\r", ...) are not text.
        if text.chars().all(|c| !c.is_control()) && !text.is_empty() {
            Logical::Text(TextBuf::new(text))
        } else {
            Logical::None
        }
    }

    /// (shift, control, alt, super) effective in `state`.
    pub fn modifiers(&self, state: &State) -> [ModState; 4] {
        let active = |index: u32| {
            // SAFETY: a live state; an unknown modifier is XKB_MOD_INVALID, which reports inactive (-1).
            let on = unsafe {
                (self.fns.state_mod_index_is_active)(
                    state.ptr.as_ptr(),
                    index,
                    STATE_MODS_EFFECTIVE,
                )
            } > 0;
            ModState {
                held: on,
                left: false,
                right: false,
            }
        };
        state.mods.map(active)
    }
}

impl Drop for Xkb {
    fn drop(&mut self) {
        // SAFETY: the context made in `open`, released once (keymaps and states hold their own references).
        unsafe { (self.fns.context_unref)(self.ctx.as_ptr()) };
    }
}

impl Keymap {
    pub fn release(self, xkb: &Xkb) {
        // SAFETY: a keymap reference this value owns.
        unsafe { (xkb.fns.keymap_unref)(self.ptr.as_ptr()) };
    }
}

impl State {
    pub fn release(self, xkb: &Xkb) {
        // SAFETY: a state reference this value owns.
        unsafe { (xkb.fns.state_unref)(self.ptr.as_ptr()) };
    }
}

fn named_key(sym: u32) -> Option<NamedKey> {
    Some(match sym {
        0x0020 => NamedKey::Space,
        0xff0d | 0xff8d => NamedKey::Enter,
        0xff1b => NamedKey::Escape,
        0xff09 | 0xfe20 => NamedKey::Tab,
        0xff08 => NamedKey::Backspace,
        0xffff => NamedKey::Delete,
        0xff51 => NamedKey::ArrowLeft,
        0xff53 => NamedKey::ArrowRight,
        0xff50 => NamedKey::Home,
        0xff57 => NamedKey::End,
        _ => return None,
    })
}
