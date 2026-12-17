//! libxcb and its extension libraries through `dlopen`: the C functions the backend calls, and a byte view of the
//! replies and events they return (the wire layout from `/usr/share/xcb/*.xml`, in the client's byte order).

use anvil_platform::dylib::Library;
use core::ffi::{CStr, c_char, c_int, c_void};
use core::ptr::NonNull;

pub type Conn = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Cookie(pub u32);

#[repr(C)]
pub struct Screen {
    pub root: u32,
    pub default_colormap: u32,
    pub white_pixel: u32,
    pub black_pixel: u32,
    pub current_input_masks: u32,
    pub width_in_pixels: u16,
    pub height_in_pixels: u16,
    pub width_in_mm: u16,
    pub height_in_mm: u16,
    pub min_installed_maps: u16,
    pub max_installed_maps: u16,
    pub root_visual: u32,
    pub backing_stores: u8,
    pub save_unders: u8,
    pub root_depth: u8,
    pub allowed_depths_len: u8,
}

#[repr(C)]
pub struct ScreenIter {
    pub data: *mut Screen,
    pub rem: c_int,
    pub index: c_int,
}

#[repr(C)]
pub struct ExtData {
    pub response_type: u8,
    pub pad0: u8,
    pub sequence: u16,
    pub length: u32,
    pub present: u8,
    pub major_opcode: u8,
    pub first_event: u8,
    pub first_error: u8,
}

macro_rules! table {
    ($(#[$meta:meta])* $name:ident, { $($field:ident => fn($($arg:ty),*) $(-> $ret:ty)?,)* }) => {
        $(#[$meta])*
        #[allow(non_snake_case, reason = "C function names")]
        pub struct $name {
            $(pub $field: unsafe extern "C" fn($($arg),*) $(-> $ret)?,)*
            _lib: Library,
        }

        impl $name {
            /// Loads the library and every function; `None` when the library or one symbol is missing.
            pub fn load(lib_names: &[&CStr]) -> Option<$name> {
                let lib = Library::open(lib_names)?;
                $(let $field = lib.symbol(const { match core::ffi::CStr::from_bytes_with_nul(concat!(stringify!($field), "\0").as_bytes()) { Ok(c) => c, Err(_) => panic!() } })?;)*
                // SAFETY: each symbol is the documented C function with this signature.
                Some(unsafe {
                    $name {
                        $($field: core::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) $(-> $ret)?>($field.as_ptr()),)*
                        _lib: lib,
                    }
                })
            }

            /// The `xcb_extension_t` this library exports, for `xcb_get_extension_data`.
            #[allow(dead_code, reason = "only some tables name an extension")]
            pub fn extension(&self, id: &CStr) -> Option<NonNull<c_void>> {
                self._lib.symbol(id)
            }
        }
    };
}

table! {
    /// libxcb: the core protocol.
    Core, {
        xcb_connect => fn(*const c_char, *mut c_int) -> Conn,
        xcb_disconnect => fn(Conn),
        xcb_connection_has_error => fn(Conn) -> c_int,
        xcb_get_setup => fn(Conn) -> *const u8,
        xcb_setup_roots_iterator => fn(*const u8) -> ScreenIter,
        xcb_screen_next => fn(*mut ScreenIter),
        xcb_get_file_descriptor => fn(Conn) -> c_int,
        xcb_generate_id => fn(Conn) -> u32,
        xcb_flush => fn(Conn) -> c_int,
        xcb_poll_for_event => fn(Conn) -> *mut u8,
        xcb_get_extension_data => fn(Conn, *mut c_void) -> *const ExtData,
        xcb_create_window => fn(Conn, u8, u32, u32, i16, i16, u16, u16, u16, u16, u32, u32, *const c_void) -> Cookie,
        xcb_destroy_window => fn(Conn, u32) -> Cookie,
        xcb_map_window => fn(Conn, u32) -> Cookie,
        xcb_configure_window => fn(Conn, u32, u16, *const c_void) -> Cookie,
        xcb_change_window_attributes => fn(Conn, u32, u32, *const c_void) -> Cookie,
        xcb_change_property => fn(Conn, u8, u32, u32, u32, u8, u32, *const c_void) -> Cookie,
        xcb_intern_atom => fn(Conn, u8, u16, *const c_char) -> Cookie,
        xcb_intern_atom_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_get_property => fn(Conn, u8, u32, u32, u32, u32, u32) -> Cookie,
        xcb_get_property_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_get_geometry => fn(Conn, u32) -> Cookie,
        xcb_get_geometry_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_get_input_focus => fn(Conn) -> Cookie,
        xcb_get_input_focus_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_send_event => fn(Conn, u8, u32, u32, *const c_char) -> Cookie,
        xcb_warp_pointer => fn(Conn, u32, u32, i16, i16, u16, u16, i16, i16) -> Cookie,
        xcb_create_pixmap => fn(Conn, u8, u32, u32, u16, u16) -> Cookie,
        xcb_free_pixmap => fn(Conn, u32) -> Cookie,
        xcb_create_gc => fn(Conn, u32, u32, u32, *const c_void) -> Cookie,
        xcb_free_gc => fn(Conn, u32) -> Cookie,
        xcb_put_image => fn(Conn, u8, u32, u32, u16, u16, i16, i16, u8, u8, u32, *const u8) -> Cookie,
        xcb_create_cursor => fn(Conn, u32, u32, u32, u16, u16, u16, u16, u16, u16, u16, u16) -> Cookie,
        xcb_free_cursor => fn(Conn, u32) -> Cookie,
    }
}

table! {
    /// libxcb-randr.
    Randr, {
        xcb_randr_query_version => fn(Conn, u32, u32) -> Cookie,
        xcb_randr_query_version_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_randr_get_monitors => fn(Conn, u32, u8) -> Cookie,
        xcb_randr_get_monitors_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_randr_get_screen_resources_current => fn(Conn, u32) -> Cookie,
        xcb_randr_get_screen_resources_current_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_randr_get_output_info => fn(Conn, u32, u32) -> Cookie,
        xcb_randr_get_output_info_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_randr_select_input => fn(Conn, u32, u16) -> Cookie,
    }
}

table! {
    /// libxcb-xinput.
    Input, {
        xcb_input_xi_query_version => fn(Conn, u16, u16) -> Cookie,
        xcb_input_xi_query_version_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_input_xi_select_events => fn(Conn, u32, u16, *const c_void) -> Cookie,
    }
}

table! {
    /// libxcb-render.
    Render, {
        xcb_render_query_version => fn(Conn, u32, u32) -> Cookie,
        xcb_render_query_version_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_render_query_pict_formats => fn(Conn) -> Cookie,
        xcb_render_query_pict_formats_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
        xcb_render_create_picture => fn(Conn, u32, u32, u32, u32, *const c_void) -> Cookie,
        xcb_render_free_picture => fn(Conn, u32) -> Cookie,
        xcb_render_create_cursor => fn(Conn, u32, u32, u16, u16) -> Cookie,
    }
}

table! {
    /// libxcb-xkb (the keyboard extension's requests; the keymap itself comes from libxkbcommon-x11).
    XkbExt, {
        xcb_xkb_select_events => fn(Conn, u16, u16, u16, u16, u16, u16, *const c_void) -> Cookie,
        xcb_xkb_per_client_flags => fn(Conn, u16, u32, u32, u32, u32, u32) -> Cookie,
        xcb_xkb_per_client_flags_reply => fn(Conn, Cookie, *mut *mut u8) -> *mut u8,
    }
}

/// A malloc'ed reply or event: the wire bytes, freed on drop. Reads past the end return 0.
pub struct Blob {
    ptr: NonNull<u8>,
    len: usize,
}

impl Blob {
    /// A reply: 32 bytes plus `length` 4-byte words.
    ///
    /// # Safety
    /// `ptr` is a reply returned by libxcb (non-null) that this value now owns.
    pub unsafe fn reply(ptr: *mut u8) -> Option<Blob> {
        let ptr = NonNull::new(ptr)?;
        // SAFETY: every reply has at least the 32-byte header.
        let words = unsafe {
            u32::from_ne_bytes(core::ptr::read_unaligned(
                ptr.as_ptr().add(4).cast::<[u8; 4]>(),
            ))
        };
        Some(Blob {
            ptr,
            len: 32 + 4 * words as usize,
        })
    }

    /// An event from `xcb_poll_for_event`: 32 bytes, or a generic event with its extra data (which libxcb places
    /// after the 4-byte full sequence at offset 32).
    ///
    /// # Safety
    /// `ptr` is an event returned by libxcb (non-null) that this value now owns.
    pub unsafe fn event(ptr: *mut u8) -> Option<Blob> {
        let ptr = NonNull::new(ptr)?;
        // SAFETY: every event has at least 32 bytes.
        let (kind, words) = unsafe {
            (
                *ptr.as_ptr() & 0x7f,
                u32::from_ne_bytes(core::ptr::read_unaligned(
                    ptr.as_ptr().add(4).cast::<[u8; 4]>(),
                )),
            )
        };
        let len = if kind == 35 {
            36 + 4 * words as usize
        } else {
            32
        };
        Some(Blob { ptr, len })
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: `len` bytes were allocated by libxcb for this reply / event.
        unsafe { core::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    fn array<const N: usize>(&self, off: usize) -> [u8; N] {
        let mut out = [0u8; N];
        if let Some(src) = self.bytes().get(off..off + N) {
            out.copy_from_slice(src);
        }
        out
    }

    pub fn u8(&self, off: usize) -> u8 {
        self.array::<1>(off)[0]
    }

    pub fn u16(&self, off: usize) -> u16 {
        u16::from_ne_bytes(self.array(off))
    }

    pub fn i16(&self, off: usize) -> i16 {
        i16::from_ne_bytes(self.array(off))
    }

    pub fn u32(&self, off: usize) -> u32 {
        u32::from_ne_bytes(self.array(off))
    }

    pub fn i32(&self, off: usize) -> i32 {
        i32::from_ne_bytes(self.array(off))
    }
}

impl Drop for Blob {
    fn drop(&mut self) {
        // SAFETY: libxcb allocates replies and events with malloc and hands ownership to the caller.
        unsafe { anvil_platform::os::linux::c_free(self.ptr.as_ptr().cast()) };
    }
}
