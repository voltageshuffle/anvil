//! libwayland-client through `dlopen`: the C layouts of `wl_interface` / `wl_message` / `wl_array`, the function
//! table, and the core interface objects (`wl_surface_interface`, ...) the library exports as data symbols.

use crate::Error;
use anvil_platform::dylib::Library;
use core::ffi::{CStr, c_char, c_int, c_void};

pub type Proxy = *mut c_void;

#[repr(C)]
pub struct WlMessage {
    pub name: *const c_char,
    pub signature: *const c_char,
    pub types: *const *const WlInterface,
}

#[repr(C)]
pub struct WlInterface {
    pub name: *const c_char,
    pub version: c_int,
    pub method_count: c_int,
    pub methods: *const WlMessage,
    pub event_count: c_int,
    pub events: *const WlMessage,
}

#[repr(C)]
pub struct WlArray {
    pub size: usize,
    pub alloc: usize,
    pub data: *mut c_void,
}

/// `wl_proxy_marshal_flags`: `(proxy, opcode, interface, version, flags, args...)`.
pub type MarshalFlags =
    unsafe extern "C" fn(Proxy, u32, *const WlInterface, u32, u32, ...) -> Proxy;

pub const FLAG_DESTROY: u32 = 1;

#[derive(Clone, Copy)]
pub struct Fns {
    pub connect: unsafe extern "C" fn(*const c_char) -> Proxy,
    pub disconnect: unsafe extern "C" fn(Proxy),
    pub get_fd: unsafe extern "C" fn(Proxy) -> c_int,
    pub dispatch_pending: unsafe extern "C" fn(Proxy) -> c_int,
    pub flush: unsafe extern "C" fn(Proxy) -> c_int,
    pub prepare_read: unsafe extern "C" fn(Proxy) -> c_int,
    pub read_events: unsafe extern "C" fn(Proxy) -> c_int,
    pub cancel_read: unsafe extern "C" fn(Proxy),
    pub roundtrip: unsafe extern "C" fn(Proxy) -> c_int,
    pub marshal_flags: MarshalFlags,
    pub add_listener: unsafe extern "C" fn(Proxy, *const c_void, *mut c_void) -> c_int,
    pub proxy_destroy: unsafe extern "C" fn(Proxy),
    pub get_version: unsafe extern "C" fn(Proxy) -> u32,
}

#[derive(Clone, Copy)]
pub struct Core {
    pub registry: *const WlInterface,
    pub compositor: *const WlInterface,
    pub surface: *const WlInterface,
    pub seat: *const WlInterface,
    pub pointer: *const WlInterface,
    pub keyboard: *const WlInterface,
    pub output: *const WlInterface,
    pub shm: *const WlInterface,
    pub shm_pool: *const WlInterface,
    pub buffer: *const WlInterface,
}

pub struct Loaded {
    pub fns: Fns,
    pub core: Core,
    pub lib: Library,
}

fn func<T: Copy>(lib: &Library, name: &CStr, lib_name: &'static CStr) -> Result<T, Error> {
    const { assert!(size_of::<T>() == size_of::<*mut c_void>()) };
    let p = lib.symbol(name).ok_or(Error::Library(lib_name))?.as_ptr();
    // SAFETY: `T` is the pointer-sized `extern "C"` fn type documented for this libwayland symbol.
    Ok(unsafe { core::mem::transmute_copy::<*mut c_void, T>(&p) })
}

fn data(lib: &Library, name: &CStr, lib_name: &'static CStr) -> Result<*const WlInterface, Error> {
    Ok(lib
        .symbol(name)
        .ok_or(Error::Library(lib_name))?
        .as_ptr()
        .cast_const()
        .cast())
}

pub fn load() -> Result<Loaded, Error> {
    let n = c"libwayland-client.so.0";
    let lib = Library::open(&[n]).ok_or(Error::Library(n))?;
    let fns = Fns {
        connect: func(&lib, c"wl_display_connect", n)?,
        disconnect: func(&lib, c"wl_display_disconnect", n)?,
        get_fd: func(&lib, c"wl_display_get_fd", n)?,
        dispatch_pending: func(&lib, c"wl_display_dispatch_pending", n)?,
        flush: func(&lib, c"wl_display_flush", n)?,
        prepare_read: func(&lib, c"wl_display_prepare_read", n)?,
        read_events: func(&lib, c"wl_display_read_events", n)?,
        cancel_read: func(&lib, c"wl_display_cancel_read", n)?,
        roundtrip: func(&lib, c"wl_display_roundtrip", n)?,
        marshal_flags: func(&lib, c"wl_proxy_marshal_flags", n)?,
        add_listener: func(&lib, c"wl_proxy_add_listener", n)?,
        proxy_destroy: func(&lib, c"wl_proxy_destroy", n)?,
        get_version: func(&lib, c"wl_proxy_get_version", n)?,
    };
    let core = Core {
        registry: data(&lib, c"wl_registry_interface", n)?,
        compositor: data(&lib, c"wl_compositor_interface", n)?,
        surface: data(&lib, c"wl_surface_interface", n)?,
        seat: data(&lib, c"wl_seat_interface", n)?,
        pointer: data(&lib, c"wl_pointer_interface", n)?,
        keyboard: data(&lib, c"wl_keyboard_interface", n)?,
        output: data(&lib, c"wl_output_interface", n)?,
        shm: data(&lib, c"wl_shm_interface", n)?,
        shm_pool: data(&lib, c"wl_shm_pool_interface", n)?,
        buffer: data(&lib, c"wl_buffer_interface", n)?,
    };
    Ok(Loaded { fns, core, lib })
}

impl Fns {
    #[inline]
    pub fn version(&self, proxy: Proxy) -> u32 {
        // SAFETY: a live proxy.
        unsafe { (self.get_version)(proxy) }
    }

    /// Destroys `proxy` on the wire with its destructor request (`opcode`) and frees the local object.
    pub fn destroy(&self, proxy: Proxy, opcode: u32) {
        if proxy.is_null() {
            return;
        }
        // SAFETY: a live proxy whose `opcode` is a destructor request (no arguments); the proxy is not used again.
        unsafe {
            (self.marshal_flags)(
                proxy,
                opcode,
                core::ptr::null(),
                self.version(proxy),
                FLAG_DESTROY,
            )
        };
    }

    /// Frees the local object without a destructor request (interfaces that have none, or old versions).
    pub fn forget(&self, proxy: Proxy) {
        if !proxy.is_null() {
            // SAFETY: a live proxy, not used again.
            unsafe { (self.proxy_destroy)(proxy) };
        }
    }
}

/// A request with no new object: `send!(fns, proxy, opcode, args...)`.
macro_rules! send {
    ($fns:expr, $proxy:expr, $op:expr $(, $arg:expr)* $(,)?) => {{
        let f = &$fns;
        let p: $crate::wayland::ffi::Proxy = $proxy;
        // SAFETY: a live proxy; opcode and argument types follow the protocol XML for this request.
        #[allow(unused_unsafe)]
        unsafe { (f.marshal_flags)(p, $op, core::ptr::null(), f.version(p), 0 $(, $arg)*) };
    }};
}

/// A request that creates an object of `iface` (the `new_id` argument is passed as null where it appears in the
/// argument list): `create!(fns, proxy, opcode, iface, version, args...) -> Proxy`.
macro_rules! create {
    ($fns:expr, $proxy:expr, $op:expr, $iface:expr, $ver:expr $(, $arg:expr)* $(,)?) => {{
        let f = &$fns;
        // SAFETY: a live proxy; opcode, interface and argument types follow the protocol XML for this request.
        #[allow(unused_unsafe)]
        let new: $crate::wayland::ffi::Proxy =
            unsafe { (f.marshal_flags)($proxy, $op, $iface, $ver, 0 $(, $arg)*) };
        new
    }};
}

pub(super) use {create, send};
