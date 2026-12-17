//! The glibc symbols the process keeps as the host of foreign code. The system libraries opened at run time
//! (Vulkan loader and drivers, Wayland, xcb, PipeWire, ALSA, xkbcommon) are built against glibc and need its
//! dynamic loader, its thread control blocks and its TLS, so libraries are opened with `dlopen` and every thread
//! is a pthread (a raw `clone` thread has no glibc TCB: the first `errno` inside a driver would fault). Besides,
//! `free` releases memory such a library hands over (xcb replies) and `__errno_location` reads the error a library
//! call left in glibc's thread-local `errno` (libwayland). Nothing else of glibc is called.

use core::ffi::{c_char, c_void};

pub const RTLD_NOW: i32 = 2;
pub const RTLD_LOCAL: i32 = 0;

/// glibc's `pthread_attr_t` on x86-64: 56 opaque bytes.
#[repr(C, align(8))]
pub struct PthreadAttr([u8; 56]);

/// glibc's `pthread_t`.
pub type Pthread = u64;

unsafe extern "C" {
    pub fn pthread_attr_init(attr: *mut PthreadAttr) -> i32;
    pub fn pthread_attr_setstacksize(attr: *mut PthreadAttr, size: usize) -> i32;
    pub fn pthread_attr_destroy(attr: *mut PthreadAttr) -> i32;
    pub fn pthread_create(
        thread: *mut Pthread,
        attr: *const PthreadAttr,
        start: extern "C" fn(*mut c_void) -> *mut c_void,
        arg: *mut c_void,
    ) -> i32;
    pub fn pthread_join(thread: Pthread, ret: *mut *mut c_void) -> i32;
    pub fn pthread_detach(thread: Pthread) -> i32;
    pub fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
    pub fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
    pub fn dlclose(lib: *mut c_void) -> i32;
    pub fn free(p: *mut c_void);
    pub fn __errno_location() -> *mut i32;
}
