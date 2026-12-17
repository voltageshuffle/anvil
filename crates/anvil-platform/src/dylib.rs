//! Runtime-loaded system libraries (`dlopen` / `LoadLibrary`), so the engine links nothing it can live without.

use core::ffi::{CStr, c_void};
use core::ptr::NonNull;

/// A loaded library, unloaded on drop.
pub struct Library(NonNull<c_void>);

// SAFETY: a module handle is a process-wide id; symbol lookup is thread-safe.
unsafe impl Send for Library {}
// SAFETY: as above.
unsafe impl Sync for Library {}

impl Library {
    /// Loads the first of `names` that exists (e.g. `["libvulkan.so.1", "libvulkan.so"]`).
    pub fn open(names: &[&CStr]) -> Option<Library> {
        names.iter().find_map(|n| sys::open(n)).map(Library)
    }

    /// The address of the exported symbol `name`.
    pub fn symbol(&self, name: &CStr) -> Option<NonNull<c_void>> {
        sys::symbol(self.0, name)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        sys::close(self.0);
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use super::*;
    use crate::sys::linux::host::*;

    pub fn open(name: &CStr) -> Option<NonNull<c_void>> {
        // SAFETY: `name` is NUL-terminated.
        NonNull::new(unsafe { dlopen(name.as_ptr(), RTLD_NOW | RTLD_LOCAL) })
    }

    pub fn symbol(lib: NonNull<c_void>, name: &CStr) -> Option<NonNull<c_void>> {
        // SAFETY: `lib` is a live handle, `name` NUL-terminated.
        NonNull::new(unsafe { dlsym(lib.as_ptr(), name.as_ptr()) })
    }

    pub fn close(lib: NonNull<c_void>) {
        // SAFETY: a handle this module opened, closed once.
        unsafe { dlclose(lib.as_ptr()) };
    }
}

#[cfg(windows)]
mod sys {
    use super::*;
    use crate::sys::windows::*;

    pub fn open(name: &CStr) -> Option<NonNull<c_void>> {
        let wide: crate::vec::Vec<u16> = name
            .to_bytes()
            .iter()
            .map(|&b| u16::from(b))
            .chain(core::iter::once(0))
            .collect();
        // SAFETY: `wide` is NUL-terminated.
        NonNull::new(unsafe { LoadLibraryW(wide.as_ptr()) })
    }

    pub fn symbol(lib: NonNull<c_void>, name: &CStr) -> Option<NonNull<c_void>> {
        // SAFETY: `lib` is a live module, `name` NUL-terminated.
        NonNull::new(unsafe { GetProcAddress(lib.as_ptr(), name.as_ptr().cast()) })
    }

    pub fn close(lib: NonNull<c_void>) {
        // SAFETY: a module this crate loaded, freed once.
        unsafe { FreeLibrary(lib.as_ptr()) };
    }
}
