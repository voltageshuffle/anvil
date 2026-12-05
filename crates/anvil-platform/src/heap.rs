//! The global allocator: the C runtime's `malloc` family, so a `no_std` binary needs no std heap shim.
//! `malloc_trim` / `mallopt` (glibc) keep acting on the live heap.

use core::alloc::{GlobalAlloc, Layout};
use core::ffi::c_void;

/// What `malloc` guarantees on the supported targets (x86-64 glibc / msvcrt).
const MIN_ALIGN: usize = 16;

pub struct Malloc;

/// Whether plain `malloc` / `free` serve this layout (the rule std uses).
#[inline]
fn simple(l: &Layout) -> bool {
    l.align() <= MIN_ALIGN && l.align() <= l.size()
}

// SAFETY: forwards to the C allocator, which returns blocks of the requested size and alignment or null.
unsafe impl GlobalAlloc for Malloc {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: the layout's size is non-zero by the GlobalAlloc contract.
        unsafe {
            if simple(&l) {
                libc::malloc(l.size()).cast()
            } else {
                sys::aligned(l.size(), l.align())
            }
        }
    }

    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        // SAFETY: as in `alloc`.
        unsafe {
            if simple(&l) {
                libc::calloc(l.size(), 1).cast()
            } else {
                let p = sys::aligned(l.size(), l.align());
                if !p.is_null() {
                    p.write_bytes(0, l.size());
                }
                p
            }
        }
    }

    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: `p` came from `alloc` with this layout, so the matching free is picked by the same rule.
        unsafe {
            if simple(&l) {
                libc::free(p.cast())
            } else {
                sys::aligned_free(p)
            }
        }
    }

    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: `p` came from `alloc` with `l`; `new_size` is non-zero and the new layout is valid.
        unsafe {
            let new = Layout::from_size_align_unchecked(new_size, l.align());
            if simple(&l) && simple(&new) {
                return libc::realloc(p.cast::<c_void>(), new_size).cast();
            }
            let q = self.alloc(new);
            if !q.is_null() {
                core::ptr::copy_nonoverlapping(p, q, l.size().min(new_size));
                self.dealloc(p, l);
            }
            q
        }
    }
}

#[cfg(target_os = "linux")]
mod sys {
    use core::ffi::c_void;

    pub unsafe fn aligned(size: usize, align: usize) -> *mut u8 {
        let mut p: *mut c_void = core::ptr::null_mut();
        // posix_memalign wants a power-of-two multiple of the pointer size.
        // SAFETY: valid out pointer.
        if unsafe { libc::posix_memalign(&mut p, align.max(core::mem::size_of::<usize>()), size) }
            == 0
        {
            p.cast()
        } else {
            core::ptr::null_mut()
        }
    }

    pub unsafe fn aligned_free(p: *mut u8) {
        // SAFETY: posix_memalign blocks are freed with free.
        unsafe { libc::free(p.cast()) }
    }
}

#[cfg(windows)]
mod sys {
    use crate::sys::windows::*;

    pub unsafe fn aligned(size: usize, align: usize) -> *mut u8 {
        // SAFETY: plain CRT call.
        unsafe { _aligned_malloc(size, align).cast() }
    }

    pub unsafe fn aligned_free(p: *mut u8) {
        // SAFETY: blocks from _aligned_malloc are freed with _aligned_free.
        unsafe { _aligned_free(p.cast()) }
    }
}
