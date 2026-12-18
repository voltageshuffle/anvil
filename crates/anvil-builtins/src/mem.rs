//! The C memory functions the compiler emits calls to (`memcpy`, `memmove`, `memset`, `memcmp`, `bcmp`) and
//! `strlen` (`CStr::from_ptr`), so no C library has to provide them; on Windows also `wcslen` (LLVM turns a loop
//! counting UTF-16 units to a NUL into a call to it) and the stack probe `__chkstk`.
//!
//! x86-64-v3 throughout:
//! - Sizes up to [`SMALL`] bytes are straight-line code by size class: a pair of overlapping scalar, SSE or AVX2
//!   accesses (head and tail), up to eight 32-byte ones. Every load comes before any store, so the same code is a
//!   correct `memmove` for overlapping ranges.
//! - Larger forward copies are a 32-byte AVX2 loop in assembly (unaligned loads, aligned stores, four blocks per
//!   iteration; head and tail as overlapping unaligned blocks). Only above [`STRING_COPY`] bytes with source and
//!   destination equally aligned mod 64 does a copy use `rep movsb`: x86-64-v3 does not imply ERMS, and on Zen 3/4
//!   `rep movsb` from an aligned source to a misaligned destination runs many times slower (glibc BZ 30994).
//!   Fills always use the loop (glibc stopped preferring `rep stosb` on Zen 3+ as well). A larger backward move
//!   (destination above an overlapping source) is the same loop run from the end down.
//! - Compares walk 32-byte blocks (`vpcmpeqb` + `vpmovmskb`), the tail as one block ending at the last byte;
//!   `strlen` scans aligned 32-byte blocks (an aligned load never crosses a page).
//!
//! On Linux they are hidden symbols (see the `global_asm!` below): code in the libraries opened at run time keeps
//! glibc's. A Windows image exports nothing it does not mark.
//!
//! The bodies hold no loop the compiler could recognise as a copy or fill idiom and turn back into a call to the
//! function itself: loops are assembly or vector compares. Assembly that touches `ymm` ends in `vzeroupper` (LLVM
//! inserts it only after its own AVX code): dirty upper halves make legacy-SSE code in system libraries run
//! with false dependencies.

use core::arch::asm;
use core::arch::*;
use core::ffi::{c_char, c_int, c_void};
use core::ptr::{read_unaligned as ld, write_unaligned as st};

// Hidden: the executable keeps these to itself. Exported, they would interpose glibc's for every library opened at
// run time (the linker exports a definition a linked shared library references); the strictest visibility any
// object gives a symbol wins, so this holds however the code is split into objects.
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".hidden memcpy",
    ".hidden memmove",
    ".hidden memset",
    ".hidden memcmp",
    ".hidden bcmp",
    ".hidden strlen",
);

// The MSVC ABI's stack probe: a function whose frame exceeds a page calls it with the frame size in `rax` before
// moving `rsp`; it touches every page from the caller's `rsp` down, in order, so the guard page grows the stack.
// Every register is preserved. The C runtime would provide it; a Windows image here links none.
#[cfg(windows)]
core::arch::global_asm!(
    ".globl __chkstk",
    "__chkstk:",
    "push rcx",
    "push rax",
    // The caller's `rsp`: above the two pushes and the return address.
    "lea rcx, [rsp + 24]",
    "cmp rax, 0x1000",
    "jb 2f",
    "3:",
    "sub rcx, 0x1000",
    "or qword ptr [rcx], 0",
    "sub rax, 0x1000",
    "cmp rax, 0x1000",
    "ja 3b",
    "2:",
    "sub rcx, rax",
    "or qword ptr [rcx], 0",
    "pop rax",
    "pop rcx",
    "ret",
);

/// Sizes up to this are copied / filled with straight-line code; above, with the loops.
const SMALL: usize = 256;
/// Forward copies above this many bytes, with source and destination equally aligned mod 64, use `rep movsb`.
const STRING_COPY: usize = 4096;

/// Copies `n <= SMALL` bytes, all loads before any store (overlap-safe).
#[inline(always)]
unsafe fn copy_small(d: *mut u8, s: *const u8, n: usize) {
    // SAFETY: the caller's ranges hold `n` bytes; every access lies in `[0, n)`.
    unsafe {
        if n <= 16 {
            if n >= 8 {
                let (a, b) = (ld(s.cast::<u64>()), ld(s.add(n - 8).cast::<u64>()));
                st(d.cast::<u64>(), a);
                st(d.add(n - 8).cast::<u64>(), b);
            } else if n >= 4 {
                let (a, b) = (ld(s.cast::<u32>()), ld(s.add(n - 4).cast::<u32>()));
                st(d.cast::<u32>(), a);
                st(d.add(n - 4).cast::<u32>(), b);
            } else if n >= 2 {
                let (a, b) = (ld(s.cast::<u16>()), ld(s.add(n - 2).cast::<u16>()));
                st(d.cast::<u16>(), a);
                st(d.add(n - 2).cast::<u16>(), b);
            } else if n == 1 {
                *d = *s;
            }
        } else if n <= 32 {
            let (a, b) = (
                _mm_loadu_si128(s.cast()),
                _mm_loadu_si128(s.add(n - 16).cast()),
            );
            _mm_storeu_si128(d.cast(), a);
            _mm_storeu_si128(d.add(n - 16).cast(), b);
        } else if n <= 64 {
            let (a, b) = (
                _mm256_loadu_si256(s.cast()),
                _mm256_loadu_si256(s.add(n - 32).cast()),
            );
            _mm256_storeu_si256(d.cast(), a);
            _mm256_storeu_si256(d.add(n - 32).cast(), b);
        } else if n <= 128 {
            let a = _mm256_loadu_si256(s.cast());
            let b = _mm256_loadu_si256(s.add(32).cast());
            let c = _mm256_loadu_si256(s.add(n - 64).cast());
            let e = _mm256_loadu_si256(s.add(n - 32).cast());
            _mm256_storeu_si256(d.cast(), a);
            _mm256_storeu_si256(d.add(32).cast(), b);
            _mm256_storeu_si256(d.add(n - 64).cast(), c);
            _mm256_storeu_si256(d.add(n - 32).cast(), e);
        } else {
            debug_assert!(n <= SMALL);
            let a = _mm256_loadu_si256(s.cast());
            let b = _mm256_loadu_si256(s.add(32).cast());
            let c = _mm256_loadu_si256(s.add(64).cast());
            let e = _mm256_loadu_si256(s.add(96).cast());
            let f = _mm256_loadu_si256(s.add(n - 128).cast());
            let g = _mm256_loadu_si256(s.add(n - 96).cast());
            let h = _mm256_loadu_si256(s.add(n - 64).cast());
            let i = _mm256_loadu_si256(s.add(n - 32).cast());
            _mm256_storeu_si256(d.cast(), a);
            _mm256_storeu_si256(d.add(32).cast(), b);
            _mm256_storeu_si256(d.add(64).cast(), c);
            _mm256_storeu_si256(d.add(96).cast(), e);
            _mm256_storeu_si256(d.add(n - 128).cast(), f);
            _mm256_storeu_si256(d.add(n - 96).cast(), g);
            _mm256_storeu_si256(d.add(n - 64).cast(), h);
            _mm256_storeu_si256(d.add(n - 32).cast(), i);
        }
    }
}

/// Copies `n > SMALL` bytes forward (also correct for a destination below an overlapping source: a block stored
/// at offset `i` lies below every source byte still unread, `>= i + 32` from the source start, and the tail is
/// loaded first).
#[inline(always)]
unsafe fn copy_forward(d: *mut u8, s: *const u8, n: usize) {
    debug_assert!(n > SMALL);
    // SAFETY: the caller's ranges hold `n` bytes; the direction flag is clear by the ABI.
    unsafe {
        if n > STRING_COPY && (d as usize ^ s as usize) & 63 == 0 {
            asm!("rep movsb", inout("rcx") n => _, inout("rdi") d => _, inout("rsi") s => _,
                options(nostack, preserves_flags));
            return;
        }
        // `i` starts at the first 32-aligned destination byte; blocks run while they end before the tail block
        // (`end = n - 32`), four at a time while four fit. The head and tail blocks, loaded first, are stored
        // last.
        asm!(
            "vmovdqu {h}, ymmword ptr [rsi]",
            "vmovdqu {t}, ymmword ptr [rsi + rcx - 32]",
            "lea {end}, [rcx - 32]",
            "lea {e4}, [rcx - 160]",
            "mov {i}, rdi",
            "neg {i}",
            "and {i}, 31",
            "cmp {i}, {e4}",
            "ja 3f",
            "2:",
            "vmovdqu {a}, ymmword ptr [rsi + {i}]",
            "vmovdqu {b}, ymmword ptr [rsi + {i} + 32]",
            "vmovdqu {c}, ymmword ptr [rsi + {i} + 64]",
            "vmovdqu {e}, ymmword ptr [rsi + {i} + 96]",
            "vmovdqa ymmword ptr [rdi + {i}], {a}",
            "vmovdqa ymmword ptr [rdi + {i} + 32], {b}",
            "vmovdqa ymmword ptr [rdi + {i} + 64], {c}",
            "vmovdqa ymmword ptr [rdi + {i} + 96], {e}",
            "add {i}, 128",
            "cmp {i}, {e4}",
            "jbe 2b",
            "3:",
            "cmp {i}, {end}",
            "jae 4f",
            "5:",
            "vmovdqu {a}, ymmword ptr [rsi + {i}]",
            "vmovdqa ymmword ptr [rdi + {i}], {a}",
            "add {i}, 32",
            "cmp {i}, {end}",
            "jb 5b",
            "4:",
            "vmovdqu ymmword ptr [rdi + {end}], {t}",
            "vmovdqu ymmword ptr [rdi], {h}",
            "vzeroupper",
            h = out(ymm_reg) _,
            t = out(ymm_reg) _,
            a = out(ymm_reg) _,
            b = out(ymm_reg) _,
            c = out(ymm_reg) _,
            e = out(ymm_reg) _,
            end = out(reg) _,
            e4 = out(reg) _,
            i = out(reg) _,
            in("rcx") n,
            in("rdi") d,
            in("rsi") s,
            options(nostack),
        );
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    let (d, s) = (dst.cast::<u8>(), src.cast::<u8>());
    // SAFETY: the C contract: both ranges hold `n` bytes and do not overlap.
    unsafe {
        if n <= SMALL {
            copy_small(d, s, n);
        } else {
            copy_forward(d, s, n);
        }
    }
    dst
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
    let (d, s) = (dst.cast::<u8>(), src.cast::<u8>());
    // SAFETY: the C contract: both ranges hold `n` bytes.
    unsafe {
        if n <= SMALL {
            copy_small(d, s, n);
        } else if (d as usize).wrapping_sub(s as usize) >= n {
            // Destination below the source, or no overlap: forward.
            copy_forward(d, s, n);
        } else {
            // Destination above an overlapping source: 32-byte blocks from the end down. A block written at
            // offset `i` lies above every source byte still unread (`< i`); the first 32 source bytes are loaded
            // before any store and written last, covering the final partial block.
            asm!(
                "vmovdqu {head}, ymmword ptr [rsi]",
                "2:",
                "sub rcx, 32",
                "vmovdqu {blk}, ymmword ptr [rsi + rcx]",
                "vmovdqu ymmword ptr [rdi + rcx], {blk}",
                "cmp rcx, 32",
                "ja 2b",
                "vmovdqu ymmword ptr [rdi], {head}",
                "vzeroupper",
                head = out(ymm_reg) _,
                blk = out(ymm_reg) _,
                inout("rcx") n => _,
                in("rdi") d,
                in("rsi") s,
                options(nostack),
            );
        }
    }
    dst
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memset(dst: *mut c_void, c: c_int, n: usize) -> *mut c_void {
    let d = dst.cast::<u8>();
    // SAFETY: the C contract: the range holds `n` bytes; every access lies in `[0, n)`.
    unsafe {
        let b = c as u8;
        if n <= 16 {
            let v = u64::from(b) * 0x0101_0101_0101_0101;
            if n >= 8 {
                st(d.cast::<u64>(), v);
                st(d.add(n - 8).cast::<u64>(), v);
            } else if n >= 4 {
                st(d.cast::<u32>(), v as u32);
                st(d.add(n - 4).cast::<u32>(), v as u32);
            } else if n >= 2 {
                st(d.cast::<u16>(), v as u16);
                st(d.add(n - 2).cast::<u16>(), v as u16);
            } else if n == 1 {
                *d = b;
            }
        } else if n <= 32 {
            let v = _mm_set1_epi8(b as i8);
            _mm_storeu_si128(d.cast(), v);
            _mm_storeu_si128(d.add(n - 16).cast(), v);
        } else if n <= 64 {
            let v = _mm256_set1_epi8(b as i8);
            _mm256_storeu_si256(d.cast(), v);
            _mm256_storeu_si256(d.add(n - 32).cast(), v);
        } else if n <= 128 {
            let v = _mm256_set1_epi8(b as i8);
            _mm256_storeu_si256(d.cast(), v);
            _mm256_storeu_si256(d.add(32).cast(), v);
            _mm256_storeu_si256(d.add(n - 64).cast(), v);
            _mm256_storeu_si256(d.add(n - 32).cast(), v);
        } else if n <= SMALL {
            let v = _mm256_set1_epi8(b as i8);
            _mm256_storeu_si256(d.cast(), v);
            _mm256_storeu_si256(d.add(32).cast(), v);
            _mm256_storeu_si256(d.add(64).cast(), v);
            _mm256_storeu_si256(d.add(96).cast(), v);
            _mm256_storeu_si256(d.add(n - 128).cast(), v);
            _mm256_storeu_si256(d.add(n - 96).cast(), v);
            _mm256_storeu_si256(d.add(n - 64).cast(), v);
            _mm256_storeu_si256(d.add(n - 32).cast(), v);
        } else {
            // Unaligned head and tail blocks, aligned blocks between (four per iteration while four fit), as in
            // `copy_forward`.
            let v = _mm256_set1_epi8(b as i8);
            asm!(
                "vmovdqu ymmword ptr [rdi], {v}",
                "vmovdqu ymmword ptr [rdi + rcx - 32], {v}",
                "lea {end}, [rcx - 32]",
                "lea {e4}, [rcx - 160]",
                "mov {i}, rdi",
                "neg {i}",
                "and {i}, 31",
                "cmp {i}, {e4}",
                "ja 3f",
                "2:",
                "vmovdqa ymmword ptr [rdi + {i}], {v}",
                "vmovdqa ymmword ptr [rdi + {i} + 32], {v}",
                "vmovdqa ymmword ptr [rdi + {i} + 64], {v}",
                "vmovdqa ymmword ptr [rdi + {i} + 96], {v}",
                "add {i}, 128",
                "cmp {i}, {e4}",
                "jbe 2b",
                "3:",
                "cmp {i}, {end}",
                "jae 4f",
                "5:",
                "vmovdqa ymmword ptr [rdi + {i}], {v}",
                "add {i}, 32",
                "cmp {i}, {end}",
                "jb 5b",
                "4:",
                v = in(ymm_reg) v,
                end = out(reg) _,
                e4 = out(reg) _,
                i = out(reg) _,
                in("rcx") n,
                in("rdi") d,
                options(nostack),
            );
        }
    }
    dst
}

/// The mask of equal bytes of the 32-byte blocks at `a` and `b` (bit set: equal).
#[inline(always)]
unsafe fn eq32(a: *const u8, b: *const u8) -> u32 {
    // SAFETY: the caller's ranges hold 32 bytes.
    unsafe {
        _mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_loadu_si256(a.cast()),
            _mm256_loadu_si256(b.cast()),
        )) as u32
    }
}

/// The first `n <= 32` bytes as a big-endian number pair (head, tail), for an ordered compare of `n >= 4` bytes
/// with two overlapping loads; the tail compare only matters when the heads are equal.
#[inline(always)]
unsafe fn order_small(a: *const u8, b: *const u8, n: usize) -> i32 {
    // SAFETY: the caller's ranges hold `n` bytes; every access lies in `[0, n)`.
    unsafe {
        let (x, y) = if n >= 8 {
            let h = (
                ld(a.cast::<u64>()).swap_bytes(),
                ld(b.cast::<u64>()).swap_bytes(),
            );
            if h.0 != h.1 {
                h
            } else {
                (
                    ld(a.add(n - 8).cast::<u64>()).swap_bytes(),
                    ld(b.add(n - 8).cast::<u64>()).swap_bytes(),
                )
            }
        } else if n >= 4 {
            let h = (
                ld(a.cast::<u32>()).swap_bytes(),
                ld(b.cast::<u32>()).swap_bytes(),
            );
            if h.0 != h.1 {
                (u64::from(h.0), u64::from(h.1))
            } else {
                (
                    u64::from(ld(a.add(n - 4).cast::<u32>()).swap_bytes()),
                    u64::from(ld(b.add(n - 4).cast::<u32>()).swap_bytes()),
                )
            }
        } else {
            // 0 to 3 bytes: big-endian by hand.
            let mut x = 0u64;
            let mut y = 0u64;
            for i in 0..n {
                x = x << 8 | u64::from(*a.add(i));
                y = y << 8 | u64::from(*b.add(i));
            }
            (x, y)
        };
        (x > y) as i32 - (x < y) as i32
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn memcmp(x: *const c_void, y: *const c_void, n: usize) -> c_int {
    let (a, b) = (x.cast::<u8>(), y.cast::<u8>());
    // SAFETY: the C contract: both ranges hold `n` bytes; every access lies in `[0, n)`.
    unsafe {
        if n < 32 {
            if n >= 16 {
                let m = eq16(a, b);
                if m != 0xffff {
                    let j = (!m).trailing_zeros() as usize;
                    return i32::from(*a.add(j)) - i32::from(*b.add(j));
                }
                let m = eq16(a.add(n - 16), b.add(n - 16));
                if m != 0xffff {
                    let j = n - 16 + (!m).trailing_zeros() as usize;
                    return i32::from(*a.add(j)) - i32::from(*b.add(j));
                }
                return 0;
            }
            return order_small(a, b, n);
        }
        let mut i = 0;
        loop {
            // The last block ends at the last byte (it may overlap compared, equal bytes).
            let at = if i + 32 <= n { i } else { n - 32 };
            let m = eq32(a.add(at), b.add(at));
            if m != u32::MAX {
                let j = at + (!m).trailing_zeros() as usize;
                return i32::from(*a.add(j)) - i32::from(*b.add(j));
            }
            i += 32;
            if i >= n {
                return 0;
            }
        }
    }
}

/// The mask of equal bytes of the 16-byte blocks at `a` and `b` (bit set: equal).
#[inline(always)]
unsafe fn eq16(a: *const u8, b: *const u8) -> u32 {
    // SAFETY: the caller's ranges hold 16 bytes.
    unsafe {
        _mm_movemask_epi8(_mm_cmpeq_epi8(
            _mm_loadu_si128(a.cast()),
            _mm_loadu_si128(b.cast()),
        )) as u32
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn bcmp(x: *const c_void, y: *const c_void, n: usize) -> c_int {
    let (a, b) = (x.cast::<u8>(), y.cast::<u8>());
    // SAFETY: the C contract: both ranges hold `n` bytes; every access lies in `[0, n)`.
    unsafe {
        if n < 32 {
            if n >= 16 {
                return ((eq16(a, b) & eq16(a.add(n - 16), b.add(n - 16))) != 0xffff) as i32;
            }
            if n >= 8 {
                let x = ld(a.cast::<u64>()) ^ ld(b.cast::<u64>());
                let y = ld(a.add(n - 8).cast::<u64>()) ^ ld(b.add(n - 8).cast::<u64>());
                return ((x | y) != 0) as i32;
            }
            if n >= 4 {
                let x = ld(a.cast::<u32>()) ^ ld(b.cast::<u32>());
                let y = ld(a.add(n - 4).cast::<u32>()) ^ ld(b.add(n - 4).cast::<u32>());
                return ((x | y) != 0) as i32;
            }
            return order_small(a, b, n);
        }
        let mut i = 0;
        loop {
            let at = if i + 32 <= n { i } else { n - 32 };
            if eq32(a.add(at), b.add(at)) != u32::MAX {
                return 1;
            }
            i += 32;
            if i >= n {
                return 0;
            }
        }
    }
}

/// The length in 16-bit units of a NUL-terminated UTF-16 string (Windows `wchar_t`).
#[cfg(windows)]
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn wcslen(s: *const u16) -> usize {
    // SAFETY: the C contract: `s` is 2-byte aligned and NUL-terminated. As in `strlen`, whole aligned 32-byte
    // blocks are read, starting with the one holding `s` (an even offset into it); one never crosses into an
    // unmapped page past the terminator.
    unsafe {
        let zero = _mm256_setzero_si256();
        let off = s as usize & 31;
        let mut p = s.cast::<u8>().sub(off);
        // Two mask bits per unit; a zero unit sets both.
        let m = _mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_load_si256(p.cast()), zero)) as u32
            >> off;
        if m != 0 {
            return m.trailing_zeros() as usize / 2;
        }
        loop {
            p = p.add(32);
            let m =
                _mm256_movemask_epi8(_mm256_cmpeq_epi16(_mm256_load_si256(p.cast()), zero)) as u32;
            if m != 0 {
                return (p as usize - s as usize + m.trailing_zeros() as usize) / 2;
            }
        }
    }
}

// Never inlined (`wcslen` too): the first aligned block starts before `s` and the scan may read past the
// terminator, fine for the machine (an aligned block never crosses a page) but outside the object for LLVM's
// alias analysis if it saw the caller's object.
#[unsafe(no_mangle)]
#[inline(never)]
pub unsafe extern "C" fn strlen(s: *const c_char) -> usize {
    let s = s.cast::<u8>();
    // SAFETY: the C contract: `s` is NUL-terminated. The scan reads whole aligned 32-byte blocks, starting with the
    // one holding `s`; an aligned block never crosses into an unmapped page past the terminator.
    unsafe {
        let zero = _mm256_setzero_si256();
        let off = s as usize & 31;
        let mut p = s.sub(off);
        let m = _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256(p.cast()), zero)) as u32
            >> off;
        if m != 0 {
            return m.trailing_zeros() as usize;
        }
        loop {
            p = p.add(32);
            let m =
                _mm256_movemask_epi8(_mm256_cmpeq_epi8(_mm256_load_si256(p.cast()), zero)) as u32;
            if m != 0 {
                return p as usize - s as usize + m.trailing_zeros() as usize;
            }
        }
    }
}
