//! The entry point of `#![no_std] #![no_main]` binaries: apps, tools, build scripts and test binaries.
//!
//! `anvil_platform::entry!(run)` defines what such a binary needs and std would otherwise supply: the panic handler
//! ([`panic`](fn@panic): `panic: {info}` on standard error, then abort), the Linux unwinder stubs the precompiled
//! `core` names (`rust_eh_personality`, `_Unwind_Resume`; the MSVC CRT has its own), and the C `main` calling
//! `run`, whose return value is the exit code. There is no global allocator: the containers call [`crate::heap`]
//! directly. On Linux `main` first captures the start state (`init`: arguments, environment, vDSO). A binary
//! invokes it once. Every unit that links it is built with `panic = "abort"`: nothing unwinds, the stubs only
//! satisfy the linker.
//!
//! On Linux the process entry is our own `_start` (below): it reads `argc` / `argv` off the initial stack, calls
//! `main`, and ends the process with `exit_group` (no C `atexit` handlers or library destructors run). glibc's
//! `__libc_start_main` is not involved: the dynamic loader has already run libc's initialisers, all glibc needs to
//! host the libraries opened at run time. Binaries link with `-nostartfiles` (`.cargo/config.toml`). `_start` is a
//! weak symbol, so a link that keeps the C start files (build scripts, whose host flags omit it, or a `RUSTFLAGS`
//! override) takes crt1's strong `_start` instead and enters `main` through glibc; `main` captures the start state
//! on both paths.
//!
//! On Windows there is no C runtime: `entry!` defines the image entry `mainCRTStartup` (runs `main`, then
//! `ExitProcess`; the `main` symbol also lets the linker infer a console image, build scripts included),
//! `_fltused` (named by floating-point code under the MSVC ABI), a `__CxxFrameHandler3` stub (the unwind
//! personality the precompiled `core` / `alloc` name; nothing unwinds, and an SEH dispatch that reaches it is
//! told to keep searching) and the TLS directory the CRT would supply: `_tls_index`, and `_tls_used` spanning the
//! `.tls` section between a `.tls` start marker and a `.tls$ZZZ` end marker (the linker sorts `.tls`, then every
//! `.tls$` contribution, then `$ZZZ`). They live in the binary's own crate, so the linker always keeps them.
//!
//! `anvil_platform::test_entry!()` is the same for a test binary: its `main` runs `test_main`, the entry
//! `reexport_test_harness_main` names (see [`crate::test`]).

use core::panic::PanicInfo;

/// The panic handler: `panic` to standard error, then abort (every profile builds with `-Zlocation-detail=none` and
/// immediate-abort panics, so there is no message or location to print).
pub fn panic(_info: &PanicInfo) -> ! {
    crate::io::write_stderr(b"panic\n");
    crate::process::abort()
}

/// Captures the process start state on Linux; `entry!`'s `main` calls it first.
///
/// # Safety
/// `argv` is the kernel's argument vector of `argc` entries on the initial process stack; called once, before any
/// other code of the binary and before any thread starts.
#[cfg(target_os = "linux")]
#[doc(hidden)]
pub unsafe fn init(argc: i32, argv: *const *const u8) {
    // SAFETY: by the contract.
    unsafe { crate::sys::linux::init(argc, argv) }
}

// The process entry: the ABI's initial stack is `argc`, the `argv` pointers, a null, the environment, the
// auxiliary vector. `rbp` cleared marks the outermost frame; the stack is realigned for the call.
#[cfg(target_os = "linux")]
core::arch::global_asm!(
    ".weak _start",
    ".type _start, @function",
    "_start:",
    "xor ebp, ebp",
    "mov rdi, rsp",
    "and rsp, -16",
    "call {start}",
    "ud2",
    ".size _start, . - _start",
    start = sym start,
);

#[cfg(target_os = "linux")]
unsafe extern "C" {
    /// The process entry above; `entry!` names it so the linker keeps this object.
    pub fn _start() -> !;
    /// The C `main` `entry!` defines.
    fn main(argc: i32, argv: *const *const u8) -> i32;
}

/// Runs `main` with the initial stack's arguments and ends the process with its return value.
///
/// # Safety
/// `sp` is the initial process stack pointer.
#[cfg(target_os = "linux")]
unsafe extern "C" fn start(sp: *const usize) -> ! {
    // SAFETY: by the contract, `sp` holds `argc` followed by the argument vector.
    unsafe { crate::process::exit(main(*sp as i32, sp.add(1).cast())) }
}

/// The image's TLS directory (`IMAGE_TLS_DIRECTORY64`) with no callbacks; `entry!` defines it as `_tls_used`.
#[cfg(windows)]
#[doc(hidden)]
#[repr(C)]
pub struct TlsDirectory {
    start: *const u8,
    end: *const u8,
    index: *const u32,
    callbacks: *const usize,
    zero_fill: u32,
    characteristics: u32,
}

// SAFETY: a read-only table of addresses for the loader.
#[cfg(windows)]
unsafe impl Sync for TlsDirectory {}

#[cfg(windows)]
static NO_TLS_CALLBACKS: [usize; 1] = [0];

#[cfg(windows)]
impl TlsDirectory {
    pub const fn new(start: *const u8, end: *const u8, index: *const u32) -> TlsDirectory {
        TlsDirectory {
            start,
            end,
            index,
            callbacks: NO_TLS_CALLBACKS.as_ptr(),
            zero_fill: 0,
            characteristics: 0,
        }
    }
}

/// Defines the panic handler, unwinder stubs and C `main` of a `no_main` binary; `$run` is a path to a
/// `fn() -> i32` returning the exit code.
#[macro_export]
macro_rules! entry {
    ($run:path) => {
        #[panic_handler]
        fn __anvil_panic(info: &::core::panic::PanicInfo) -> ! {
            $crate::entry::panic(info)
        }

        #[cfg(target_os = "linux")]
        #[unsafe(no_mangle)]
        extern "C" fn rust_eh_personality() {}

        #[cfg(target_os = "linux")]
        #[unsafe(no_mangle)]
        extern "C" fn _Unwind_Resume() -> ! {
            $crate::process::abort()
        }

        /// References the weak process entry, so the linker pulls it out of `anvil-platform`.
        #[cfg(target_os = "linux")]
        #[used]
        static __ANVIL_START: unsafe extern "C" fn() -> ! = $crate::entry::_start;

        /// The C entry point: our `_start`, or crt1's through glibc.
        #[cfg(target_os = "linux")]
        #[unsafe(no_mangle)]
        #[allow(
            clippy::not_unsafe_ptr_arg_deref,
            reason = "the C runtime's entry signature; it passes the initial argument vector"
        )]
        pub extern "C" fn main(argc: i32, argv: *const *const u8) -> i32 {
            // SAFETY: the entry passes the initial argument vector; nothing else ran yet.
            unsafe { $crate::entry::init(argc, argv) };
            $run()
        }

        /// The program (the command line is read with `GetCommandLineW`). Its name makes the linker infer the
        /// console subsystem, whose default entry is `mainCRTStartup`.
        #[cfg(windows)]
        #[unsafe(no_mangle)]
        pub extern "C" fn main() -> i32 {
            $run()
        }

        /// The image entry (no C runtime).
        #[cfg(windows)]
        #[unsafe(no_mangle)]
        #[allow(non_snake_case, reason = "the name the linker looks for")]
        pub extern "system" fn mainCRTStartup() -> ! {
            $crate::process::exit(main())
        }

        /// `ExceptionContinueSearch`: this frame handles nothing.
        #[cfg(windows)]
        #[unsafe(no_mangle)]
        #[allow(non_snake_case, reason = "the MSVC personality routine's name")]
        extern "C" fn __CxxFrameHandler3() -> i32 {
            1
        }

        #[cfg(windows)]
        #[unsafe(no_mangle)]
        #[allow(non_upper_case_globals, reason = "the MSVC ABI's name")]
        static _fltused: i32 = 0;

        /// This image's TLS slot, written by the loader.
        #[cfg(windows)]
        #[unsafe(no_mangle)]
        #[allow(non_upper_case_globals, reason = "the MSVC ABI's name")]
        static mut _tls_index: u32 = 0;

        #[cfg(windows)]
        #[unsafe(link_section = ".tls")]
        static mut __ANVIL_TLS_START: u8 = 0;

        #[cfg(windows)]
        #[unsafe(link_section = ".tls$ZZZ")]
        static mut __ANVIL_TLS_END: u8 = 0;

        #[cfg(windows)]
        #[unsafe(no_mangle)]
        #[used]
        #[allow(non_upper_case_globals, reason = "the name the linker looks for")]
        static _tls_used: $crate::entry::TlsDirectory = $crate::entry::TlsDirectory::new(
            &raw const __ANVIL_TLS_START,
            &raw const __ANVIL_TLS_END,
            &raw const _tls_index,
        );
    };
}

/// [`entry!`] for a test binary: `main` runs the generated `test_main` (the crate root has
/// `reexport_test_harness_main = "test_main"`), which never returns.
#[macro_export]
#[allow(
    clippy::crate_in_macro_def,
    reason = "`test_main` is generated at the root of the crate invoking the macro"
)]
macro_rules! test_entry {
    () => {
        fn __anvil_test_main() -> i32 {
            crate::test_main();
            0
        }
        $crate::entry!(__anvil_test_main);
    };
}
