//! What a panic carries. Every profile aborts on panic and prints nothing (AGENTS.md), so these are only the
//! shapes the compiler requires (`#[track_caller]` locations, the `#[panic_handler]` argument).

/// A source location (the compiler builds these for `#[track_caller]`; nothing reads them).
#[lang = "panic_location"]
#[derive(Clone, Copy)]
pub struct Location<'a> {
    _file: &'a str,
    _line: u32,
    _col: u32,
}

/// The argument of a `#[panic_handler]`. Our panics never reach the handler (they trap in place); it exists so a
/// handler can be declared.
#[lang = "panic_info"]
pub struct PanicInfo<'a> {
    _location: &'a Location<'a>,
}

/// What the built-in `assert!(cond, msg)` expands to: one trap, the message ignored.
pub macro panic_2021 {
    () => ($crate::panicking::panic_explicit()),
    ($($t:tt)+) => ($crate::panicking::panic_explicit()),
}
