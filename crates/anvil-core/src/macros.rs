//! The macros every crate sees through the prelude: the compiler's built-ins re-declared (a
//! `#[rustc_builtin_macro]` declaration is the compiler's macro of that name, whichever crate declares it) and
//! ours (`panic!` and friends ignore their messages: AGENTS.md, nothing is printed).

/// `#[derive(..)]`.
#[rustc_builtin_macro]
pub macro derive($item:item) {
    /* compiler built-in */
}
/// `#[test]` (built-in attribute).
#[rustc_builtin_macro]
pub macro test($item:item) {
    /* compiler built-in */
}
/// `#[test_case]` (custom test frameworks).
#[rustc_builtin_macro]
pub macro test_case($item:item) {
    /* compiler built-in */
}

/// `assert!(cond)`: traps if false. (Built in: expands to `::core::panicking::panic`.)
#[rustc_builtin_macro]
#[macro_export]
macro_rules! assert {
    ($cond:expr $(,)?) => {{ /* compiler built-in */ }};
    ($cond:expr, $($arg:tt)+) => {{ /* compiler built-in */ }};
}
/// `assert!` in builds with debug assertions only. (The diagnostic item is how clippy's
/// `debug_assert_with_mut_call` finds it.)
#[rustc_diagnostic_item = "debug_assert_macro"]
#[macro_export]
macro_rules! debug_assert {
    ($($arg:tt)*) => {
        if $crate::cfg!(debug_assertions) {
            $crate::assert!($($arg)*);
        }
    };
}
/// A trap; the message is ignored.
#[macro_export]
macro_rules! panic {
    ($($arg:tt)*) => {
        $crate::panicking::panic_explicit()
    };
}
/// A trap; the message is ignored.
#[macro_export]
macro_rules! unreachable {
    ($($arg:tt)*) => {
        $crate::panicking::panic_explicit()
    };
}
/// Whether `expr` matches the pattern.
#[macro_export]
macro_rules! matches {
    ($expression:expr, $pattern:pat $(if $guard:expr)? $(,)?) => {
        match $expression {
            $pattern $(if $guard)? => true,
            _ => false
        }
    };
}

/// `cfg!(..)`: whether a configuration predicate holds.
#[rustc_builtin_macro]
#[macro_export]
macro_rules! cfg {
    ($($cfg:tt)*) => {
        /* compiler built-in */
    };
}
/// The literal pieces joined into one `&'static str`.
#[rustc_builtin_macro]
#[macro_export]
macro_rules! concat {
    ($($e:expr),* $(,)?) => {{ /* compiler built-in */ }};
}
/// The tokens as a `&'static str`.
#[rustc_builtin_macro]
#[macro_export]
macro_rules! stringify {
    ($($t:tt)*) => {
        /* compiler built-in */
    };
}
/// A compile-time environment variable.
#[rustc_builtin_macro]
#[macro_export]
macro_rules! env {
    ($name:expr $(,)?) => {{ /* compiler built-in */ }};
    ($name:expr, $error_msg:expr $(,)?) => {{ /* compiler built-in */ }};
}
/// The current module path.
#[rustc_builtin_macro]
#[macro_export]
macro_rules! module_path {
    () => {
        /* compiler built-in */
    };
}
/// A file's bytes, as `&'static [u8; N]`.
#[rustc_builtin_macro]
#[macro_export]
macro_rules! include_bytes {
    ($file:expr $(,)?) => {{ /* compiler built-in */ }};
}
/// A file's text, as `&'static str`.
#[rustc_builtin_macro]
#[macro_export]
macro_rules! include_str {
    ($file:expr $(,)?) => {{ /* compiler built-in */ }};
}
/// A file's tokens, in place.
#[rustc_builtin_macro]
#[macro_export]
macro_rules! include {
    ($file:expr $(,)?) => {{ /* compiler built-in */ }};
}
/// A compile error with this message.
#[rustc_builtin_macro]
#[macro_export]
macro_rules! compile_error {
    ($msg:expr $(,)?) => {{ /* compiler built-in */ }};
}
