//! Dev-build logging: [`error!`](crate::error!), [`warn!`](crate::warn!), [`info!`](crate::info!),
//! [`debug!`](crate::debug!) and [`trace!`](crate::trace!) take [`fmt`](crate::fmt) pieces and print
//! `seconds LEVEL module: message` to stderr, one write per line.
//!
//! - A crate built without debug assertions compiles its calls out (nothing is formatted or emitted), unless the
//!   `log` feature is on: then every crate logs, e.g. in an optimised profiling build.
//! - `trace!` is compiled out everywhere; its arguments are still type-checked.
//! - Nothing prints until [`init`]. Directives: a bare level, and `module=level` for a module and those under it
//!   (longest match wins), e.g. `warn,my_crate::net=debug`. No directives: `info`; module rules without a bare level:
//!   errors elsewhere. At most [`RULES`] module rules.
//! - The call site checks the most verbose level named; the module's own level is checked before formatting.

use crate::fmt::{Fixed, Left, Right};
use crate::io::Line;
use crate::sync::Once;
use crate::sync::atomic::{AtomicU8, Ordering::Relaxed};
use crate::time::Instant;

pub use crate::{debug, error, info, trace, warn};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum Level {
    Off,
    Error,
    Warn,
    Info,
    Debug,
    Trace,
}

impl Level {
    fn parse(text: &str) -> Option<Self> {
        Some(match text.trim() {
            t if t.eq_ignore_ascii_case("off") => Level::Off,
            t if t.eq_ignore_ascii_case("error") => Level::Error,
            t if t.eq_ignore_ascii_case("warn") => Level::Warn,
            t if t.eq_ignore_ascii_case("info") => Level::Info,
            t if t.eq_ignore_ascii_case("debug") => Level::Debug,
            t if t.eq_ignore_ascii_case("trace") => Level::Trace,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        ["OFF", "ERROR", "WARN", "INFO", "DEBUG", "TRACE"][self as usize]
    }
}

/// The most verbose level printed (`Off` until [`init`]).
static MAX: AtomicU8 = AtomicU8::new(Level::Off as u8);
static START: Once<Instant> = Once::new();
static FILTER: Once<Filter> = Once::new();

pub const RULES: usize = 8;
/// Bytes for the rules' module paths.
const PATHS: usize = 256;

/// The parsed directives: `rules` are (start in `paths`, length, level).
struct Filter {
    paths: [u8; PATHS],
    rules: [(u8, u8, Level); RULES],
    n: usize,
    base: Level,
}

impl Filter {
    fn parse(directives: &str) -> Self {
        let mut f = Filter {
            paths: [0; PATHS],
            rules: [(0, 0, Level::Off); RULES],
            n: 0,
            base: Level::Info,
        };
        let (mut bare, mut used) = (None, 0usize);
        for part in directives.split(',') {
            match part.split_once('=') {
                None => bare = Level::parse(part).or(bare),
                Some((path, level)) => {
                    let (path, Some(level)) = (path.trim(), Level::parse(level)) else {
                        continue;
                    };
                    if f.n == RULES || used + path.len() > PATHS || path.is_empty() {
                        continue;
                    }
                    f.paths[used..used + path.len()].copy_from_slice(path.as_bytes());
                    f.rules[f.n] = (used as u8, path.len() as u8, level);
                    used += path.len();
                    f.n += 1;
                }
            }
        }
        f.base = bare.unwrap_or(if f.n > 0 { Level::Error } else { Level::Info });
        f
    }

    /// The most verbose level any module logs.
    fn max(&self) -> Level {
        self.rules[..self.n]
            .iter()
            .fold(self.base, |m, r| m.max(r.2))
    }

    /// The level of `module`: its longest matching rule's, else the bare level.
    fn level(&self, module: &str) -> Level {
        let mut best = (0usize, self.base);
        for &(start, len, level) in &self.rules[..self.n] {
            let (start, len) = (start as usize, len as usize);
            let path = &self.paths[start..start + len];
            let m = module.as_bytes();
            if len > best.0
                && m.starts_with(path)
                && (m.len() == len || m[len..].starts_with(b"::"))
            {
                best = (len, level);
            }
        }
        best.1
    }
}

/// Starts logging; `directives` (comma separated `level` or `module=level`) pick the levels (module doc).
pub fn init(directives: Option<&str>) {
    START.call_once(Instant::now);
    let f = FILTER.call_once(|| Filter::parse(directives.unwrap_or_default()));
    MAX.store(f.max() as u8, Relaxed);
}

/// The `log` feature: calls stay in crates built without debug assertions.
#[doc(hidden)]
pub const FORCED: bool = cfg!(feature = "log");

#[doc(hidden)]
#[inline(always)]
pub fn enabled(level: Level) -> bool {
    level as u8 <= MAX.load(Relaxed)
}

#[doc(hidden)]
#[cold]
pub fn write(level: Level, module: &str, message: impl FnOnce(&mut Line)) {
    // SAFETY: `enabled` passed, so `init` ran and set `START` and `FILTER` before raising `MAX`.
    let (start, filter) = unsafe {
        (
            START.get().unwrap_unchecked(),
            FILTER.get().unwrap_unchecked(),
        )
    };
    if level > filter.level(module) {
        return;
    }
    crate::io::__line(true, true, |o| {
        crate::fmt!(
            o,
            Right(Fixed(start.elapsed().as_secs_f32(), 3), 8),
            ' ',
            Left(level.name(), 5),
            ' ',
            module,
            ": "
        );
        message(o);
    });
}

#[doc(hidden)]
#[macro_export]
macro_rules! __log {
    ($level:expr, $($arg:tt)+) => {
        if (cfg!(debug_assertions) || $crate::log::FORCED) && $crate::log::enabled($level) {
            $crate::log::write($level, module_path!(), |__o: &mut $crate::io::Line| { $crate::__fmt!(__o; $($arg)+); });
        }
    };
}

#[macro_export]
macro_rules! error {
    ($($arg:tt)+) => { $crate::__log!($crate::log::Level::Error, $($arg)+) };
}

#[macro_export]
macro_rules! warn {
    ($($arg:tt)+) => { $crate::__log!($crate::log::Level::Warn, $($arg)+) };
}

#[macro_export]
macro_rules! info {
    ($($arg:tt)+) => { $crate::__log!($crate::log::Level::Info, $($arg)+) };
}

#[macro_export]
macro_rules! debug {
    ($($arg:tt)+) => { $crate::__log!($crate::log::Level::Debug, $($arg)+) };
}

#[macro_export]
macro_rules! trace {
    ($($arg:tt)+) => {
        if false {
            $crate::log::write($crate::log::Level::Trace, module_path!(), |__o: &mut $crate::io::Line| { $crate::__fmt!(__o; $($arg)+); });
        }
    };
}
