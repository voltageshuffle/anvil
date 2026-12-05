//! The dev build's logger: every `log` record to stderr as `seconds LEVEL target: message`.
//! Default level `info`; the caller's directives (`level` or `target=level`, comma separated) apply on top,
//! the longest matching target prefix wins. The engine reads no environment: the caller passes the text.
//! Enabled by the `logger` feature, which a game lists only in dev builds; a release build (no debug assertions)
//! has every log macro compiled out by `log`'s `release_max_level_off`, so nothing is formatted or emitted.
use crate::prelude::*;
use anvil_platform::io::Stderr;
use anvil_platform::time::Instant;
use core::fmt::Write as _;
use log::{LevelFilter, Log, Metadata, Record};

struct Logger {
    start: Instant,
    default: LevelFilter,
    targets: Vec<(String, LevelFilter)>,
}

impl Logger {
    fn directives(&mut self, text: &str) {
        for part in text.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            match part.split_once('=') {
                Some((target, level)) => {
                    if let Ok(level) = level.trim().parse() {
                        self.targets.push((target.trim().into(), level));
                    }
                }
                None => match part.parse() {
                    Ok(level) => self.default = level,
                    Err(_) => self.targets.push((part.into(), LevelFilter::Trace)),
                },
            }
        }
    }

    fn filter(&self, target: &str) -> LevelFilter {
        self.targets
            .iter()
            .filter(|(prefix, _)| target.starts_with(prefix.as_str()))
            .max_by_key(|(prefix, _)| prefix.len())
            .map_or(self.default, |(_, level)| *level)
    }
}

impl Log for Logger {
    fn enabled(&self, meta: &Metadata) -> bool {
        meta.level() <= self.filter(meta.target())
    }

    fn log(&self, record: &Record) {
        if self.enabled(record.metadata()) {
            // One write per record, so lines from different threads do not interleave.
            let mut line = String::new();
            writeln!(
                line,
                "{:8.3} {:5} {}: {}",
                self.start.elapsed().as_secs_f32(),
                record.level(),
                record.target(),
                record.args()
            )
            .unwrap_or_default();
            Stderr.write_str(&line).unwrap_or_default();
        }
    }

    fn flush(&self) {}
}

/// Installs the logger; `directives` is the caller's override text (`None` keeps `info`).
pub fn init(directives: Option<&str>) {
    let mut logger = Logger {
        start: Instant::now(),
        default: LevelFilter::Info,
        targets: Vec::new(),
    };
    if let Some(text) = directives {
        logger.directives(text);
    }
    let max = logger
        .targets
        .iter()
        .map(|(_, level)| *level)
        .fold(logger.default, core::cmp::max);
    if let Err(e) = log::set_logger(Box::leak(Box::new(logger))) {
        writeln!(Stderr, "logger: {e}").unwrap_or_default();
        return;
    }
    log::set_max_level(max);
}
