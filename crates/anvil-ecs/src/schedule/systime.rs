//! Per-system CPU times (feature `systime`, off until [`enable`]): each schedule's executor times every system it
//! runs and logs, on its first run and then once a second, its run count, its total and its costliest systems in ms
//! per run (a schedule run once, as `Startup` or an `OnEnter`, is reported once). A system's time includes the
//! evaluation of its own and its sets' run conditions, also when they skip it; deferred commands applied at sync
//! points count as `apply_deferred`.

use anvil_platform::fmt;
use anvil_platform::fmt::Fixed;
use anvil_platform::slice::SliceSort as _;
use anvil_platform::string::String;
use anvil_platform::sync::atomic::{AtomicBool, Ordering};
use anvil_platform::vec::Vec;

use anvil_platform::log::info;
use anvil_platform::time::Instant;

use super::executor::SystemSchedule;
use crate::label;

/// Systems listed per schedule and line; the rest sum into `rest`.
const TOP: usize = 24;
/// Systems under this many ms per run are left out of the list (still in the total).
const MIN_MS: f64 = 0.005;

static ENABLED: AtomicBool = AtomicBool::new(false);

/// Starts timing every schedule's systems.
pub fn enable() {
    ENABLED.store(true, Ordering::Relaxed);
}

#[inline]
pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed)
}

/// One schedule's accumulated nanoseconds per system position, since the last log line.
pub(crate) struct SysTimes {
    /// The schedule's label id.
    pub(crate) label: u32,
    pub(crate) ns: Vec<u64>,
    pub(crate) deferred_ns: u64,
    runs: u32,
    since: Option<Instant>,
    order: Vec<u32>,
}

impl SysTimes {
    pub(crate) const fn new() -> Self {
        Self {
            label: 0,
            ns: Vec::new(),
            deferred_ns: 0,
            runs: 0,
            since: None,
            order: Vec::new(),
        }
    }

    pub(crate) fn init(&mut self, systems: usize) {
        self.ns.clear();
        self.ns.resize(systems, 0);
        self.deferred_ns = 0;
        self.runs = 0;
        self.since = None;
    }

    /// Counts a run of `schedule` and logs once a second.
    #[cold]
    pub(super) fn finish(&mut self, schedule: &SystemSchedule, arena: *mut u8) {
        self.runs += 1;
        if let Some(since) = self.since
            && since.elapsed().as_secs_f32() < 1.0
        {
            return;
        }
        let runs = f64::from(self.runs);
        let ms = |ns: u64| ns as f64 * 1e-6 / runs;
        let total = self.ns.iter().sum::<u64>() + self.deferred_ns;
        self.order.clear();
        self.order
            .extend((0..self.ns.len() as u32).filter(|&i| self.ns[i as usize] > 0));
        self.order
            .unstable_sort_by_key(|&i| core::cmp::Reverse(self.ns[i as usize]));
        let mut line = String::new();
        let mut listed = 0;
        for &i in self.order.iter().take(TOP) {
            let t = ms(self.ns[i as usize]);
            if t < MIN_MS {
                break;
            }
            listed += self.ns[i as usize];
            let entry = schedule.systems[i as usize];
            // SAFETY: the entry's state lives at `entry.state` in `arena`.
            let name = unsafe { (entry.cold.name)(arena.add(entry.state as usize)) };
            fmt!(line, " ", name, " ", Fixed(t, 3));
        }
        if self.deferred_ns > 0 {
            listed += self.deferred_ns;
            fmt!(line, " apply_deferred ", Fixed(ms(self.deferred_ns), 3));
        }
        fmt!(line, " rest ", Fixed(ms(total - listed), 3));
        info!(
            "cpu ms/run ",
            label::schedule_name(self.label),
            " over ",
            self.runs,
            " runs: total ",
            Fixed(ms(total), 3),
            ":",
            line
        );
        self.ns.fill(0);
        self.deferred_ns = 0;
        self.runs = 0;
        self.since = Some(Instant::now());
    }
}
