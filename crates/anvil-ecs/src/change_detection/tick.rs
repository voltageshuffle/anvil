use core::{
    cell::UnsafeCell,
    fmt::{self, Debug, Formatter},
    sync::atomic::{AtomicU32, Ordering},
};

use crate::change_detection::MAX_CHANGE_AGE;

/// A value that tracks when a system ran relative to other systems.
#[derive(Copy, Clone, Default, Debug, Eq, Hash, PartialEq)]
pub struct Tick {
    tick: u32,
}

impl Tick {
    pub const MAX: Self = Self::new(MAX_CHANGE_AGE);

    #[inline]
    pub const fn new(tick: u32) -> Self {
        Self { tick }
    }

    #[inline]
    pub const fn get(self) -> u32 {
        self.tick
    }

    #[inline]
    pub fn is_newer_than(self, last_run: Tick, this_run: Tick) -> bool {
        let ticks_since_insert = this_run.relative_to(self).tick.min(MAX_CHANGE_AGE);
        let ticks_since_system = this_run.relative_to(last_run).tick.min(MAX_CHANGE_AGE);

        ticks_since_system > ticks_since_insert
    }

    #[inline]
    pub(crate) fn relative_to(self, other: Self) -> Self {
        let tick = self.tick.wrapping_sub(other.tick);
        Self { tick }
    }

    #[inline]
    pub fn check_tick(&mut self, check: CheckChangeTicks) -> bool {
        let age = check.present_tick().relative_to(*self);
        if age.get() > Self::MAX.get() {
            *self = check.present_tick().relative_to(Self::MAX);
            true
        } else {
            false
        }
    }
}

/// A tick that can be updated from multiple threads.
#[derive(Default)]
pub struct AtomicTick {
    tick: AtomicU32,
}

impl AtomicTick {
    pub fn get(&self) -> Tick {
        Tick {
            tick: self.tick.load(Ordering::Relaxed),
        }
    }
    pub fn set(&self, new_tick: Tick) {
        if self.tick.load(Ordering::Relaxed) != new_tick.get() {
            self.tick.store(new_tick.get(), Ordering::Relaxed);
        }
    }
}

impl Debug for AtomicTick {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        f.debug_struct("AtomicTick")
            .field("tick", &self.get().get())
            .finish()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CheckChangeTicks(pub(crate) Tick);

impl CheckChangeTicks {
    pub fn present_tick(self) -> Tick {
        self.0
    }
}

/// Interior-mutable access to the [`Tick`]s of a single component or resource.
#[derive(Copy, Clone, Debug)]
pub struct ComponentTickCells<'a> {
    pub added: &'a UnsafeCell<Tick>,
    pub changed: &'a UnsafeCell<Tick>,
    pub summary_tick: Option<&'a AtomicTick>,
}

/// Records when a component or resource was added and when it was last mutably dereferenced (or added).
#[derive(Copy, Clone, Debug)]
pub struct ComponentTicks {
    pub added: Tick,

    pub changed: Tick,
}
