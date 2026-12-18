use super::futex;
use crate::sync::atomic::{
    AtomicU32,
    Ordering::{Acquire, Relaxed, Release},
};
use crate::time::Duration;

const PARKED: u32 = u32::MAX;
const EMPTY: u32 = 0;
const NOTIFIED: u32 = 1;

/// Blocks one thread until another calls [`Parker::unpark`]. An `unpark` before the `park` is remembered, so the
/// pair never loses a wake-up.
pub struct Parker {
    state: AtomicU32,
}

impl Parker {
    pub const fn new() -> Self {
        Self {
            state: AtomicU32::new(EMPTY),
        }
    }

    /// Blocks until unparked. Only the owning thread may call `park` / `park_timeout`.
    pub fn park(&self) {
        if self.state.fetch_sub(1, Acquire) == NOTIFIED {
            return;
        }
        loop {
            futex::wait(&self.state, PARKED, None);
            if self
                .state
                .compare_exchange(NOTIFIED, EMPTY, Acquire, Acquire)
                .is_ok()
            {
                return;
            }
        }
    }

    /// Blocks until unparked or `timeout` passes.
    pub fn park_timeout(&self, timeout: Duration) {
        if self.state.fetch_sub(1, Acquire) == NOTIFIED {
            return;
        }
        let start = crate::time::Instant::now();
        let mut remaining = timeout;
        loop {
            if remaining.is_zero() {
                self.state.swap(EMPTY, Acquire);
                return;
            }
            futex::wait(&self.state, PARKED, Some(remaining));
            if self
                .state
                .compare_exchange(NOTIFIED, EMPTY, Acquire, Relaxed)
                .is_ok()
            {
                return;
            }
            remaining = timeout.saturating_sub(start.elapsed());
        }
    }

    pub fn unpark(&self) {
        if self.state.swap(NOTIFIED, Release) == PARKED {
            futex::wake_one(&self.state);
        }
    }
}

impl Default for Parker {
    fn default() -> Self {
        Self::new()
    }
}
