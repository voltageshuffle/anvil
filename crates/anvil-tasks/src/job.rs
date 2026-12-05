//! Background jobs: run a closure on a worker thread, poll its result from a system.
//!
//! The engine has one shape of background work (asset decode, level scan, trim): a `'static` closure that takes
//! milliseconds to seconds and whose result a system picks up on a later frame. A [`Job`] is that result slot; the
//! workers are plain [`anvil_platform::thread`]s draining one FIFO queue. Spawning costs two small allocations (the
//! slot and the boxed closure), polling is one atomic load. There are no futures, wakers or executor: this is not
//! the fork-join [`TaskPool`](crate::TaskPool) the ECS schedules run on.

use alloc::{boxed::Box, collections::VecDeque, format, sync::Arc, vec::Vec};
use anvil_platform::{
    sync::{Mutex, Parker},
    thread,
};
use core::{
    cell::UnsafeCell,
    mem::MaybeUninit,
    sync::atomic::{AtomicU8, AtomicUsize, Ordering},
};

/// The closure is queued or running; the slot is empty.
const PENDING: u8 = 0;
/// The result is in the slot.
const DONE: u8 = 1;
/// The result was handed out.
const TAKEN: u8 = 2;

/// The shared result slot: written once by a worker, read once by the [`Job`].
struct Slot<T> {
    state: AtomicU8,
    value: UnsafeCell<MaybeUninit<T>>,
}

// SAFETY: `value` is written by one worker before it stores `DONE` (release) and read by the one `Job` after it
// loads `DONE` (acquire); `T` crosses threads once.
unsafe impl<T: Send> Send for Slot<T> {}
// SAFETY: as above.
unsafe impl<T: Send> Sync for Slot<T> {}

impl<T> Drop for Slot<T> {
    fn drop(&mut self) {
        // A finished job whose handle was dropped unpolled still owns its result.
        if *self.state.get_mut() == DONE {
            // SAFETY: `DONE` means the value is initialised and not yet taken.
            unsafe { self.value.get_mut().assume_init_drop() };
        }
    }
}

/// The handle to a spawned closure's result. Dropping it before the closure started cancels the closure; dropping it
/// later discards the result.
pub struct Job<T>(Arc<Slot<T>>);

impl<T: Send + 'static> Job<T> {
    /// Queues `f` for the workers ([`start_jobs`] must have run).
    pub fn spawn(f: impl FnOnce() -> T + Send + 'static) -> Self {
        assert!(
            WORKERS.load(Ordering::Relaxed) != 0,
            "anvil_tasks::start_jobs was not called (anvil_appcore::TaskPoolPlugin does)"
        );
        let slot = Arc::new(Slot {
            state: AtomicU8::new(PENDING),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        });
        let worker_slot = Arc::clone(&slot);
        let work: Work = Box::new(move || {
            // The handle is gone: nobody wants the result, skip the work.
            if Arc::strong_count(&worker_slot) == 1 {
                return;
            }
            let v = f();
            // SAFETY: this closure is the slot's only writer and runs once.
            unsafe { (*worker_slot.value.get()).write(v) };
            worker_slot.state.store(DONE, Ordering::Release);
        });
        let sleeper = {
            let mut q = QUEUE.lock();
            q.work.push_back(work);
            q.idle.pop()
        };
        if let Some(p) = sleeper {
            p.unpark();
        }
        Self(slot)
    }

    /// Whether the closure finished (its result may still wait in the slot).
    #[inline]
    pub fn is_finished(&self) -> bool {
        self.0.state.load(Ordering::Acquire) != PENDING
    }

    /// The result once the closure finished, exactly once; `None` while it is queued or running (and after the
    /// result was taken).
    #[inline]
    pub fn poll(&mut self) -> Option<T> {
        if self.0.state.load(Ordering::Acquire) != DONE {
            return None;
        }
        self.0.state.store(TAKEN, Ordering::Relaxed);
        // SAFETY: `DONE` was observed with acquire, so the value is initialised; `TAKEN` makes this the only read.
        Some(unsafe { (*self.0.value.get()).assume_init_read() })
    }
}

type Work = Box<dyn FnOnce() + Send>;

struct Queue {
    work: VecDeque<Work>,
    /// Workers waiting for work, most recently idle first.
    idle: Vec<&'static Parker>,
}

static QUEUE: Mutex<Queue> = Mutex::new(Queue {
    work: VecDeque::new(),
    idle: Vec::new(),
});
static WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Starts the `threads` job workers; later calls do nothing. They live until the process exits.
pub fn start_jobs(threads: usize) {
    if WORKERS
        .compare_exchange(0, threads, Ordering::Relaxed, Ordering::Relaxed)
        .is_err()
    {
        return;
    }
    for i in 0..threads {
        let parker: &'static Parker = Box::leak(Box::new(Parker::new()));
        thread::spawn(&format!("Job ({i})"), move || worker(parker))
            .expect("Failed to spawn thread.");
    }
}

fn worker(parker: &'static Parker) {
    loop {
        let work = {
            let mut q = QUEUE.lock();
            let Some(work) = q.work.pop_front() else {
                q.idle.push(parker);
                drop(q);
                parker.park();
                continue;
            };
            work
        };
        work();
    }
}
