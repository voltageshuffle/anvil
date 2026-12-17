//! The worker threads behind [`TaskPool::run_unit`](crate::UnitScope): they drain one queue of unit jobs and park
//! on a stack of idle parkers when it is empty. Pools live until the process exits.

use anvil_base::sync::Once;
use anvil_platform::{boxed::Box, vec::Vec};
use anvil_platform::{
    sync::{Mutex, Parker},
    thread::{self, MAX_THREADS},
};
use core::{
    mem::MaybeUninit,
    ops::Deref,
    ptr,
    sync::atomic::{AtomicBool, Ordering},
};

use crate::unit_scope::{Packet, UnitQueue, UnitSlot};
use anvil_platform::text;

struct Queue {
    units: UnitQueue,
    /// Workers waiting for work, most recently idle first.
    idle: Vec<&'static Parker>,
}

pub(crate) struct Shared {
    queue: Mutex<Queue>,
    /// Whether `queue.units` may be nonempty: set under the lock on push, cleared under it when emptied.
    hint: AtomicBool,
}

impl Shared {
    /// Publishes a unit job and wakes one idle worker.
    pub(crate) fn push(&self, slot: &UnitSlot, packet: Packet) {
        let sleeper = {
            let mut q = self.queue.lock();
            // SAFETY: the lock is held; `slot` is idle and outlives its stay in the queue (`UnitScope::submit`).
            unsafe { q.units.push(slot, packet) };
            self.hint.store(true, Ordering::Release);
            q.idle.pop()
        };
        if let Some(p) = sleeper {
            p.unpark();
        }
    }

    /// The oldest queued unit job, if any.
    pub(crate) fn try_pop(&self) -> Option<Packet> {
        if !self.hint.load(Ordering::Acquire) {
            return None;
        }
        let mut q = self.queue.lock();
        self.pop_locked(&mut q)
    }

    fn pop_locked(&self, q: &mut Queue) -> Option<Packet> {
        // SAFETY: the lock is held.
        let packet = unsafe { q.units.pop() };
        if q.units.is_empty() {
            self.hint.store(false, Ordering::Release);
        }
        packet
    }

    fn work(&self, parker: &'static Parker) -> ! {
        loop {
            let packet = {
                let mut q = self.queue.lock();
                let Some(packet) = self.pop_locked(&mut q) else {
                    q.idle.push(parker);
                    drop(q);
                    parker.park();
                    continue;
                };
                packet
            };
            // SAFETY: packets come from `UnitScope::submit` and are popped once.
            unsafe { packet.run() };
        }
    }
}

/// A pool of worker threads that run the unit jobs of [`TaskPool::run_unit`] (see `unit_scope`).
pub struct TaskPool {
    pub(crate) shared: &'static Shared,
    workers: usize,
}

impl TaskPool {
    /// A pool of `num_threads` worker threads.
    pub fn new(num_threads: usize) -> Self {
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            queue: Mutex::new(Queue {
                units: UnitQueue::new(),
                idle: Vec::with_capacity(num_threads),
            }),
            hint: AtomicBool::new(false),
        }));
        for i in 0..num_threads {
            let parker: &'static Parker = Box::leak(Box::new(Parker::new()));
            thread::spawn(&text!("TaskPool (", i, ")"), move || shared.work(parker))
                .ok()
                .expect("Failed to spawn thread.");
        }
        Self {
            shared,
            workers: num_threads,
        }
    }

    /// The number of worker threads.
    #[inline]
    pub fn thread_num(&self) -> usize {
        self.workers
    }

    /// Runs `f(start, chunk)` on `chunk`-sized pieces of `items` in parallel, `chunk` being at least `min_chunk`
    /// and splitting `items` over the workers; one piece (or no workers) runs `f` inline.
    pub fn par_chunks_mut<T: Send>(
        &self,
        items: &mut [T],
        min_chunk: usize,
        f: impl Fn(usize, &mut [T]) + Sync,
    ) {
        struct Base<T>(*mut T);
        // SAFETY: each job derefs a disjoint range of `items`, and `T: Send`.
        unsafe impl<T: Send> Sync for Base<T> {}
        impl<T> Base<T> {
            #[inline]
            fn get(&self) -> *mut T {
                self.0
            }
        }

        let len = items.len();
        let chunk = len.div_ceil(self.workers.max(1)).max(min_chunk).max(1);
        if chunk >= len {
            return f(0, items);
        }
        let jobs = len.div_ceil(chunk);
        debug_assert!(jobs <= MAX_THREADS);
        // Only the `jobs` slots in use are initialised, not all `MAX_THREADS`.
        let mut storage = [const { MaybeUninit::<UnitSlot>::uninit() }; MAX_THREADS];
        let storage = &mut storage[..jobs];
        for slot in storage.iter_mut() {
            slot.write(UnitSlot::new());
        }
        // SAFETY: every element of `storage` was initialised above; `UnitSlot` has no drop glue.
        let slots = unsafe { &mut *(ptr::from_mut(storage) as *mut [UnitSlot]) };
        let base = Base(items.as_mut_ptr());
        self.run_unit(
            slots,
            true,
            |scope| {
                for job in 0..jobs as u32 {
                    // SAFETY: each slot is in range and submitted once; job zero runs on this thread.
                    unsafe { scope.submit(job, job, job == 0) };
                }
            },
            |_, job| {
                let start = job as usize * chunk;
                let end = (start + chunk).min(len);
                // SAFETY: the ranges of distinct jobs are disjoint and inside `items`.
                f(start, unsafe {
                    core::slice::from_raw_parts_mut(base.get().add(start), end - start)
                });
            },
        );
    }
}

impl Default for TaskPool {
    /// One worker per logical core.
    fn default() -> Self {
        Self::new(thread::available_parallelism())
    }
}

static COMPUTE_TASK_POOL: Once<ComputeTaskPool> = Once::new();

/// The global task pool for CPU work that must be done to deliver the next frame (parallel systems and queries).
pub struct ComputeTaskPool(TaskPool);

impl ComputeTaskPool {
    /// The global instance, initialized with `f` if it is not yet.
    pub fn get_or_init(f: impl FnOnce() -> TaskPool) -> &'static Self {
        COMPUTE_TASK_POOL.call_once(|| Self(f()))
    }

    /// The global instance; it is initialized by the first multi-threaded schedule run or `TaskPoolPlugin`.
    #[inline]
    pub fn get() -> &'static Self {
        COMPUTE_TASK_POOL
            .get()
            .expect("ComputeTaskPool not initialized")
    }
}

impl Deref for ComputeTaskPool {
    type Target = TaskPool;

    #[inline]
    fn deref(&self) -> &TaskPool {
        &self.0
    }
}
