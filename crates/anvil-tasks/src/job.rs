//! Background jobs: run a closure on a worker thread, poll its result from a system.
//!
//! The engine has one shape of background work (asset decode, level scan, trim): a `'static` closure that takes
//! milliseconds to seconds and whose result a system picks up on a later frame. The workers are plain
//! [`anvil_platform::thread`]s draining one FIFO queue of `{ run, task, slot }` records: `run` is a monomorphized
//! function pointer, `task` the one heap block that holds the closure and, once it ran, its result.
//!
//! A [`Job`] is a `(slot index, generation)` pair into a process-lifetime table of [`Slot`]s. Each slot is an
//! atomic state word (generation and status) plus the pointer to its task block; the word is the completion flag,
//! so polling is one atomic load and taking the result frees the slot for reuse (the generation makes stale
//! handles inert). Spawning costs one allocation. There are no futures, wakers or executor: this is not the
//! fork-join [`TaskPool`](crate::TaskPool) the ECS schedules run on.

use alloc::{boxed::Box, collections::VecDeque, format, vec::Vec};
use anvil_platform::{
    sync::{Mutex, Parker},
    thread,
};
use core::{
    cell::UnsafeCell,
    marker::PhantomData,
    mem::{ManuallyDrop, MaybeUninit},
    ptr,
    sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering},
};

// A slot's state word is `generation << 3 | status`; the generation advances every time the slot is freed.
const STATUS: u32 = 7;
/// The slot is unused.
const FREE: u32 = 0;
/// The work is queued; the handle is live.
const QUEUED: u32 = 1;
/// A worker runs the work; the handle is live.
const RUNNING: u32 = 2;
/// The result is in the task block; the handle is live.
const DONE: u32 = 3;
/// The handle was dropped while queued: the worker discards the work unrun and frees the slot.
const ABANDONED_QUEUED: u32 = 4;
/// The handle was dropped while running: the worker discards the result and frees the slot.
const ABANDONED_RUNNING: u32 = 5;

/// The one allocation of a job: the result (first, so [`Job`] reads it knowing only `T`) and the closure.
#[repr(C)]
struct Task<T, F> {
    result: MaybeUninit<T>,
    f: ManuallyDrop<F>,
}

/// What of a task block is still alive when it is released (the block itself is always freed).
#[derive(Clone, Copy)]
enum Live {
    Closure,
    Result,
    Nothing,
}

/// Runs the closure and stores its result.
///
/// # Safety
/// `task` is a `Box<Task<T, F>>` pointer whose closure was not run or dropped.
unsafe fn run<T, F: FnOnce() -> T>(task: *mut u8) {
    let t = task.cast::<Task<T, F>>();
    // SAFETY: by the contract above; the closure is taken out once.
    unsafe {
        let f = ManuallyDrop::take(&mut (*t).f);
        (*t).result.write(f());
    }
}

/// Drops what is `live` of the task and frees its block.
///
/// # Safety
/// `task` is a `Box<Task<T, F>>` pointer, released once; `live` names exactly the parts still initialised.
unsafe fn release<T, F>(task: *mut u8, live: Live) {
    let mut t = unsafe { Box::from_raw(task.cast::<Task<T, F>>()) };
    // SAFETY: by the contract above.
    unsafe {
        match live {
            Live::Closure => ManuallyDrop::drop(&mut t.f),
            Live::Result => t.result.assume_init_drop(),
            Live::Nothing => {}
        }
    }
}

type RunFn = unsafe fn(*mut u8);
type ReleaseFn = unsafe fn(*mut u8, Live);

/// Placeholder of a slot that was never allocated; never called.
unsafe fn vacant(_: *mut u8, _: Live) {
    unreachable!("released a vacant job slot");
}

/// One entry of the result table.
struct Slot {
    state: AtomicU32,
    /// The task block and how to release it. Written by the spawner while the slot is out of the free list,
    /// read by whoever then owns the task (the handle or the worker) after observing `state`.
    task: UnsafeCell<*mut u8>,
    release: UnsafeCell<ReleaseFn>,
}

// SAFETY: `task` and `release` are written by the spawner before the slot is published (queue mutex, release
// store of `state`) and read only after observing the published state; `state` is atomic.
unsafe impl Sync for Slot {}

const CHUNK_SHIFT: u32 = 8;
const CHUNK: usize = 1 << CHUNK_SHIFT;
const CHUNKS: usize = 1024;

/// The table: fixed-size chunks that are allocated on demand and never move or free, so slots are addressed
/// without a lock. Process-lifetime, like the workers.
static TABLE: [AtomicPtr<Slot>; CHUNKS] = [const { AtomicPtr::new(ptr::null_mut()) }; CHUNKS];

#[inline]
fn slot(index: u32) -> &'static Slot {
    let chunk = TABLE[(index >> CHUNK_SHIFT) as usize].load(Ordering::Acquire);
    // SAFETY: an index in circulation comes from `Pool::alloc`, which allocated its chunk first (never freed).
    unsafe { &*chunk.add(index as usize & (CHUNK - 1)) }
}

/// A queued unit of work: the monomorphized entry, its task block and the slot that tracks it.
struct Work {
    run: RunFn,
    task: *mut u8,
    slot: u32,
}

// SAFETY: the task block holds a `Send` closure and is owned by whichever thread holds the record.
unsafe impl Send for Work {}

struct Pool {
    work: VecDeque<Work>,
    /// Workers waiting for work, most recently idle first.
    idle: Vec<&'static Parker>,
    /// Indices of free slots.
    free: Vec<u32>,
    /// Slots ever allocated: the table is full up to here.
    len: u32,
}

impl Pool {
    fn alloc(&mut self) -> u32 {
        if let Some(i) = self.free.pop() {
            return i;
        }
        let i = self.len;
        assert!((i as usize) < CHUNKS * CHUNK, "job table full");
        if i as usize & (CHUNK - 1) == 0 {
            let chunk: Box<[Slot]> = (0..CHUNK)
                .map(|_| Slot {
                    state: AtomicU32::new(FREE),
                    task: UnsafeCell::new(ptr::null_mut()),
                    release: UnsafeCell::new(vacant),
                })
                .collect();
            TABLE[(i >> CHUNK_SHIFT) as usize]
                .store(Box::leak(chunk).as_mut_ptr(), Ordering::Release);
        }
        self.len += 1;
        i
    }
}

static POOL: Mutex<Pool> = Mutex::new(Pool {
    work: VecDeque::new(),
    idle: Vec::new(),
    free: Vec::new(),
    len: 0,
});
static WORKERS: AtomicUsize = AtomicUsize::new(0);

/// Frees slot `index` whose state word was `state`: the next generation starts out `FREE`.
fn free_slot(index: u32, state: u32) {
    slot(index)
        .state
        .store((state & !STATUS).wrapping_add(1 << 3), Ordering::Relaxed);
    POOL.lock().free.push(index);
}

/// The handle to a spawned closure's result. Dropping it before the closure started cancels the closure; dropping it
/// later discards the result.
pub struct Job<T> {
    index: u32,
    generation: u32,
    _result: PhantomData<fn() -> T>,
}

impl<T: Send + 'static> Job<T> {
    /// Queues `f` for the workers ([`start_jobs`] must have run).
    pub fn spawn<F: FnOnce() -> T + Send + 'static>(f: F) -> Self {
        assert!(
            WORKERS.load(Ordering::Relaxed) != 0,
            "anvil_tasks::start_jobs was not called (anvil_appcore::TaskPoolPlugin does)"
        );
        let task = Box::into_raw(Box::new(Task::<T, F> {
            result: MaybeUninit::uninit(),
            f: ManuallyDrop::new(f),
        }))
        .cast::<u8>();
        let (index, state, sleeper) = {
            let mut pool = POOL.lock();
            let index = pool.alloc();
            let s = slot(index);
            // SAFETY: the slot is off the free list and unpublished, so nobody else reads these fields.
            unsafe {
                *s.task.get() = task;
                *s.release.get() = release::<T, F>;
            }
            let state = s.state.load(Ordering::Relaxed) | QUEUED;
            s.state.store(state, Ordering::Release);
            pool.work.push_back(Work {
                run: run::<T, F>,
                task,
                slot: index,
            });
            (index, state, pool.idle.pop())
        };
        if let Some(p) = sleeper {
            p.unpark();
        }
        Self {
            index,
            generation: state >> 3,
            _result: PhantomData,
        }
    }

    #[inline]
    fn word(&self, status: u32) -> u32 {
        self.generation << 3 | status
    }

    /// Whether the closure finished (its result may still wait in its task block).
    #[inline]
    pub fn is_finished(&self) -> bool {
        let s = slot(self.index).state.load(Ordering::Acquire);
        s != self.word(QUEUED) && s != self.word(RUNNING)
    }

    /// The result once the closure finished, exactly once; `None` while it is queued or running (and after the
    /// result was taken).
    #[inline]
    pub fn poll(&mut self) -> Option<T> {
        let s = slot(self.index);
        let state = self.word(DONE);
        if s.state.load(Ordering::Acquire) != state {
            return None;
        }
        // SAFETY: `DONE` was observed with acquire, so the task block holds the result, which only this handle
        // reads; the generation bump in `free_slot` makes this the only take.
        let v = unsafe {
            let task = *s.task.get();
            let v = task.cast::<T>().read();
            (*s.release.get())(task, Live::Nothing);
            v
        };
        free_slot(self.index, state);
        Some(v)
    }
}

impl<T> Drop for Job<T> {
    fn drop(&mut self) {
        let s = slot(self.index);
        let mut state = s.state.load(Ordering::Acquire);
        loop {
            if state >> 3 != self.generation {
                return; // the result was taken
            }
            let next = match state & STATUS {
                QUEUED => ABANDONED_QUEUED,
                RUNNING => ABANDONED_RUNNING,
                _ => {
                    // SAFETY: `DONE`: the result is in the block and nobody else will read it.
                    unsafe { (*s.release.get())(*s.task.get(), Live::Result) };
                    free_slot(self.index, state);
                    return;
                }
            };
            match s.state.compare_exchange(
                state,
                state & !STATUS | next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return,
                Err(now) => state = now,
            }
        }
    }
}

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
    // Background work yields the cores to the frame's threads (the ECS pool, the main thread).
    thread::lower_priority();
    loop {
        let work = {
            let mut pool = POOL.lock();
            let Some(work) = pool.work.pop_front() else {
                pool.idle.push(parker);
                drop(pool);
                parker.park();
                continue;
            };
            work
        };
        execute(work);
    }
}

/// Runs one record: claims its slot (a dropped handle cancels the work), runs it, publishes the result.
fn execute(
    Work {
        run,
        task,
        slot: index,
    }: Work,
) {
    let s = slot(index);
    let mut state = s.state.load(Ordering::Acquire);
    loop {
        if state & STATUS == ABANDONED_QUEUED {
            // SAFETY: the work never ran, so the closure is alive; the abandoned slot is ours to free.
            unsafe { (*s.release.get())(task, Live::Closure) };
            free_slot(index, state);
            return;
        }
        match s.state.compare_exchange(
            state,
            state & !STATUS | RUNNING,
            Ordering::Acquire,
            Ordering::Acquire,
        ) {
            Ok(_) => break,
            Err(now) => state = now,
        }
    }
    state = state & !STATUS | RUNNING;
    // SAFETY: the task block's closure was not run or dropped.
    unsafe { run(task) };
    match s.state.compare_exchange(
        state,
        state & !STATUS | DONE,
        Ordering::AcqRel,
        Ordering::Acquire,
    ) {
        Ok(_) => {}
        Err(abandoned) => {
            // SAFETY: the handle is gone, so the result is ours to drop.
            unsafe { (*s.release.get())(task, Live::Result) };
            free_slot(index, abandoned);
        }
    }
}
