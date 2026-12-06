//! ANVIL-PATCH: the executors under `multi_threaded`, ported from `async-executor` 1.14.1 (MIT OR Apache-2.0, smol-rs)
//! so the pool needs neither `std::sync` nor `std::thread`. What changed against the original:
//! - locks are `anvil_platform::sync::Mutex` (futex, no poisoning, no std);
//! - the active-task `Slab` is a small free-list vector, `fastrand` a xorshift, `pin_project_lite` one `map_unchecked_mut`;
//! - `Executor` keeps the global queue, per-runner local queues and stealing, but drop the
//!   `spawn_many` batching, the `static` executors and the `Debug` introspection.

use alloc::sync::Arc;
use alloc::vec::Vec;
use core::fmt;
use core::future::Future;
use core::marker::PhantomData;
use core::pin::Pin;
use core::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use core::task::{Context, Poll, Waker};

use anvil_platform::sync::{Mutex, MutexGuard};
use async_task::{Builder, Runnable, Task};
use concurrent_queue::ConcurrentQueue;
use futures_lite::future;

use crate::unit_scope::{Packet, UnitQueue, UnitSlot};

/// A thread-safe executor.
pub struct Executor<'a> {
    /// The executor state, created on first use so `new` can be `const`.
    state: AtomicPtr<State>,
    _marker: PhantomData<core::cell::UnsafeCell<&'a ()>>,
}

// SAFETY: Executor stores no thread local state that can be accessed via other thread.
unsafe impl Send for Executor<'_> {}
// SAFETY: Executor internally synchronizes all of its operations.
unsafe impl Sync for Executor<'_> {}

impl fmt::Debug for Executor<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Executor")
    }
}

impl<'a> Executor<'a> {
    /// Creates a new executor.
    pub const fn new() -> Self {
        Self {
            state: AtomicPtr::new(core::ptr::null_mut()),
            _marker: PhantomData,
        }
    }

    /// Spawns a task onto the executor.
    pub fn spawn<T: Send + 'a>(&self, future: impl Future<Output = T> + Send + 'a) -> Task<T> {
        let mut active = self.state().active();
        // Remove the task from the set of active tasks when the future finishes.
        let index = active.reserve();
        let state = self.state_as_arc();
        let future = AsyncCallOnDrop::new(future, move || state.active().remove(index));

        // SAFETY: as in async-executor: `'a` is upheld because dropping the executor wakes every active task and
        // drains the queue before it ends; the future and its output are `Send`.
        let (runnable, task) =
            unsafe { Builder::new().spawn_unchecked(|()| future, self.schedule()) };
        active.fill(index, runnable.waker());
        runnable.schedule();
        task
    }

    /// Attempts to run a task if at least one is scheduled.
    pub fn try_tick(&self) -> bool {
        self.state().try_tick()
    }

    /// Runs a single task.
    pub async fn tick(&self) {
        self.state().tick().await;
    }

    /// Runs the executor until the given future completes.
    pub async fn run<T>(&self, future: impl Future<Output = T>) -> T {
        self.state().run(future).await
    }

    pub(crate) async fn run_helper<T>(&self, future: impl Future<Output = T>) -> T {
        self.state().run_helper(future).await
    }

    /// Publishes a unit job to the pool threads and helpers.
    #[inline]
    pub(crate) fn push_unit(&self, slot: &UnitSlot, packet: Packet) {
        self.state().push_unit(slot, packet);
    }

    fn schedule(&self) -> impl Fn(Runnable) + Send + Sync + 'static {
        let state = self.state_as_arc();
        move |runnable| {
            // The queue is unbounded: the push cannot fail.
            drop(state.queue.push(runnable));
            state.notify();
        }
    }

    #[inline]
    fn state_ptr(&self) -> *const State {
        #[cold]
        fn alloc_state(atomic_ptr: &AtomicPtr<State>) -> *mut State {
            let ptr = Arc::into_raw(Arc::new(State::new())).cast_mut();
            if let Err(actual) = atomic_ptr.compare_exchange(
                core::ptr::null_mut(),
                ptr,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                // SAFETY: just created from `Arc::into_raw`.
                drop(unsafe { Arc::from_raw(ptr) });
                actual
            } else {
                ptr
            }
        }

        let mut ptr = self.state.load(Ordering::Acquire);
        if ptr.is_null() {
            ptr = alloc_state(&self.state);
        }
        ptr
    }

    #[inline]
    fn state(&self) -> &State {
        // SAFETY: while an Executor lives its state pointer is a valid Arc.
        unsafe { &*self.state_ptr() }
    }

    #[inline]
    fn state_as_arc(&self) -> Arc<State> {
        // SAFETY: the state pointer is a valid Arc made by `Arc::into_raw`; the strong count is bumped.
        unsafe {
            Arc::increment_strong_count(self.state_ptr());
            Arc::from_raw(self.state_ptr())
        }
    }
}

impl Drop for Executor<'_> {
    fn drop(&mut self) {
        let ptr = *self.state.get_mut();
        if ptr.is_null() {
            return;
        }
        // SAFETY: non-null means `state_ptr` made it with `Arc::into_raw`.
        let state = unsafe { Arc::from_raw(ptr) };

        let mut active = state.active();
        for w in active.drain() {
            w.wake();
        }
        drop(active);

        while state.queue.pop().is_ok() {}
    }
}

impl Default for Executor<'_> {
    fn default() -> Self {
        Self::new()
    }
}

/// The wakers of the unfinished tasks, in a free-list vector.
#[derive(Default)]
struct Active {
    slots: Vec<Option<Waker>>,
    free: Vec<usize>,
    len: usize,
}

impl Active {
    fn reserve(&mut self) -> usize {
        self.len += 1;
        match self.free.pop() {
            Some(i) => i,
            None => {
                self.slots.push(None);
                self.slots.len() - 1
            }
        }
    }

    fn fill(&mut self, index: usize, waker: Waker) {
        self.slots[index] = Some(waker);
    }

    fn remove(&mut self, index: usize) {
        if let Some(slot) = self.slots.get_mut(index)
            && slot.take().is_some()
        {
            self.len -= 1;
            self.free.push(index);
        }
    }

    fn drain(&mut self) -> impl Iterator<Item = Waker> + '_ {
        self.free.clear();
        self.len = 0;
        self.slots.drain(..).flatten()
    }
}

/// The state of a executor.
struct State {
    /// The global queue.
    queue: ConcurrentQueue<Runnable>,
    /// Local queues created by runners.
    local_queues: Mutex<Vec<Arc<ConcurrentQueue<Runnable>>>>,
    /// Set to `true` when a sleeping ticker is notified or no tickers are sleeping.
    notified: AtomicBool,
    /// A list of sleeping tickers.
    sleepers: Mutex<Sleepers>,
    /// Currently active tasks.
    active: Mutex<Active>,
    /// Unit jobs of `TaskPool::run_unit`, tried before any async work.
    units: Mutex<UnitQueue>,
    /// Whether `units` may be nonempty: set under its lock on push, cleared under it when emptied.
    units_hint: AtomicBool,
}

impl State {
    fn new() -> Self {
        Self {
            queue: ConcurrentQueue::unbounded(),
            local_queues: Mutex::new(Vec::new()),
            notified: AtomicBool::new(true),
            sleepers: Mutex::new(Sleepers {
                count: 0,
                wakers: Vec::new(),
                free_ids: Vec::new(),
            }),
            active: Mutex::new(Active::default()),
            units: Mutex::new(UnitQueue::new()),
            units_hint: AtomicBool::new(false),
        }
    }

    fn active(&self) -> MutexGuard<'_, Active> {
        self.active.lock()
    }

    /// Notifies a sleeping ticker.
    #[inline]
    fn notify(&self) {
        if self
            .notified
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            let waker = self.sleepers.lock().notify();
            if let Some(w) = waker {
                w.wake();
            }
        }
    }

    fn try_tick(&self) -> bool {
        match self.queue.pop() {
            Err(_) => false,
            Ok(runnable) => {
                // Notify another ticker now, in case running the task takes a long time.
                self.notify();
                runnable.run();
                true
            }
        }
    }

    async fn tick(&self) {
        let runnable = Ticker::new(self).runnable().await;
        runnable.run();
    }

    async fn run<T>(&self, future: impl Future<Output = T>) -> T {
        let mut runner = Runner::new(self);
        let mut rng = Rng::new();

        // A future that runs tasks forever.
        let run_forever = async {
            loop {
                for _ in 0..200 {
                    runner.work(&mut rng).await.run();
                }
                future::yield_now().await;
            }
        };

        // Run `future` and `run_forever` concurrently until `future` completes.
        future::or(future, run_forever).await
    }

    async fn run_helper<T>(&self, future: impl Future<Output = T>) -> T {
        let mut ticker = Ticker::new(self);
        let mut rng = Rng::new();
        let run_forever = async {
            loop {
                for _ in 0..200 {
                    ticker
                        .runnable_with(|| self.helper_work(&mut rng))
                        .await
                        .run();
                }
                future::yield_now().await;
            }
        };
        future::or(future, run_forever).await
    }

    fn helper_work(&self, rng: &mut Rng) -> Option<Work> {
        if let Some(packet) = self.pop_unit() {
            return Some(Work::Unit(packet));
        }
        if let Ok(runnable) = self.queue.pop() {
            return Some(Work::Async(runnable));
        }
        // A failed `try_lock` is no evidence that there is no work, so block on the registry.
        let queues = self.local_queues.lock();
        let n = queues.len();
        if n == 0 {
            return None;
        }
        queues
            .iter()
            .cycle()
            .skip(rng.below(n))
            .take(n)
            .find_map(|queue| queue.pop().ok())
            .map(Work::Async)
    }

    fn push_unit(&self, slot: &UnitSlot, packet: Packet) {
        {
            let mut units = self.units.lock();
            // SAFETY: the lock is held; `slot` is idle and outlives its stay in the queue (`UnitScope::submit`).
            unsafe { units.push(slot, packet) };
            self.units_hint.store(true, Ordering::Release);
        }
        self.notify();
    }

    #[inline]
    fn pop_unit(&self) -> Option<Packet> {
        if !self.units_hint.load(Ordering::Acquire) {
            return None;
        }
        let mut units = self.units.lock();
        // SAFETY: the lock is held.
        let packet = unsafe { units.pop() };
        if units.is_empty() {
            self.units_hint.store(false, Ordering::Release);
        }
        packet
    }
}

/// A xorshift generator picking which runner to steal from first.
struct Rng(u64);

impl Rng {
    fn new() -> Self {
        Self(anvil_platform::time::Instant::now().as_nanos() | 1)
    }

    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % n as u64) as usize
    }
}

/// A list of sleeping tickers.
struct Sleepers {
    /// Number of sleeping tickers (both notified and unnotified).
    count: usize,
    /// IDs and wakers of sleeping unnotified tickers; a sleeping ticker is notified when its waker is missing.
    wakers: Vec<(usize, Waker)>,
    /// Reclaimed IDs.
    free_ids: Vec<usize>,
}

impl Sleepers {
    /// Inserts a new sleeping ticker.
    fn insert(&mut self, waker: &Waker) -> usize {
        let id = match self.free_ids.pop() {
            Some(id) => id,
            None => self.count + 1,
        };
        self.count += 1;
        self.wakers.push((id, waker.clone()));
        id
    }

    /// Re-inserts a sleeping ticker's waker if it was notified. Returns `true` if it was.
    fn update(&mut self, id: usize, waker: &Waker) -> bool {
        for item in &mut self.wakers {
            if item.0 == id {
                item.1.clone_from(waker);
                return false;
            }
        }
        self.wakers.push((id, waker.clone()));
        true
    }

    /// Removes a previously inserted sleeping ticker. Returns `true` if it was notified.
    fn remove(&mut self, id: usize) -> bool {
        self.count -= 1;
        self.free_ids.push(id);
        for i in (0..self.wakers.len()).rev() {
            if self.wakers[i].0 == id {
                self.wakers.remove(i);
                return false;
            }
        }
        true
    }

    /// Returns `true` if a sleeping ticker is notified or no tickers are sleeping.
    fn is_notified(&self) -> bool {
        self.count == 0 || self.count > self.wakers.len()
    }

    /// Returns a waker for notifying a sleeping ticker, if all are unnotified.
    fn notify(&mut self) -> Option<Waker> {
        if self.wakers.len() == self.count {
            self.wakers.pop().map(|item| item.1)
        } else {
            None
        }
    }
}

/// Runs tasks one by one.
struct Ticker<'a> {
    state: &'a State,
    /// 2a + 1 when sleeping and unnotified, 2a when notified, 0 when awake.
    sleeping: usize,
}

impl<'a> Ticker<'a> {
    fn new(state: &'a State) -> Self {
        Self { state, sleeping: 0 }
    }

    /// Moves the ticker into sleeping and unnotified state. Returns `false` if it was notified.
    fn sleep(&mut self, waker: &Waker) -> bool {
        let mut sleepers = self.state.sleepers.lock();
        match self.sleeping {
            0 => self.sleeping = sleepers.insert(waker),
            id => {
                if !sleepers.update(id, waker) {
                    return false;
                }
            }
        }
        self.state
            .notified
            .store(sleepers.is_notified(), Ordering::Release);
        true
    }

    /// Moves the ticker into awake state.
    fn wake(&mut self) {
        if self.sleeping != 0 {
            let mut sleepers = self.state.sleepers.lock();
            sleepers.remove(self.sleeping);
            self.state
                .notified
                .store(sleepers.is_notified(), Ordering::Release);
        }
        self.sleeping = 0;
    }

    async fn runnable(&mut self) -> Runnable {
        let state = self.state;
        self.runnable_with(|| state.queue.pop().ok()).await
    }

    async fn runnable_with<T>(&mut self, mut search: impl FnMut() -> Option<T>) -> T {
        future::poll_fn(|cx| {
            loop {
                match search() {
                    None => {
                        // Move to sleeping and unnotified state; if already so, wait.
                        if !self.sleep(cx.waker()) {
                            return Poll::Pending;
                        }
                    }
                    Some(r) => {
                        self.wake();
                        // Notify another ticker now to pick up where this ticker left off.
                        self.state.notify();
                        return Poll::Ready(r);
                    }
                }
            }
        })
        .await
    }
}

impl Drop for Ticker<'_> {
    fn drop(&mut self) {
        // If this ticker is in sleeping state, it must be removed from the sleepers list.
        if self.sleeping != 0 {
            let mut sleepers = self.state.sleepers.lock();
            let notified = sleepers.remove(self.sleeping);
            self.state
                .notified
                .store(sleepers.is_notified(), Ordering::Release);
            // If this ticker was notified, then notify another ticker.
            if notified {
                drop(sleepers);
                self.state.notify();
            }
        }
    }
}

/// A worker in a work-stealing executor: a ticker with a local queue.
struct Runner<'a> {
    state: &'a State,
    ticker: Ticker<'a>,
    local: Arc<ConcurrentQueue<Runnable>>,
    ticks: usize,
}

impl<'a> Runner<'a> {
    fn new(state: &'a State) -> Self {
        let runner = Self {
            state,
            ticker: Ticker::new(state),
            local: Arc::new(ConcurrentQueue::bounded(512)),
            ticks: 0,
        };
        state.local_queues.lock().push(runner.local.clone());
        runner
    }

    async fn work(&mut self, rng: &mut Rng) -> Work {
        let state = self.state;
        let local = &self.local;
        let work = self
            .ticker
            .runnable_with(|| {
                // Unit jobs first.
                if let Some(packet) = state.pop_unit() {
                    return Some(Work::Unit(packet));
                }
                // Try the local queue.
                if let Ok(r) = local.pop() {
                    return Some(Work::Async(r));
                }
                // Try stealing from the global queue.
                if let Ok(r) = state.queue.pop() {
                    steal(&state.queue, local);
                    return Some(Work::Async(r));
                }
                // Try stealing from other runners.
                if let Some(local_queues) = state.local_queues.try_lock() {
                    // Pick a random starting point and rotate the list.
                    let n = local_queues.len();
                    let start = rng.below(n);
                    let iter = local_queues
                        .iter()
                        .chain(local_queues.iter())
                        .skip(start)
                        .take(n);
                    // Remove this runner's local queue.
                    let iter = iter.filter(|other| !Arc::ptr_eq(other, local));
                    for other in iter {
                        steal(other, local);
                        if let Ok(r) = local.pop() {
                            return Some(Work::Async(r));
                        }
                    }
                }
                None
            })
            .await;

        // Bump the tick counter.
        self.ticks = self.ticks.wrapping_add(1);
        if self.ticks % 64 == 0 {
            // Steal tasks from the global queue to ensure fair task scheduling.
            steal(&self.state.queue, &self.local);
        }
        work
    }
}

impl Drop for Runner<'_> {
    fn drop(&mut self) {
        // Remove the local queue.
        self.state
            .local_queues
            .lock()
            .retain(|local| !Arc::ptr_eq(local, &self.local));
        // Re-schedule remaining tasks in the local queue.
        while let Ok(r) = self.local.pop() {
            r.schedule();
        }
    }
}

/// Steals some items from one queue into another.
fn steal<T>(src: &ConcurrentQueue<T>, dest: &ConcurrentQueue<T>) {
    // Half of `src`'s length rounded up.
    let mut count = src.len().div_ceil(2);
    if count > 0 {
        // Don't steal more than fits into the queue.
        if let Some(cap) = dest.capacity() {
            count = count.min(cap - dest.len());
        }
        for _ in 0..count {
            if let Ok(t) = src.pop() {
                assert!(dest.push(t).is_ok());
            } else {
                break;
            }
        }
    }
}

/// Runs a closure when dropped.
struct CallOnDrop<F: FnMut()>(F);

impl<F: FnMut()> Drop for CallOnDrop<F> {
    fn drop(&mut self) {
        (self.0)();
    }
}

/// A wrapper around a future, running a closure when dropped.
struct AsyncCallOnDrop<Fut, Cleanup: FnMut()> {
    future: Fut,
    // Dropped after `future` (field order), like async-executor's.
    _cleanup: CallOnDrop<Cleanup>,
}

impl<Fut, Cleanup: FnMut()> AsyncCallOnDrop<Fut, Cleanup> {
    fn new(future: Fut, cleanup: Cleanup) -> Self {
        Self {
            future,
            _cleanup: CallOnDrop(cleanup),
        }
    }
}

impl<Fut: Future, Cleanup: FnMut()> Future for AsyncCallOnDrop<Fut, Cleanup> {
    type Output = Fut::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        // SAFETY: `future` is structurally pinned: it is never moved out of `self` and `self` has no `Drop`
        // impl that could move it.
        unsafe { self.map_unchecked_mut(|s| &mut s.future) }.poll(cx)
    }
}

/// What a pool thread found to do: a unit job of `TaskPool::run_unit`, or an async task.
enum Work {
    Unit(Packet),
    Async(Runnable),
}

impl Work {
    #[inline]
    fn run(self) {
        match self {
            // SAFETY: packets are only created by `UnitScope::submit` and popped from the queue once.
            Self::Unit(packet) => unsafe { packet.run() },
            Self::Async(runnable) => {
                runnable.run();
            }
        }
    }
}
