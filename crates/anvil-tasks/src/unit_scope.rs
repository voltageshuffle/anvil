//! ANVIL-PATCH: synchronous, value-less scoped dispatch (`TaskPool::run_unit`). Unlike [`crate::Scope`] it builds no
//! `async_task` task and no future and allocates nothing: each job is a [`UnitSlot`] the caller owns (a stack array or
//! a reusable vector), linked intrusively into the executor's unit queue or the scope's owner queue and run through a
//! monomorphized function pointer.

use core::cell::UnsafeCell;
use core::future::Future;
use core::task::{Poll, Waker};

use anvil_platform::sync::Mutex;

use crate::anvil_executor::Executor;
use crate::task_pool::TaskPool;

/// One published job: which scope runs it, the dispatch index it gets, and the monomorphized entry point.
#[derive(Clone, Copy)]
pub(crate) struct Packet {
    scope: *const (),
    index: u32,
    invoke: unsafe fn(*const (), u32),
}

impl Packet {
    /// Runs the job. After this returns the scope this packet came from may be gone.
    ///
    /// # Safety
    /// The packet came from [`UnitScope::submit`] and runs exactly once, while its scope is still joining.
    #[inline]
    pub(crate) unsafe fn run(self) {
        // SAFETY: forwarded.
        unsafe { (self.invoke)(self.scope, self.index) }
    }
}

struct Entry {
    next: *const UnitSlot,
    packet: Option<Packet>,
}

/// Storage for one job of a [`UnitScope`]: the intrusive queue node and its packet. Owned by the submitter, used by
/// the scope at most once per [`TaskPool::run_unit`].
pub struct UnitSlot {
    entry: UnsafeCell<Entry>,
}

impl UnitSlot {
    /// An idle slot.
    pub const fn new() -> Self {
        Self {
            entry: UnsafeCell::new(Entry {
                next: core::ptr::null(),
                packet: None,
            }),
        }
    }
}

impl Default for UnitSlot {
    fn default() -> Self {
        Self::new()
    }
}

// SAFETY: an idle slot holds null/`None`. While published, its entry is only accessed by the queue code under the
// lock of the queue holding it; the packet inside is plain data.
unsafe impl Send for UnitSlot {}
// SAFETY: as above; shared references only reach the entry through a queue's lock.
unsafe impl Sync for UnitSlot {}

/// An intrusive FIFO of [`UnitSlot`]s, protected by the mutex that contains it.
pub(crate) struct UnitQueue {
    head: *const UnitSlot,
    tail: *const UnitSlot,
}

// SAFETY: the raw links are only touched by methods called with the containing mutex held; every linked slot is
// borrowed by a scope that outlives its stay in the queue.
unsafe impl Send for UnitQueue {}

impl UnitQueue {
    pub(crate) const fn new() -> Self {
        Self {
            head: core::ptr::null(),
            tail: core::ptr::null(),
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.head.is_null()
    }

    /// Appends `slot` holding `packet`.
    ///
    /// # Safety
    /// The queue's lock is held, `slot` is idle and stays alive until popped, and it is not in any other queue.
    pub(crate) unsafe fn push(&mut self, slot: &UnitSlot, packet: Packet) {
        // SAFETY: an idle slot is exclusively ours under the lock.
        let entry = unsafe { &mut *slot.entry.get() };
        entry.next = core::ptr::null();
        entry.packet = Some(packet);
        if self.tail.is_null() {
            self.head = slot;
        } else {
            // SAFETY: the tail is a linked slot of this queue, alive and accessed only under the lock.
            unsafe { (*(*self.tail).entry.get()).next = slot };
        }
        self.tail = slot;
    }

    /// Removes the oldest job, clearing its node.
    ///
    /// # Safety
    /// The queue's lock is held.
    pub(crate) unsafe fn pop(&mut self) -> Option<Packet> {
        if self.head.is_null() {
            return None;
        }
        // SAFETY: the head is a linked slot of this queue, alive and accessed only under the lock.
        let entry = unsafe { &mut *(*self.head).entry.get() };
        let packet = entry.packet.take();
        let next = core::mem::replace(&mut entry.next, core::ptr::null());
        self.head = next;
        if next.is_null() {
            self.tail = core::ptr::null();
        }
        packet
    }
}

struct Join {
    /// Submitted jobs that have not finished, including owner jobs not yet run.
    pending: usize,
    owner_jobs: UnitQueue,
    waiter: Option<Waker>,
}

/// The handle jobs are submitted through while [`TaskPool::run_unit`] runs.
pub struct UnitScope<'a> {
    executor: &'a Executor<'static>,
    slots: &'a [UnitSlot],
    callback: *const (),
    invoke: unsafe fn(*const (), u32),
    join: Mutex<Join>,
}

// SAFETY: `callback` points to a `Sync` closure that outlives the scope (`run_unit` joins before returning); the
// slots are `Sync`; the queue links are only accessed under `join`'s lock; a slot is published at most once.
unsafe impl Sync for UnitScope<'_> {}
// SAFETY: as above; the scope is only ever shared by reference.
unsafe impl Send for UnitScope<'_> {}

/// Aborts the process when dropped, unless forgotten: a panic must not unwind past storage that scoped work uses.
struct AbortOnUnwind;

impl Drop for AbortOnUnwind {
    fn drop(&mut self) {
        anvil_platform::process::abort();
    }
}

impl UnitScope<'_> {
    /// Publishes job `slot` to run `run(scope, dispatch)`, on the thread that called [`TaskPool::run_unit`] if
    /// `on_owner`, otherwise on any pool thread (or the owner, while it helps).
    ///
    /// # Safety
    /// `slot` is in range and was never submitted before in this scope.
    pub unsafe fn submit(&self, slot: u32, dispatch: u32, on_owner: bool) {
        debug_assert!((slot as usize) < self.slots.len());
        // SAFETY: in range by contract.
        let slot = unsafe { self.slots.get_unchecked(slot as usize) };
        let packet = Packet {
            scope: core::ptr::from_ref(self).cast(),
            index: dispatch,
            invoke: self.invoke,
        };
        // Count the job before it can be seen, so the join cannot reach zero while it is in flight.
        let mut join = self.join.lock();
        join.pending += 1;
        if on_owner {
            // SAFETY: `join` is held; the slot is idle (submitted once) and outlives the scope.
            unsafe { join.owner_jobs.push(slot, packet) };
            let waiter = join.waiter.take();
            drop(join);
            if let Some(waiter) = waiter {
                waiter.wake();
            }
        } else {
            drop(join);
            self.executor.push_unit(slot, packet);
        }
    }

    /// One job finished.
    fn finish(&self) {
        let mut join = self.join.lock();
        join.pending -= 1;
        let waiter = if join.pending == 0 {
            join.waiter.take()
        } else {
            None
        };
        drop(join);
        // The scope may be gone from here on: only the owned waker is used.
        if let Some(waiter) = waiter {
            waiter.wake();
        }
    }

    /// Runs owner jobs as they arrive until nothing is pending.
    fn wait(&self) -> impl Future<Output = ()> + '_ {
        futures_lite::future::poll_fn(|cx| {
            loop {
                let mut join = self.join.lock();
                // SAFETY: `join` is held.
                if let Some(packet) = unsafe { join.owner_jobs.pop() } {
                    drop(join);
                    // SAFETY: published by `submit` of this scope, popped once.
                    unsafe { packet.run() };
                    continue;
                }
                if join.pending == 0 {
                    return Poll::Ready(());
                }
                match &mut join.waiter {
                    Some(waiter) => waiter.clone_from(cx.waker()),
                    waiter @ None => *waiter = Some(cx.waker().clone()),
                }
                return Poll::Pending;
            }
        })
    }
}

/// The monomorphized entry point of a job: calls the callback, then retires the job.
///
/// # Safety
/// `scope` is a live `UnitScope` created by `run_unit_with::<F>`.
unsafe fn invoke<F: Fn(&UnitScope<'_>, u32)>(scope: *const (), index: u32) {
    // SAFETY: the scope is joined before it dies, and this job is still pending.
    let scope = unsafe { &*scope.cast::<UnitScope<'_>>() };
    // SAFETY: `callback` is `&F`, valid for the whole scope.
    let callback = unsafe { &*scope.callback.cast::<F>() };
    let guard = AbortOnUnwind;
    callback(scope, index);
    core::mem::forget(guard);
    scope.finish();
}

impl TaskPool {
    /// ANVIL-PATCH: runs `start` on the calling thread, then joins every job it (and the jobs) submitted through the
    /// [`UnitScope`]; each job runs `run(scope, dispatch)` exactly once. Nothing is allocated: a job lives in its
    /// slot, `slots[slot]`, which `start` and `run` index in [`UnitScope::submit`].
    ///
    /// Owner jobs always run on the calling thread, which drives them even with no workers. The calling thread
    /// also runs other pool work while waiting if `help` is set (or the pool has no workers). A panic in `start` or
    /// `run` aborts the process.
    pub fn run_unit(
        &self,
        slots: &mut [UnitSlot],
        help: bool,
        start: impl FnOnce(&UnitScope<'_>),
        run: impl Fn(&UnitScope<'_>, u32) + Sync,
    ) {
        self.run_unit_with(slots, help, start, run);
    }

    fn run_unit_with<S, F>(&self, slots: &mut [UnitSlot], help: bool, start: S, run: F)
    where
        S: FnOnce(&UnitScope<'_>),
        F: Fn(&UnitScope<'_>, u32) + Sync,
    {
        let executor: &Executor<'static> = &self.executor;
        let scope = UnitScope {
            executor,
            slots,
            callback: core::ptr::from_ref(&run).cast(),
            invoke: invoke::<F>,
            join: Mutex::new(Join {
                pending: 0,
                owner_jobs: UnitQueue::new(),
                waiter: None,
            }),
        };
        let guard = AbortOnUnwind;
        start(&scope);
        if scope.join.lock().pending != 0 {
            if help || self.threads.is_empty() {
                anvil_base::future::block_on(executor.run_helper(scope.wait()));
            } else {
                anvil_base::future::block_on(scope.wait());
            }
        }
        core::mem::forget(guard);
        debug_assert!(scope.join.lock().owner_jobs.is_empty());
    }
}
