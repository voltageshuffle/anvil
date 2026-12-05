//! Platform-aware future utilities.
//!
//! ANVIL-PATCH: `block_on` parks the thread on a `anvil_platform` futex parker on every target (upstream busy-waits
//! without `std`, and the `futures-lite` / `async-io` versions need `std`).

use alloc::sync::Arc;
use alloc::task::Wake;
use anvil_platform::sync::Parker;
use anvil_platform::thread::LocalKey;
use core::cell::Cell;
use core::future::Future;
use core::pin::pin;
use core::task::{Context, Poll, Waker};

struct Unparker(Parker);

impl Wake for Unparker {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.0.unpark();
    }
}

/// The calling thread's parker and its waker, reused across calls.
struct Cache {
    unparker: Arc<Unparker>,
    waker: Waker,
    /// True while a `block_on` on this thread uses the cached parker (a nested call makes its own).
    busy: Cell<bool>,
}

fn new_cache() -> Cache {
    let unparker = Arc::new(Unparker(Parker::new()));
    Cache {
        waker: Waker::from(unparker.clone()),
        unparker,
        busy: Cell::new(false),
    }
}

static CACHE: LocalKey<Cache> = LocalKey::new(new_cache);

fn run<T>(future: impl Future<Output = T>, unparker: &Unparker, waker: &Waker) -> T {
    let mut future = pin!(future);
    let mut cx = Context::from_waker(waker);
    loop {
        match future.as_mut().poll(&mut cx) {
            Poll::Ready(output) => return output,
            Poll::Pending => unparker.0.park(),
        }
    }
}

/// Blocks the current thread on the supplied `future`, parking while it is pending.
pub fn block_on<T>(future: impl Future<Output = T>) -> T {
    CACHE.with(|cache| {
        if cache.busy.replace(true) {
            let fresh = new_cache();
            return run(future, &fresh.unparker, &fresh.waker);
        }
        let out = run(future, &cache.unparker, &cache.waker);
        cache.busy.set(false);
        out
    })
}
