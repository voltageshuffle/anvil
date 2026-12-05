//! Probes for the hand-written unsafe in the shims: the run-time aligned byte vector and the parking `block_on`.

use crate::collections::AlignedVec;
use crate::future::block_on;
use crate::sync::{Arc, Mutex};
use alloc::vec::Vec;
use anvil_platform::{thread, time};
use core::future::Future;
use core::pin::Pin;
use core::task::{Context, Poll, Waker};
use core::time::Duration;

fn is_aligned(v: &AlignedVec, align: usize) -> bool {
    (v.as_ptr() as usize).is_multiple_of(align)
}

/// Odd-sized appends cross several reallocations at every alignment (the buffer must stay aligned and keep its
/// bytes), a clone and a cleared-and-reused vector keep the alignment, and a `Vec` adopted into an `AlignedVec` grows
/// with the layout it was allocated with.
#[test]
fn aligned_vec_keeps_alignment_and_bytes_across_growth_clone_and_adoption() {
    for align in [1usize, 2, 8, 64, 4096] {
        let mut v = AlignedVec::new(align);
        assert!(is_aligned(&v, align) && v.is_empty());
        let mut reference: Vec<u8> = Vec::new();
        let mut chunk = 1usize;
        for round in 0..40usize {
            let data: Vec<u8> = (0..chunk).map(|i| (round * 7 + i) as u8).collect();
            v.extend_from_slice(&data);
            reference.extend_from_slice(&data);
            assert!(
                is_aligned(&v, align),
                "align {align}: lost after {} bytes",
                reference.len()
            );
            assert_eq!(&v[..], &reference[..], "align {align}: bytes changed");
            chunk = chunk * 3 % 97 + 1;
        }
        let copy = v.clone();
        assert!(is_aligned(&copy, align) && copy[..] == reference[..]);
        v.clear();
        assert!(v.is_empty());
        v.extend_from_slice(b"abc");
        v.reserve(1 << 16);
        assert!(is_aligned(&v, align) && v[..] == *b"abc");
    }

    #[cfg(feature = "bytemuck")]
    {
        let mut adopted = AlignedVec::from(alloc::vec![1u64, 2, 3]);
        assert_eq!(adopted.len(), 24);
        adopted.extend_from_slice(&9u64.to_ne_bytes());
        assert!(is_aligned(&adopted, 8));
        assert_eq!(adopted.cast_slice::<u64>(), [1, 2, 3, 9]);
        assert!(AlignedVec::from(Vec::<u32>::new()).is_empty());
        // A zero-sized element type reports capacity usize::MAX: no byte capacity, nothing to free.
        assert!(AlignedVec::from(alloc::vec![(); 5]).is_empty());
    }
}

/// A one-shot gate a future waits on; `open` wakes the stored waker.
struct Gate(Mutex<(bool, Option<Waker>)>);

impl Gate {
    fn new() -> Arc<Gate> {
        Arc::new(Gate(Mutex::new((false, None))))
    }

    fn open(&self) {
        let waker = {
            let mut g = self.0.lock();
            g.0 = true;
            g.1.take()
        };
        if let Some(w) = waker {
            w.wake();
        }
    }
}

struct Wait(Arc<Gate>);

impl Future for Wait {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let mut g = self.0.0.lock();
        if g.0 {
            Poll::Ready(())
        } else {
            g.1 = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

/// Wakes itself, then reports `Pending` once.
struct SelfWake(bool);

impl Future for SelfWake {
    type Output = ();

    fn poll(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        if self.0 {
            Poll::Ready(())
        } else {
            self.0 = true;
            cx.waker().wake_by_ref();
            Poll::Pending
        }
    }
}

fn open_later(gate: &Arc<Gate>, ms: u64) -> thread::JoinHandle {
    let gate = gate.clone();
    thread::spawn("gate", move || {
        time::sleep(Duration::from_millis(ms));
        gate.open();
    })
    .expect("spawn")
}

/// `block_on` parks on a futex parker: a wake from another thread while parked, a wake that lands before the park
/// (the future wakes itself and then says `Pending`), and a nested `block_on` while the thread's cached parker is
/// in use must all complete, and the cache must be usable again afterwards. A lost wake-up hangs this test.
#[test]
fn block_on_handles_cross_thread_early_and_nested_wakes() {
    let gate = Gate::new();
    let opener = open_later(&gate, 30);
    block_on(Wait(gate));
    opener.join();

    block_on(SelfWake(false));
    assert_eq!(block_on(async { 5 }), 5);

    let (outer, inner) = (Gate::new(), Gate::new());
    let openers = [open_later(&inner, 20), open_later(&outer, 40)];
    let out = block_on(async {
        block_on(Wait(inner));
        Wait(outer).await;
        7
    });
    assert_eq!(out, 7);
    for h in openers {
        h.join();
    }

    block_on(SelfWake(false));
    let gate = Gate::new();
    let opener = open_later(&gate, 10);
    block_on(Wait(gate));
    opener.join();
}
