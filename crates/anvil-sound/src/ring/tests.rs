extern crate std;

use super::*;
use alloc::rc::Rc;
use alloc::vec::Vec;
use core::cell::Cell;
use core::sync::atomic::Ordering;

/// Counts its drops.
struct Counted(u32, Rc<Cell<u32>>);

impl Drop for Counted {
    fn drop(&mut self) {
        self.1.set(self.1.get() + 1);
    }
}

/// The indices are free-running and the slot is `index & mask`: across the `usize` wrap FIFO order, fullness and
/// the drop of values still queued must stay right (a real run takes decades to get there, so seed the indices).
#[test]
fn indices_wrap_at_usize_max() {
    const ROUNDS: u32 = 40;
    for cap in [1usize, 2, 8] {
        let drops = Rc::new(Cell::new(0));
        let (mut tx, mut rx) = channel::<Counted>(cap);
        let start = usize::MAX - 3;
        tx.0.head.0.store(start, Ordering::Relaxed);
        tx.0.tail.0.store(start, Ordering::Relaxed);
        let (mut made, mut popped) = (0u32, 0u32);
        for round in 0..ROUNDS {
            // Fill to the brim: exactly `cap` values fit, the next one comes back.
            while tx.has_room() {
                assert!(tx.push(Counted(made, drops.clone())).is_ok());
                made += 1;
            }
            assert_eq!((made - popped) as usize, cap);
            let back = tx.push(Counted(u32::MAX, drops.clone())).err();
            assert_eq!(
                back.map(|c| c.0),
                Some(u32::MAX),
                "a full ring hands the value back"
            );
            // Even rounds leave one value queued across the next fill, odd ones drain everything.
            let keep = usize::from(round % 2 == 0 && cap > 1);
            for _ in 0..cap - keep {
                let v = rx.pop().expect("queued value");
                assert_eq!(v.0, popped, "FIFO order");
                popped += 1;
            }
            if keep == 0 {
                assert!(rx.pop().is_none());
            }
        }
        // The refused values and the popped ones are gone; the rest (head..tail, wrapped) goes with the ring.
        assert_eq!(drops.get(), popped + ROUNDS);
        drop(tx);
        assert_eq!(
            drops.get(),
            popped + ROUNDS,
            "the ring lives on through `rx`"
        );
        drop(rx);
        assert_eq!(
            drops.get(),
            made + ROUNDS,
            "every queued value is dropped exactly once"
        );
    }
}

/// One producer thread, one consumer thread, a ring much smaller than the traffic: every value arrives once, in
/// order, with its heap payload intact.
#[test]
fn threads_hand_values_over_in_order() {
    const N: u32 = 200_000;
    let (mut tx, mut rx) = channel::<(u32, Vec<u32>)>(4);
    let producer = std::thread::spawn(move || {
        for i in 0..N {
            let mut v = (i, alloc::vec![i; 3]);
            while let Err(back) = tx.push(v) {
                v = back;
                std::thread::yield_now();
            }
        }
    });
    let mut expect = 0;
    while expect < N {
        match rx.pop() {
            Some((i, payload)) => {
                assert_eq!(i, expect);
                assert_eq!(payload, [i, i, i]);
                expect += 1;
            }
            None => std::thread::yield_now(),
        }
    }
    producer.join().unwrap();
    assert!(rx.pop().is_none());
}
