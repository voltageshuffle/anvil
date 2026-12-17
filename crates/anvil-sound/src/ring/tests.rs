use super::*;
use anvil_platform::vec::Vec;
use core::sync::atomic::AtomicU32;
use core::sync::atomic::Ordering;

/// Counts its drops.
struct Counted(u32, &'static AtomicU32);

/// [`Counted`]'s drops in `indices_wrap_at_usize_max` (the channel holds `'static` values), reset per capacity.
static DROPS: AtomicU32 = AtomicU32::new(0);

impl Drop for Counted {
    fn drop(&mut self) {
        self.1.fetch_add(1, Ordering::Relaxed);
    }
}

/// The indices are free-running and the slot is `index & mask`: across the `usize` wrap FIFO order and fullness
/// must stay right (a real run takes decades to get there, so seed the indices).
#[test_case]
fn indices_wrap_at_usize_max() {
    const ROUNDS: u32 = 40;
    for cap in [1usize, 2, 8] {
        let drops = &DROPS;
        drops.store(0, Ordering::Relaxed);
        let (mut tx, mut rx) = channel::<Counted, 8>(cap);
        let start = usize::MAX - 3;
        tx.0.head.0.store(start, Ordering::Relaxed);
        tx.0.tail.0.store(start, Ordering::Relaxed);
        let (mut made, mut popped) = (0u32, 0u32);
        for round in 0..ROUNDS {
            // Fill to the brim: exactly `cap` values fit, the next one comes back.
            while tx.has_room() {
                assert!(tx.push(Counted(made, drops)).is_ok());
                made += 1;
            }
            assert!(((made - popped) as usize) == cap);
            let back = tx.push(Counted(u32::MAX, drops)).err();
            assert!(back.map(|c| c.0) == Some(u32::MAX));
            // Even rounds leave one value queued across the next fill, odd ones drain everything.
            let keep = usize::from(round % 2 == 0 && cap > 1);
            for _ in 0..cap - keep {
                let v = rx.pop().expect("queued value");
                assert!(v.0 == popped);
                popped += 1;
            }
            if keep == 0 {
                assert!(rx.pop().is_none());
            }
        }
        // The last round is odd: everything queued was popped, and the refused values are gone too.
        assert!(made == popped);
        assert!(drops.load(Ordering::Relaxed) == popped + ROUNDS);
    }
}

/// One producer thread, one consumer thread, a ring much smaller than the traffic: every value arrives once, in
/// order, with its heap payload intact.
#[test_case]
fn threads_hand_values_over_in_order() {
    const N: u32 = 200_000;
    let (mut tx, mut rx) = channel::<(u32, Vec<u32>), 4>(4);
    let producer = anvil_platform::thread::spawn("producer", move || {
        for i in 0..N {
            let mut v = (i, anvil_platform::vec![i; 3]);
            while let Err(back) = tx.push(v) {
                v = back;
                anvil_platform::thread::yield_now();
            }
        }
    });
    let mut expect = 0;
    while expect < N {
        match rx.pop() {
            Some((i, payload)) => {
                assert!(i == expect);
                assert!(payload == [i, i, i]);
                expect += 1;
            }
            None => anvil_platform::thread::yield_now(),
        }
    }
    producer.ok().expect("spawn").join();
    assert!(rx.pop().is_none());
}
