//! Probes for the hand-written unsafe in the shims: the run-time aligned byte vector.

use crate::collections::AlignedVec;
use alloc::vec::Vec;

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
