//! Ownership probes for the untyped pointers: every value is dropped exactly once on every path, including through
//! `deconstruct_moving_ptr!` and for data that is not aligned for its type.

use super::*;
use core::cell::Cell;
use core::mem::offset_of;

struct Counted<'a>(&'a Cell<u32>);

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

#[test]
fn pointers_drop_exactly_once_on_every_path_and_read_unaligned_data() {
    let drops = Cell::new(0u32);

    // SAFETY: the pointee is a `Counted` in every case below, and consumed once.
    OwningPtr::make(Counted(&drops), |p| unsafe { p.drop_as::<Counted>() });
    assert_eq!(drops.get(), 1, "drop_as");
    let kept = OwningPtr::make(Counted(&drops), |p| unsafe { p.read::<Counted>() });
    assert_eq!(
        drops.get(),
        1,
        "read moves the value out, it must not drop it"
    );
    drop(kept);
    assert_eq!(drops.get(), 2);

    {
        let value = Counted(&drops);
        move_as_ptr!(value);
        let _ = &value;
        assert_eq!(drops.get(), 2, "move_as_ptr must not drop the original");
    }
    assert_eq!(
        drops.get(),
        3,
        "a MovingPtr drops its value when it goes out of scope"
    );

    let value = Counted(&drops);
    move_as_ptr!(value);
    let owned: OwningPtr<'_> = value.into();
    // SAFETY: the pointee is a `Counted`.
    let back = unsafe { owned.read::<Counted>() };
    assert_eq!(
        drops.get(),
        3,
        "MovingPtr -> OwningPtr must forget the MovingPtr, not drop through it"
    );
    drop(back);
    assert_eq!(drops.get(), 4);

    let second_drops = Cell::new(0u32);
    {
        let pair = (Counted(&drops), Counted(&second_drops));
        move_as_ptr!(pair);
        deconstruct_moving_ptr!({
            let tuple {
                0: first,
                1: second,
            } = pair;
        });
        assert_eq!(
            (drops.get(), second_drops.get()),
            (4, 0),
            "deconstruction must not drop the tuple"
        );
        drop(first);
        assert_eq!(
            (drops.get(), second_drops.get()),
            (5, 0),
            "each field drops on its own"
        );
        // SAFETY: the pointee is a `Counted`.
        drop(unsafe { OwningPtr::from(second).read::<Counted>() });
        assert_eq!((drops.get(), second_drops.get()), (5, 1));
    }
    assert_eq!(
        (drops.get(), second_drops.get()),
        (5, 1),
        "the deconstructed pointer dropped the tuple again"
    );

    // Data that is not aligned for its type: 8-byte values at byte offset 1 of an 8-aligned buffer.
    #[repr(align(8))]
    struct Buf([u8; 24]);
    let mut buf = Buf([0; 24]);
    // SAFETY: offset 1 + 8 bytes fits the buffer; every access is unaligned-safe for the `Unaligned` pointers.
    unsafe {
        let at = buf.0.as_mut_ptr().add(1);
        at.cast::<u64>().write_unaligned(0x0102_0304_0506_0708);
        let owning = OwningPtr::<Unaligned>::new(NonNull::new_unchecked(at));
        assert_eq!(owning.read_unaligned::<u64>(), 0x0102_0304_0506_0708);

        at.cast::<Counted>().write_unaligned(Counted(&drops));
        let moving =
            MovingPtr::<Counted, Unaligned>::new(NonNull::new_unchecked(at.cast::<Counted>()));
        drop(moving);
    }
    assert_eq!(drops.get(), 6, "dropping an unaligned value");

    #[repr(C)]
    struct Mixed {
        a: u8,
        b: u32,
        c: u16,
    }
    let mut mixed = Mixed {
        a: 1,
        b: 0xDEAD_BEEF,
        c: 7,
    };
    // SAFETY: the offsets come from `offset_of!` and the types match the fields.
    unsafe {
        let base = Ptr::from(&mixed);
        assert_eq!(
            *base.byte_add(offset_of!(Mixed, b)).deref::<u32>(),
            0xDEAD_BEEF
        );
        assert_eq!(*base.byte_add(offset_of!(Mixed, c)).deref::<u16>(), 7);
        *PtrMut::from(&mut mixed)
            .byte_add(offset_of!(Mixed, c))
            .deref_mut::<u16>() = 9;
    }
    assert_eq!((mixed.a, mixed.c), (1, 9));

    let wide = [1u128, 2, 3];
    let thin = ThinSlicePtr::from(&wide[..]);
    // SAFETY: the indices are in bounds.
    unsafe {
        assert_eq!(
            (*thin.get_unchecked(0), *thin.clone().get_unchecked(2)),
            (1, 3)
        )
    };
}
