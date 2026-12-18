//! The functions the compiler and our macros call on a failed check (bounds, `unwrap`, `assert!`, `panic!`,
//! `unreachable!`, division by zero). All end in [`fail`]: a trap (`ud2`) in checked builds, nothing in shipped ones
//! (`--cfg anvil_unchecked`, set for Anvil's target specs), where a failed check is undefined behaviour and the
//! compiler deletes the check and assumes its condition. No message, no location, no unwinding (AGENTS.md).
//! A failure that can happen in a correct program (I/O, the GPU, allocation, untrusted data) does not panic: it calls
//! `Option::or_abort` / `Result::or_abort` or `anvil_platform::process::abort`, which end the process in every build.

/// A failed check: a trap, or in shipped builds an assumption that it never happens.
#[inline(always)]
pub(crate) const fn fail() -> ! {
    #[cfg(not(anvil_unchecked))]
    crate::intrinsics::abort_immediate();
    // SAFETY: shipped builds take every checked condition as an invariant (module doc).
    #[cfg(anvil_unchecked)]
    unsafe {
        crate::intrinsics::unreachable()
    }
}

/// `assert!` without a message, and the compiler's generic panic.
#[lang = "panic"]
#[inline(always)]
#[track_caller]
pub const fn panic(_expr: &'static str) -> ! {
    fail()
}
/// `panic!` / `unreachable!` / a failed `unwrap` or `expect`: a trap.
#[inline(always)]
#[track_caller]
pub const fn panic_explicit() -> ! {
    fail()
}
/// Out-of-bounds index.
#[lang = "panic_bounds_check"]
#[inline(always)]
#[track_caller]
pub fn panic_bounds_check(_index: usize, _len: usize) -> ! {
    fail()
}
/// A panic inside a function that must not unwind.
#[lang = "panic_nounwind"]
#[inline(always)]
pub const fn panic_nounwind(_expr: &'static str) -> ! {
    fail()
}
#[lang = "panic_cannot_unwind"]
#[inline(always)]
pub fn panic_cannot_unwind() -> ! {
    fail()
}
#[lang = "panic_in_cleanup"]
#[inline(always)]
pub fn panic_in_cleanup() -> ! {
    fail()
}
#[lang = "panic_misaligned_pointer_dereference"]
#[inline(always)]
#[track_caller]
pub fn panic_misaligned_pointer_dereference(_required: usize, _found: usize) -> ! {
    fail()
}
#[lang = "panic_null_pointer_dereference"]
#[inline(always)]
#[track_caller]
pub fn panic_null_pointer_dereference() -> ! {
    fail()
}
#[lang = "panic_null_reference_constructed"]
#[inline(always)]
#[track_caller]
pub fn panic_null_reference_constructed() -> ! {
    fail()
}

/// The `panic_const_*` lang items for arithmetic overflow and division by zero (debug builds), all one trap.
macro_rules! panic_const {
    ($($lang:ident,)*) => {$(
        #[lang = stringify!($lang)]
        #[inline(always)]
        #[track_caller]
        pub const fn $lang() -> ! {
            fail()
        }
    )*};
}
panic_const! {
    panic_const_add_overflow,
    panic_const_sub_overflow,
    panic_const_mul_overflow,
    panic_const_div_overflow,
    panic_const_rem_overflow,
    panic_const_neg_overflow,
    panic_const_shr_overflow,
    panic_const_shl_overflow,
    panic_const_div_by_zero,
    panic_const_rem_by_zero,
}
