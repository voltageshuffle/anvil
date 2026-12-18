//! Hints to the optimiser.

use crate::intrinsics;

/// # Safety
/// Never reached.
#[inline(always)]
pub const unsafe fn unreachable_unchecked() -> ! {
    // SAFETY: caller.
    unsafe { intrinsics::unreachable() }
}
/// An opaque identity: keeps `x` from being optimised away (benchmarks).
#[inline(always)]
pub fn black_box<T>(x: T) -> T {
    intrinsics::black_box(x)
}
/// Inside a spin-wait loop (`pause`).
#[inline(always)]
pub fn spin_loop() {
    // SAFETY: `pause` has no effect beyond a delay.
    unsafe { crate::arch::asm!("pause", options(nomem, nostack, preserves_flags)) }
}
/// The current path is unlikely.
#[inline(always)]
pub const fn cold_path() {
    intrinsics::cold_path()
}
/// `if condition { true_val } else { false_val }`, as a branchless select. The other value is forgotten, not
/// dropped.
#[inline(always)]
pub fn select_unpredictable<T>(condition: bool, true_val: T, false_val: T) -> T {
    intrinsics::select_unpredictable(condition, true_val, false_val)
}
