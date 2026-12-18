//! The compiler's intrinsics, declared here (`#[rustc_intrinsic]`: a declaration is the compiler's operation of
//! that name, whichever crate declares it). Signatures follow what this nightly's compiler checks; the bounds it
//! does not check are dropped.
//!
//! Every declaration needs a body (clippy-driver builds MIR for every fn and crashes on a body-less intrinsic),
//! and the compiler treats any body as a *fallback* that codegen may run instead of lowering the intrinsic. So:
//! - where Rust's `core` gives the intrinsic a fallback body, LLVM codegen may not lower it (it does not for
//!   `rotate_left`), so ours carries the correct body (`cold_path`, `select_unpredictable`) or the
//!   intrinsic is not declared at all (rotations and float sign operations are written out in `num`, which LLVM
//!   selects to the same instructions);
//! - everything else is one Rust's `core` declares body-less, which LLVM codegen always lowers; the placeholder
//!   body is `abort_immediate()`, so a fallback run by mistake traps instead of hanging.
//!
//! Before declaring a new intrinsic, check its declaration in Rust's `core` (`library/core/src/intrinsics`).
#![allow(clippy::missing_safety_doc, unused_variables)]

use crate::marker::DiscriminantKind;

#[rustc_intrinsic]
pub const fn size_of<T>() -> usize {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn align_of<T>() -> usize {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn size_of_val<T: ?Sized>(ptr: *const T) -> usize {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn transmute<Src, Dst>(src: Src) -> Dst {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn transmute_unchecked<Src, Dst>(src: Src) -> Dst {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn discriminant_value<T>(v: &T) -> <T as DiscriminantKind>::Discriminant {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn copy_nonoverlapping<T>(src: *const T, dst: *mut T, count: usize) {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn copy<T>(src: *const T, dst: *mut T, count: usize) {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn write_bytes<T>(dst: *mut T, val: u8, count: usize) {
    abort_immediate()
}
/// A trap (`ud2`). Always lowered; the body cannot call itself.
#[rustc_intrinsic]
#[allow(clippy::empty_loop)]
pub const fn abort_immediate() -> ! {
    loop {}
}
#[rustc_intrinsic]
pub const unsafe fn unreachable() -> ! {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn cold_path() {}
#[rustc_intrinsic]
pub const fn needs_drop<T: ?Sized>() -> bool {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn forget<T>(_: T) {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn ptr_offset_from<T>(ptr: *const T, base: *const T) -> isize {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn ptr_offset_from_unsigned<T>(ptr: *const T, base: *const T) -> usize {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn ptr_metadata<P: crate::ptr::Pointee<Metadata = M> + ?Sized, M>(ptr: *const P) -> M {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn aggregate_raw_ptr<P, D, M>(data: D, meta: M) -> P {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn offset<Ptr, Delta>(dst: Ptr, offset: Delta) -> Ptr {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn arith_offset<T>(dst: *const T, offset: isize) -> *const T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn read_via_copy<T>(ptr: *const T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn write_via_move<T>(ptr: *mut T, value: T) {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn volatile_load<T>(src: *const T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn volatile_store<T>(dst: *mut T, val: T) {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn ctpop<T: Copy>(x: T) -> u32 {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn ctlz<T: Copy>(x: T) -> u32 {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn cttz<T: Copy>(x: T) -> u32 {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn ctlz_nonzero<T: Copy>(x: T) -> u32 {
    abort_immediate()
}
#[rustc_intrinsic]
pub const unsafe fn cttz_nonzero<T: Copy>(x: T) -> u32 {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn bswap<T: Copy>(x: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn bitreverse<T: Copy>(x: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn add_with_overflow<T: Copy>(x: T, y: T) -> (T, bool) {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn sub_with_overflow<T: Copy>(x: T, y: T) -> (T, bool) {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn mul_with_overflow<T: Copy>(x: T, y: T) -> (T, bool) {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn wrapping_add<T: Copy>(a: T, b: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn wrapping_sub<T: Copy>(a: T, b: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn wrapping_mul<T: Copy>(a: T, b: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn saturating_add<T: Copy>(a: T, b: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn saturating_sub<T: Copy>(a: T, b: T) -> T {
    abort_immediate()
}
/// `memcmp`: negative, zero or positive.
#[rustc_intrinsic]
pub const unsafe fn compare_bytes(left: *const u8, right: *const u8, bytes: usize) -> i32 {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn three_way_compare<T: Copy>(lhs: T, rhs: T) -> crate::cmp::Ordering {
    abort_immediate()
}
/// A field's byte offset (what `offset_of!` expands to). The compiler evaluates it; a body would be run by the
/// const interpreter instead, so it has none.
#[rustc_intrinsic]
#[lang = "offset_of"]
#[rustc_comptime]
pub fn offset_of<T: ?Sized>(variant: u32, field: u32) -> usize;
#[rustc_intrinsic]
pub const fn type_id<T: ?Sized>() -> crate::any::TypeId {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn type_name<T: ?Sized>() -> &'static str {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn black_box<T>(dummy: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn select_unpredictable<T>(b: bool, true_val: T, false_val: T) -> T {
    // Rust's `core` has this fallback: the plain choice, the other value forgotten (not dropped).
    if b {
        crate::mem::forget(false_val);
        true_val
    } else {
        crate::mem::forget(true_val);
        false_val
    }
}
#[rustc_intrinsic]
pub fn sqrt<T: Copy>(x: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn fma<T: Copy>(a: T, b: T, c: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn floor<T: Copy>(x: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn ceil<T: Copy>(x: T) -> T {
    abort_immediate()
}
#[rustc_intrinsic]
pub const fn trunc<T: Copy>(x: T) -> T {
    abort_immediate()
}
/// Rounds half away from zero.
#[rustc_intrinsic]
pub const fn round<T: Copy>(x: T) -> T {
    abort_immediate()
}
/// Rounds half to even (`roundss` mode 0).
#[rustc_intrinsic]
pub const fn round_ties_even<T: Copy>(x: T) -> T {
    abort_immediate()
}

pub mod simd;
