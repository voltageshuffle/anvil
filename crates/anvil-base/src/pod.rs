//! Plain-old-data byte views for GPU uploads and file headers.
//!
//! [`Pod`] marks a type whose every bit pattern (the all-zero one included) is a valid value, with no padding and no
//! pointers or interior mutability, so it may be viewed as bytes and read back from them. Implement it with
//! [`unsafe_pod!`](crate::unsafe_pod) for a `#[repr(C)]` struct of `Pod` fields; padding is spelled out as explicit
//! `_pad` fields. Nothing here checks at run time: the size and alignment invariants of the casts are `debug_assert!`s.

use core::slice;

/// Plain old data: `Copy`, no padding, no pointers, every bit pattern valid (all zeros included).
///
/// # Safety
/// The implementing type has no padding bytes, no niches (no `bool`, `char`, enums, references, `NonZero`), no interior
/// mutability, and any `size_of::<Self>()` bytes are a valid value of it.
pub unsafe trait Pod: Copy + 'static {}

macro_rules! impl_pod {
    ($($t:ty),* $(,)?) => {$(
        // SAFETY: a primitive number (or the unit type) has no padding and every bit pattern is valid.
        unsafe impl Pod for $t {}
    )*};
}
impl_pod!(
    (),
    u8,
    i8,
    u16,
    i16,
    u32,
    i32,
    u64,
    i64,
    u128,
    i128,
    usize,
    isize,
    f32,
    f64
);

// SAFETY: an array of `Pod` elements has no padding between them and every bit pattern of each is valid.
unsafe impl<T: Pod, const N: usize> Pod for [T; N] {}

/// `unsafe impl`s [`Pod`] for each listed type, which must be `#[repr(C)]` with only `Pod` fields.
#[macro_export]
macro_rules! unsafe_pod {
    ($($t:ty),* $(,)?) => {$(
        // SAFETY: the invoker states the type is `#[repr(C)]` plain data without padding.
        unsafe impl $crate::pod::Pod for $t {}
    )*};
}

/// The bytes of `v`.
#[inline]
pub fn bytes_of<T: Pod>(v: &T) -> &[u8] {
    // SAFETY: `T: Pod` has no padding, so all `size_of::<T>()` bytes are initialized.
    unsafe { slice::from_raw_parts(core::ptr::from_ref(v).cast::<u8>(), size_of::<T>()) }
}

/// `a` viewed as `B`s. The caller guarantees `a` is aligned for `B` (always true for `B = u8` or a `B` no more aligned
/// than `A`) and its byte length is a multiple of `size_of::<B>()`.
#[inline]
pub fn cast_slice<A: Pod, B: Pod>(a: &[A]) -> &[B] {
    const { assert!(size_of::<B>() != 0) };
    debug_assert!(a.as_ptr().cast::<B>().is_aligned());
    debug_assert!(size_of_val(a).is_multiple_of(size_of::<B>()));
    // SAFETY: both are `Pod`; alignment and length are the caller's guarantee (asserted above).
    unsafe { slice::from_raw_parts(a.as_ptr().cast::<B>(), size_of_val(a) / size_of::<B>()) }
}

/// `a` viewed as `B`s, writable; same guarantees as [`cast_slice`].
#[inline]
pub fn cast_slice_mut<A: Pod, B: Pod>(a: &mut [A]) -> &mut [B] {
    const { assert!(size_of::<B>() != 0) };
    debug_assert!(a.as_ptr().cast::<B>().is_aligned());
    debug_assert!(size_of_val(a).is_multiple_of(size_of::<B>()));
    let n = size_of_val(a) / size_of::<B>();
    // SAFETY: both are `Pod`; alignment and length are the caller's guarantee (asserted above).
    unsafe { slice::from_raw_parts_mut(a.as_mut_ptr().cast::<B>(), n) }
}

/// A `T` read from the first `size_of::<T>()` bytes of `bytes`, which need not be aligned.
#[inline]
pub fn pod_read_unaligned<T: Pod>(bytes: &[u8]) -> T {
    debug_assert!(bytes.len() >= size_of::<T>());
    // SAFETY: `T: Pod` accepts any bytes; the caller supplies at least `size_of::<T>()` of them.
    unsafe { bytes.as_ptr().cast::<T>().read_unaligned() }
}

/// An all-zero `T`.
#[inline]
pub fn zeroed<T: Pod>() -> T {
    // SAFETY: all-zero is a valid `Pod`.
    unsafe { core::mem::zeroed() }
}
