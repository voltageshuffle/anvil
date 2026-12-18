//! Sizes, moves without drop, and the uninitialised / no-drop wrappers.

use crate::intrinsics;
use crate::ops::{Deref, DerefMut};

pub use crate::intrinsics::transmute;

/// A sized type's size and alignment as associated constants: language items codegen reads (`mem_size_const`,
/// `mem_align_const`).
pub trait SizedTypeProperties: Sized {
    #[lang = "mem_size_const"]
    const SIZE: usize = intrinsics::size_of::<Self>();
    #[lang = "mem_align_const"]
    const ALIGN: usize = intrinsics::align_of::<Self>();
}
impl<T> SizedTypeProperties for T {}

#[inline(always)]
pub const fn size_of<T>() -> usize {
    const { intrinsics::size_of::<T>() }
}
#[inline(always)]
pub const fn align_of<T>() -> usize {
    const { intrinsics::align_of::<T>() }
}
#[inline(always)]
pub const fn size_of_val<T: ?Sized>(val: &T) -> usize {
    // SAFETY: `val` is a valid reference.
    unsafe { intrinsics::size_of_val(val) }
}
#[inline(always)]
pub const fn needs_drop<T: ?Sized>() -> bool {
    const { intrinsics::needs_drop::<T>() }
}
/// Ends `t`'s ownership without running its destructor.
#[inline(always)]
pub const fn forget<T>(t: T) {
    let _ = ManuallyDrop::new(t);
}
/// Drops `x` now.
#[inline(always)]
pub fn drop<T>(_x: T) {}
/// Reads `src` as a `Dst` of the same or smaller size, by copy.
///
/// # Safety
/// The bytes are a valid `Dst`.
#[inline(always)]
pub const unsafe fn transmute_copy<Src, Dst>(src: &Src) -> Dst {
    // SAFETY: caller; an unaligned read is valid for any alignment.
    unsafe { crate::ptr::read_unaligned(src as *const Src as *const Dst) }
}
/// All-zero bytes as a `T`.
///
/// # Safety
/// Zero bytes are a valid `T`.
#[inline(always)]
pub const unsafe fn zeroed<T>() -> T {
    // SAFETY: caller.
    unsafe { MaybeUninit::zeroed().assume_init() }
}
/// Swaps two values in place.
#[inline(always)]
pub const fn swap<T>(x: &mut T, y: &mut T) {
    // SAFETY: two distinct live `&mut` (they cannot alias).
    unsafe {
        let t = crate::ptr::read(x);
        crate::ptr::copy_nonoverlapping(y, x, 1);
        crate::ptr::write(y, t);
    }
}
/// Puts `src` in `dest` and returns the old value.
#[inline(always)]
pub const fn replace<T>(dest: &mut T, src: T) -> T {
    // SAFETY: `dest` is live; the old value moves out before the new one moves in.
    unsafe {
        let result = crate::ptr::read(dest);
        crate::ptr::write(dest, src);
        result
    }
}
/// Takes the value, leaving the default.
#[inline(always)]
pub fn take<T: Default>(dest: &mut T) -> T {
    replace(dest, T::default())
}
/// An enum value's discriminant, for comparing variants without their fields.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Discriminant<T>(<T as crate::marker::DiscriminantKind>::Discriminant);
#[inline(always)]
pub const fn discriminant<T>(v: &T) -> Discriminant<T> {
    Discriminant(intrinsics::discriminant_value(v))
}

/// `offset_of!(Type, field)`: a constant.
#[allow_internal_unstable(forced_keywords, internal_syntax)]
pub macro offset_of($Container:ty, $($fields:expr)+ $(,)?) {
    const { k#offset_of($Container, $($fields)+) }
}

/// Wraps a `T` without dropping it.
#[lang = "manually_drop"]
#[derive(Copy, Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
#[rustc_pub_transparent]
pub struct ManuallyDrop<T: ?Sized> {
    value: T,
}
impl<T> ManuallyDrop<T> {
    #[inline(always)]
    pub const fn new(value: T) -> ManuallyDrop<T> {
        ManuallyDrop { value }
    }
    #[inline(always)]
    pub const fn into_inner(slot: ManuallyDrop<T>) -> T {
        // SAFETY: `ManuallyDrop<T>` is a transparent `T` that will not be dropped.
        unsafe { intrinsics::transmute_unchecked(slot) }
    }
    /// # Safety
    /// `slot` is not used again.
    #[inline(always)]
    pub const unsafe fn take(slot: &mut ManuallyDrop<T>) -> T {
        // SAFETY: caller.
        unsafe { crate::ptr::read(&slot.value) }
    }
}
impl<T: ?Sized> ManuallyDrop<T> {
    /// # Safety
    /// `slot` is not used again.
    #[inline(always)]
    pub unsafe fn drop(slot: &mut ManuallyDrop<T>) {
        // SAFETY: caller.
        unsafe { crate::ptr::drop_in_place(&mut slot.value) }
    }
}
impl<T: ?Sized> Deref for ManuallyDrop<T> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        &self.value
    }
}
impl<T: ?Sized> DerefMut for ManuallyDrop<T> {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        &mut self.value
    }
}

/// Storage for a `T` that may not be initialised.
#[lang = "maybe_uninit"]
#[derive(Copy)]
#[repr(transparent)]
#[rustc_pub_transparent]
pub union MaybeUninit<T> {
    uninit: (),
    value: ManuallyDrop<T>,
}
impl<T: Copy> Clone for MaybeUninit<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> MaybeUninit<T> {
    #[inline(always)]
    pub const fn new(val: T) -> MaybeUninit<T> {
        MaybeUninit {
            value: ManuallyDrop::new(val),
        }
    }
    #[inline(always)]
    pub const fn uninit() -> MaybeUninit<T> {
        MaybeUninit { uninit: () }
    }
    #[inline(always)]
    pub const fn zeroed() -> MaybeUninit<T> {
        let mut u = MaybeUninit::<T>::uninit();
        // SAFETY: writes `size_of::<T>()` bytes into owned storage.
        unsafe { intrinsics::write_bytes(u.as_mut_ptr(), 0u8, 1) };
        u
    }
    /// An array of uninitialised elements.
    #[inline(always)]
    pub const fn uninit_array<const N: usize>() -> [Self; N] {
        // SAFETY: an array of `MaybeUninit` needs no initialisation.
        unsafe { MaybeUninit::<[MaybeUninit<T>; N]>::uninit().assume_init() }
    }
    #[inline(always)]
    pub const fn write(&mut self, val: T) -> &mut T {
        *self = MaybeUninit::new(val);
        // SAFETY: just written.
        unsafe { self.assume_init_mut() }
    }
    #[inline(always)]
    pub const fn as_ptr(&self) -> *const T {
        self as *const _ as *const T
    }
    #[inline(always)]
    pub const fn as_mut_ptr(&mut self) -> *mut T {
        self as *mut _ as *mut T
    }
    /// # Safety
    /// Initialised.
    #[inline(always)]
    pub const unsafe fn assume_init(self) -> T {
        // SAFETY: caller.
        unsafe { ManuallyDrop::into_inner(self.value) }
    }
    /// # Safety
    /// Initialised; the value is not read again.
    #[inline(always)]
    pub const unsafe fn assume_init_read(&self) -> T {
        // SAFETY: caller.
        unsafe { crate::ptr::read(self.as_ptr()) }
    }
    /// # Safety
    /// Initialised.
    #[inline(always)]
    pub const unsafe fn assume_init_ref(&self) -> &T {
        // SAFETY: caller.
        unsafe { &*self.as_ptr() }
    }
    /// # Safety
    /// Initialised.
    #[inline(always)]
    pub const unsafe fn assume_init_mut(&mut self) -> &mut T {
        // SAFETY: caller.
        unsafe { &mut *self.as_mut_ptr() }
    }
    /// # Safety
    /// Initialised.
    #[inline(always)]
    pub unsafe fn assume_init_drop(&mut self) {
        // SAFETY: caller.
        unsafe { crate::ptr::drop_in_place(self.as_mut_ptr()) }
    }
}
impl<T> [MaybeUninit<T>] {
    /// # Safety
    /// Every element is initialised.
    #[inline(always)]
    pub const unsafe fn assume_init_ref(&self) -> &[T] {
        // SAFETY: caller; `MaybeUninit<T>` has `T`'s layout.
        unsafe { &*(self as *const [MaybeUninit<T>] as *const [T]) }
    }
    /// # Safety
    /// Every element is initialised.
    #[inline(always)]
    pub const unsafe fn assume_init_mut(&mut self) -> &mut [T] {
        // SAFETY: as above.
        unsafe { &mut *(self as *mut [MaybeUninit<T>] as *mut [T]) }
    }
}
impl<T, const N: usize> [MaybeUninit<T>; N] {
    /// The elements as one array.
    #[inline(always)]
    pub const fn transpose(self) -> MaybeUninit<[T; N]> {
        // SAFETY: same layout.
        unsafe { intrinsics::transmute_unchecked(self) }
    }
}
