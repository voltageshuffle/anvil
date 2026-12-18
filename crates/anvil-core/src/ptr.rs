//! Raw pointers: the free functions, the inherent methods on `*const T` / `*mut T`, `NonNull`, and the pointer
//! metadata the compiler attaches to slices and trait objects.

use crate::intrinsics;
use crate::marker::{PointeeSized, Unsize};
use crate::ops::{CoerceUnsized, DispatchFromDyn};

/// The metadata of a pointer to `Self` (`()` for sized types, the length for slices, a vtable for `dyn`).
#[lang = "pointee_trait"]
#[rustc_deny_explicit_impl]
pub trait Pointee: PointeeSized {
    #[lang = "metadata_type"]
    type Metadata: Copy
        + Send
        + Sync
        + Ord
        + crate::hash::Hash
        + crate::marker::Unpin
        + crate::marker::Freeze;
}

/// The metadata of a `*const dyn Trait`: its vtable pointer. The compiler lays it out as that bare pointer, so
/// the fields are never accessed: `vtable_addr` reads it by transmute.
#[lang = "dyn_metadata"]
pub struct DynMetadata<Dyn: ?Sized> {
    _vtable: NonNull<u8>,
    _phantom: crate::marker::PhantomData<Dyn>,
}
impl<Dyn: ?Sized> DynMetadata<Dyn> {
    #[inline(always)]
    fn vtable_addr(self) -> usize {
        // SAFETY: the layout is one pointer.
        unsafe { intrinsics::transmute_unchecked::<Self, *const u8>(self) }.addr()
    }
}
unsafe impl<Dyn: ?Sized> Send for DynMetadata<Dyn> {}
unsafe impl<Dyn: ?Sized> Sync for DynMetadata<Dyn> {}
impl<Dyn: ?Sized> Clone for DynMetadata<Dyn> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<Dyn: ?Sized> Copy for DynMetadata<Dyn> {}
impl<Dyn: ?Sized> PartialEq for DynMetadata<Dyn> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        self.vtable_addr() == other.vtable_addr()
    }
}
impl<Dyn: ?Sized> Eq for DynMetadata<Dyn> {}
impl<Dyn: ?Sized> PartialOrd for DynMetadata<Dyn> {
    #[inline(always)]
    fn partial_cmp(&self, other: &Self) -> Option<crate::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl<Dyn: ?Sized> Ord for DynMetadata<Dyn> {
    #[inline(always)]
    fn cmp(&self, other: &Self) -> crate::cmp::Ordering {
        self.vtable_addr().cmp(&other.vtable_addr())
    }
}
impl<Dyn: ?Sized> crate::hash::Hash for DynMetadata<Dyn> {
    #[inline(always)]
    fn hash<H: crate::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.vtable_addr())
    }
}

#[inline(always)]
pub const fn metadata<T: ?Sized>(ptr: *const T) -> <T as Pointee>::Metadata {
    intrinsics::ptr_metadata(ptr)
}

/// Runs `T`'s destructor in place.
///
/// # Safety
/// `to_drop` is valid, aligned and not used afterwards.
#[inline(always)]
pub unsafe fn drop_in_place<T: ?Sized>(to_drop: *mut T) {
    // SAFETY: caller.
    unsafe { drop_glue(&mut *to_drop) }
}
/// The compiler replaces the body with `T`'s drop glue.
#[lang = "drop_glue"]
unsafe fn drop_glue<T: ?Sized>(_: &mut T) {}

/// `r` as a raw pointer.
#[inline(always)]
pub const fn from_ref<T: ?Sized>(r: &T) -> *const T {
    r
}
/// `r` as a raw pointer.
#[inline(always)]
pub const fn from_mut<T: ?Sized>(r: &mut T) -> *mut T {
    r
}
#[inline(always)]
pub const fn null<T>() -> *const T {
    without_provenance(0)
}
#[inline(always)]
pub const fn null_mut<T>() -> *mut T {
    without_provenance_mut(0)
}
#[inline(always)]
pub const fn without_provenance<T>(addr: usize) -> *const T {
    // SAFETY: an integer-to-pointer transmute yields a pointer without provenance, which is what we want.
    unsafe { intrinsics::transmute(addr) }
}
#[inline(always)]
pub const fn without_provenance_mut<T>(addr: usize) -> *mut T {
    // SAFETY: as above.
    unsafe { intrinsics::transmute(addr) }
}
#[inline(always)]
pub const fn dangling<T>() -> *const T {
    without_provenance(const { intrinsics::align_of::<T>() })
}
#[inline(always)]
pub const fn slice_from_raw_parts<T>(data: *const T, len: usize) -> *const [T] {
    intrinsics::aggregate_raw_ptr(data, len)
}
#[inline(always)]
pub const fn slice_from_raw_parts_mut<T>(data: *mut T, len: usize) -> *mut [T] {
    intrinsics::aggregate_raw_ptr(data, len)
}

/// # Safety
/// `src` is valid and aligned for a read of `T`.
#[inline(always)]
pub const unsafe fn read<T>(src: *const T) -> T {
    // SAFETY: caller.
    unsafe { intrinsics::read_via_copy(src) }
}
/// # Safety
/// `src` is valid for a read of `size_of::<T>()` bytes (any alignment).
#[inline(always)]
pub const unsafe fn read_unaligned<T>(src: *const T) -> T {
    let mut tmp = crate::mem::MaybeUninit::<T>::uninit();
    // SAFETY: caller; `tmp` is owned and `T`-sized; a byte copy has no alignment needs.
    unsafe {
        intrinsics::copy_nonoverlapping(
            src as *const u8,
            tmp.as_mut_ptr() as *mut u8,
            const { intrinsics::size_of::<T>() },
        );
        tmp.assume_init()
    }
}
/// # Safety
/// `dst` is valid and aligned for a write of `T`; the old value is not dropped.
#[inline(always)]
pub const unsafe fn write<T>(dst: *mut T, src: T) {
    // SAFETY: caller.
    unsafe { intrinsics::write_via_move(dst, src) }
}
/// # Safety
/// `dst` is valid for a write of `size_of::<T>()` bytes (any alignment).
#[inline(always)]
pub const unsafe fn write_unaligned<T>(dst: *mut T, src: T) {
    // SAFETY: caller; a byte copy has no alignment needs.
    unsafe {
        intrinsics::copy_nonoverlapping(
            &src as *const T as *const u8,
            dst as *mut u8,
            const { intrinsics::size_of::<T>() },
        );
        intrinsics::forget(src);
    }
}
/// # Safety
/// `src` and `dst` are valid for `count` elements and do not overlap.
#[inline(always)]
pub const unsafe fn copy_nonoverlapping<T>(src: *const T, dst: *mut T, count: usize) {
    // SAFETY: caller.
    unsafe { intrinsics::copy_nonoverlapping(src, dst, count) }
}
/// # Safety
/// `src` and `dst` are valid for `count` elements (they may overlap).
#[inline(always)]
pub const unsafe fn copy<T>(src: *const T, dst: *mut T, count: usize) {
    // SAFETY: caller.
    unsafe { intrinsics::copy(src, dst, count) }
}
/// # Safety
/// `dst` is valid for `count` elements.
#[inline(always)]
pub const unsafe fn write_bytes<T>(dst: *mut T, val: u8, count: usize) {
    // SAFETY: caller.
    unsafe { intrinsics::write_bytes(dst, val, count) }
}
/// # Safety
/// Both are valid and aligned (they may be equal).
#[inline(always)]
pub const unsafe fn swap<T>(x: *mut T, y: *mut T) {
    // SAFETY: caller; the temporary holds `x` while `y` moves over it.
    unsafe {
        let tmp = read(x);
        copy(y, x, 1);
        write(y, tmp);
    }
}
/// # Safety
/// Both are valid for `count` elements and do not overlap.
#[inline(always)]
pub const unsafe fn swap_nonoverlapping<T>(x: *mut T, y: *mut T, count: usize) {
    let mut i = 0;
    while i < count {
        // SAFETY: caller; `i < count`.
        unsafe { swap(x.add(i), y.add(i)) };
        i += 1;
    }
}
/// # Safety
/// `dst` is valid and aligned; the old value is returned, not dropped.
#[inline(always)]
pub const unsafe fn replace<T>(dst: *mut T, src: T) -> T {
    // SAFETY: caller.
    unsafe {
        let old = read(dst);
        write(dst, src);
        old
    }
}
/// # Safety
/// `src` is valid for a volatile read.
#[inline(always)]
pub unsafe fn read_volatile<T>(src: *const T) -> T {
    // SAFETY: caller.
    unsafe { intrinsics::volatile_load(src) }
}
/// # Safety
/// `dst` is valid for a volatile write.
#[inline(always)]
pub unsafe fn write_volatile<T>(dst: *mut T, src: T) {
    // SAFETY: caller.
    unsafe { intrinsics::volatile_store(dst, src) }
}
/// Address (and metadata) equality.
#[inline(always)]
#[allow(ambiguous_wide_pointer_comparisons)]
pub fn eq<T: ?Sized>(a: *const T, b: *const T) -> bool {
    a == b
}

macro_rules! raw_methods {
    ($mutability:ident) => {
        impl<T: ?Sized> *$mutability T {
            #[inline(always)]
            pub fn is_null(self) -> bool {
                (self as *const u8).addr() == 0
            }
            #[inline(always)]
            pub const fn cast<U>(self) -> *$mutability U {
                self as *$mutability U
            }
            #[inline(always)]
            pub fn addr(self) -> usize {
                // SAFETY: a pointer-to-integer transmute strips provenance, which `addr` promises.
                unsafe { intrinsics::transmute::<*const (), usize>(self as *const ()) }
            }
            /// This pointer moved to `addr`, keeping its provenance.
            #[inline(always)]
            pub fn with_addr(self, addr: usize) -> *$mutability T
            where
                T: Sized,
            {
                let delta = addr.wrapping_sub(self.addr()) as isize;
                (self as *$mutability u8).wrapping_offset(delta) as *$mutability T
            }
            #[inline(always)]
            pub fn map_addr(self, f: impl FnOnce(usize) -> usize) -> *$mutability T
            where
                T: Sized,
            {
                self.with_addr(f(self.addr()))
            }
            /// # Safety
            /// Valid for reads of `T`.
            #[inline(always)]
            pub unsafe fn as_ref<'a>(self) -> Option<&'a T> {
                // SAFETY: caller; null checked.
                if self.is_null() { None } else { Some(unsafe { &*self }) }
            }
        }
        impl<T> *$mutability T {
            /// # Safety
            /// The result stays in the same allocation.
            #[inline(always)]
            pub const unsafe fn add(self, count: usize) -> *$mutability T {
                // SAFETY: caller.
                unsafe { intrinsics::offset(self, count) }
            }
            /// # Safety
            /// The result stays in the same allocation.
            #[inline(always)]
            pub const unsafe fn sub(self, count: usize) -> *$mutability T {
                // SAFETY: caller.
                unsafe { intrinsics::offset(self, 0isize.wrapping_sub(count as isize)) }
            }
            /// # Safety
            /// The result stays in the same allocation.
            #[inline(always)]
            pub const unsafe fn offset(self, count: isize) -> *$mutability T {
                // SAFETY: caller.
                unsafe { intrinsics::offset(self, count) }
            }
            /// # Safety
            /// The result stays in the same allocation.
            #[inline(always)]
            pub const unsafe fn byte_add(self, count: usize) -> *$mutability T {
                // SAFETY: caller.
                unsafe { (self as *$mutability u8).add(count) as *$mutability T }
            }
            #[inline(always)]
            pub const fn wrapping_add(self, count: usize) -> *$mutability T {
                self.wrapping_offset(count as isize)
            }
            #[inline(always)]
            pub const fn wrapping_sub(self, count: usize) -> *$mutability T {
                self.wrapping_offset(0isize.wrapping_sub(count as isize))
            }
            #[inline(always)]
            pub const fn wrapping_offset(self, count: isize) -> *$mutability T {
                // SAFETY: `arith_offset` is wrapping pointer arithmetic, defined for any count.
                unsafe { intrinsics::arith_offset(self as *const T, count) as *$mutability T }
            }
            /// Elements from `origin` to `self`.
            ///
            /// # Safety
            /// Same allocation, distance a multiple of `size_of::<T>()`.
            #[inline(always)]
            pub const unsafe fn offset_from(self, origin: *const T) -> isize {
                // SAFETY: caller.
                unsafe { intrinsics::ptr_offset_from(self as *const T, origin) }
            }
            /// # Safety
            /// As `offset_from`, and `self >= origin`.
            #[inline(always)]
            pub const unsafe fn offset_from_unsigned(self, origin: *const T) -> usize {
                // SAFETY: caller.
                unsafe { intrinsics::ptr_offset_from_unsigned(self as *const T, origin) }
            }
            /// # Safety
            /// See `ptr::read`.
            #[inline(always)]
            pub const unsafe fn read(self) -> T {
                // SAFETY: caller.
                unsafe { read(self) }
            }
            /// # Safety
            /// See `ptr::read_unaligned`.
            #[inline(always)]
            pub const unsafe fn read_unaligned(self) -> T {
                // SAFETY: caller.
                unsafe { read_unaligned(self) }
            }
            #[inline(always)]
            pub fn is_aligned(self) -> bool {
                self.addr() & (const { intrinsics::align_of::<T>() } - 1) == 0
            }
            /// Elements to add to reach `align` (a power of two).
            #[inline(always)]
            pub fn align_offset(self, align: usize) -> usize {
                let addr = self.addr();
                let aligned = (addr + align - 1) & !(align - 1);
                let size = const { intrinsics::size_of::<T>() };
                if size == 0 { 0 } else { (aligned - addr) / size }
            }
        }
    };
}
raw_methods!(const);
raw_methods!(mut);

impl<T: ?Sized> *mut T {
    #[inline(always)]
    pub const fn cast_const(self) -> *const T {
        self as *const T
    }
    /// # Safety
    /// Valid for writes of `T`, uniquely borrowed for `'a`.
    #[inline(always)]
    pub unsafe fn as_mut<'a>(self) -> Option<&'a mut T> {
        // SAFETY: caller; null checked.
        if self.is_null() {
            None
        } else {
            Some(unsafe { &mut *self })
        }
    }
}
impl<T: ?Sized> *const T {
    #[inline(always)]
    pub const fn cast_mut(self) -> *mut T {
        self as *mut T
    }
}
impl<T> *mut T {
    /// # Safety
    /// See `ptr::write`.
    #[inline(always)]
    pub const unsafe fn write(self, val: T) {
        // SAFETY: caller.
        unsafe { write(self, val) }
    }
    /// # Safety
    /// See `ptr::write_unaligned`.
    #[inline(always)]
    pub const unsafe fn write_unaligned(self, val: T) {
        // SAFETY: caller.
        unsafe { write_unaligned(self, val) }
    }
    /// # Safety
    /// See `ptr::write_bytes`.
    #[inline(always)]
    pub const unsafe fn write_bytes(self, val: u8, count: usize) {
        // SAFETY: caller.
        unsafe { write_bytes(self, val, count) }
    }
    /// # Safety
    /// See `ptr::replace`.
    #[inline(always)]
    pub const unsafe fn replace(self, src: T) -> T {
        // SAFETY: caller.
        unsafe { replace(self, src) }
    }
    /// # Safety
    /// See `ptr::swap`.
    #[inline(always)]
    pub const unsafe fn swap(self, with: *mut T) {
        // SAFETY: caller.
        unsafe { swap(self, with) }
    }
    /// # Safety
    /// See `ptr::drop_in_place`.
    #[inline(always)]
    pub unsafe fn drop_in_place(self) {
        // SAFETY: caller.
        unsafe { drop_in_place(self) }
    }
}
impl<T> *const [T] {
    #[inline(always)]
    pub const fn len(self) -> usize {
        metadata(self)
    }
    #[inline(always)]
    pub const fn as_ptr(self) -> *const T {
        self as *const T
    }
}
impl<T> *mut [T] {
    #[inline(always)]
    pub const fn len(self) -> usize {
        metadata(self)
    }
    #[inline(always)]
    pub const fn as_mut_ptr(self) -> *mut T {
        self as *mut T
    }
}

/// A non-null `*mut T` (`Option<NonNull<T>>` is pointer-sized).
#[repr(transparent)]
#[rustc_nonnull_optimization_guaranteed]
#[lang = "non_null"]
pub struct NonNull<T: ?Sized> {
    pointer: crate::pat::pattern_type!(*const T is !null),
}
impl<T: ?Sized> Clone for NonNull<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ?Sized> Copy for NonNull<T> {}
impl<T: ?Sized> PartialEq for NonNull<T> {
    #[inline(always)]
    #[allow(ambiguous_wide_pointer_comparisons)]
    fn eq(&self, other: &Self) -> bool {
        self.as_ptr() == other.as_ptr()
    }
}
impl<T: ?Sized> Eq for NonNull<T> {}
impl<T: ?Sized> crate::hash::Hash for NonNull<T> {
    #[inline(always)]
    fn hash<H: crate::hash::Hasher>(&self, state: &mut H) {
        state.write_usize(self.as_ptr().addr())
    }
}
impl<T: ?Sized> !Send for NonNull<T> {}
impl<T: ?Sized> !Sync for NonNull<T> {}
impl<T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<NonNull<U>> for NonNull<T> {}
impl<T: ?Sized + Unsize<U>, U: ?Sized> DispatchFromDyn<NonNull<U>> for NonNull<T> {}
impl<T: ?Sized> From<&T> for NonNull<T> {
    #[inline(always)]
    fn from(r: &T) -> Self {
        // SAFETY: references are non-null.
        unsafe { NonNull::from_raw(r as *const T) }
    }
}
impl<T: ?Sized> From<&mut T> for NonNull<T> {
    #[inline(always)]
    fn from(r: &mut T) -> Self {
        // SAFETY: references are non-null.
        unsafe { NonNull::from_raw(r as *mut T) }
    }
}
impl<T> NonNull<T> {
    /// A pointer at `addr` with no provenance (not valid for access).
    #[inline(always)]
    pub const fn without_provenance(addr: crate::num::NonZero<usize>) -> Self {
        // SAFETY: `addr` is non-zero.
        unsafe { NonNull::from_raw(without_provenance(addr.get())) }
    }
    /// An aligned, non-null pointer to nothing.
    #[inline(always)]
    pub const fn dangling() -> Self {
        // SAFETY: the alignment is non-zero.
        unsafe { NonNull::from_raw(dangling::<T>()) }
    }
    /// # Safety
    /// The result stays in the same allocation.
    #[inline(always)]
    pub const unsafe fn add(self, count: usize) -> Self {
        // SAFETY: caller; in-bounds offsets of a non-null pointer are non-null.
        unsafe { NonNull::from_raw(self.raw().add(count)) }
    }
    /// # Safety
    /// The result stays in the same allocation.
    #[inline(always)]
    pub const unsafe fn sub(self, count: usize) -> Self {
        // SAFETY: as above.
        unsafe { NonNull::from_raw(self.raw().sub(count)) }
    }
    /// # Safety
    /// The result stays in the same allocation.
    #[inline(always)]
    pub const unsafe fn offset(self, count: isize) -> Self {
        // SAFETY: as above.
        unsafe { NonNull::from_raw(self.raw().offset(count)) }
    }
    /// # Safety
    /// See `<*const T>::offset_from`.
    #[inline(always)]
    pub const unsafe fn offset_from(self, origin: NonNull<T>) -> isize {
        // SAFETY: caller.
        unsafe { self.raw().offset_from(origin.raw()) }
    }
    /// # Safety
    /// See `ptr::read`.
    #[inline(always)]
    pub const unsafe fn read(self) -> T {
        // SAFETY: caller.
        unsafe { read(self.raw()) }
    }
    /// # Safety
    /// See `ptr::write`.
    #[inline(always)]
    pub const unsafe fn write(self, val: T) {
        // SAFETY: caller.
        unsafe { write(self.raw() as *mut T, val) }
    }
    #[inline(always)]
    pub fn addr(self) -> crate::num::NonZero<usize> {
        // SAFETY: non-null.
        unsafe { crate::num::NonZero::<usize>::new_unchecked(self.raw().addr()) }
    }
}
impl<T: ?Sized> NonNull<T> {
    /// The plain pointer (the pattern type's base).
    #[inline(always)]
    const fn raw(self) -> *const T {
        // SAFETY: a pattern type has its base type's layout.
        unsafe { crate::intrinsics::transmute_unchecked(self.pointer) }
    }
    /// # Safety
    /// `p` is non-null.
    #[inline(always)]
    const unsafe fn from_raw(p: *const T) -> Self {
        // SAFETY: caller; same layout.
        NonNull {
            pointer: unsafe { crate::intrinsics::transmute_unchecked(p) },
        }
    }
    /// # Safety
    /// `ptr` is non-null.
    #[inline(always)]
    pub const unsafe fn new_unchecked(ptr: *mut T) -> Self {
        // SAFETY: caller.
        unsafe { NonNull::from_raw(ptr as *const T) }
    }
    #[inline(always)]
    pub fn new(ptr: *mut T) -> Option<Self> {
        if (ptr as *mut u8).is_null() {
            None
        } else {
            // SAFETY: checked.
            Some(unsafe { NonNull::from_raw(ptr as *const T) })
        }
    }
    #[inline(always)]
    pub const fn from_ref(r: &T) -> Self {
        // SAFETY: references are non-null.
        unsafe { NonNull::from_raw(r as *const T) }
    }
    #[inline(always)]
    pub const fn from_mut(r: &mut T) -> Self {
        // SAFETY: references are non-null.
        unsafe { NonNull::from_raw(r as *mut T) }
    }
    #[inline(always)]
    pub const fn as_ptr(self) -> *mut T {
        self.raw() as *mut T
    }
    /// # Safety
    /// Valid for reads for `'a`.
    #[inline(always)]
    pub const unsafe fn as_ref<'a>(&self) -> &'a T {
        // SAFETY: caller.
        unsafe { &*self.raw() }
    }
    /// # Safety
    /// Valid for writes, uniquely borrowed for `'a`.
    #[inline(always)]
    pub const unsafe fn as_mut<'a>(&mut self) -> &'a mut T {
        // SAFETY: caller.
        unsafe { &mut *(self.raw() as *mut T) }
    }
    #[inline(always)]
    pub const fn cast<U>(self) -> NonNull<U> {
        // SAFETY: a cast keeps the address.
        unsafe { NonNull::from_raw(self.raw() as *const U) }
    }
    /// # Safety
    /// See `ptr::drop_in_place`.
    #[inline(always)]
    pub unsafe fn drop_in_place(self) {
        // SAFETY: caller.
        unsafe { drop_in_place(self.raw() as *mut T) }
    }
}
