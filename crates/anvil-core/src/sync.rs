//! Atomics.
//!
//! [`atomic`]'s types are `core`'s in shape (`AtomicU32::new`, `load`, `store`, `fetch_add`, `compare_exchange`,
//! ...), with one deliberate difference: **the memory ordering is a type, chosen at compile time**.
//! `atomic::Ordering` is a module of zero-sized markers (`Relaxed`, `Acquire`, `Release`, `AcqRel`, `SeqCst`), so
//! `x.load(Relaxed)` and `x.load(Ordering::Acquire)` read as in `core`, but each call monomorphises straight to the
//! compiler intrinsic with that ordering: no runtime `match` on an enum, no panic arm for an invalid ordering.
//! Invalid orderings do not compile (a `Release` load, an `AcqRel` store, a `Release` compare-exchange failure),
//! because each marker implements only the operation traits ([`atomic::Load`], [`atomic::Store`],
//! [`atomic::Rmw`], [`atomic::Fail`]) where it is valid. Code that forwards an ordering takes it as a generic
//! (`fn place<O: Store>(.., order: O)`).
//!
//! The intrinsics are declared here (`#[rustc_intrinsic]`, ordering as a const generic of our own
//! `AtomicOrdering`, whose discriminants the compiler reads), so nothing goes through `core::intrinsics`.
//! Only the types and operations in use exist; add one when code needs it.

pub mod atomic {
    // `AtomicPtr`'s methods take a pointer as the stored value and never dereference it.
    #![allow(clippy::missing_safety_doc, clippy::not_unsafe_ptr_arg_deref)]

    use core::cell::UnsafeCell;
    use core::marker::ConstParamTy;

    /// The compiler's ordering constants: the discriminants must match `rustc_middle`'s `AtomicOrdering`.
    #[derive(ConstParamTy, PartialEq, Eq)]
    #[doc(hidden)]
    pub enum AtomicOrdering {
        Relaxed = 0,
        Release = 1,
        Acquire = 2,
        AcqRel = 3,
        SeqCst = 4,
    }
    use AtomicOrdering as AO;

    mod intrinsics {
        use super::AtomicOrdering;

        // Placeholder bodies, never run (see `crate::intrinsics`).
        #[rustc_intrinsic]
        pub unsafe fn atomic_load<T: Copy, const ORD: AtomicOrdering, const VOLATILE: bool>(
            src: *const T,
        ) -> T {
            crate::intrinsics::abort_immediate()
        }
        #[rustc_intrinsic]
        pub unsafe fn atomic_store<T: Copy, const ORD: AtomicOrdering, const VOLATILE: bool>(
            dst: *mut T,
            val: T,
        ) {
            crate::intrinsics::abort_immediate()
        }
        #[rustc_intrinsic]
        pub unsafe fn atomic_xchg<T: Copy, const ORD: AtomicOrdering>(dst: *mut T, src: T) -> T {
            crate::intrinsics::abort_immediate()
        }
        #[rustc_intrinsic]
        pub unsafe fn atomic_xadd<T: Copy, U: Copy, const ORD: AtomicOrdering>(
            dst: *mut T,
            src: U,
        ) -> T {
            crate::intrinsics::abort_immediate()
        }
        #[rustc_intrinsic]
        pub unsafe fn atomic_xsub<T: Copy, U: Copy, const ORD: AtomicOrdering>(
            dst: *mut T,
            src: U,
        ) -> T {
            crate::intrinsics::abort_immediate()
        }
        #[rustc_intrinsic]
        pub unsafe fn atomic_and<T: Copy, U: Copy, const ORD: AtomicOrdering>(
            dst: *mut T,
            src: U,
        ) -> T {
            crate::intrinsics::abort_immediate()
        }
        #[rustc_intrinsic]
        pub unsafe fn atomic_cxchg<
            T: Copy,
            const OK: AtomicOrdering,
            const FAIL: AtomicOrdering,
        >(
            dst: *mut T,
            old: T,
            src: T,
        ) -> (T, bool) {
            crate::intrinsics::abort_immediate()
        }
        #[rustc_intrinsic]
        pub unsafe fn atomic_cxchgweak<
            T: Copy,
            const OK: AtomicOrdering,
            const FAIL: AtomicOrdering,
        >(
            dst: *mut T,
            old: T,
            src: T,
        ) -> (T, bool) {
            crate::intrinsics::abort_immediate()
        }
    }
    use intrinsics::*;

    /// The orderings, as zero-sized markers (module doc).
    #[allow(non_snake_case)]
    pub mod Ordering {
        #[derive(Clone, Copy)]
        pub struct Relaxed;
        #[derive(Clone, Copy)]
        pub struct Acquire;
        #[derive(Clone, Copy)]
        pub struct Release;
        #[derive(Clone, Copy)]
        pub struct AcqRel;
        #[derive(Clone, Copy)]
        pub struct SeqCst;
    }
    pub use Ordering::*;

    /// Orderings valid for a load.
    pub trait Load: Copy {
        #[doc(hidden)]
        unsafe fn load<T: Copy>(p: *const T) -> T;
    }
    /// Orderings valid for a store.
    pub trait Store: Copy {
        #[doc(hidden)]
        unsafe fn store<T: Copy>(p: *mut T, v: T);
    }
    /// Orderings valid for a compare-exchange failure (a load).
    pub trait Fail: Copy {
        #[doc(hidden)]
        unsafe fn cxchg<T: Copy, const OK: AtomicOrdering>(p: *mut T, old: T, new: T) -> (T, bool);
        #[doc(hidden)]
        unsafe fn cxchg_weak<T: Copy, const OK: AtomicOrdering>(
            p: *mut T,
            old: T,
            new: T,
        ) -> (T, bool);
    }
    /// Orderings valid for a read-modify-write.
    pub trait Rmw: Copy {
        #[doc(hidden)]
        unsafe fn xchg<T: Copy>(p: *mut T, v: T) -> T;
        #[doc(hidden)]
        unsafe fn add<T: Copy>(p: *mut T, v: T) -> T;
        #[doc(hidden)]
        unsafe fn sub<T: Copy>(p: *mut T, v: T) -> T;
        #[doc(hidden)]
        unsafe fn and<T: Copy>(p: *mut T, v: T) -> T;
        #[doc(hidden)]
        unsafe fn cxchg<T: Copy, F: Fail>(p: *mut T, old: T, new: T) -> (T, bool);
        #[doc(hidden)]
        unsafe fn cxchg_weak<T: Copy, F: Fail>(p: *mut T, old: T, new: T) -> (T, bool);
    }

    macro_rules! load {
        ($($m:ident),*) => {$(
            impl Load for $m {
                #[inline(always)]
                unsafe fn load<T: Copy>(p: *const T) -> T {
                    // SAFETY: caller: `p` is a live, aligned atomic cell.
                    unsafe { atomic_load::<T, { AO::$m }, false>(p) }
                }
            }
            impl Fail for $m {
                #[inline(always)]
                unsafe fn cxchg<T: Copy, const OK: AtomicOrdering>(p: *mut T, old: T, new: T) -> (T, bool) {
                    // SAFETY: as above.
                    unsafe { atomic_cxchg::<T, OK, { AO::$m }>(p, old, new) }
                }
                #[inline(always)]
                unsafe fn cxchg_weak<T: Copy, const OK: AtomicOrdering>(p: *mut T, old: T, new: T) -> (T, bool) {
                    // SAFETY: as above.
                    unsafe { atomic_cxchgweak::<T, OK, { AO::$m }>(p, old, new) }
                }
            }
        )*};
    }
    macro_rules! store {
        ($($m:ident),*) => {$(
            impl Store for $m {
                #[inline(always)]
                unsafe fn store<T: Copy>(p: *mut T, v: T) {
                    // SAFETY: caller: `p` is a live, aligned atomic cell.
                    unsafe { atomic_store::<T, { AO::$m }, false>(p, v) }
                }
            }
        )*};
    }
    macro_rules! rmw {
        ($($m:ident),*) => {$(
            impl Rmw for $m {
                #[inline(always)]
                unsafe fn xchg<T: Copy>(p: *mut T, v: T) -> T {
                    // SAFETY: caller: `p` is a live, aligned atomic cell.
                    unsafe { atomic_xchg::<T, { AO::$m }>(p, v) }
                }
                #[inline(always)]
                unsafe fn add<T: Copy>(p: *mut T, v: T) -> T {
                    // SAFETY: as above.
                    unsafe { atomic_xadd::<T, T, { AO::$m }>(p, v) }
                }
                #[inline(always)]
                unsafe fn sub<T: Copy>(p: *mut T, v: T) -> T {
                    // SAFETY: as above.
                    unsafe { atomic_xsub::<T, T, { AO::$m }>(p, v) }
                }
                #[inline(always)]
                unsafe fn and<T: Copy>(p: *mut T, v: T) -> T {
                    // SAFETY: as above.
                    unsafe { atomic_and::<T, T, { AO::$m }>(p, v) }
                }
                #[inline(always)]
                unsafe fn cxchg<T: Copy, F: Fail>(p: *mut T, old: T, new: T) -> (T, bool) {
                    // SAFETY: as above.
                    unsafe { F::cxchg::<T, { AO::$m }>(p, old, new) }
                }
                #[inline(always)]
                unsafe fn cxchg_weak<T: Copy, F: Fail>(p: *mut T, old: T, new: T) -> (T, bool) {
                    // SAFETY: as above.
                    unsafe { F::cxchg_weak::<T, { AO::$m }>(p, old, new) }
                }
            }
        )*};
    }
    load!(Relaxed, Acquire, SeqCst);
    store!(Relaxed, Release, SeqCst);
    rmw!(Relaxed, Acquire, Release, AcqRel, SeqCst);

    /// `(value, swapped)` from the intrinsic as `core`'s `Result`: `Ok(previous)` when it swapped.
    #[inline(always)]
    fn result<T>((v, ok): (T, bool)) -> Result<T, T> {
        if ok { Ok(v) } else { Err(v) }
    }

    /// The operations every atomic integer and pointer has; `$t` is the stored value.
    macro_rules! common {
        ($t:ty) => {
            #[inline(always)]
            pub const fn new(v: $t) -> Self {
                Self {
                    v: UnsafeCell::new(v),
                }
            }
            #[inline(always)]
            pub fn load<O: Load>(&self, _: O) -> $t {
                // SAFETY: `self.v` is a live, aligned cell only accessed atomically while shared.
                unsafe { O::load(self.v.get()) }
            }
            #[inline(always)]
            pub fn store<O: Store>(&self, v: $t, _: O) {
                // SAFETY: as above.
                unsafe { O::store(self.v.get(), v) }
            }
            #[inline(always)]
            pub fn swap<O: Rmw>(&self, v: $t, _: O) -> $t {
                // SAFETY: as above.
                unsafe { O::xchg(self.v.get(), v) }
            }
            /// `Ok(previous)` if it held `current` and now holds `new`, else `Err(actual)`.
            #[inline(always)]
            pub fn compare_exchange<O: Rmw, F: Fail>(
                &self,
                current: $t,
                new: $t,
                _: O,
                _: F,
            ) -> Result<$t, $t> {
                // SAFETY: as above.
                result(unsafe { O::cxchg::<$t, F>(self.v.get(), current, new) })
            }
            /// As [`Self::compare_exchange`], but may fail spuriously (for retry loops).
            #[inline(always)]
            pub fn compare_exchange_weak<O: Rmw, F: Fail>(
                &self,
                current: $t,
                new: $t,
                _: O,
                _: F,
            ) -> Result<$t, $t> {
                // SAFETY: as above.
                result(unsafe { O::cxchg_weak::<$t, F>(self.v.get(), current, new) })
            }
            #[inline(always)]
            pub fn get_mut(&mut self) -> &mut $t {
                self.v.get_mut()
            }
            #[inline(always)]
            pub const fn into_inner(self) -> $t {
                self.v.into_inner()
            }
            #[inline(always)]
            pub const fn as_ptr(&self) -> *mut $t {
                self.v.get()
            }
        };
    }

    macro_rules! int {
        ($($(#[$m:meta])* $name:ident($t:ty, $align:literal);)*) => {$(
            $(#[$m])*
            #[repr(C, align($align))]
            pub struct $name {
                v: UnsafeCell<$t>,
            }
            // SAFETY: every shared access goes through an atomic intrinsic.
            unsafe impl Sync for $name {}
            impl $name {
                common!($t);
                /// Wrapping add; returns the previous value.
                #[inline(always)]
                pub fn fetch_add<O: Rmw>(&self, v: $t, _: O) -> $t {
                    // SAFETY: as in `load`.
                    unsafe { O::add(self.v.get(), v) }
                }
                /// Wrapping sub; returns the previous value.
                #[inline(always)]
                pub fn fetch_sub<O: Rmw>(&self, v: $t, _: O) -> $t {
                    // SAFETY: as in `load`.
                    unsafe { O::sub(self.v.get(), v) }
                }
                /// Returns the previous value.
                #[inline(always)]
                pub fn fetch_and<O: Rmw>(&self, v: $t, _: O) -> $t {
                    // SAFETY: as in `load`.
                    unsafe { O::and(self.v.get(), v) }
                }
            }
            impl Default for $name {
                #[inline(always)]
                fn default() -> Self {
                    Self::new(0)
                }
            }
        )*};
    }
    int! {
        AtomicU8(u8, 1);
        AtomicU32(u32, 4);
        AtomicU64(u64, 8);
        AtomicUsize(usize, 8);
    }

    /// A `bool` stored as a byte (0 or 1).
    #[repr(C, align(1))]
    pub struct AtomicBool {
        v: UnsafeCell<u8>,
    }
    // SAFETY: every shared access goes through an atomic intrinsic.
    unsafe impl Sync for AtomicBool {}
    impl AtomicBool {
        #[inline(always)]
        pub const fn new(v: bool) -> Self {
            Self {
                v: UnsafeCell::new(v as u8),
            }
        }
        #[inline(always)]
        pub fn load<O: Load>(&self, _: O) -> bool {
            // SAFETY: `self.v` is a live cell only accessed atomically while shared.
            unsafe { O::load(self.v.get()) != 0 }
        }
        #[inline(always)]
        pub fn store<O: Store>(&self, v: bool, _: O) {
            // SAFETY: as above.
            unsafe { O::store(self.v.get(), v as u8) }
        }
        #[inline(always)]
        pub fn swap<O: Rmw>(&self, v: bool, _: O) -> bool {
            // SAFETY: as above.
            unsafe { O::xchg(self.v.get(), v as u8) != 0 }
        }
        /// `Ok(previous)` if it held `current` and now holds `new`, else `Err(actual)`.
        #[inline(always)]
        pub fn compare_exchange<O: Rmw, F: Fail>(
            &self,
            current: bool,
            new: bool,
            _: O,
            _: F,
        ) -> Result<bool, bool> {
            // SAFETY: as above.
            match unsafe { O::cxchg::<u8, F>(self.v.get(), current as u8, new as u8) } {
                (v, true) => Ok(v != 0),
                (v, false) => Err(v != 0),
            }
        }
        #[inline(always)]
        pub fn get_mut(&mut self) -> &mut bool {
            // SAFETY: the byte only ever holds 0 or 1; `&mut self` excludes other access.
            unsafe { &mut *self.v.get().cast::<bool>() }
        }
        #[inline(always)]
        pub const fn into_inner(self) -> bool {
            self.v.into_inner() != 0
        }
    }
    impl Default for AtomicBool {
        #[inline(always)]
        fn default() -> Self {
            Self::new(false)
        }
    }

    /// A `*mut T`.
    #[repr(C, align(8))]
    pub struct AtomicPtr<T> {
        v: UnsafeCell<*mut T>,
    }
    // SAFETY: every shared access goes through an atomic intrinsic; the pointee is the user's to synchronise.
    unsafe impl<T> Sync for AtomicPtr<T> {}
    // SAFETY: as above.
    unsafe impl<T> Send for AtomicPtr<T> {}
    impl<T> AtomicPtr<T> {
        common!(*mut T);
    }
    impl<T> Default for AtomicPtr<T> {
        #[inline(always)]
        fn default() -> Self {
            Self::new(core::ptr::null_mut())
        }
    }
}
