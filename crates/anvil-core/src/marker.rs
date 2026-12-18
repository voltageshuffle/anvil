//! The marker traits the compiler knows (`Sized` and its hierarchy, `Copy`, `Send`, `Sync`, `Freeze`, `Unsize`,
//! `Tuple`, ...) and `PhantomData`.

/// Every type: the root of the sized hierarchy.
#[lang = "pointee_sized"]
#[rustc_deny_explicit_impl]
#[rustc_coinductive]
pub trait PointeeSized {}

/// Types whose size is known from their metadata (all but extern types).
#[lang = "meta_sized"]
#[rustc_deny_explicit_impl]
#[rustc_coinductive]
pub trait MetaSized: PointeeSized {}

/// Types with a size known at compile time.
#[lang = "sized"]
#[rustc_deny_explicit_impl]
#[rustc_coinductive]
#[fundamental]
pub trait Sized: MetaSized {}

/// Types copied bit for bit on move.
#[lang = "copy"]
pub trait Copy: Clone {}

/// Types whose ownership may cross threads.
#[rustc_diagnostic_item = "Send"]
pub unsafe auto trait Send {}

/// Types whose shared references may cross threads.
#[lang = "sync"]
pub unsafe auto trait Sync {}

/// Types without interior mutability (the compiler's `Freeze`).
#[lang = "freeze"]
pub unsafe auto trait Freeze {}

/// Types that may move after being pinned (all of ours).
#[lang = "unpin"]
pub auto trait Unpin {}

/// Types whose `&mut` may be assumed unaliased (codegen's `noalias`); every type of ours, as nothing here is
/// `UnsafePinned`.
#[lang = "unsafe_unpin"]
pub unsafe auto trait UnsafeUnpin {}

/// `T: Unsize<U>`: `T` coerces to the dynamically sized `U` (`[T; N]` to `[T]`, a type to `dyn Trait`).
#[lang = "unsize"]
#[rustc_deny_explicit_impl]
pub trait Unsize<T: ?Sized> {}

/// Tuples (the argument lists of the `Fn` traits).
#[lang = "tuple_trait"]
#[fundamental]
#[rustc_deny_explicit_impl]
pub trait Tuple {}

/// Implemented by `derive(PartialEq)`: the type's `==` is structural, so constants of it may be patterns.
#[lang = "structural_peq"]
pub trait StructuralPartialEq {}

/// Types usable as const generic parameters.
#[lang = "const_param_ty"]
pub trait ConstParamTy_: StructuralPartialEq + Eq {}

/// `derive(ConstParamTy)`.
#[rustc_builtin_macro(ConstParamTy, attributes(unsized_const_params))]
pub macro ConstParamTy($item:item) {
    /* compiler built-in */
}

/// The type of an enum's discriminant (`intrinsics::discriminant_value`).
#[lang = "discriminant_kind"]
#[rustc_deny_explicit_impl]
pub trait DiscriminantKind {
    #[lang = "discriminant_type"]
    type Discriminant: Copy + Eq + Ord + Send + Sync + Unpin + crate::hash::Hash;
}

/// Types the compiler can destruct in a const context (every type here).
#[lang = "destruct"]
#[rustc_deny_explicit_impl]
pub trait Destruct {}

/// Types whose drop is guaranteed to be a no-op (union fields).
#[lang = "bikeshed_guaranteed_no_drop"]
pub trait BikeshedGuaranteedNoDrop {}

/// Zero-sized ownership marker for `T`.
#[lang = "phantom_data"]
pub struct PhantomData<T: ?Sized>;

impl<T: ?Sized> Clone for PhantomData<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<T: ?Sized> Copy for PhantomData<T> {}
impl<T: ?Sized> Default for PhantomData<T> {
    #[inline(always)]
    fn default() -> Self {
        PhantomData
    }
}
impl<T: ?Sized> PartialEq for PhantomData<T> {
    #[inline(always)]
    fn eq(&self, _: &Self) -> bool {
        true
    }
}
impl<T: ?Sized> Eq for PhantomData<T> {}
impl<T: ?Sized> crate::hash::Hash for PhantomData<T> {
    #[inline(always)]
    fn hash<H: crate::hash::Hasher>(&self, _: &mut H) {}
}
impl<T: ?Sized> StructuralPartialEq for PhantomData<T> {}

/// `derive(Copy)`.
#[rustc_builtin_macro]
pub macro Copy($item:item) {
    /* compiler built-in */
}

macro_rules! copy_prim {
    ($($t:ty),*) => {$(
        impl Copy for $t {}
    )*};
}
copy_prim!(
    u8,
    u16,
    u32,
    u64,
    u128,
    usize,
    i8,
    i16,
    i32,
    i64,
    i128,
    isize,
    f32,
    f64,
    bool,
    char,
    !
);
impl<T: ?Sized> Copy for &T {}
impl<T: ?Sized> Copy for *const T {}
impl<T: ?Sized> Copy for *mut T {}
impl<T: Copy, const N: usize> Copy for [T; N] {}

// `&mut T` may cross threads when `T` may; shared references when `T: Sync`. Raw pointers never do.
unsafe impl<T: Sync + ?Sized> Send for &T {}
unsafe impl<T: Send + ?Sized> Send for &mut T {}
impl<T: ?Sized> !Send for *const T {}
impl<T: ?Sized> !Send for *mut T {}
impl<T: ?Sized> !Sync for *const T {}
impl<T: ?Sized> !Sync for *mut T {}

impl ConstParamTy_ for u8 {}
impl ConstParamTy_ for u16 {}
impl ConstParamTy_ for u32 {}
impl ConstParamTy_ for u64 {}
impl ConstParamTy_ for usize {}
impl ConstParamTy_ for i8 {}
impl ConstParamTy_ for i16 {}
impl ConstParamTy_ for i32 {}
impl ConstParamTy_ for i64 {}
impl ConstParamTy_ for isize {}
impl ConstParamTy_ for bool {}
impl ConstParamTy_ for char {}
impl StructuralPartialEq for u8 {}
impl StructuralPartialEq for u16 {}
impl StructuralPartialEq for u32 {}
impl StructuralPartialEq for u64 {}
impl StructuralPartialEq for usize {}
impl StructuralPartialEq for i8 {}
impl StructuralPartialEq for i16 {}
impl StructuralPartialEq for i32 {}
impl StructuralPartialEq for i64 {}
impl StructuralPartialEq for isize {}
impl StructuralPartialEq for bool {}
impl StructuralPartialEq for char {}
