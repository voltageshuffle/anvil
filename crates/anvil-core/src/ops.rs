//! The traits the compiler lowers operators, `*`, `[]`, closures, ranges, `?` and unsizing coercions to.

use crate::marker::{PointeeSized, Tuple, Unsize};

// ---------------------------------------------------------------- arithmetic and bits

macro_rules! binop_trait {
    ($($lang:literal $Trait:ident $method:ident;)*) => {$(
        #[lang = $lang]
        pub trait $Trait<Rhs = Self> {
            type Output;
            fn $method(self, rhs: Rhs) -> Self::Output;
        }
    )*};
}
binop_trait! {
    "add" Add add; "sub" Sub sub; "mul" Mul mul; "div" Div div; "rem" Rem rem;
    "bitand" BitAnd bitand; "bitor" BitOr bitor; "bitxor" BitXor bitxor; "shl" Shl shl; "shr" Shr shr;
}

macro_rules! assign_trait {
    ($($lang:literal $Trait:ident $method:ident;)*) => {$(
        #[lang = $lang]
        pub trait $Trait<Rhs = Self> {
            fn $method(&mut self, rhs: Rhs);
        }
    )*};
}
assign_trait! {
    "add_assign" AddAssign add_assign; "sub_assign" SubAssign sub_assign; "mul_assign" MulAssign mul_assign;
    "div_assign" DivAssign div_assign; "rem_assign" RemAssign rem_assign; "bitand_assign" BitAndAssign bitand_assign;
    "bitor_assign" BitOrAssign bitor_assign; "bitxor_assign" BitXorAssign bitxor_assign;
    "shl_assign" ShlAssign shl_assign; "shr_assign" ShrAssign shr_assign;
}

/// `-self`.
#[lang = "neg"]
pub trait Neg {
    type Output;
    fn neg(self) -> Self::Output;
}
/// `!self`.
#[lang = "not"]
pub trait Not {
    type Output;
    fn not(self) -> Self::Output;
}

/// `T op T`, `T op &T`, `&T op T`, `&T op &T` and `T op= T`, `T op= &T` for primitive `T`: the body is the
/// built-in operator (the compiler emits the instruction; overflow checks follow the profile).
macro_rules! binop_impls {
    ($Trait:ident $method:ident $Assign:ident $assign:ident $op:tt; $($t:ty)*) => {$(
        impl $Trait for $t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn $method(self, rhs: $t) -> $t { self $op rhs }
        }
        impl $Trait<&$t> for $t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn $method(self, rhs: &$t) -> $t { self $op *rhs }
        }
        impl $Trait<$t> for &$t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn $method(self, rhs: $t) -> $t { *self $op rhs }
        }
        impl $Trait<&$t> for &$t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn $method(self, rhs: &$t) -> $t { *self $op *rhs }
        }
        impl $Assign for $t {
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn $assign(&mut self, rhs: $t) { *self = *self $op rhs }
        }
        impl $Assign<&$t> for $t {
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn $assign(&mut self, rhs: &$t) { *self = *self $op *rhs }
        }
    )*};
}
macro_rules! arith {
    ($($t:ty)*) => {
        binop_impls!(Add add AddAssign add_assign +; $($t)*);
        binop_impls!(Sub sub SubAssign sub_assign -; $($t)*);
        binop_impls!(Mul mul MulAssign mul_assign *; $($t)*);
        binop_impls!(Div div DivAssign div_assign /; $($t)*);
        binop_impls!(Rem rem RemAssign rem_assign %; $($t)*);
    };
}
arith!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize f32 f64);
macro_rules! bits {
    ($($t:ty)*) => {
        binop_impls!(BitAnd bitand BitAndAssign bitand_assign &; $($t)*);
        binop_impls!(BitOr bitor BitOrAssign bitor_assign |; $($t)*);
        binop_impls!(BitXor bitxor BitXorAssign bitxor_assign ^; $($t)*);
    };
}
bits!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize bool);

/// Shifts: every integer type by every integer type (the compiler requires the impls even for built-in shifts).
macro_rules! shift_rhs {
    ($t:ty; $($r:ty)*) => {$(
        impl Shl<$r> for $t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn shl(self, rhs: $r) -> $t { self << rhs }
        }
        impl Shr<$r> for $t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn shr(self, rhs: $r) -> $t { self >> rhs }
        }
        impl Shl<&$r> for $t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn shl(self, rhs: &$r) -> $t { self << *rhs }
        }
        impl Shr<&$r> for $t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn shr(self, rhs: &$r) -> $t { self >> *rhs }
        }
        impl Shl<$r> for &$t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn shl(self, rhs: $r) -> $t { *self << rhs }
        }
        impl Shr<$r> for &$t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn shr(self, rhs: $r) -> $t { *self >> rhs }
        }
        impl ShlAssign<$r> for $t {
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn shl_assign(&mut self, rhs: $r) { *self = *self << rhs }
        }
        impl ShrAssign<$r> for $t {
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn shr_assign(&mut self, rhs: $r) { *self = *self >> rhs }
        }
    )*};
}
macro_rules! shifts {
    ($($t:ty)*) => {$(
        shift_rhs!($t; u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize);
    )*};
}
shifts!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize);

macro_rules! neg {
    ($($t:ty)*) => {$(
        impl Neg for $t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn neg(self) -> $t { -self }
        }
        impl Neg for &$t {
            type Output = $t;
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn neg(self) -> $t { -*self }
        }
    )*};
}
neg!(i8 i16 i32 i64 i128 isize f32 f64);
macro_rules! not {
    ($($t:ty)*) => {$(
        impl Not for $t {
            type Output = $t;
            #[inline(always)]
            fn not(self) -> $t { !self }
        }
        impl Not for &$t {
            type Output = $t;
            #[inline(always)]
            fn not(self) -> $t { !*self }
        }
    )*};
}
not!(u8 u16 u32 u64 u128 usize i8 i16 i32 i64 i128 isize bool);
impl Not for ! {
    type Output = !;
    #[inline(always)]
    fn not(self) -> ! {
        self
    }
}

// ---------------------------------------------------------------- deref, drop, index

/// `*self` for smart pointers.
#[lang = "deref"]
pub trait Deref: PointeeSized {
    #[lang = "deref_target"]
    type Target: ?Sized;
    fn deref(&self) -> &Self::Target;
}
/// `*self` as a place to write.
#[lang = "deref_mut"]
pub trait DerefMut: Deref + PointeeSized {
    fn deref_mut(&mut self) -> &mut Self::Target;
}

impl<T: ?Sized> Deref for &T {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        *self
    }
}
impl<T: ?Sized> Deref for &mut T {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        self
    }
}
impl<T: ?Sized> DerefMut for &mut T {
    #[inline(always)]
    fn deref_mut(&mut self) -> &mut T {
        self
    }
}

/// Method receivers (`self: Box<Self>` style): every `Deref` type.
#[lang = "receiver"]
pub trait Receiver: PointeeSized {
    #[lang = "receiver_target"]
    type Target: ?Sized;
}
impl<P: ?Sized + Deref> Receiver for P {
    type Target = <P as Deref>::Target;
}

/// Method receivers through references (`&self`).
#[lang = "legacy_receiver"]
pub trait LegacyReceiver: PointeeSized {}
impl<T: ?Sized> LegacyReceiver for &T {}
impl<T: ?Sized> LegacyReceiver for &mut T {}

/// Runs when a value goes out of scope.
#[lang = "drop"]
pub trait Drop {
    fn drop(&mut self);
}

/// `self[index]`.
#[lang = "index"]
pub trait Index<Idx: ?Sized> {
    type Output: ?Sized;
    fn index(&self, index: Idx) -> &Self::Output;
}
/// `self[index]` as a place to write.
#[lang = "index_mut"]
pub trait IndexMut<Idx: ?Sized>: Index<Idx> {
    fn index_mut(&mut self, index: Idx) -> &mut Self::Output;
}

// ---------------------------------------------------------------- closures

/// Calls through a shared reference.
#[lang = "fn"]
#[rustc_paren_sugar]
#[fundamental]
pub trait Fn<Args: Tuple>: FnMut<Args> {
    extern "rust-call" fn call(&self, args: Args) -> Self::Output;
}
/// Calls through a unique reference.
#[lang = "fn_mut"]
#[rustc_paren_sugar]
#[fundamental]
pub trait FnMut<Args: Tuple>: FnOnce<Args> {
    extern "rust-call" fn call_mut(&mut self, args: Args) -> Self::Output;
}
/// Calls by value, once.
#[lang = "fn_once"]
#[rustc_paren_sugar]
#[fundamental]
pub trait FnOnce<Args: Tuple> {
    #[lang = "fn_once_output"]
    type Output;
    extern "rust-call" fn call_once(self, args: Args) -> Self::Output;
}

impl<A: Tuple, F: ?Sized + Fn<A>> Fn<A> for &F {
    #[inline(always)]
    extern "rust-call" fn call(&self, args: A) -> F::Output {
        (**self).call(args)
    }
}
impl<A: Tuple, F: ?Sized + Fn<A>> FnMut<A> for &F {
    #[inline(always)]
    extern "rust-call" fn call_mut(&mut self, args: A) -> F::Output {
        (**self).call(args)
    }
}
impl<A: Tuple, F: ?Sized + Fn<A>> FnOnce<A> for &F {
    type Output = F::Output;
    #[inline(always)]
    extern "rust-call" fn call_once(self, args: A) -> F::Output {
        (*self).call(args)
    }
}
impl<A: Tuple, F: ?Sized + FnMut<A>> FnMut<A> for &mut F {
    #[inline(always)]
    extern "rust-call" fn call_mut(&mut self, args: A) -> F::Output {
        (*self).call_mut(args)
    }
}
impl<A: Tuple, F: ?Sized + FnMut<A>> FnOnce<A> for &mut F {
    type Output = F::Output;
    #[inline(always)]
    extern "rust-call" fn call_once(self, args: A) -> F::Output {
        (*self).call_mut(args)
    }
}

// ---------------------------------------------------------------- ranges

/// `start..end`.
#[lang = "Range"]
#[derive(Clone, PartialEq, Eq, Hash, Default)]
pub struct Range<Idx> {
    pub start: Idx,
    pub end: Idx,
}
/// `start..`.
#[lang = "RangeFrom"]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct RangeFrom<Idx> {
    pub start: Idx,
}
/// `..end`.
#[lang = "RangeTo"]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RangeTo<Idx> {
    pub end: Idx,
}
/// `..`.
#[lang = "RangeFull"]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct RangeFull;
/// `start..=end`. `exhausted` marks an inclusive range iterated past its end (`start == end` alone cannot).
#[lang = "RangeInclusive"]
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct RangeInclusive<Idx> {
    pub(crate) start: Idx,
    pub(crate) end: Idx,
    pub(crate) exhausted: bool,
}
impl<Idx> RangeInclusive<Idx> {
    #[lang = "range_inclusive_new"]
    #[inline(always)]
    pub const fn new(start: Idx, end: Idx) -> Self {
        Self {
            start,
            end,
            exhausted: false,
        }
    }
}
/// `..=end`.
#[lang = "RangeToInclusive"]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct RangeToInclusive<Idx> {
    pub end: Idx,
}

impl<Idx: PartialOrd> Range<Idx> {
    #[inline(always)]
    pub fn contains(&self, item: &Idx) -> bool {
        self.start <= *item && *item < self.end
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        !(self.start < self.end)
    }
}
impl<Idx: PartialOrd> RangeInclusive<Idx> {
    #[inline(always)]
    pub fn contains(&self, item: &Idx) -> bool {
        self.start <= *item && *item <= self.end
    }
    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.exhausted || !(self.start <= self.end)
    }
}
impl<Idx: PartialOrd> RangeFrom<Idx> {
    #[inline(always)]
    pub fn contains(&self, item: &Idx) -> bool {
        self.start <= *item
    }
}
impl<Idx: PartialOrd> RangeTo<Idx> {
    #[inline(always)]
    pub fn contains(&self, item: &Idx) -> bool {
        *item < self.end
    }
}

/// One end of a range.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum Bound<T> {
    Included(T),
    Excluded(T),
    Unbounded,
}
/// Ranges as a pair of bounds (`RangeBounds::start_bound`).
pub trait RangeBounds<T: ?Sized> {
    fn start_bound(&self) -> Bound<&T>;
    fn end_bound(&self) -> Bound<&T>;
    #[inline(always)]
    fn contains<U>(&self, item: &U) -> bool
    where
        T: PartialOrd<U>,
        U: ?Sized + PartialOrd<T>,
    {
        (match self.start_bound() {
            Bound::Included(s) => *s <= *item,
            Bound::Excluded(s) => *s < *item,
            Bound::Unbounded => true,
        }) && (match self.end_bound() {
            Bound::Included(e) => *item <= *e,
            Bound::Excluded(e) => *item < *e,
            Bound::Unbounded => true,
        })
    }
}
impl<T> RangeBounds<T> for Range<T> {
    #[inline(always)]
    fn start_bound(&self) -> Bound<&T> {
        Bound::Included(&self.start)
    }
    #[inline(always)]
    fn end_bound(&self) -> Bound<&T> {
        Bound::Excluded(&self.end)
    }
}
impl<T> RangeBounds<T> for RangeInclusive<T> {
    #[inline(always)]
    fn start_bound(&self) -> Bound<&T> {
        Bound::Included(&self.start)
    }
    #[inline(always)]
    fn end_bound(&self) -> Bound<&T> {
        Bound::Included(&self.end)
    }
}
impl<T> RangeBounds<T> for RangeFrom<T> {
    #[inline(always)]
    fn start_bound(&self) -> Bound<&T> {
        Bound::Included(&self.start)
    }
    #[inline(always)]
    fn end_bound(&self) -> Bound<&T> {
        Bound::Unbounded
    }
}
impl<T> RangeBounds<T> for RangeTo<T> {
    #[inline(always)]
    fn start_bound(&self) -> Bound<&T> {
        Bound::Unbounded
    }
    #[inline(always)]
    fn end_bound(&self) -> Bound<&T> {
        Bound::Excluded(&self.end)
    }
}
impl<T> RangeBounds<T> for RangeToInclusive<T> {
    #[inline(always)]
    fn start_bound(&self) -> Bound<&T> {
        Bound::Unbounded
    }
    #[inline(always)]
    fn end_bound(&self) -> Bound<&T> {
        Bound::Included(&self.end)
    }
}
impl<T: ?Sized> RangeBounds<T> for RangeFull {
    #[inline(always)]
    fn start_bound(&self) -> Bound<&T> {
        Bound::Unbounded
    }
    #[inline(always)]
    fn end_bound(&self) -> Bound<&T> {
        Bound::Unbounded
    }
}

// ---------------------------------------------------------------- `?`

/// Whether an operation should continue or exit early (what `?` branches on).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControlFlow<B, C = ()> {
    #[lang = "Continue"]
    Continue(C),
    #[lang = "Break"]
    Break(B),
}
impl<B, C> ControlFlow<B, C> {
    #[inline(always)]
    pub fn is_continue(&self) -> bool {
        matches!(*self, ControlFlow::Continue(_))
    }
}

/// `?`: splits a value into the output and the early-exit residual.
#[lang = "Try"]
pub trait Try: FromResidual {
    type Output;
    type Residual;
    #[lang = "from_output"]
    fn from_output(output: Self::Output) -> Self;
    #[lang = "branch"]
    fn branch(self) -> ControlFlow<Self::Residual, Self::Output>;
}
/// `?`: rebuilds the function's return type from a residual.
#[rustc_diagnostic_item = "FromResidual"]
pub trait FromResidual<R = <Self as Try>::Residual> {
    #[lang = "from_residual"]
    fn from_residual(residual: R) -> Self;
}

impl<B, C> Try for ControlFlow<B, C> {
    type Output = C;
    type Residual = ControlFlow<B, crate::convert::Infallible>;
    #[inline(always)]
    fn from_output(output: C) -> Self {
        ControlFlow::Continue(output)
    }
    #[inline(always)]
    fn branch(self) -> ControlFlow<Self::Residual, C> {
        match self {
            ControlFlow::Continue(c) => ControlFlow::Continue(c),
            ControlFlow::Break(b) => ControlFlow::Break(ControlFlow::Break(b)),
        }
    }
}
impl<B, C> FromResidual<ControlFlow<B, crate::convert::Infallible>> for ControlFlow<B, C> {
    #[inline(always)]
    fn from_residual(residual: ControlFlow<B, crate::convert::Infallible>) -> Self {
        match residual {
            ControlFlow::Break(b) => ControlFlow::Break(b),
        }
    }
}

// ---------------------------------------------------------------- unsizing

/// `Ptr<T>` coerces to `Ptr<U>` when `T: Unsize<U>` (`&[T; N]` to `&[T]`, `&T` to `&dyn Trait`).
#[lang = "coerce_unsized"]
pub trait CoerceUnsized<T: ?Sized> {}
impl<'a, T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<&'a mut U> for &'a mut T {}
impl<'a, 'b: 'a, T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<&'a U> for &'b mut T {}
impl<'a, T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<*mut U> for &'a mut T {}
impl<'a, T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<*const U> for &'a mut T {}
impl<'a, 'b: 'a, T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<&'a U> for &'b T {}
impl<'a, T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<*const U> for &'a T {}
impl<T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<*mut U> for *mut T {}
impl<T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<*const U> for *mut T {}
impl<T: ?Sized + Unsize<U>, U: ?Sized> CoerceUnsized<*const U> for *const T {}

/// Dynamic dispatch through `self: Ptr<Self>` receivers.
#[lang = "dispatch_from_dyn"]
pub trait DispatchFromDyn<T> {}
impl<'a, T: ?Sized + Unsize<U>, U: ?Sized> DispatchFromDyn<&'a U> for &'a T {}
impl<'a, T: ?Sized + Unsize<U>, U: ?Sized> DispatchFromDyn<&'a mut U> for &'a mut T {}
impl<T: ?Sized + Unsize<U>, U: ?Sized> DispatchFromDyn<*const U> for *const T {}
impl<T: ?Sized + Unsize<U>, U: ?Sized> DispatchFromDyn<*mut U> for *mut T {}
