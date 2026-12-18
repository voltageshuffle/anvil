//! Interior mutability: `UnsafeCell` (the compiler's) and `Cell`. No `RefCell`: its run-time borrow counting is
//! the kind of check this codebase does not make.

/// The only legal way to mutate through a shared reference.
#[lang = "unsafe_cell"]
#[repr(transparent)]
#[rustc_pub_transparent]
pub struct UnsafeCell<T: ?Sized> {
    value: T,
}
impl<T: ?Sized> !Sync for UnsafeCell<T> {}
/// Interior mutability: statics holding one go to writable memory.
impl<T: ?Sized> !crate::marker::Freeze for UnsafeCell<T> {}
impl<T> UnsafeCell<T> {
    #[inline(always)]
    pub const fn new(value: T) -> UnsafeCell<T> {
        UnsafeCell { value }
    }
    #[inline(always)]
    pub const fn into_inner(self) -> T {
        // SAFETY: transparent; `self` is consumed.
        unsafe { crate::intrinsics::transmute_unchecked(self) }
    }
}
impl<T: ?Sized> UnsafeCell<T> {
    #[inline(always)]
    pub const fn get(&self) -> *mut T {
        self as *const UnsafeCell<T> as *const T as *mut T
    }
    #[inline(always)]
    pub const fn get_mut(&mut self) -> &mut T {
        &mut self.value
    }
    #[inline(always)]
    pub const fn raw_get(this: *const Self) -> *mut T {
        this as *const T as *mut T
    }
}
impl<T: Default> Default for UnsafeCell<T> {
    #[inline(always)]
    fn default() -> UnsafeCell<T> {
        UnsafeCell::new(T::default())
    }
}

/// A value computed on first access, on one thread. Panics abort, so there is no poisoned state: it holds the
/// function or the value.
pub struct LazyCell<T, F = fn() -> T> {
    state: UnsafeCell<LazyState<T, F>>,
}
enum LazyState<T, F> {
    Uninit(F),
    Init(T),
    /// Only while `F` runs (it is moved out first).
    Running,
}
impl<T, F: FnOnce() -> T> LazyCell<T, F> {
    #[inline(always)]
    pub const fn new(f: F) -> LazyCell<T, F> {
        LazyCell {
            state: UnsafeCell::new(LazyState::Uninit(f)),
        }
    }
    /// The value, computing it on the first call.
    #[inline]
    pub fn force(this: &LazyCell<T, F>) -> &T {
        // SAFETY: single-threaded (`!Sync`); the only `&mut` into the state lives inside this call, and `F` cannot
        // reach this cell again without recursing into an initialisation, which is a bug the caller does not make.
        unsafe {
            let state = &mut *this.state.get();
            if let LazyState::Init(v) = state {
                return v;
            }
            let LazyState::Uninit(f) = crate::mem::replace(state, LazyState::Running) else {
                crate::hint::unreachable_unchecked()
            };
            *state = LazyState::Init(f());
            let LazyState::Init(v) = state else {
                crate::hint::unreachable_unchecked()
            };
            v
        }
    }
}
impl<T, F: FnOnce() -> T> crate::ops::Deref for LazyCell<T, F> {
    type Target = T;
    #[inline(always)]
    fn deref(&self) -> &T {
        LazyCell::force(self)
    }
}

/// A mutable value behind a shared reference, moved in and out by copy (single thread).
#[repr(transparent)]
pub struct Cell<T: ?Sized> {
    value: UnsafeCell<T>,
}
unsafe impl<T: ?Sized + Send> Send for Cell<T> {}
impl<T: ?Sized> !Sync for Cell<T> {}
impl<T> Cell<T> {
    #[inline(always)]
    pub const fn new(value: T) -> Cell<T> {
        Cell {
            value: UnsafeCell::new(value),
        }
    }
    #[inline(always)]
    pub fn set(&self, val: T) {
        self.replace(val);
    }
    #[inline(always)]
    pub fn replace(&self, val: T) -> T {
        // SAFETY: single-threaded (`!Sync`), and no reference into the cell outlives a call.
        crate::mem::replace(unsafe { &mut *self.value.get() }, val)
    }
    #[inline(always)]
    pub fn into_inner(self) -> T {
        self.value.into_inner()
    }
    #[inline(always)]
    pub fn take(&self) -> T
    where
        T: Default,
    {
        self.replace(T::default())
    }
}
impl<T: Copy> Cell<T> {
    #[inline(always)]
    pub const fn get(&self) -> T {
        // SAFETY: as in `replace`.
        unsafe { *self.value.get() }
    }
}
impl<T: ?Sized> Cell<T> {
    #[inline(always)]
    pub const fn as_ptr(&self) -> *mut T {
        self.value.get()
    }
    #[inline(always)]
    pub const fn get_mut(&mut self) -> &mut T {
        self.value.get_mut()
    }
}
impl<T: Copy> Clone for Cell<T> {
    #[inline(always)]
    fn clone(&self) -> Cell<T> {
        Cell::new(self.get())
    }
}
impl<T: Default> Default for Cell<T> {
    #[inline(always)]
    fn default() -> Cell<T> {
        Cell::new(T::default())
    }
}
impl<T: PartialEq + Copy> PartialEq for Cell<T> {
    #[inline(always)]
    fn eq(&self, other: &Cell<T>) -> bool {
        self.get() == other.get()
    }
}
impl<T: Eq + Copy> Eq for Cell<T> {}
