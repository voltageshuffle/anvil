//! `Borrow` / `BorrowMut`: a type borrowable as another with the same `Eq` / `Hash` (the hash tables look up
//! `String` keys by `&str`).

pub trait Borrow<Borrowed: ?Sized> {
    fn borrow(&self) -> &Borrowed;
}
pub trait BorrowMut<Borrowed: ?Sized>: Borrow<Borrowed> {
    fn borrow_mut(&mut self) -> &mut Borrowed;
}
impl<T: ?Sized> Borrow<T> for T {
    #[inline(always)]
    fn borrow(&self) -> &T {
        self
    }
}
impl<T: ?Sized> BorrowMut<T> for T {
    #[inline(always)]
    fn borrow_mut(&mut self) -> &mut T {
        self
    }
}
impl<T: ?Sized> Borrow<T> for &T {
    #[inline(always)]
    fn borrow(&self) -> &T {
        self
    }
}
impl<T: ?Sized> Borrow<T> for &mut T {
    #[inline(always)]
    fn borrow(&self) -> &T {
        self
    }
}
impl<T: ?Sized> BorrowMut<T> for &mut T {
    #[inline(always)]
    fn borrow_mut(&mut self) -> &mut T {
        self
    }
}
impl<T, const N: usize> Borrow<[T]> for [T; N] {
    #[inline(always)]
    fn borrow(&self) -> &[T] {
        self
    }
}
impl<T, const N: usize> BorrowMut<[T]> for [T; N] {
    #[inline(always)]
    fn borrow_mut(&mut self) -> &mut [T] {
        self
    }
}
