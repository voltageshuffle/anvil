//! Iterators: the traits, the adapters and sources in use, integer ranges, `Sum` / `Product`. Every adapter
//! forwards `size_hint` where it is exact and overrides `fold` only where that beats the `next` loop; the
//! compiler turns the rest into the loop it would write by hand.

use crate::ops::{Range, RangeFrom, RangeInclusive};

/// `for` loops call `into_iter` on the expression, then `next` until `None`.
#[rustc_on_unimplemented(message = "`{Self}` is not an iterator")]
pub trait IntoIterator {
    type Item;
    type IntoIter: Iterator<Item = Self::Item>;
    #[lang = "into_iter"]
    fn into_iter(self) -> Self::IntoIter;
}
impl<I: Iterator> IntoIterator for I {
    type Item = I::Item;
    type IntoIter = I;
    #[inline(always)]
    fn into_iter(self) -> I {
        self
    }
}

/// Collects an iterator into a container.
pub trait FromIterator<A>: Sized {
    fn from_iter<T: IntoIterator<Item = A>>(iter: T) -> Self;
}
/// Appends an iterator's items.
pub trait Extend<A> {
    fn extend<T: IntoIterator<Item = A>>(&mut self, iter: T);
}
/// Sums an iterator (`iter.sum()`).
pub trait Sum<A = Self>: Sized {
    fn sum<I: Iterator<Item = A>>(iter: I) -> Self;
}
/// Multiplies an iterator (`iter.product()`).
pub trait Product<A = Self>: Sized {
    fn product<I: Iterator<Item = A>>(iter: I) -> Self;
}
macro_rules! sum_product {
    ($($t:ty => $zero:expr, $one:expr;)*) => {$(
        impl Sum for $t {
            #[inline(always)]
            fn sum<I: Iterator<Item = $t>>(iter: I) -> $t { iter.fold($zero, |a, b| a + b) }
        }
        impl<'a> Sum<&'a $t> for $t {
            #[inline(always)]
            fn sum<I: Iterator<Item = &'a $t>>(iter: I) -> $t { iter.fold($zero, |a, b| a + *b) }
        }
        impl Product for $t {
            #[inline(always)]
            fn product<I: Iterator<Item = $t>>(iter: I) -> $t { iter.fold($one, |a, b| a * b) }
        }
        impl<'a> Product<&'a $t> for $t {
            #[inline(always)]
            fn product<I: Iterator<Item = &'a $t>>(iter: I) -> $t { iter.fold($one, |a, b| a * *b) }
        }
    )*};
}
sum_product! {
    u8 => 0, 1; u16 => 0, 1; u32 => 0, 1; u64 => 0, 1; u128 => 0, 1; usize => 0, 1;
    i8 => 0, 1; i16 => 0, 1; i32 => 0, 1; i64 => 0, 1; i128 => 0, 1; isize => 0, 1;
    f32 => 0.0, 1.0; f64 => 0.0, 1.0;
}

/// An iterator.
#[must_use = "iterators are lazy and do nothing unless consumed"]
#[rustc_diagnostic_item = "Iterator"]
pub trait Iterator {
    type Item;

    #[lang = "next"]
    fn next(&mut self) -> Option<Self::Item>;

    /// Bounds on the remaining length.
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, None)
    }

    #[inline(always)]
    fn count(self) -> usize
    where
        Self: Sized,
    {
        self.fold(0, |n, _| n + 1)
    }
    #[inline(always)]
    fn last(self) -> Option<Self::Item>
    where
        Self: Sized,
    {
        self.fold(None, |_, x| Some(x))
    }
    #[inline]
    fn nth(&mut self, mut n: usize) -> Option<Self::Item> {
        while n > 0 {
            self.next()?;
            n -= 1;
        }
        self.next()
    }
    #[inline(always)]
    fn fold<B, F: FnMut(B, Self::Item) -> B>(mut self, init: B, mut f: F) -> B
    where
        Self: Sized,
    {
        let mut acc = init;
        while let Some(x) = self.next() {
            acc = f(acc, x);
        }
        acc
    }
    #[inline(always)]
    fn reduce<F: FnMut(Self::Item, Self::Item) -> Self::Item>(mut self, f: F) -> Option<Self::Item>
    where
        Self: Sized,
    {
        let first = self.next()?;
        Some(self.fold(first, f))
    }
    #[inline(always)]
    fn for_each<F: FnMut(Self::Item)>(self, mut f: F)
    where
        Self: Sized,
    {
        self.fold((), move |(), x| f(x));
    }
    #[inline(always)]
    fn all<F: FnMut(Self::Item) -> bool>(&mut self, mut f: F) -> bool
    where
        Self: Sized,
    {
        while let Some(x) = self.next() {
            if !f(x) {
                return false;
            }
        }
        true
    }
    #[inline(always)]
    fn any<F: FnMut(Self::Item) -> bool>(&mut self, mut f: F) -> bool
    where
        Self: Sized,
    {
        while let Some(x) = self.next() {
            if f(x) {
                return true;
            }
        }
        false
    }
    #[inline(always)]
    fn find<P: FnMut(&Self::Item) -> bool>(&mut self, mut predicate: P) -> Option<Self::Item>
    where
        Self: Sized,
    {
        while let Some(x) = self.next() {
            if predicate(&x) {
                return Some(x);
            }
        }
        None
    }
    #[inline(always)]
    fn find_map<B, F: FnMut(Self::Item) -> Option<B>>(&mut self, mut f: F) -> Option<B>
    where
        Self: Sized,
    {
        while let Some(x) = self.next() {
            if let Some(b) = f(x) {
                return Some(b);
            }
        }
        None
    }
    #[inline(always)]
    fn position<P: FnMut(Self::Item) -> bool>(&mut self, mut predicate: P) -> Option<usize>
    where
        Self: Sized,
    {
        let mut i = 0;
        while let Some(x) = self.next() {
            if predicate(x) {
                return Some(i);
            }
            i += 1;
        }
        None
    }
    #[inline(always)]
    fn rposition<P: FnMut(Self::Item) -> bool>(&mut self, mut predicate: P) -> Option<usize>
    where
        Self: Sized + ExactSizeIterator + DoubleEndedIterator,
    {
        let mut i = self.len();
        while let Some(x) = self.next_back() {
            i -= 1;
            if predicate(x) {
                return Some(i);
            }
        }
        None
    }
    #[inline(always)]
    fn max(self) -> Option<Self::Item>
    where
        Self: Sized,
        Self::Item: Ord,
    {
        self.reduce(|a, b| if b >= a { b } else { a })
    }
    #[inline(always)]
    fn min(self) -> Option<Self::Item>
    where
        Self: Sized,
        Self::Item: Ord,
    {
        self.reduce(|a, b| if b < a { b } else { a })
    }
    /// The last maximum by key.
    #[inline(always)]
    fn max_by_key<B: Ord, F: FnMut(&Self::Item) -> B>(self, mut f: F) -> Option<Self::Item>
    where
        Self: Sized,
    {
        let mut best: Option<(B, Self::Item)> = None;
        self.for_each(|x| {
            let k = f(&x);
            match &best {
                Some((bk, _)) if k < *bk => {}
                _ => best = Some((k, x)),
            }
        });
        best.map(|(_, x)| x)
    }
    /// The first minimum by key.
    #[inline(always)]
    fn min_by_key<B: Ord, F: FnMut(&Self::Item) -> B>(self, mut f: F) -> Option<Self::Item>
    where
        Self: Sized,
    {
        let mut best: Option<(B, Self::Item)> = None;
        self.for_each(|x| {
            let k = f(&x);
            match &best {
                Some((bk, _)) if k >= *bk => {}
                _ => best = Some((k, x)),
            }
        });
        best.map(|(_, x)| x)
    }
    /// The last maximum by `compare`.
    #[inline(always)]
    fn max_by<F: FnMut(&Self::Item, &Self::Item) -> crate::cmp::Ordering>(
        self,
        mut compare: F,
    ) -> Option<Self::Item>
    where
        Self: Sized,
    {
        self.reduce(|a, b| if compare(&b, &a).is_ge() { b } else { a })
    }
    /// The first minimum by `compare`.
    #[inline(always)]
    fn min_by<F: FnMut(&Self::Item, &Self::Item) -> crate::cmp::Ordering>(
        self,
        mut compare: F,
    ) -> Option<Self::Item>
    where
        Self: Sized,
    {
        self.reduce(|a, b| if compare(&b, &a).is_lt() { b } else { a })
    }
    #[inline(always)]
    fn sum<S: Sum<Self::Item>>(self) -> S
    where
        Self: Sized,
    {
        S::sum(self)
    }
    #[inline(always)]
    fn product<P: Product<Self::Item>>(self) -> P
    where
        Self: Sized,
    {
        P::product(self)
    }
    #[inline(always)]
    fn collect<B: FromIterator<Self::Item>>(self) -> B
    where
        Self: Sized,
    {
        B::from_iter(self)
    }
    /// Splits pairs into two collections.
    #[inline(always)]
    fn unzip<A, B, FromA: Default + Extend<A>, FromB: Default + Extend<B>>(self) -> (FromA, FromB)
    where
        Self: Sized + Iterator<Item = (A, B)>,
    {
        let mut a = FromA::default();
        let mut b = FromB::default();
        self.for_each(|(x, y)| {
            a.extend(Some(x));
            b.extend(Some(y));
        });
        (a, b)
    }
    #[inline(always)]
    fn partition<B: Default + Extend<Self::Item>, F: FnMut(&Self::Item) -> bool>(
        self,
        mut f: F,
    ) -> (B, B)
    where
        Self: Sized,
    {
        let mut left = B::default();
        let mut right = B::default();
        self.for_each(|x| {
            if f(&x) {
                left.extend(Some(x))
            } else {
                right.extend(Some(x))
            }
        });
        (left, right)
    }
    /// Lexicographic order of the two sequences (a prefix sorts first).
    #[inline]
    fn cmp<I: IntoIterator<Item = Self::Item>>(self, other: I) -> crate::cmp::Ordering
    where
        Self: Sized,
        Self::Item: Ord,
    {
        use crate::cmp::Ordering;
        let mut other = other.into_iter();
        let mut this = self;
        loop {
            match (this.next(), other.next()) {
                (None, None) => return Ordering::Equal,
                (None, Some(_)) => return Ordering::Less,
                (Some(_), None) => return Ordering::Greater,
                (Some(a), Some(b)) => match a.cmp(&b) {
                    Ordering::Equal => {}
                    o => return o,
                },
            }
        }
    }
    #[inline(always)]
    fn eq<I: IntoIterator>(self, other: I) -> bool
    where
        Self: Sized,
        Self::Item: PartialEq<I::Item>,
    {
        let mut other = other.into_iter();
        let mut this = self;
        loop {
            match (this.next(), other.next()) {
                (None, None) => return true,
                (Some(a), Some(b)) if a == b => {}
                _ => return false,
            }
        }
    }
    #[inline(always)]
    fn by_ref(&mut self) -> &mut Self
    where
        Self: Sized,
    {
        self
    }

    // ---- adapters

    #[inline(always)]
    fn map<B, F: FnMut(Self::Item) -> B>(self, f: F) -> Map<Self, F>
    where
        Self: Sized,
    {
        Map { iter: self, f }
    }
    #[inline(always)]
    fn filter<P: FnMut(&Self::Item) -> bool>(self, predicate: P) -> Filter<Self, P>
    where
        Self: Sized,
    {
        Filter {
            iter: self,
            predicate,
        }
    }
    #[inline(always)]
    fn filter_map<B, F: FnMut(Self::Item) -> Option<B>>(self, f: F) -> FilterMap<Self, F>
    where
        Self: Sized,
    {
        FilterMap { iter: self, f }
    }
    #[inline(always)]
    fn enumerate(self) -> Enumerate<Self>
    where
        Self: Sized,
    {
        Enumerate {
            iter: self,
            count: 0,
        }
    }
    #[inline(always)]
    fn zip<U: IntoIterator>(self, other: U) -> Zip<Self, U::IntoIter>
    where
        Self: Sized,
    {
        Zip {
            a: self,
            b: other.into_iter(),
        }
    }
    #[inline(always)]
    fn chain<U: IntoIterator<Item = Self::Item>>(self, other: U) -> Chain<Self, U::IntoIter>
    where
        Self: Sized,
    {
        Chain {
            a: Some(self),
            b: Some(other.into_iter()),
        }
    }
    #[inline(always)]
    fn rev(self) -> Rev<Self>
    where
        Self: Sized + DoubleEndedIterator,
    {
        Rev { iter: self }
    }
    #[inline(always)]
    fn take(self, n: usize) -> Take<Self>
    where
        Self: Sized,
    {
        Take { iter: self, n }
    }
    #[inline(always)]
    fn skip(self, n: usize) -> Skip<Self>
    where
        Self: Sized,
    {
        Skip { iter: self, n }
    }
    /// Every `step`-th item, starting with the first (`step > 0`).
    #[inline(always)]
    fn step_by(self, step: usize) -> StepBy<Self>
    where
        Self: Sized,
    {
        StepBy {
            iter: self,
            step_minus_one: step - 1,
            first_take: true,
        }
    }
    #[inline(always)]
    fn take_while<P: FnMut(&Self::Item) -> bool>(self, predicate: P) -> TakeWhile<Self, P>
    where
        Self: Sized,
    {
        TakeWhile {
            iter: self,
            flag: false,
            predicate,
        }
    }
    #[inline(always)]
    fn map_while<B, P: FnMut(Self::Item) -> Option<B>>(self, predicate: P) -> MapWhile<Self, P>
    where
        Self: Sized,
    {
        MapWhile {
            iter: self,
            predicate,
        }
    }
    #[inline(always)]
    fn peekable(self) -> Peekable<Self>
    where
        Self: Sized,
    {
        Peekable {
            iter: self,
            peeked: None,
        }
    }
    #[inline(always)]
    fn inspect<F: FnMut(&Self::Item)>(self, f: F) -> Inspect<Self, F>
    where
        Self: Sized,
    {
        Inspect { iter: self, f }
    }
    #[inline(always)]
    fn scan<St, B, F: FnMut(&mut St, Self::Item) -> Option<B>>(
        self,
        initial_state: St,
        f: F,
    ) -> Scan<Self, St, F>
    where
        Self: Sized,
    {
        Scan {
            iter: self,
            f,
            state: initial_state,
        }
    }
    #[inline(always)]
    fn flat_map<U: IntoIterator, F: FnMut(Self::Item) -> U>(self, f: F) -> FlatMap<Self, U, F>
    where
        Self: Sized,
    {
        FlatMap {
            iter: self,
            f,
            front: None,
            back: None,
        }
    }
    #[inline(always)]
    fn flatten(self) -> Flatten<Self>
    where
        Self: Sized,
        Self::Item: IntoIterator,
    {
        Flatten {
            iter: self,
            front: None,
            back: None,
        }
    }
    #[inline(always)]
    fn copied<'a, T: 'a + Copy>(self) -> Copied<Self>
    where
        Self: Sized + Iterator<Item = &'a T>,
    {
        Copied { iter: self }
    }
    #[inline(always)]
    fn cloned<'a, T: 'a + Clone>(self) -> Cloned<Self>
    where
        Self: Sized + Iterator<Item = &'a T>,
    {
        Cloned { iter: self }
    }
}

impl<I: Iterator + ?Sized> Iterator for &mut I {
    type Item = I::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<I::Item> {
        (**self).next()
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (**self).size_hint()
    }
}

/// Iterates from both ends.
pub trait DoubleEndedIterator: Iterator {
    fn next_back(&mut self) -> Option<Self::Item>;
    #[inline]
    fn nth_back(&mut self, mut n: usize) -> Option<Self::Item> {
        while n > 0 {
            self.next_back()?;
            n -= 1;
        }
        self.next_back()
    }
    #[inline(always)]
    fn rfold<B, F: FnMut(B, Self::Item) -> B>(mut self, init: B, mut f: F) -> B
    where
        Self: Sized,
    {
        let mut acc = init;
        while let Some(x) = self.next_back() {
            acc = f(acc, x);
        }
        acc
    }
    #[inline(always)]
    fn rfind<P: FnMut(&Self::Item) -> bool>(&mut self, mut predicate: P) -> Option<Self::Item>
    where
        Self: Sized,
    {
        while let Some(x) = self.next_back() {
            if predicate(&x) {
                return Some(x);
            }
        }
        None
    }
}
impl<I: DoubleEndedIterator + ?Sized> DoubleEndedIterator for &mut I {
    #[inline(always)]
    fn next_back(&mut self) -> Option<I::Item> {
        (**self).next_back()
    }
}

/// Knows its exact remaining length.
pub trait ExactSizeIterator: Iterator {
    #[inline(always)]
    fn len(&self) -> usize {
        self.size_hint().0
    }
    #[inline(always)]
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
impl<I: ExactSizeIterator + ?Sized> ExactSizeIterator for &mut I {}

/// Iterators that keep returning `None` once done.
pub trait FusedIterator: Iterator {}

// ---------------------------------------------------------------- adapters

#[derive(Clone)]
pub struct Map<I, F> {
    iter: I,
    f: F,
}
impl<B, I: Iterator, F: FnMut(I::Item) -> B> Iterator for Map<I, F> {
    type Item = B;
    #[inline(always)]
    fn next(&mut self) -> Option<B> {
        match self.iter.next() {
            Some(x) => Some((self.f)(x)),
            None => None,
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
    #[inline(always)]
    fn fold<Acc, G: FnMut(Acc, B) -> Acc>(self, init: Acc, mut g: G) -> Acc {
        let mut f = self.f;
        self.iter.fold(init, move |acc, x| g(acc, f(x)))
    }
}
impl<B, I: DoubleEndedIterator, F: FnMut(I::Item) -> B> DoubleEndedIterator for Map<I, F> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<B> {
        match self.iter.next_back() {
            Some(x) => Some((self.f)(x)),
            None => None,
        }
    }
}
impl<B, I: ExactSizeIterator, F: FnMut(I::Item) -> B> ExactSizeIterator for Map<I, F> {}

#[derive(Clone)]
pub struct Filter<I, P> {
    iter: I,
    predicate: P,
}
impl<I: Iterator, P: FnMut(&I::Item) -> bool> Iterator for Filter<I, P> {
    type Item = I::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<I::Item> {
        self.iter.find(&mut self.predicate)
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, self.iter.size_hint().1)
    }
    #[inline(always)]
    fn fold<Acc, G: FnMut(Acc, I::Item) -> Acc>(self, init: Acc, mut g: G) -> Acc {
        let mut p = self.predicate;
        self.iter
            .fold(init, move |acc, x| if p(&x) { g(acc, x) } else { acc })
    }
    /// Branch-free count: adds the predicate as 0/1.
    #[inline(always)]
    fn count(self) -> usize {
        let mut p = self.predicate;
        self.iter.fold(0, move |n, x| n + p(&x) as usize)
    }
}
impl<I: DoubleEndedIterator, P: FnMut(&I::Item) -> bool> DoubleEndedIterator for Filter<I, P> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<I::Item> {
        self.iter.rfind(&mut self.predicate)
    }
}

#[derive(Clone)]
pub struct FilterMap<I, F> {
    iter: I,
    f: F,
}
impl<B, I: Iterator, F: FnMut(I::Item) -> Option<B>> Iterator for FilterMap<I, F> {
    type Item = B;
    #[inline(always)]
    fn next(&mut self) -> Option<B> {
        self.iter.find_map(&mut self.f)
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, self.iter.size_hint().1)
    }
    #[inline(always)]
    fn fold<Acc, G: FnMut(Acc, B) -> Acc>(self, init: Acc, mut g: G) -> Acc {
        let mut f = self.f;
        self.iter.fold(init, move |acc, x| match f(x) {
            Some(b) => g(acc, b),
            None => acc,
        })
    }
}
impl<B, I: DoubleEndedIterator, F: FnMut(I::Item) -> Option<B>> DoubleEndedIterator
    for FilterMap<I, F>
{
    #[inline(always)]
    fn next_back(&mut self) -> Option<B> {
        while let Some(x) = self.iter.next_back() {
            if let Some(b) = (self.f)(x) {
                return Some(b);
            }
        }
        None
    }
}

#[derive(Clone)]
pub struct Enumerate<I> {
    iter: I,
    count: usize,
}
impl<I: Iterator> Iterator for Enumerate<I> {
    type Item = (usize, I::Item);
    #[inline(always)]
    fn next(&mut self) -> Option<(usize, I::Item)> {
        let a = self.iter.next()?;
        let i = self.count;
        self.count += 1;
        Some((i, a))
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
    #[inline(always)]
    fn nth(&mut self, n: usize) -> Option<(usize, I::Item)> {
        let a = self.iter.nth(n)?;
        let i = self.count + n;
        self.count = i + 1;
        Some((i, a))
    }
    #[inline(always)]
    fn fold<Acc, G: FnMut(Acc, (usize, I::Item)) -> Acc>(self, init: Acc, mut g: G) -> Acc {
        let mut count = self.count;
        self.iter.fold(init, move |acc, x| {
            let r = g(acc, (count, x));
            count += 1;
            r
        })
    }
}
impl<I: ExactSizeIterator + DoubleEndedIterator> DoubleEndedIterator for Enumerate<I> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<(usize, I::Item)> {
        let a = self.iter.next_back()?;
        let len = self.iter.len();
        Some((self.count + len, a))
    }
}
impl<I: ExactSizeIterator> ExactSizeIterator for Enumerate<I> {}

#[derive(Clone)]
pub struct Zip<A, B> {
    a: A,
    b: B,
}
impl<A: Iterator, B: Iterator> Iterator for Zip<A, B> {
    type Item = (A::Item, B::Item);
    #[inline(always)]
    fn next(&mut self) -> Option<(A::Item, B::Item)> {
        let x = self.a.next()?;
        let y = self.b.next()?;
        Some((x, y))
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let (al, ah) = self.a.size_hint();
        let (bl, bh) = self.b.size_hint();
        let lo = if al < bl { al } else { bl };
        let hi = match (ah, bh) {
            (Some(x), Some(y)) => Some(if x < y { x } else { y }),
            (Some(x), None) | (None, Some(x)) => Some(x),
            (None, None) => None,
        };
        (lo, hi)
    }
}
impl<A: DoubleEndedIterator + ExactSizeIterator, B: DoubleEndedIterator + ExactSizeIterator>
    DoubleEndedIterator for Zip<A, B>
{
    #[inline(always)]
    fn next_back(&mut self) -> Option<(A::Item, B::Item)> {
        let (la, lb) = (self.a.len(), self.b.len());
        let mut i = la;
        while i > lb {
            self.a.next_back();
            i -= 1;
        }
        let mut j = lb;
        while j > la {
            self.b.next_back();
            j -= 1;
        }
        let x = self.a.next_back()?;
        let y = self.b.next_back()?;
        Some((x, y))
    }
}
impl<A: ExactSizeIterator, B: ExactSizeIterator> ExactSizeIterator for Zip<A, B> {}
/// `zip(a, b)`.
#[inline(always)]
pub fn zip<A: IntoIterator, B: IntoIterator>(a: A, b: B) -> Zip<A::IntoIter, B::IntoIter> {
    Zip {
        a: a.into_iter(),
        b: b.into_iter(),
    }
}

#[derive(Clone)]
pub struct Chain<A, B> {
    a: Option<A>,
    b: Option<B>,
}
impl<A: Iterator, B: Iterator<Item = A::Item>> Iterator for Chain<A, B> {
    type Item = A::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<A::Item> {
        if let Some(a) = &mut self.a {
            match a.next() {
                None => self.a = None,
                item => return item,
            }
        }
        match &mut self.b {
            Some(b) => b.next(),
            None => None,
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let (al, ah) = match &self.a {
            Some(a) => a.size_hint(),
            None => (0, Some(0)),
        };
        let (bl, bh) = match &self.b {
            Some(b) => b.size_hint(),
            None => (0, Some(0)),
        };
        let hi = match (ah, bh) {
            (Some(x), Some(y)) => x.checked_add(y),
            _ => None,
        };
        (al.saturating_add(bl), hi)
    }
    #[inline(always)]
    fn fold<Acc, F: FnMut(Acc, A::Item) -> Acc>(self, init: Acc, mut f: F) -> Acc {
        let mut acc = init;
        if let Some(a) = self.a {
            acc = a.fold(acc, &mut f);
        }
        if let Some(b) = self.b {
            acc = b.fold(acc, f);
        }
        acc
    }
}
impl<A: DoubleEndedIterator, B: DoubleEndedIterator<Item = A::Item>> DoubleEndedIterator
    for Chain<A, B>
{
    #[inline(always)]
    fn next_back(&mut self) -> Option<A::Item> {
        if let Some(b) = &mut self.b {
            match b.next_back() {
                None => self.b = None,
                item => return item,
            }
        }
        match &mut self.a {
            Some(a) => a.next_back(),
            None => None,
        }
    }
}

#[derive(Clone)]
pub struct Rev<I> {
    iter: I,
}
impl<I: DoubleEndedIterator> Iterator for Rev<I> {
    type Item = I::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<I::Item> {
        self.iter.next_back()
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
    #[inline(always)]
    fn nth(&mut self, n: usize) -> Option<I::Item> {
        self.iter.nth_back(n)
    }
    #[inline(always)]
    fn fold<Acc, F: FnMut(Acc, I::Item) -> Acc>(self, init: Acc, f: F) -> Acc {
        self.iter.rfold(init, f)
    }
}
impl<I: DoubleEndedIterator> DoubleEndedIterator for Rev<I> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<I::Item> {
        self.iter.next()
    }
}
impl<I: DoubleEndedIterator + ExactSizeIterator> ExactSizeIterator for Rev<I> {}

#[derive(Clone)]
pub struct Take<I> {
    iter: I,
    n: usize,
}
impl<I: Iterator> Iterator for Take<I> {
    type Item = I::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<I::Item> {
        if self.n != 0 {
            self.n -= 1;
            self.iter.next()
        } else {
            None
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.n == 0 {
            return (0, Some(0));
        }
        let (lo, hi) = self.iter.size_hint();
        let lo = if lo < self.n { lo } else { self.n };
        let hi = match hi {
            Some(x) if x < self.n => Some(x),
            _ => Some(self.n),
        };
        (lo, hi)
    }
}
impl<I: ExactSizeIterator> ExactSizeIterator for Take<I> {}
impl<I: DoubleEndedIterator + ExactSizeIterator> DoubleEndedIterator for Take<I> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<I::Item> {
        if self.n == 0 {
            return None;
        }
        let len = self.iter.len();
        if len > self.n {
            let _ = self.iter.nth_back(len - self.n - 1);
        }
        self.n -= 1;
        self.iter.next_back()
    }
}

#[derive(Clone)]
pub struct Skip<I> {
    iter: I,
    n: usize,
}
impl<I: Iterator> Iterator for Skip<I> {
    type Item = I::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<I::Item> {
        if self.n > 0 {
            let n = crate::mem::replace(&mut self.n, 0);
            self.iter.nth(n)
        } else {
            self.iter.next()
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let (lo, hi) = self.iter.size_hint();
        (
            lo.saturating_sub(self.n),
            hi.map(|x| x.saturating_sub(self.n)),
        )
    }
}
impl<I: ExactSizeIterator> ExactSizeIterator for Skip<I> {}
impl<I: DoubleEndedIterator + ExactSizeIterator> DoubleEndedIterator for Skip<I> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<I::Item> {
        if self.len() > 0 {
            self.iter.next_back()
        } else {
            None
        }
    }
}

#[derive(Clone)]
pub struct StepBy<I> {
    iter: I,
    step_minus_one: usize,
    first_take: bool,
}
impl<I: Iterator> Iterator for StepBy<I> {
    type Item = I::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<I::Item> {
        if self.first_take {
            self.first_take = false;
            self.iter.next()
        } else {
            self.iter.nth(self.step_minus_one)
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let step = self.step_minus_one + 1;
        let (lo, hi) = self.iter.size_hint();
        if self.first_take {
            let f = |n: usize| if n == 0 { 0 } else { 1 + (n - 1) / step };
            (f(lo), hi.map(f))
        } else {
            (lo / step, hi.map(|n| n / step))
        }
    }
}

#[derive(Clone)]
pub struct TakeWhile<I, P> {
    iter: I,
    flag: bool,
    predicate: P,
}
impl<I: Iterator, P: FnMut(&I::Item) -> bool> Iterator for TakeWhile<I, P> {
    type Item = I::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<I::Item> {
        if self.flag {
            return None;
        }
        let x = self.iter.next()?;
        if (self.predicate)(&x) {
            Some(x)
        } else {
            self.flag = true;
            None
        }
    }
}
#[derive(Clone)]
pub struct MapWhile<I, P> {
    iter: I,
    predicate: P,
}
impl<B, I: Iterator, P: FnMut(I::Item) -> Option<B>> Iterator for MapWhile<I, P> {
    type Item = B;
    #[inline(always)]
    fn next(&mut self) -> Option<B> {
        let x = self.iter.next()?;
        (self.predicate)(x)
    }
}

#[derive(Clone)]
pub struct Peekable<I: Iterator> {
    iter: I,
    peeked: Option<Option<I::Item>>,
}
impl<I: Iterator> Iterator for Peekable<I> {
    type Item = I::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<I::Item> {
        match self.peeked.take() {
            Some(v) => v,
            None => self.iter.next(),
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let peek_len = match self.peeked {
            Some(None) => return (0, Some(0)),
            Some(Some(_)) => 1,
            None => 0,
        };
        let (lo, hi) = self.iter.size_hint();
        (
            lo.saturating_add(peek_len),
            hi.and_then(|x| x.checked_add(peek_len)),
        )
    }
}
impl<I: ExactSizeIterator> ExactSizeIterator for Peekable<I> {}
impl<I: Iterator> Peekable<I> {
    #[inline(always)]
    pub fn peek(&mut self) -> Option<&I::Item> {
        let iter = &mut self.iter;
        self.peeked.get_or_insert_with(|| iter.next()).as_ref()
    }
    /// The next item if it satisfies `func`.
    #[inline(always)]
    pub fn next_if(&mut self, func: impl FnOnce(&I::Item) -> bool) -> Option<I::Item> {
        match self.next() {
            Some(matched) if func(&matched) => Some(matched),
            other => {
                self.peeked = Some(other);
                None
            }
        }
    }
    #[inline(always)]
    pub fn next_if_eq<T: ?Sized>(&mut self, expected: &T) -> Option<I::Item>
    where
        I::Item: PartialEq<T>,
    {
        self.next_if(|next| next == expected)
    }
}

#[derive(Clone)]
pub struct Inspect<I, F> {
    iter: I,
    f: F,
}
impl<I: Iterator, F: FnMut(&I::Item)> Iterator for Inspect<I, F> {
    type Item = I::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<I::Item> {
        let x = self.iter.next()?;
        (self.f)(&x);
        Some(x)
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}

#[derive(Clone)]
pub struct Scan<I, St, F> {
    iter: I,
    f: F,
    state: St,
}
impl<B, I: Iterator, St, F: FnMut(&mut St, I::Item) -> Option<B>> Iterator for Scan<I, St, F> {
    type Item = B;
    #[inline(always)]
    fn next(&mut self) -> Option<B> {
        let a = self.iter.next()?;
        (self.f)(&mut self.state, a)
    }
}

pub struct FlatMap<I, U: IntoIterator, F> {
    iter: I,
    f: F,
    front: Option<U::IntoIter>,
    back: Option<U::IntoIter>,
}
impl<I: Clone, U: IntoIterator<IntoIter: Clone>, F: Clone> Clone for FlatMap<I, U, F> {
    #[inline(always)]
    fn clone(&self) -> Self {
        FlatMap {
            iter: self.iter.clone(),
            f: self.f.clone(),
            front: self.front.clone(),
            back: self.back.clone(),
        }
    }
}
impl<I: Iterator, U: IntoIterator, F: FnMut(I::Item) -> U> Iterator for FlatMap<I, U, F> {
    type Item = U::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<U::Item> {
        loop {
            if let Some(inner) = &mut self.front {
                match inner.next() {
                    None => self.front = None,
                    item => return item,
                }
            }
            match self.iter.next() {
                Some(x) => self.front = Some((self.f)(x).into_iter()),
                None => {
                    return match &mut self.back {
                        Some(b) => {
                            let r = b.next();
                            if r.is_none() {
                                self.back = None;
                            }
                            r
                        }
                        None => None,
                    };
                }
            }
        }
    }
    #[inline(always)]
    fn fold<Acc, G: FnMut(Acc, U::Item) -> Acc>(self, init: Acc, mut g: G) -> Acc {
        let mut acc = init;
        if let Some(front) = self.front {
            acc = front.fold(acc, &mut g);
        }
        let mut f = self.f;
        acc = self
            .iter
            .fold(acc, |acc, x| f(x).into_iter().fold(acc, &mut g));
        if let Some(back) = self.back {
            acc = back.fold(acc, &mut g);
        }
        acc
    }
}
impl<I: DoubleEndedIterator, U: IntoIterator<IntoIter: DoubleEndedIterator>, F: FnMut(I::Item) -> U>
    DoubleEndedIterator for FlatMap<I, U, F>
{
    #[inline(always)]
    fn next_back(&mut self) -> Option<U::Item> {
        loop {
            if let Some(inner) = &mut self.back {
                match inner.next_back() {
                    None => self.back = None,
                    item => return item,
                }
            }
            match self.iter.next_back() {
                Some(x) => self.back = Some((self.f)(x).into_iter()),
                None => {
                    return match &mut self.front {
                        Some(f) => {
                            let r = f.next_back();
                            if r.is_none() {
                                self.front = None;
                            }
                            r
                        }
                        None => None,
                    };
                }
            }
        }
    }
}

pub struct Flatten<I: Iterator<Item: IntoIterator>> {
    iter: I,
    front: Option<<I::Item as IntoIterator>::IntoIter>,
    back: Option<<I::Item as IntoIterator>::IntoIter>,
}
impl<I: Iterator<Item: IntoIterator<IntoIter: Clone>> + Clone> Clone for Flatten<I> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Flatten {
            iter: self.iter.clone(),
            front: self.front.clone(),
            back: self.back.clone(),
        }
    }
}
impl<I: Iterator<Item: IntoIterator>> Iterator for Flatten<I> {
    type Item = <I::Item as IntoIterator>::Item;
    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        loop {
            if let Some(inner) = &mut self.front {
                match inner.next() {
                    None => self.front = None,
                    item => return item,
                }
            }
            match self.iter.next() {
                Some(x) => self.front = Some(x.into_iter()),
                None => {
                    return match &mut self.back {
                        Some(b) => {
                            let r = b.next();
                            if r.is_none() {
                                self.back = None;
                            }
                            r
                        }
                        None => None,
                    };
                }
            }
        }
    }
}

#[derive(Clone)]
pub struct Copied<I> {
    iter: I,
}
impl<'a, T: 'a + Copy, I: Iterator<Item = &'a T>> Iterator for Copied<I> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        self.iter.next().copied()
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
    #[inline(always)]
    fn nth(&mut self, n: usize) -> Option<T> {
        self.iter.nth(n).copied()
    }
    #[inline(always)]
    fn fold<Acc, F: FnMut(Acc, T) -> Acc>(self, init: Acc, mut f: F) -> Acc {
        self.iter.fold(init, move |acc, &x| f(acc, x))
    }
}
impl<'a, T: 'a + Copy, I: DoubleEndedIterator<Item = &'a T>> DoubleEndedIterator for Copied<I> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<T> {
        self.iter.next_back().copied()
    }
}
impl<'a, T: 'a + Copy, I: ExactSizeIterator<Item = &'a T>> ExactSizeIterator for Copied<I> {}

#[derive(Clone)]
pub struct Cloned<I> {
    iter: I,
}
impl<'a, T: 'a + Clone, I: Iterator<Item = &'a T>> Iterator for Cloned<I> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        self.iter.next().cloned()
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.iter.size_hint()
    }
}
impl<'a, T: 'a + Clone, I: DoubleEndedIterator<Item = &'a T>> DoubleEndedIterator for Cloned<I> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<T> {
        self.iter.next_back().cloned()
    }
}
impl<'a, T: 'a + Clone, I: ExactSizeIterator<Item = &'a T>> ExactSizeIterator for Cloned<I> {}

// ---------------------------------------------------------------- collecting `Result` / `Option`

/// Yields the `Ok` values until the first `Err`, which it keeps (the adapter `collect::<Result<_, _>>` drives).
struct ResultShunt<'a, I, E> {
    iter: I,
    error: &'a mut Option<E>,
}
impl<T, E, I: Iterator<Item = Result<T, E>>> Iterator for ResultShunt<'_, I, E> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        match self.iter.next()? {
            Ok(v) => Some(v),
            Err(e) => {
                *self.error = Some(e);
                None
            }
        }
    }
}
/// The first `Err`, or every `Ok` collected.
impl<A, E, V: FromIterator<A>> FromIterator<Result<A, E>> for Result<V, E> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = Result<A, E>>>(iter: I) -> Result<V, E> {
        let mut error = None;
        let v = V::from_iter(ResultShunt {
            iter: iter.into_iter(),
            error: &mut error,
        });
        match error {
            Some(e) => Err(e),
            None => Ok(v),
        }
    }
}
/// `None` if any item is, else every value collected.
impl<A, V: FromIterator<A>> FromIterator<Option<A>> for Option<V> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = Option<A>>>(iter: I) -> Option<V> {
        let mut none = None;
        let v = V::from_iter(ResultShunt {
            iter: iter.into_iter().map(|o| o.ok_or(())),
            error: &mut none,
        });
        match none {
            Some(()) => None,
            None => Some(v),
        }
    }
}

// ---------------------------------------------------------------- sources

/// No items.
pub struct Empty<T>(crate::marker::PhantomData<T>);
impl<T> Iterator for Empty<T> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        None
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (0, Some(0))
    }
}
impl<T> DoubleEndedIterator for Empty<T> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<T> {
        None
    }
}
impl<T> ExactSizeIterator for Empty<T> {}
impl<T> Clone for Empty<T> {
    #[inline(always)]
    fn clone(&self) -> Self {
        Empty(crate::marker::PhantomData)
    }
}
#[inline(always)]
pub const fn empty<T>() -> Empty<T> {
    Empty(crate::marker::PhantomData)
}
/// One item.
#[derive(Clone)]
pub struct Once<T> {
    inner: Option<T>,
}
impl<T> Iterator for Once<T> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        self.inner.take()
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let n = self.inner.is_some() as usize;
        (n, Some(n))
    }
}
impl<T> DoubleEndedIterator for Once<T> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<T> {
        self.inner.take()
    }
}
impl<T> ExactSizeIterator for Once<T> {}
#[inline(always)]
pub fn once<T>(value: T) -> Once<T> {
    Once { inner: Some(value) }
}
/// The same item forever.
#[derive(Clone)]
pub struct Repeat<T> {
    element: T,
}
impl<T: Clone> Iterator for Repeat<T> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        Some(self.element.clone())
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (usize::MAX, None)
    }
}
impl<T: Clone> DoubleEndedIterator for Repeat<T> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<T> {
        Some(self.element.clone())
    }
}
#[inline(always)]
pub fn repeat<T: Clone>(elt: T) -> Repeat<T> {
    Repeat { element: elt }
}
/// The same item `count` times.
#[derive(Clone)]
pub struct RepeatN<T> {
    element: T,
    count: usize,
}
impl<T: Clone> Iterator for RepeatN<T> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        if self.count == 0 {
            return None;
        }
        self.count -= 1;
        Some(self.element.clone())
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.count, Some(self.count))
    }
}
impl<T: Clone> ExactSizeIterator for RepeatN<T> {}
#[inline(always)]
pub fn repeat_n<T: Clone>(element: T, count: usize) -> RepeatN<T> {
    RepeatN { element, count }
}
/// Items from a closure until it returns `None`.
#[derive(Clone)]
pub struct FromFn<F>(F);
impl<T, F: FnMut() -> Option<T>> Iterator for FromFn<F> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        (self.0)()
    }
}
#[inline(always)]
pub fn from_fn<T, F: FnMut() -> Option<T>>(f: F) -> FromFn<F> {
    FromFn(f)
}
/// `first`, then `succ` of each item until `None`.
#[derive(Clone)]
pub struct Successors<T, F> {
    next: Option<T>,
    succ: F,
}
impl<T, F: FnMut(&T) -> Option<T>> Iterator for Successors<T, F> {
    type Item = T;
    #[inline(always)]
    fn next(&mut self) -> Option<T> {
        let item = self.next.take()?;
        self.next = (self.succ)(&item);
        Some(item)
    }
}
#[inline(always)]
pub fn successors<T, F: FnMut(&T) -> Option<T>>(first: Option<T>, succ: F) -> Successors<T, F> {
    Successors { next: first, succ }
}

// ---------------------------------------------------------------- ranges

/// Types ranges can iterate (the integers and `char`).
pub trait Step: Clone + PartialOrd + Sized {
    /// `end - start` if it fits a `usize` (`start <= end`).
    fn steps_between(start: &Self, end: &Self) -> (usize, Option<usize>);
    fn forward(start: Self, count: usize) -> Self;
    fn backward(start: Self, count: usize) -> Self;
    /// # Safety
    /// No overflow.
    unsafe fn forward_unchecked(start: Self, count: usize) -> Self;
    /// # Safety
    /// No overflow.
    unsafe fn backward_unchecked(start: Self, count: usize) -> Self;
}
macro_rules! step_int {
    ($($t:ty => $u:ty),*) => {$(
        impl Step for $t {
            #[inline(always)]
            fn steps_between(start: &$t, end: &$t) -> (usize, Option<usize>) {
                if *start <= *end {
                    let n = (*end as $u).wrapping_sub(*start as $u) as usize;
                    (n, Some(n))
                } else {
                    (0, None)
                }
            }
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn forward(start: $t, count: usize) -> $t { start + count as $t }
            #[inline(always)]
            #[rustc_inherit_overflow_checks]
            fn backward(start: $t, count: usize) -> $t { start - count as $t }
            #[inline(always)]
            unsafe fn forward_unchecked(start: $t, count: usize) -> $t { start.wrapping_add(count as $t) }
            #[inline(always)]
            unsafe fn backward_unchecked(start: $t, count: usize) -> $t { start.wrapping_sub(count as $t) }
        }
    )*};
}
step_int!(u8 => u8, u16 => u16, u32 => u32, u64 => u64, usize => usize, i8 => u8, i16 => u16, i32 => u32,
    i64 => u64, isize => usize);
impl Step for char {
    #[inline(always)]
    fn steps_between(start: &char, end: &char) -> (usize, Option<usize>) {
        <u32 as Step>::steps_between(&(*start as u32), &(*end as u32))
    }
    #[inline(always)]
    fn forward(start: char, count: usize) -> char {
        // SAFETY: char ranges used here stay below the surrogates (ASCII and Latin-1).
        unsafe { char::from_u32_unchecked(start as u32 + count as u32) }
    }
    #[inline(always)]
    fn backward(start: char, count: usize) -> char {
        // SAFETY: as above.
        unsafe { char::from_u32_unchecked(start as u32 - count as u32) }
    }
    #[inline(always)]
    unsafe fn forward_unchecked(start: char, count: usize) -> char {
        Self::forward(start, count)
    }
    #[inline(always)]
    unsafe fn backward_unchecked(start: char, count: usize) -> char {
        Self::backward(start, count)
    }
}

impl<A: Step> Iterator for Range<A> {
    type Item = A;
    #[inline(always)]
    fn next(&mut self) -> Option<A> {
        if self.start < self.end {
            // SAFETY: `start < end`, so `start + 1` does not overflow.
            let n = unsafe { Step::forward_unchecked(self.start.clone(), 1) };
            Some(crate::mem::replace(&mut self.start, n))
        } else {
            None
        }
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.start < self.end {
            Step::steps_between(&self.start, &self.end)
        } else {
            (0, Some(0))
        }
    }
    #[inline(always)]
    fn nth(&mut self, n: usize) -> Option<A> {
        if let (_, Some(len)) = self.size_hint()
            && n < len
        {
            // SAFETY: `start + n < end`.
            let plus_n = unsafe { Step::forward_unchecked(self.start.clone(), n) };
            // SAFETY: `start + n + 1 <= end`.
            self.start = unsafe { Step::forward_unchecked(plus_n.clone(), 1) };
            return Some(plus_n);
        }
        self.start = self.end.clone();
        None
    }
    #[inline(always)]
    fn last(mut self) -> Option<A> {
        self.next_back()
    }
    #[inline(always)]
    fn min(mut self) -> Option<A>
    where
        A: Ord,
    {
        self.next()
    }
    #[inline(always)]
    fn max(mut self) -> Option<A>
    where
        A: Ord,
    {
        self.next_back()
    }
}
impl<A: Step> DoubleEndedIterator for Range<A> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<A> {
        if self.start < self.end {
            // SAFETY: `end > start`, so `end - 1` does not underflow.
            self.end = unsafe { Step::backward_unchecked(self.end.clone(), 1) };
            Some(self.end.clone())
        } else {
            None
        }
    }
}
impl<A: Step> ExactSizeIterator for Range<A> {}
impl<A: Step> Iterator for RangeFrom<A> {
    type Item = A;
    #[inline(always)]
    fn next(&mut self) -> Option<A> {
        let n = Step::forward(self.start.clone(), 1);
        Some(crate::mem::replace(&mut self.start, n))
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        (usize::MAX, None)
    }
    #[inline(always)]
    fn nth(&mut self, n: usize) -> Option<A> {
        let plus_n = Step::forward(self.start.clone(), n);
        self.start = Step::forward(plus_n.clone(), 1);
        Some(plus_n)
    }
}
impl<A: Step> Iterator for RangeInclusive<A> {
    type Item = A;
    #[inline(always)]
    fn next(&mut self) -> Option<A> {
        if self.exhausted || !(self.start <= self.end) {
            return None;
        }
        Some(if self.start < self.end {
            // SAFETY: `start < end`.
            let n = unsafe { Step::forward_unchecked(self.start.clone(), 1) };
            crate::mem::replace(&mut self.start, n)
        } else {
            self.exhausted = true;
            self.start.clone()
        })
    }
    #[inline(always)]
    fn size_hint(&self) -> (usize, Option<usize>) {
        if self.exhausted || !(self.start <= self.end) {
            return (0, Some(0));
        }
        let (lo, hi) = Step::steps_between(&self.start, &self.end);
        (lo.saturating_add(1), hi.and_then(|s| s.checked_add(1)))
    }
    #[inline(always)]
    fn fold<B, F: FnMut(B, A) -> B>(mut self, init: B, mut f: F) -> B {
        if self.exhausted || !(self.start <= self.end) {
            return init;
        }
        let mut acc = init;
        while self.start < self.end {
            // SAFETY: `start < end`.
            let n = unsafe { Step::forward_unchecked(self.start.clone(), 1) };
            acc = f(acc, crate::mem::replace(&mut self.start, n));
        }
        f(acc, self.start)
    }
}
impl<A: Step> DoubleEndedIterator for RangeInclusive<A> {
    #[inline(always)]
    fn next_back(&mut self) -> Option<A> {
        if self.exhausted || !(self.start <= self.end) {
            return None;
        }
        Some(if self.start < self.end {
            // SAFETY: `end > start`.
            let n = unsafe { Step::backward_unchecked(self.end.clone(), 1) };
            crate::mem::replace(&mut self.end, n)
        } else {
            self.exhausted = true;
            self.end.clone()
        })
    }
}
impl ExactSizeIterator for RangeInclusive<u8> {}
impl ExactSizeIterator for RangeInclusive<u16> {}
impl ExactSizeIterator for RangeInclusive<i8> {}
impl ExactSizeIterator for RangeInclusive<i16> {}
