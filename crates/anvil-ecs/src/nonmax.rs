//! `u32` that is never `u32::MAX`, so `Option<NonMaxU32>` is four bytes: [`TableRow`](crate::storage::TableRow),
//! [`ArchetypeRow`](crate::archetype::ArchetypeRow) and [`EntityIndex`](crate::entity::EntityIndex) hold one.

use anvil_platform::fmt::{Fmt, Sink};
use core::cmp::Ordering;
use core::num::NonZeroU32;

/// A `u32` below `u32::MAX`, stored bit-inverted in a [`NonZeroU32`] (so `Option` uses the zero niche). Orders and
/// formats by the value.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct NonMaxU32(NonZeroU32);

impl NonMaxU32 {
    /// `u32::MAX - 1`.
    pub const MAX: Self = Self(NonZeroU32::MIN);

    /// # Safety
    /// `value` must not be `u32::MAX`.
    #[inline(always)]
    pub const unsafe fn new_unchecked(value: u32) -> Self {
        debug_assert!(value != u32::MAX);
        // SAFETY: `!value` is zero only for `u32::MAX`.
        Self(unsafe { NonZeroU32::new_unchecked(!value) })
    }

    #[inline(always)]
    pub const fn get(self) -> u32 {
        !self.0.get()
    }
}

impl PartialOrd for NonMaxU32 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NonMaxU32 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        // The stored bits are inverted, so the order of the stored values is reversed.
        other.0.cmp(&self.0)
    }
}

impl Fmt for NonMaxU32 {
    fn fmt<S: Sink + ?Sized>(&self, f: &mut S) {
        self.get().fmt(f)
    }
}
