//! [`Duration`]: a span of time as one `u64` of nanoseconds.
//!
//! Deviations from `core` (by design, for speed):
//! - **One `u64` of nanoseconds** (8 bytes) instead of seconds plus sub-second nanoseconds (16 bytes): add, sub
//!   and compare are single integer instructions with no carry fix-up, and every `as_*` is one 64-bit division
//!   by a constant (a multiply), never `core`'s 128-bit `as_nanos` / `as_millis`. The range is about 584 years.
//! - **No overflow panics.** `+`, `-`, `*` and the `from_*` constructors assume the result fits (debug builds
//!   check, release wraps); spans that may go negative use [`Duration::saturating_sub`] or
//!   [`Duration::checked_sub`].
//! - **Float conversions are fast, not exact**: [`Duration::as_secs_f32`] is `ns as f32 * 1e-9` (within an ulp
//!   or two of `core`'s), [`Duration::from_secs_f32`] / [`Duration::from_secs_f64`] saturate like `as` (NaN and
//!   negatives give zero, huge values `u64::MAX` nanoseconds) instead of panicking.

use core::ops::{Add, AddAssign, Div, Mul, Sub, SubAssign};

const NANOS_PER_SEC: u64 = 1_000_000_000;
const NANOS_PER_MILLI: u64 = 1_000_000;
const NANOS_PER_MICRO: u64 = 1_000;

/// A span of time in nanoseconds (module doc).
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(transparent)]
pub struct Duration(u64);

impl Duration {
    pub const ZERO: Self = Self(0);

    #[inline(always)]
    pub const fn from_secs(secs: u64) -> Self {
        Self(secs * NANOS_PER_SEC)
    }
    #[inline(always)]
    pub const fn from_millis(millis: u64) -> Self {
        Self(millis * NANOS_PER_MILLI)
    }
    #[inline(always)]
    pub const fn from_micros(micros: u64) -> Self {
        Self(micros * NANOS_PER_MICRO)
    }
    #[inline(always)]
    pub const fn from_nanos(nanos: u64) -> Self {
        Self(nanos)
    }
    /// Saturating like `as`: NaN and negatives give zero.
    #[inline(always)]
    pub fn from_secs_f32(secs: f32) -> Self {
        Self((f64::from(secs) * NANOS_PER_SEC as f64) as u64)
    }
    /// Saturating like `as`: NaN and negatives give zero.
    #[inline(always)]
    pub fn from_secs_f64(secs: f64) -> Self {
        Self((secs * NANOS_PER_SEC as f64) as u64)
    }

    #[inline(always)]
    pub const fn is_zero(self) -> bool {
        self.0 == 0
    }
    /// Whole seconds.
    #[inline(always)]
    pub const fn as_secs(self) -> u64 {
        self.0 / NANOS_PER_SEC
    }
    /// Whole milliseconds.
    #[inline(always)]
    pub const fn as_millis(self) -> u64 {
        self.0 / NANOS_PER_MILLI
    }
    /// Milliseconds, rounded up.
    #[inline(always)]
    pub const fn as_millis_ceil(self) -> u64 {
        self.0.div_ceil(NANOS_PER_MILLI)
    }
    #[inline(always)]
    pub const fn as_nanos(self) -> u64 {
        self.0
    }
    /// The nanoseconds past the last whole second.
    #[inline(always)]
    pub const fn subsec_nanos(self) -> u32 {
        (self.0 % NANOS_PER_SEC) as u32
    }
    #[inline(always)]
    pub fn as_secs_f32(self) -> f32 {
        self.0 as f32 * 1e-9
    }
    #[inline(always)]
    pub fn as_secs_f64(self) -> f64 {
        self.0 as f64 * 1e-9
    }

    #[inline(always)]
    pub const fn checked_sub(self, rhs: Self) -> Option<Self> {
        match self.0.checked_sub(rhs.0) {
            Some(n) => Some(Self(n)),
            None => None,
        }
    }
    #[inline(always)]
    pub const fn saturating_sub(self, rhs: Self) -> Self {
        Self(self.0.saturating_sub(rhs.0))
    }
}

impl Add for Duration {
    type Output = Self;
    #[inline(always)]
    fn add(self, rhs: Self) -> Self {
        Self(self.0 + rhs.0)
    }
}
impl AddAssign for Duration {
    #[inline(always)]
    fn add_assign(&mut self, rhs: Self) {
        self.0 += rhs.0;
    }
}
impl Sub for Duration {
    type Output = Self;
    #[inline(always)]
    fn sub(self, rhs: Self) -> Self {
        Self(self.0 - rhs.0)
    }
}
impl SubAssign for Duration {
    #[inline(always)]
    fn sub_assign(&mut self, rhs: Self) {
        self.0 -= rhs.0;
    }
}
impl Mul<u32> for Duration {
    type Output = Self;
    #[inline(always)]
    fn mul(self, rhs: u32) -> Self {
        Self(self.0 * u64::from(rhs))
    }
}
impl Div<u32> for Duration {
    type Output = Self;
    #[inline(always)]
    fn div(self, rhs: u32) -> Self {
        Self(self.0 / u64::from(rhs))
    }
}
