//! `Layout`: a size and a power-of-two alignment (the heap is `anvil_platform::heap`).

/// A size and alignment. Invariants: `align` is a power of two; `size` rounded up to `align` fits an `isize`.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct Layout {
    size: usize,
    align: usize,
}

/// `size` / `align` broke the invariants.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct LayoutError;

impl Layout {
    /// `None` unless `align` is a power of two and `size` rounded up to it fits an `isize`.
    #[inline(always)]
    pub const fn from_size_align(size: usize, align: usize) -> Result<Layout, LayoutError> {
        if !align.is_power_of_two() || size > isize::MAX as usize - (align - 1) {
            return Err(LayoutError);
        }
        Ok(Layout { size, align })
    }
    /// # Safety
    /// The invariants hold.
    #[inline(always)]
    pub const unsafe fn from_size_align_unchecked(size: usize, align: usize) -> Layout {
        Layout { size, align }
    }
    #[inline(always)]
    pub const fn new<T>() -> Layout {
        Layout {
            size: crate::mem::size_of::<T>(),
            align: crate::mem::align_of::<T>(),
        }
    }
    /// `n` elements of `T`; `Err` on overflow.
    #[inline(always)]
    pub const fn array<T>(n: usize) -> Result<Layout, LayoutError> {
        let (size, align) = (crate::mem::size_of::<T>(), crate::mem::align_of::<T>());
        match size.checked_mul(n) {
            Some(bytes) if bytes <= isize::MAX as usize - (align - 1) => {
                Ok(Layout { size: bytes, align })
            }
            _ => Err(LayoutError),
        }
    }
    #[inline(always)]
    pub const fn size(&self) -> usize {
        self.size
    }
    #[inline(always)]
    pub const fn align(&self) -> usize {
        self.align
    }
    /// `n` copies back to back without padding between them; `Err` on overflow.
    #[inline(always)]
    pub const fn repeat_packed(&self, n: usize) -> Result<Layout, LayoutError> {
        match self.size.checked_mul(n) {
            Some(size) => Layout::from_size_align(size, self.align),
            None => Err(LayoutError),
        }
    }
    /// The size rounded up to the alignment.
    #[inline(always)]
    pub const fn pad_to_align(&self) -> Layout {
        Layout {
            size: (self.size + self.align - 1) & !(self.align - 1),
            align: self.align,
        }
    }
}
