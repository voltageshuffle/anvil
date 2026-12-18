//! A growable set of small integers, stored as blocks of four `u64` words (256 bits).
//!
//! Every operation works a block at a time: a block is one vector register, the queries (`is_disjoint`,
//! `is_subset`, `is_clear`, `==`) leave at the first block that decides them, and no loop has a scalar remainder.
//! Bits past the last block are zero: sets of different lengths compare and combine as if the shorter one were
//! padded with zero blocks. The set is sized in whole blocks, so it suits sets of up to a few thousand bits
//! (component ids, archetype ids, system indices); the `*_in_range` accessors skip the bounds check for callers
//! that sized the set with [`BitSet::with_bits`] and never leave that size.

use anvil_platform::vec::Vec;

/// Four words, aligned to a vector register so a block never straddles a cache line.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(C, align(32))]
struct Block([u64; 4]);

const ZERO: Block = Block([0; 4]);

const BLOCK_BITS: usize = 256;

#[derive(Default)]
pub(crate) struct BitSet {
    blocks: Vec<Block>,
}

impl Clone for BitSet {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            blocks: self.blocks.clone(),
        }
    }

    #[inline]
    fn clone_from(&mut self, source: &Self) {
        self.blocks.clone_from(&source.blocks);
    }
}

#[inline(always)]
const fn word_of(bit: usize) -> usize {
    bit / 64
}

#[inline(always)]
const fn mask_of(bit: usize) -> u64 {
    1 << (bit % 64)
}

impl BitSet {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self { blocks: Vec::new() }
    }

    /// A set of zeros that holds bits `0..bits` without growing.
    pub(crate) fn with_bits(bits: usize) -> Self {
        Self {
            blocks: anvil_platform::vec![ZERO; bits.div_ceil(BLOCK_BITS)],
        }
    }

    /// The words, bit `i` being bit `i % 64` of word `i / 64`.
    #[inline]
    pub(crate) fn words_mut(&mut self) -> &mut [u64] {
        // SAFETY: a block is exactly four `u64` words with no padding.
        unsafe {
            core::slice::from_raw_parts_mut(self.blocks.as_mut_ptr().cast(), self.blocks.len() * 4)
        }
    }

    #[inline(always)]
    fn words(&self) -> &[u64] {
        // SAFETY: a block is exactly four `u64` words with no padding.
        unsafe { core::slice::from_raw_parts(self.blocks.as_ptr().cast(), self.blocks.len() * 4) }
    }

    #[inline]
    pub(crate) fn contains(&self, bit: usize) -> bool {
        if bit >= self.blocks.len() * BLOCK_BITS {
            return false;
        }
        // SAFETY: the word is inside block `bit / 256`, which exists (checked above).
        unsafe { *self.blocks.as_ptr().cast::<u64>().add(word_of(bit)) & mask_of(bit) != 0 }
    }

    /// `contains` for a `bit` inside the set's size.
    #[inline(always)]
    pub(crate) fn contains_in_range(&self, bit: usize) -> bool {
        debug_assert!(word_of(bit) < self.words().len());
        // SAFETY: the caller keeps `bit` inside the size given at construction.
        unsafe { *self.words().get_unchecked(word_of(bit)) & mask_of(bit) != 0 }
    }

    /// Inserts `bit`, growing the set to hold it.
    #[inline]
    pub(crate) fn insert(&mut self, bit: usize) {
        let block = bit / BLOCK_BITS;
        if block >= self.blocks.len() {
            self.grow(block + 1);
        }
        // SAFETY: just grown to hold `block`.
        unsafe { self.blocks.get_unchecked_mut(block).0[(bit / 64) % 4] |= mask_of(bit) };
    }

    /// Inserts `bit`, growing the set to hold it; returns whether it was already set.
    #[inline]
    pub(crate) fn put(&mut self, bit: usize) -> bool {
        let block = bit / BLOCK_BITS;
        if block >= self.blocks.len() {
            self.grow(block + 1);
        }
        // SAFETY: just grown to hold `block`.
        let word = unsafe { &mut self.blocks.get_unchecked_mut(block).0[(bit / 64) % 4] };
        let was = *word & mask_of(bit) != 0;
        *word |= mask_of(bit);
        was
    }

    /// Sets `bit` to `on` for a `bit` inside the set's size.
    #[inline(always)]
    pub(crate) fn set_in_range(&mut self, bit: usize, on: bool) {
        debug_assert!(word_of(bit) < self.words().len());
        // SAFETY: the caller keeps `bit` inside the size given at construction.
        let word = unsafe { self.words_mut().get_unchecked_mut(word_of(bit)) };
        *word = (*word & !mask_of(bit)) | (u64::from(on) << (bit % 64));
    }

    /// Grows the set to hold bits `0..bits`, so the `*_in_range` accessors accept them.
    #[inline]
    pub(crate) fn reserve_bits(&mut self, bits: usize) {
        let blocks = bits.div_ceil(BLOCK_BITS);
        if blocks > self.blocks.len() {
            self.grow(blocks);
        }
    }

    /// Extends with zero blocks to `len` blocks.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, len: usize) {
        self.blocks.resize(len, ZERO);
    }

    /// Removes `bit` if present.
    #[inline]
    pub(crate) fn remove(&mut self, bit: usize) {
        if let Some(block) = self.blocks.get_mut(bit / BLOCK_BITS) {
            block.0[(bit / 64) % 4] &= !mask_of(bit);
        }
    }

    /// Zeroes every bit, keeping the size.
    #[inline]
    pub(crate) fn clear(&mut self) {
        self.blocks.fill(ZERO);
    }

    #[inline]
    pub(crate) fn is_clear(&self) -> bool {
        !any_nonzero(&self.blocks, |block| block)
    }

    #[inline]
    pub(crate) fn is_disjoint(&self, other: &Self) -> bool {
        !any_pair_nonzero(&self.blocks, &other.blocks, |a, b| a & b)
    }

    #[inline]
    pub(crate) fn is_subset(&self, other: &Self) -> bool {
        let common = self.blocks.len().min(other.blocks.len());
        // The blocks of `self` past `other` must be zero.
        !any_pair_nonzero(&self.blocks, &other.blocks, |a, b| a & !b)
            && !any_nonzero(&self.blocks[common..], |block| block)
    }

    #[inline]
    pub(crate) fn union_with(&mut self, other: &Self) {
        if other.blocks.len() > self.blocks.len() {
            self.grow(other.blocks.len());
        }
        zip_apply(&mut self.blocks, &other.blocks, |a, b| a | b);
    }

    #[inline]
    pub(crate) fn intersect_with(&mut self, other: &Self) {
        let common = self.blocks.len().min(other.blocks.len());
        zip_apply(&mut self.blocks, &other.blocks, |a, b| a & b);
        self.blocks[common..].fill(ZERO);
    }

    #[inline]
    pub(crate) fn difference_with(&mut self, other: &Self) {
        zip_apply(&mut self.blocks, &other.blocks, |a, b| a & !b);
    }

    /// `self = other \ self`.
    #[inline]
    pub(crate) fn difference_from(&mut self, other: &Self) {
        self.blocks.resize(other.blocks.len(), ZERO);
        zip_apply(&mut self.blocks, &other.blocks, |a, b| b & !a);
    }

    /// The set bits in ascending order.
    #[inline]
    pub(crate) fn ones(&self) -> Ones<'_> {
        Ones::new(self.words())
    }
}

impl PartialEq for BitSet {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        if self.blocks.len() == other.blocks.len() {
            return blocks_eq(&self.blocks, &other.blocks);
        }
        eq_padded(&self.blocks, &other.blocks)
    }
}

/// Equality of two sets of different sizes: the longer one must be zero past the shorter.
#[cold]
#[inline(never)]
fn eq_padded(a: &[Block], b: &[Block]) -> bool {
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let (head, tail) = long.split_at(short.len());
    blocks_eq(short, head) && !any_nonzero(tail, |block| block)
}

impl Eq for BitSet {}

/// Applies `f` to the four lanes of two blocks.
#[inline(always)]
fn lanes(a: &Block, b: &Block, f: impl Fn(u64, u64) -> u64) -> Block {
    Block([
        f(a.0[0], b.0[0]),
        f(a.0[1], b.0[1]),
        f(a.0[2], b.0[2]),
        f(a.0[3], b.0[3]),
    ])
}

/// Whether any lane of `f(block)` is nonzero.
#[inline(always)]
fn any_nonzero(blocks: &[Block], f: impl Fn(Block) -> Block) -> bool {
    blocks.iter().any(|&block| {
        let [a, b, c, d] = f(block).0;
        a | b | c | d != 0
    })
}

/// Whether any lane of `f(a, b)` is nonzero, over the shorter of the two slices. A set of one block (the answer
/// is rarely predictable) takes no branch; longer sets leave at the first deciding block.
#[inline(always)]
fn any_pair_nonzero(a: &[Block], b: &[Block], f: impl Fn(u64, u64) -> u64) -> bool {
    let len = a.len().min(b.len());
    if len == 0 {
        return false;
    }
    let (a, b) = (a.as_ptr(), b.as_ptr());
    // SAFETY: `len >= 1` blocks are readable from both pointers.
    let [x, y, z, w] = lanes(unsafe { &*a }, unsafe { &*b }, &f).0;
    if len == 1 {
        return x | y | z | w != 0;
    }
    if x | y | z | w != 0 {
        return true;
    }
    let mut i = 1;
    while i < len {
        // SAFETY: `i < len` blocks are readable from both pointers.
        let [x, y, z, w] = lanes(unsafe { &*a.add(i) }, unsafe { &*b.add(i) }, &f).0;
        if x | y | z | w != 0 {
            return true;
        }
        i += 1;
    }
    false
}

/// Whether two slices of equal length are equal, leaving at the first differing block.
#[inline(always)]
fn blocks_eq(a: &[Block], b: &[Block]) -> bool {
    debug_assert!(a.len() == b.len());
    let mut i = 0;
    while i < a.len() {
        // SAFETY: `i < a.len() == b.len()`.
        if unsafe { a.get_unchecked(i) != b.get_unchecked(i) } {
            return false;
        }
        i += 1;
    }
    true
}

/// `a[i] = f(a[i], b[i])` over the shorter of the two slices.
#[inline(always)]
fn zip_apply(a: &mut [Block], b: &[Block], f: impl Fn(u64, u64) -> u64) {
    for (a, b) in a.iter_mut().zip(b) {
        *a = lanes(a, b, &f);
    }
}

/// Ascending iterator over the set bits.
pub struct Ones<'a> {
    words: core::slice::Iter<'a, u64>,
    word: u64,
    base: usize,
}

impl<'a> Ones<'a> {
    #[inline]
    fn new(words: &'a [u64]) -> Self {
        Self {
            words: words.iter(),
            word: 0,
            base: 0usize.wrapping_sub(64),
        }
    }
}

impl core::iter::FusedIterator for Ones<'_> {}

impl Iterator for Ones<'_> {
    type Item = usize;
    #[inline]
    fn next(&mut self) -> Option<usize> {
        while self.word == 0 {
            self.word = *self.words.next()?;
            self.base = self.base.wrapping_add(64);
        }
        let bit = self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        Some(self.base + bit)
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let c = self.word.count_ones() as usize;
        (c, Some(c + self.words.len() * 64))
    }
}
