//! The engine's hashers. Fixed seed, no randomisation (keys are trusted data), and no stability promise across
//! engine versions: nothing persists a hash except the mesh cache, which then rebuilds.
//!
//! - [`FixedState`] / [`FastHasher`], the general one. Integer and `bool` fields of a key (a struct, tuple or
//!   enum of small numbers) pack into one 128-bit buffer and cost a single folded multiply (the 128-bit product
//!   of two words, high half XOR low half) in `finish`; a key of one number is one multiply. Past one word both
//!   factors are keyed, so a zero field does not zero the product; whether a key needs that is known per key
//!   type (and per enum variant) at compile time, so every fixed-size key hashes straight-line. Byte strings take
//!   one multiply up to 16 bytes (two overlapping words for the tail), two independent ones up to 32, from 33 to
//!   96 bytes (asset names, resource paths) three overlapping 32-byte blocks through `crc32` and one multiply
//!   with no branch on the length, beyond that AES rounds on four lanes (16 bytes per `aesenc`); the length class
//!   is a run-time branch only for a key whose length varies (a fixed-size array's folds away), and the length is
//!   mixed in, so `str` keys need no terminator. The slice length prefix is dropped: element writes already depend
//!   on the length. `FixedState` has no data, so a map holding one pays nothing for it. Every output bit is well
//!   mixed: callers may take any bits (low bits for a slot index, high bits for a tag).
//! - [`NameState`] / [`NameHasher`], for name tables (`collections::NameMap`): `FastHasher`, except a byte string
//!   past 32 bytes hashes only its last 64 bytes and length, four two-step `crc32` chains and one multiply
//!   (`name`). Names differ near their end; keys that share their last 64 bytes and length collide.
//!
//! [`id_hash`] is the one-multiply hash of `collections::IdMap`'s integer keys; only its high bits are mixed.
//! [`NoOpHash`] passes a key that already is a good 64-bit hash (`TypeId`) straight through.

use core::hash::{BuildHasher, Hasher};

const K0: u64 = 0x243f_6a88_85a3_08d3;
const K1: u64 = 0x1319_8a2e_0370_7344;
const K2: u64 = 0xa409_3822_299f_31d0;
const K3: u64 = 0x082e_fa98_ec4e_6c89;
const K4: u64 = 0x4528_21e6_38d0_1377;
/// Odd multiplier with well-spread bits (2^64 / golden ratio, then odd): the one multiply of [`id_hash`].
const ID_K: u64 = 0x9e37_79b9_7f4a_7c15;

#[inline(always)]
fn fold(a: u64, b: u64) -> u64 {
    let p = (a as u128).wrapping_mul(b as u128);
    (p as u64) ^ ((p >> 64) as u64)
}

/// The hash of one integer key: a single multiply, high bits well mixed (a multiplicative hash: take the top bits,
/// never mask the low ones).
#[inline(always)]
pub const fn id_hash(x: u64) -> u64 {
    x.wrapping_mul(ID_K)
}

/// Hasher state for keys that write one `u64` that is already a high-quality hash ([module](self)).
#[derive(Clone, Copy, Default)]
pub struct NoOpHash;

impl BuildHasher for NoOpHash {
    type Hasher = NoOpHasher;
    #[inline(always)]
    fn build_hasher(&self) -> NoOpHasher {
        NoOpHasher(0)
    }
}

/// The hasher of [`NoOpHash`]: `finish` returns the last `u64` written. Keys write exactly one `u64`.
pub struct NoOpHasher(u64);

impl Hasher for NoOpHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, _: &[u8]) {
        debug_assert!(false);
    }

    #[inline(always)]
    fn write_u64(&mut self, i: u64) {
        self.0 = i;
    }
}

/// The general hasher state ([module](self)); stateless.
#[derive(Clone, Copy, Default)]
pub struct FixedState;

impl BuildHasher for FixedState {
    type Hasher = FastHasher;
    #[inline(always)]
    fn build_hasher(&self) -> FastHasher {
        FastHasher::with_seed(0)
    }
}

/// The hasher of [`FixedState`]: `sponge` collects the number fields written so far (`bits` of it used), `keyed`
/// says its low word holds `K0` already, and `acc` is the multiplied state.
///
/// Past one word both factors of the multiply must be keyed: a zero low word would zero the product, so every key
/// whose first number is 0 (tuple index 0) would hash alike. Up to one word the other factor is the constant `K1`
/// and only the key 0 has product 0, so the low key is left out (one constant and one `xor` less per lookup). The
/// choice is made at compile time: `bits` and `keyed` are constants at every write of a key (its `Hash` impl
/// writes a fixed sequence per type), so every test on them folds away. An enum writes its discriminant (an
/// `isize` at bit 0) first and then a different width per variant, so `bits` meets in a variable after the
/// variant `match`: the discriminant is keyed as it is written, `keyed` is the same constant in every variant,
/// and `finish` stays straight-line.
#[derive(Clone, Copy)]
pub struct FastHasher {
    acc: u64,
    sponge: u128,
    bits: u32,
    keyed: bool,
}

impl FastHasher {
    /// A hasher whose output differs with `seed`: independent streams over the same data.
    #[inline(always)]
    pub const fn with_seed(seed: u64) -> Self {
        Self {
            acc: seed,
            sponge: 0,
            bits: 0,
            keyed: false,
        }
    }

    /// Appends a `width`-bit number to the sponge; a full sponge goes through the multiply first and the number
    /// starts the next one keyed (more numbers follow it in any key that spills).
    #[inline(always)]
    fn put(&mut self, x: u64, width: u32) {
        if self.bits + width > 128 {
            self.spill();
            self.sponge = (x ^ apart(K0)) as u128;
            self.bits = width;
            self.keyed = true;
        } else {
            self.sponge |= (x as u128) << self.bits;
            self.bits += width;
        }
    }

    /// The `K0` the low word still needs before the multiply: none up to one word or when keyed already. A plain
    /// immediate: through `apart` it is hoisted into a register that a lookup loop of two-word keys then spills.
    #[inline(always)]
    fn low_key(&self) -> u64 {
        if self.bits > 64 && !self.keyed { K0 } else { 0 }
    }

    /// Folds the sponge into `acc` and empties it.
    #[inline(always)]
    fn spill(&mut self) {
        self.acc = fold(
            self.sponge as u64 ^ self.acc ^ self.low_key(),
            (self.sponge >> 64) as u64 ^ K1,
        );
        self.sponge = 0;
        self.bits = 0;
        self.keyed = false;
    }
}

/// `x` through an empty `asm!`, which emits no instruction: LLVM cannot pair two independent multiply chains
/// into vector lanes (the shuffles cost more than the multiplies), and a key constant passed through it is
/// hoisted out of a lookup loop and kept in a register (a bare 64-bit immediate is rematerialised per key).
#[inline(always)]
fn apart(mut x: u64) -> u64 {
    // SAFETY: an empty asm that returns its operand.
    unsafe {
        core::arch::asm!("/* {0} */", inout(reg) x, options(pure, nomem, nostack, preserves_flags))
    };
    x
}

#[inline(always)]
fn read_u64(b: &[u8], at: usize) -> u64 {
    debug_assert!(at + 8 <= b.len());
    // SAFETY: the caller keeps `at + 8 <= b.len()`.
    unsafe { b.as_ptr().add(at).cast::<u64>().read_unaligned() }
}

#[inline(always)]
fn read_u32(b: &[u8], at: usize) -> u64 {
    debug_assert!(at + 4 <= b.len());
    // SAFETY: the caller keeps `at + 4 <= b.len()`.
    unsafe { b.as_ptr().add(at).cast::<u32>().read_unaligned() as u64 }
}

impl Hasher for FastHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        // A constant test (see the type): an enum's variants all write something.
        if self.bits == 0 {
            self.acc
        } else {
            fold(
                self.sponge as u64 ^ self.low_key(),
                (self.sponge >> 64) as u64 ^ apart(K1),
            ) ^ self.acc
        }
    }

    #[inline(always)]
    fn write_u8(&mut self, x: u8) {
        self.put(x as u64, 8);
    }

    #[inline(always)]
    fn write_u16(&mut self, x: u16) {
        self.put(x as u64, 16);
    }

    #[inline(always)]
    fn write_u32(&mut self, x: u32) {
        self.put(x as u64, 32);
    }

    #[inline(always)]
    fn write_u64(&mut self, x: u64) {
        self.put(x, 64);
    }

    #[inline(always)]
    fn write_usize(&mut self, x: usize) {
        self.put(x as u64, 64);
    }

    /// An `isize` first in a key (an enum discriminant: `derive(Hash)` writes it first) is keyed as it is written,
    /// so the variants' different widths need no `K0` decision after the variant `match` (see the type). The
    /// constant folds into the discriminant.
    #[inline(always)]
    fn write_isize(&mut self, x: isize) {
        if self.bits == 0 && !self.keyed {
            self.put(x as u64 ^ K0, 64);
            self.keyed = true;
        } else {
            self.put(x as u64, 64);
        }
    }

    #[inline(always)]
    fn write_u128(&mut self, x: u128) {
        self.put(x as u64, 64);
        self.put((x >> 64) as u64, 64);
    }

    /// Dropped: the byte or element writes that follow depend on the length.
    #[inline(always)]
    fn write_length_prefix(&mut self, _len: usize) {}

    #[inline(always)]
    fn write_str(&mut self, s: &str) {
        self.write(s.as_bytes());
    }

    #[inline(always)]
    fn write(&mut self, b: &[u8]) {
        if self.bits != 0 {
            self.spill();
        }
        self.acc = bytes(self.acc, b);
    }
}

/// What [`FixedState`] hashes a byte string or `str` key to (`hash_one` of a `str`, `&str`, `String` or `[u8]`), as
/// one inlined function: `collections` calls it for those keys, so no hasher state passes through memory.
#[inline(always)]
pub fn hash_bytes(b: &[u8]) -> u64 {
    bytes(0, b)
}

/// The name-table hasher state ([module](self)); stateless.
#[derive(Clone, Copy, Default)]
pub struct NameState;

impl BuildHasher for NameState {
    type Hasher = NameHasher;
    #[inline(always)]
    fn build_hasher(&self) -> NameHasher {
        NameHasher(FastHasher::with_seed(0))
    }
}

/// The hasher of [`NameState`]: [`FastHasher`], except byte strings longer than 32 bytes hash only their last 64
/// bytes and their length (`name`).
#[derive(Clone, Copy)]
pub struct NameHasher(FastHasher);

impl Hasher for NameHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0.finish()
    }

    #[inline(always)]
    fn write_u8(&mut self, x: u8) {
        self.0.write_u8(x);
    }

    #[inline(always)]
    fn write_u16(&mut self, x: u16) {
        self.0.write_u16(x);
    }

    #[inline(always)]
    fn write_u32(&mut self, x: u32) {
        self.0.write_u32(x);
    }

    #[inline(always)]
    fn write_u64(&mut self, x: u64) {
        self.0.write_u64(x);
    }

    #[inline(always)]
    fn write_usize(&mut self, x: usize) {
        self.0.write_usize(x);
    }

    #[inline(always)]
    fn write_isize(&mut self, x: isize) {
        self.0.write_isize(x);
    }

    #[inline(always)]
    fn write_u128(&mut self, x: u128) {
        self.0.write_u128(x);
    }

    #[inline(always)]
    fn write_length_prefix(&mut self, _len: usize) {}

    #[inline(always)]
    fn write_str(&mut self, s: &str) {
        self.write(s.as_bytes());
    }

    #[inline(always)]
    fn write(&mut self, b: &[u8]) {
        if self.0.bits != 0 {
            self.0.spill();
        }
        self.0.acc = name(self.0.acc, b);
    }
}

/// What [`NameState`] hashes a byte string or `str` key to, as one inlined function (see [`hash_bytes`]).
#[inline(always)]
pub fn hash_name(b: &[u8]) -> u64 {
    name(0, b)
}

/// `acc` after absorbing the name `b`: [`bytes`] up to 32 bytes; past that the 64 bytes ending the name (from the
/// start below 64) as four 16-byte chunks, each two chained `crc32` steps from its own start value, and the four
/// 32-bit results with the length in one folded multiply. No branch on the length past 32, and two `crc32` deep
/// where [`medium`] is four (twelve steps, a third of them redundant below 65 bytes). Names share long prefixes
/// (directory prefixes) and differ near the end. Keys that share their last 64 bytes and length collide (still
/// correct, only slower).
#[inline(always)]
fn name(acc: u64, b: &[u8]) -> u64 {
    use crate::arch::_mm_crc32_u64 as crc;
    let len = b.len();
    if len <= 32 {
        return bytes(acc, b);
    }
    let (s, e) = (len.saturating_sub(64), len - 32);
    let chunk = |init: u64, at: usize| crc(crc(init, read_u64(b, at)), read_u64(b, at + 8));
    let (w, x) = (chunk(K2 ^ len as u64, s), chunk(K3, s + 16));
    let (y, z) = (chunk(K4, e), chunk(K0, e + 16));
    fold((w | x << 32) ^ acc ^ K0, (y | z << 32) ^ K1)
}

/// `acc` after absorbing the byte string `b`.
#[inline(always)]
fn bytes(acc: u64, b: &[u8]) -> u64 {
    let len = b.len();
    if len <= 16 {
        let (lo, hi) = if len >= 8 {
            (read_u64(b, 0), read_u64(b, len - 8))
        } else if len >= 4 {
            (read_u32(b, 0), read_u32(b, len - 4))
        } else if len > 0 {
            (
                (b[0] as u64) | (b[len / 2] as u64) << 8 | (b[len - 1] as u64) << 16,
                0,
            )
        } else {
            (0, 0)
        };
        fold(acc ^ lo ^ K0, hi ^ K1 ^ len as u64)
    } else if len <= 32 {
        let a = fold(acc ^ read_u64(b, 0) ^ K0, read_u64(b, 8) ^ K1 ^ len as u64);
        let c = apart(fold(read_u64(b, len - 16) ^ K2, read_u64(b, len - 8) ^ K4));
        a ^ c
    } else if len <= 96 {
        medium(acc, b)
    } else {
        // SAFETY: AES-NI is the baseline; `long` reads inside `b`.
        unsafe { long(acc, b) }
    }
}

/// The hash of 33 to 96 bytes without a branch on the length: three 32-byte blocks at 0, `(len - 32) / 2` and
/// `len - 32` cover the bytes; each goes through four chained `crc32` steps (8 bytes per one-µop instruction,
/// each block from its own start value) and the three 32-bit results with the length meet in one folded multiply.
/// Asset names and resource paths are 33 to 96 bytes and straddle 64 at random: a length branch there
/// mispredicts on about every other lookup, and per byte `crc32` costs a quarter of a folded multiply's µops,
/// which leaves room in the reorder window to overlap the next lookup's cache misses. `crc32` is linear: a
/// difference inside one block survives unless it is a multiple of the CRC-32C polynomial (never for a few
/// flipped bits), and the final multiply spreads the three results and the length over every output bit.
#[inline(always)]
fn medium(acc: u64, b: &[u8]) -> u64 {
    use crate::arch::_mm_crc32_u64 as crc;
    let len = b.len();
    debug_assert!((33..=96).contains(&len));
    let block = |init: u64, at: usize| {
        let x = crc(init, read_u64(b, at));
        let x = crc(x, read_u64(b, at + 8));
        let x = crc(x, read_u64(b, at + 16));
        crc(x, read_u64(b, at + 24))
    };
    let x = block(K2, 0);
    let y = block(K3, (len - 32) / 2);
    let z = block(K4, len - 32);
    fold((x | y << 32) ^ acc ^ K0, (z | (len as u64) << 32) ^ K1)
}

/// The hash of more than 96 bytes: AES rounds over 16-byte blocks on four independent lanes (the last 16 bytes
/// read as an overlapping tail block), two rounds to combine the lanes and a folded multiply to finish. One
/// `aesenc` absorbs 16 bytes and diffuses its lane in one instruction, where a folded multiply needs two loads and
/// two xors per 16 bytes. AES-NI is on every x86-64-v3 CPU (Haswell, Excavator and later); the block is not gated
/// at run time.
#[inline(never)]
#[target_feature(enable = "aes")]
unsafe fn long(acc: u64, b: &[u8]) -> u64 {
    use crate::arch::{
        __m128i, _mm_aesenc_si128, _mm_cvtsi128_si64, _mm_extract_epi64, _mm_loadu_si128,
        _mm_set_epi64x, _mm_xor_si128,
    };
    let len = b.len();
    debug_assert!(len > 96);
    let p = b.as_ptr();
    let blk = |at: usize| -> __m128i {
        debug_assert!(at + 16 <= len);
        // SAFETY: the caller keeps `at + 16 <= len`.
        unsafe { _mm_loadu_si128(p.add(at).cast()) }
    };
    let seed = _mm_set_epi64x((acc ^ len as u64) as i64, K2 as i64);
    let mut l0 = _mm_xor_si128(seed, _mm_set_epi64x(K0 as i64, K1 as i64));
    let mut l1 = _mm_xor_si128(seed, _mm_set_epi64x(K1 as i64, K4 as i64));
    let mut l2 = _mm_xor_si128(seed, _mm_set_epi64x(K4 as i64, K0 as i64));
    let mut l3 = _mm_xor_si128(seed, _mm_set_epi64x(K2 as i64, K1 as i64));
    let mut at = 0;
    while at + 64 <= len {
        l0 = _mm_aesenc_si128(l0, blk(at));
        l1 = _mm_aesenc_si128(l1, blk(at + 16));
        l2 = _mm_aesenc_si128(l2, blk(at + 32));
        l3 = _mm_aesenc_si128(l3, blk(at + 48));
        at += 64;
    }
    if at + 16 <= len {
        l0 = _mm_aesenc_si128(l0, blk(at));
        if at + 32 <= len {
            l1 = _mm_aesenc_si128(l1, blk(at + 16));
            if at + 48 <= len {
                l2 = _mm_aesenc_si128(l2, blk(at + 32));
            }
        }
    }
    l3 = _mm_aesenc_si128(l3, blk(len - 16));
    let w = _mm_aesenc_si128(_mm_aesenc_si128(l0, l2), _mm_aesenc_si128(l1, l3));
    // A folded multiply finishes: the last block enters `w` only xored in, and one multiply spreads any bit of
    // either half over the whole result (a second AES round would take four more cycles for less).
    // SAFETY: SSE4.1 (x86-64-v3 baseline) for the extract.
    fold(
        _mm_cvtsi128_si64(w) as u64 ^ K3,
        _mm_extract_epi64::<1>(w) as u64 ^ K4,
    )
}
