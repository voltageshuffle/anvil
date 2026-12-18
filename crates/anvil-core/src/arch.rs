//! x86-64-v3 vector types and the intrinsics the engine and its games use. Only what is called exists; add an
//! intrinsic here when code needs it, with the instruction's exact semantics.
//!
//! Deviations from `core::arch` (by design, not parity):
//! - **No `#[target_feature]`.** AVX2, FMA, BMI1/2, F16C and SSE4.2 are the compile-time baseline
//!   (`-Ctarget-cpu=x86-64-v3`), so value intrinsics are plain safe `fn`s; only those taking pointers are `unsafe`.
//!   The one exception is AES-NI, which v3 does not include: [`_mm_aesenc_si128`] carries
//!   `#[target_feature(enable = "aes")]` and is callable from functions that enable it.
//! - **Immediates are const generics only** (`_mm_shuffle_ps::<0x1B>(a, b)`), never a trailing argument.
//! - **No range checks on immediates**: out-of-range shift counts follow the instruction (zero, or the sign fill);
//!   other immediates use their low bits as the instruction does.
//! - The upper half of a 128 → 256 cast (`_mm256_castps128_ps256`, `_mm256_castsi128_si256`) is zero.
//!
//! Implementation: element-wise work maps onto the compiler's `simd_*` operations ([`crate::intrinsics`]), which
//! LLVM selects to the same single instructions; operations with x86-specific rules (saturating packs,
//! `min`/`max` NaN order, conversions with x86 overflow results, byte shuffles, CRC, AES) call the LLVM x86
//! intrinsic directly.
#![allow(non_camel_case_types, clippy::missing_safety_doc)]

use crate::intrinsics::simd::*;
use crate::intrinsics::transmute_unchecked;

macro_rules! vector {
    ($($(#[$m:meta])* $name:ident = [$t:ty; $n:literal];)*) => {$(
        $(#[$m])*
        #[repr(simd)]
        #[derive(Copy, Clone)]
        pub struct $name([$t; $n]);
    )*};
}

vector! {
    /// Four `f32`.
    __m128 = [f32; 4];
    /// Two `f64`.
    __m128d = [f64; 2];
    /// 128 integer bits.
    __m128i = [i64; 2];
    /// Eight `f32`.
    __m256 = [f32; 8];
    /// Four `f64`.
    __m256d = [f64; 4];
    /// 256 integer bits.
    __m256i = [i64; 4];
}

// Lane views of the integer types (and narrower float ones), private: reinterpretations through `cast`.
vector! {
    i8x16 = [i8; 16];
    u8x16 = [u8; 16];
    u8x8 = [u8; 8];
    i16x8 = [i16; 8];
    u16x8 = [u16; 8];
    i32x4 = [i32; 4];
    u32x4 = [u32; 4];
    i64x2 = [i64; 2];
    f32x2 = [f32; 2];
    f64x2 = [f64; 2];
    i8x32 = [i8; 32];
    u8x32 = [u8; 32];
    i16x16 = [i16; 16];
    u16x16 = [u16; 16];
    i32x8 = [i32; 8];
    u32x8 = [u32; 8];
    i64x4 = [i64; 4];
}

/// Constant shuffle indices.
#[repr(simd)]
#[derive(Copy, Clone)]
struct Idx<const N: usize>([u32; N]);

/// Bit reinterpretation between same-size vectors (checked at monomorphisation).
#[inline(always)]
fn cast<A, B>(a: A) -> B {
    const { assert!(size_of::<A>() == size_of::<B>()) };
    // SAFETY: same size (above); every bit pattern is a valid lane value for these POD vectors.
    unsafe { transmute_unchecked(a) }
}

/// `simd_shuffle` with constant indices: `shuffle!(a, b, [..])`.
macro_rules! shuffle {
    ($a:expr, $b:expr, $idx:expr) => {
        // SAFETY: indices are constants below the lane count of `a ++ b` (a compile error otherwise).
        unsafe { simd_shuffle($a, $b, const { Idx($idx) }) }
    };
}

/// Lane-wise simd operation on a reinterpretation: `op!(simd_add, i32x8; a, b)` → `__m256i`-shaped result.
macro_rules! op {
    ($f:ident, $v:ty; $($x:expr),+) => {
        // SAFETY: element-wise operation on valid vectors of one type.
        cast(unsafe { $f::<$v>($(cast::<_, $v>($x)),+) })
    };
}

/// Mask compare: all ones where `$cmp` holds.
macro_rules! cmp {
    ($f:ident, $v:ty; $a:expr, $b:expr) => {
        // SAFETY: comparison of two vectors of one type into a same-shape integer mask.
        cast(unsafe { $f::<$v, $v>(cast::<_, $v>($a), cast::<_, $v>($b)) })
    };
}

/// `$a` where `$a > $b` (by `$v`'s lane type), else `$b`; `$pick_a_gt` false gives the minimum.
macro_rules! minmax {
    ($v:ty, $a:expr, $b:expr, max) => {{
        let (a, b) = (cast::<_, $v>($a), cast::<_, $v>($b));
        // SAFETY: lane-wise compare and select on vectors of one type.
        cast(unsafe { simd_select::<$v, $v>(simd_gt(a, b), a, b) })
    }};
    ($v:ty, $a:expr, $b:expr, min) => {{
        let (a, b) = (cast::<_, $v>($a), cast::<_, $v>($b));
        // SAFETY: as above.
        cast(unsafe { simd_select::<$v, $v>(simd_lt(a, b), a, b) })
    }};
}

/// Lane-wise absolute value (`MIN` stays `MIN`).
macro_rules! abs {
    ($v:ty, $zero:expr, $a:expr) => {{
        let a = cast::<_, $v>($a);
        // SAFETY: lane-wise compare, negate and select on one vector type.
        cast(unsafe { simd_select::<$v, $v>(simd_lt(a, $zero), simd_neg(a), a) })
    }};
}

/// Sign-bit mask of the lanes, lane 0 in bit 0.
macro_rules! movemask {
    ($v:ty, $zero:expr, $bits:ty, $a:expr) => {{
        // SAFETY: lane-wise compare into an all-ones / all-zeros mask, then its bit pack.
        (unsafe { simd_bitmask::<$v, $bits>(simd_lt(cast::<_, $v>($a), $zero)) }) as i32
    }};
}

const fn imm4(i: i32) -> [u32; 4] {
    let i = i as u32;
    [i & 3, (i >> 2) & 3, (i >> 4) & 3, (i >> 6) & 3]
}

/// Unaligned memory access through a packed wrapper (one plain `vmovups` / `vmovdqu`).
#[repr(C, packed)]
struct Unaligned<T>(T);

#[inline(always)]
unsafe fn read<T: Copy>(p: *const u8) -> T {
    // SAFETY: caller passes a pointer to `size_of::<T>()` readable bytes; packed: no alignment needed.
    unsafe { (*p.cast::<Unaligned<T>>()).0 }
}

#[inline(always)]
unsafe fn write<T: Copy>(p: *mut u8, v: T) {
    // SAFETY: caller passes a pointer to `size_of::<T>()` writable bytes; packed: no alignment needed.
    unsafe { (*p.cast::<Unaligned<T>>()).0 = v }
}

// LLVM x86 intrinsics, for instructions whose rules the generic operations do not express.
#[allow(improper_ctypes)]
unsafe extern "llvm-intrinsic" {
    #[link_name = "llvm.x86.avx.cmp.ps.256"]
    fn vcmpps256(a: __m256, b: __m256, imm: u8) -> __m256;
    #[link_name = "llvm.x86.avx.cvt.ps2dq.256"]
    fn vcvtps2dq256(a: __m256) -> i32x8;
    #[link_name = "llvm.x86.avx.cvtt.pd2dq.256"]
    fn vcvttpd2dq256(a: __m256d) -> i32x4;
    #[link_name = "llvm.x86.avx.max.ps.256"]
    fn vmaxps256(a: __m256, b: __m256) -> __m256;
    #[link_name = "llvm.x86.avx2.pmulh.w"]
    fn pmulhw256(a: i16x16, b: i16x16) -> i16x16;
    #[link_name = "llvm.x86.avx2.packsswb"]
    fn packsswb256(a: i16x16, b: i16x16) -> i8x32;
    #[link_name = "llvm.x86.avx2.packssdw"]
    fn packssdw256(a: i32x8, b: i32x8) -> i16x16;
    #[link_name = "llvm.x86.avx2.packuswb"]
    fn packuswb256(a: i16x16, b: i16x16) -> u8x32;
    #[link_name = "llvm.x86.avx2.permps"]
    fn permps(a: __m256, idx: i32x8) -> __m256;
    #[link_name = "llvm.x86.avx2.pshuf.b"]
    fn pshufb256(a: u8x32, b: u8x32) -> u8x32;
    #[link_name = "llvm.x86.avx2.psign.d"]
    fn psignd256(a: i32x8, b: i32x8) -> i32x8;
    #[link_name = "llvm.x86.avx2.maskstore.d.256"]
    fn maskstored256(p: *mut i8, mask: i32x8, a: i32x8);
    #[link_name = "llvm.x86.aesni.aesenc"]
    fn aesenc(a: __m128i, key: __m128i) -> __m128i;
    #[link_name = "llvm.x86.sse2.pavg.b"]
    fn pavgb(a: u8x16, b: u8x16) -> u8x16;
    #[link_name = "llvm.x86.sse42.crc32.64.64"]
    fn crc32_64(crc: u64, v: u64) -> u64;
    #[link_name = "llvm.x86.sse2.cvtps2dq"]
    fn cvtps2dq(a: __m128) -> i32x4;
    #[link_name = "llvm.x86.vcvtps2ph.128"]
    fn vcvtps2ph(a: __m128, rounding: i32) -> i16x8;
    #[link_name = "llvm.x86.sse2.pmulh.w"]
    fn pmulhw(a: i16x8, b: i16x8) -> i16x8;
    #[link_name = "llvm.x86.ssse3.pmul.hr.sw.128"]
    fn pmulhrsw(a: i16x8, b: i16x8) -> i16x8;
    #[link_name = "llvm.x86.sse2.packssdw.128"]
    fn packssdw(a: i32x4, b: i32x4) -> i16x8;
    #[link_name = "llvm.x86.sse2.packuswb.128"]
    fn packuswb(a: i16x8, b: i16x8) -> u8x16;
    #[link_name = "llvm.x86.sse41.packusdw"]
    fn packusdw(a: i32x4, b: i32x4) -> u16x8;
    #[link_name = "llvm.x86.avx.vpermilvar.pd"]
    fn vpermilvarpd(a: __m128d, b: i64x2) -> __m128d;
    #[link_name = "llvm.x86.ssse3.pshuf.b.128"]
    fn pshufb(a: u8x16, b: u8x16) -> u8x16;
    #[link_name = "llvm.x86.ssse3.psign.w.128"]
    fn psignw(a: i16x8, b: i16x8) -> i16x8;
    #[link_name = "llvm.x86.avx2.psllv.d"]
    fn psllvd(a: i32x4, count: i32x4) -> i32x4;
}

// ---- Comparison predicates for `_mm256_cmp_ps` and rounding modes. ----

/// Less-than, ordered, quiet.
pub const _CMP_LT_OQ: i32 = 0x11;
/// Less-or-equal, ordered, quiet.
pub const _CMP_LE_OQ: i32 = 0x12;
/// Not-less-than, unordered, quiet.
pub const _CMP_NLT_UQ: i32 = 0x15;
/// Not-greater-or-equal, unordered, quiet.
pub const _CMP_NGE_UQ: i32 = 0x19;
/// Greater-or-equal, ordered, quiet.
pub const _CMP_GE_OQ: i32 = 0x1D;
/// Round to nearest, ties to even.
pub const _MM_FROUND_TO_NEAREST_INT: i32 = 0;

const ZERO_I8X16: i8x16 = i8x16([0; 16]);
const ZERO_I8X32: i8x32 = i8x32([0; 32]);
const ZERO_I16X8: i16x8 = i16x8([0; 8]);
const ZERO_I32X4: i32x4 = i32x4([0; 4]);
const ZERO_I32X8: i32x8 = i32x8([0; 8]);

// ================================================================== 256-bit

// -- construct, cast

#[inline(always)]
pub fn _mm256_setzero_ps() -> __m256 {
    __m256([0.0; 8])
}
#[inline(always)]
pub fn _mm256_setzero_si256() -> __m256i {
    __m256i([0; 4])
}
#[inline(always)]
pub fn _mm256_set1_ps(a: f32) -> __m256 {
    __m256([a; 8])
}
#[inline(always)]
pub fn _mm256_set1_pd(a: f64) -> __m256d {
    __m256d([a; 4])
}
#[inline(always)]
pub fn _mm256_set1_epi8(a: i8) -> __m256i {
    cast(i8x32([a; 32]))
}
#[inline(always)]
pub fn _mm256_set1_epi16(a: i16) -> __m256i {
    cast(i16x16([a; 16]))
}
#[inline(always)]
pub fn _mm256_set1_epi32(a: i32) -> __m256i {
    cast(i32x8([a; 8]))
}
#[inline(always)]
pub fn _mm256_set1_epi64x(a: i64) -> __m256i {
    __m256i([a; 4])
}
/// Lanes in argument order.
#[inline(always)]
pub fn _mm256_setr_ps(a: f32, b: f32, c: f32, d: f32, e: f32, f: f32, g: f32, h: f32) -> __m256 {
    __m256([a, b, c, d, e, f, g, h])
}
/// Lanes in argument order.
#[inline(always)]
pub fn _mm256_setr_pd(a: f64, b: f64, c: f64, d: f64) -> __m256d {
    __m256d([a, b, c, d])
}
/// Lanes in argument order.
#[inline(always)]
pub fn _mm256_setr_epi32(
    e0: i32,
    e1: i32,
    e2: i32,
    e3: i32,
    e4: i32,
    e5: i32,
    e6: i32,
    e7: i32,
) -> __m256i {
    cast(i32x8([e0, e1, e2, e3, e4, e5, e6, e7]))
}
#[inline(always)]
pub fn _mm256_set_m128(hi: __m128, lo: __m128) -> __m256 {
    shuffle!(lo, hi, [0, 1, 2, 3, 4, 5, 6, 7])
}
#[inline(always)]
pub fn _mm256_set_m128i(hi: __m128i, lo: __m128i) -> __m256i {
    shuffle!(lo, hi, [0, 1, 2, 3])
}
#[inline(always)]
pub fn _mm256_castps_si256(a: __m256) -> __m256i {
    cast(a)
}
#[inline(always)]
pub fn _mm256_castsi256_ps(a: __m256i) -> __m256 {
    cast(a)
}
#[inline(always)]
pub fn _mm256_castps_pd(a: __m256) -> __m256d {
    cast(a)
}
#[inline(always)]
pub fn _mm256_castpd_ps(a: __m256d) -> __m256 {
    cast(a)
}
#[inline(always)]
pub fn _mm256_castps256_ps128(a: __m256) -> __m128 {
    shuffle!(a, a, [0, 1, 2, 3])
}
#[inline(always)]
pub fn _mm256_castsi256_si128(a: __m256i) -> __m128i {
    shuffle!(a, a, [0, 1])
}
/// Upper half zero.
#[inline(always)]
pub fn _mm256_castps128_ps256(a: __m128) -> __m256 {
    _mm256_zextps128_ps256(a)
}
/// Upper half zero.
#[inline(always)]
pub fn _mm256_castsi128_si256(a: __m128i) -> __m256i {
    shuffle!(a, __m128i([0; 2]), [0, 1, 2, 3])
}
#[inline(always)]
pub fn _mm256_zextps128_ps256(a: __m128) -> __m256 {
    shuffle!(a, __m128([0.0; 4]), [0, 1, 2, 3, 4, 5, 6, 7])
}
#[inline(always)]
pub fn _mm256_broadcastsi128_si256(a: __m128i) -> __m256i {
    shuffle!(a, a, [0, 1, 0, 1])
}
#[inline(always)]
pub fn _mm256_extractf128_ps<const IMM1: i32>(a: __m256) -> __m128 {
    shuffle!(a, a, {
        let h = (IMM1 as u32 & 1) * 4;
        [h, h + 1, h + 2, h + 3]
    })
}
#[inline(always)]
pub fn _mm256_extracti128_si256<const IMM1: i32>(a: __m256i) -> __m128i {
    shuffle!(a, a, {
        let h = (IMM1 as u32 & 1) * 2;
        [h, h + 1]
    })
}
#[inline(always)]
pub fn _mm256_insertf128_ps<const IMM1: i32>(a: __m256, b: __m128) -> __m256 {
    let b = _mm256_zextps128_ps256(b);
    shuffle!(
        a,
        b,
        if IMM1 & 1 == 0 {
            [8, 9, 10, 11, 4, 5, 6, 7]
        } else {
            [0, 1, 2, 3, 8, 9, 10, 11]
        }
    )
}
#[inline(always)]
pub fn _mm256_inserti128_si256<const IMM1: i32>(a: __m256i, b: __m128i) -> __m256i {
    let b = _mm256_castsi128_si256(b);
    shuffle!(
        a,
        b,
        if IMM1 & 1 == 0 {
            [4, 5, 2, 3]
        } else {
            [0, 1, 4, 5]
        }
    )
}
#[inline(always)]
pub fn _mm256_cvtsi256_si32(a: __m256i) -> i32 {
    // SAFETY: lane 0 of eight.
    unsafe { simd_extract(cast::<_, i32x8>(a), 0) }
}

// -- memory

#[inline(always)]
pub unsafe fn _mm256_load_ps(p: *const f32) -> __m256 {
    // SAFETY: caller: 32 readable bytes, 32-byte aligned.
    unsafe { *p.cast::<__m256>() }
}
#[inline(always)]
pub unsafe fn _mm256_loadu_ps(p: *const f32) -> __m256 {
    // SAFETY: caller: 32 readable bytes.
    unsafe { read(p.cast()) }
}
#[inline(always)]
pub unsafe fn _mm256_load_si256(p: *const __m256i) -> __m256i {
    // SAFETY: caller: 32 readable bytes, 32-byte aligned.
    unsafe { *p }
}
#[inline(always)]
pub unsafe fn _mm256_loadu_si256(p: *const __m256i) -> __m256i {
    // SAFETY: caller: 32 readable bytes.
    unsafe { read(p.cast()) }
}
#[inline(always)]
pub unsafe fn _mm256_store_si256(p: *mut __m256i, a: __m256i) {
    // SAFETY: caller: 32 writable bytes, 32-byte aligned.
    unsafe { *p = a }
}
#[inline(always)]
pub unsafe fn _mm256_storeu_si256(p: *mut __m256i, a: __m256i) {
    // SAFETY: caller: 32 writable bytes.
    unsafe { write(p.cast(), a) }
}
#[inline(always)]
pub unsafe fn _mm256_storeu_ps(p: *mut f32, a: __m256) {
    // SAFETY: caller: 32 writable bytes.
    unsafe { write(p.cast(), a) }
}
/// Stores the `i32` lanes whose `mask` lane has its sign bit set; the others are not touched (not even read).
#[inline(always)]
pub unsafe fn _mm256_maskstore_epi32(p: *mut i32, mask: __m256i, a: __m256i) {
    // SAFETY: caller: the selected lanes are writable.
    unsafe { maskstored256(p.cast(), cast(mask), cast(a)) }
}

// -- float arithmetic

#[inline(always)]
pub fn _mm256_add_ps(a: __m256, b: __m256) -> __m256 {
    op!(simd_add, __m256; a, b)
}
#[inline(always)]
pub fn _mm256_sub_ps(a: __m256, b: __m256) -> __m256 {
    op!(simd_sub, __m256; a, b)
}
#[inline(always)]
pub fn _mm256_mul_ps(a: __m256, b: __m256) -> __m256 {
    op!(simd_mul, __m256; a, b)
}
#[inline(always)]
pub fn _mm256_div_ps(a: __m256, b: __m256) -> __m256 {
    op!(simd_div, __m256; a, b)
}
#[inline(always)]
pub fn _mm256_sub_pd(a: __m256d, b: __m256d) -> __m256d {
    op!(simd_sub, __m256d; a, b)
}
/// `a * b + c`, one rounding.
#[inline(always)]
pub fn _mm256_fmadd_ps(a: __m256, b: __m256, c: __m256) -> __m256 {
    op!(simd_fma, __m256; a, b, c)
}
/// `a * b + c`, one rounding.
#[inline(always)]
pub fn _mm256_fmadd_pd(a: __m256d, b: __m256d, c: __m256d) -> __m256d {
    op!(simd_fma, __m256d; a, b, c)
}
#[inline(always)]
pub fn _mm256_floor_pd(a: __m256d) -> __m256d {
    op!(simd_floor, __m256d; a)
}
/// x86 `maxps`: `b` when either is NaN or both are zero.
#[inline(always)]
pub fn _mm256_max_ps(a: __m256, b: __m256) -> __m256 {
    // SAFETY: plain vector instruction.
    unsafe { vmaxps256(a, b) }
}
/// Pairwise sums per 128-bit half: `[a0+a1, a2+a3, b0+b1, b2+b3, a4+a5, a6+a7, b4+b5, b6+b7]`.
#[inline(always)]
pub fn _mm256_hadd_ps(a: __m256, b: __m256) -> __m256 {
    let even: __m256 = shuffle!(a, b, [0, 2, 8, 10, 4, 6, 12, 14]);
    let odd: __m256 = shuffle!(a, b, [1, 3, 9, 11, 5, 7, 13, 15]);
    _mm256_add_ps(even, odd)
}
/// Compare by predicate `IMM5` (`_CMP_*`): all ones where true.
#[inline(always)]
pub fn _mm256_cmp_ps<const IMM5: i32>(a: __m256, b: __m256) -> __m256 {
    // SAFETY: plain vector instruction, constant predicate.
    unsafe { vcmpps256(a, b, const { IMM5 as u8 & 0x1F }) }
}

// -- float bit ops, blends, shuffles

#[inline(always)]
pub fn _mm256_and_ps(a: __m256, b: __m256) -> __m256 {
    op!(simd_and, u32x8; a, b)
}
/// `!a & b`.
#[inline(always)]
pub fn _mm256_andnot_ps(a: __m256, b: __m256) -> __m256 {
    let not_a: u32x8 = op!(simd_xor, u32x8; a, u32x8([!0; 8]));
    op!(simd_and, u32x8; not_a, b)
}
#[inline(always)]
pub fn _mm256_xor_ps(a: __m256, b: __m256) -> __m256 {
    op!(simd_xor, u32x8; a, b)
}
/// Lane `i` from `b` where bit `i` of `IMM8` is set.
#[inline(always)]
pub fn _mm256_blend_ps<const IMM8: i32>(a: __m256, b: __m256) -> __m256 {
    shuffle!(a, b, {
        let mut idx = [0u32; 8];
        let mut i = 0;
        while i < 8 {
            idx[i] = if (IMM8 >> i) & 1 != 0 {
                8 + i as u32
            } else {
                i as u32
            };
            i += 1;
        }
        idx
    })
}
/// Lane from `b` where `c`'s lane has its sign bit set.
#[inline(always)]
pub fn _mm256_blendv_ps(a: __m256, b: __m256, c: __m256) -> __m256 {
    // SAFETY: lane-wise compare and select.
    unsafe { simd_select::<i32x8, __m256>(simd_lt(cast::<_, i32x8>(c), ZERO_I32X8), b, a) }
}
#[inline(always)]
pub fn _mm256_movemask_ps(a: __m256) -> i32 {
    movemask!(i32x8, ZERO_I32X8, u8, a)
}
/// Per 128-bit half, lanes `MASK[1:0]`, `MASK[3:2]` of `a` then `MASK[5:4]`, `MASK[7:6]` of `b`.
#[inline(always)]
pub fn _mm256_shuffle_ps<const MASK: i32>(a: __m256, b: __m256) -> __m256 {
    shuffle!(a, b, {
        let m = imm4(MASK);
        [
            m[0],
            m[1],
            m[2] + 8,
            m[3] + 8,
            m[0] + 4,
            m[1] + 4,
            m[2] + 12,
            m[3] + 12,
        ]
    })
}
/// The same 4-lane permutation in both 128-bit halves.
#[inline(always)]
pub fn _mm256_permute_ps<const IMM8: i32>(a: __m256) -> __m256 {
    shuffle!(a, a, {
        let m = imm4(IMM8);
        [
            m[0],
            m[1],
            m[2],
            m[3],
            m[0] + 4,
            m[1] + 4,
            m[2] + 4,
            m[3] + 4,
        ]
    })
}
/// Each 128-bit half of the result: `IMM8`'s nibble picks a half of `a` / `b` (0..=3), bit 3 zeroes it.
#[inline(always)]
pub fn _mm256_permute2f128_ps<const IMM8: i32>(a: __m256, b: __m256) -> __m256 {
    let r: __m256 = shuffle!(a, b, {
        let (lo, hi) = ((IMM8 as u32 & 3) * 4, ((IMM8 as u32 >> 4) & 3) * 4);
        [lo, lo + 1, lo + 2, lo + 3, hi, hi + 1, hi + 2, hi + 3]
    });
    shuffle!(r, _mm256_setzero_ps(), {
        let (zl, zh) = (IMM8 & 0x08 != 0, IMM8 & 0x80 != 0);
        let mut idx = [0u32; 8];
        let mut i = 0;
        while i < 8 {
            let zero = if i < 4 { zl } else { zh };
            idx[i] = if zero { 8 } else { i as u32 };
            i += 1;
        }
        idx
    })
}
/// Lane `i` = `a[idx[i] & 7]`, across halves.
#[inline(always)]
pub fn _mm256_permutevar8x32_ps(a: __m256, idx: __m256i) -> __m256 {
    // SAFETY: plain vector instruction.
    unsafe { permps(a, cast(idx)) }
}
#[inline(always)]
pub fn _mm256_unpacklo_ps(a: __m256, b: __m256) -> __m256 {
    shuffle!(a, b, [0, 8, 1, 9, 4, 12, 5, 13])
}
#[inline(always)]
pub fn _mm256_unpackhi_ps(a: __m256, b: __m256) -> __m256 {
    shuffle!(a, b, [2, 10, 3, 11, 6, 14, 7, 15])
}
#[inline(always)]
pub fn _mm256_unpacklo_pd(a: __m256d, b: __m256d) -> __m256d {
    shuffle!(a, b, [0, 4, 2, 6])
}
#[inline(always)]
pub fn _mm256_unpackhi_pd(a: __m256d, b: __m256d) -> __m256d {
    shuffle!(a, b, [1, 5, 3, 7])
}
#[inline(always)]
pub fn _mm256_permute4x64_pd<const IMM8: i32>(a: __m256d) -> __m256d {
    shuffle!(a, a, imm4(IMM8))
}

// -- conversions

#[inline(always)]
pub fn _mm256_cvtepi32_ps(a: __m256i) -> __m256 {
    // SAFETY: lane-wise int → float.
    unsafe { simd_cast::<i32x8, __m256>(cast(a)) }
}
/// Round per MXCSR (nearest); out of range and NaN give `i32::MIN`.
#[inline(always)]
pub fn _mm256_cvtps_epi32(a: __m256) -> __m256i {
    // SAFETY: plain vector instruction.
    cast(unsafe { vcvtps2dq256(a) })
}
/// Truncate; out of range and NaN give `i32::MIN`.
#[inline(always)]
pub fn _mm256_cvttpd_epi32(a: __m256d) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { vcvttpd2dq256(a) })
}
#[inline(always)]
pub fn _mm256_cvtpd_ps(a: __m256d) -> __m128 {
    // SAFETY: lane-wise narrowing, round to nearest.
    unsafe { simd_cast::<__m256d, __m128>(a) }
}
/// Zero-extend 16 bytes to 16 `i16`.
#[inline(always)]
pub fn _mm256_cvtepu8_epi16(a: __m128i) -> __m256i {
    // SAFETY: lane-wise widening of unsigned lanes.
    cast(unsafe { simd_cast::<u8x16, i16x16>(cast(a)) })
}

// -- integer

#[inline(always)]
pub fn _mm256_and_si256(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_and, i64x4; a, b)
}
#[inline(always)]
pub fn _mm256_or_si256(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_or, i64x4; a, b)
}
#[inline(always)]
pub fn _mm256_xor_si256(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_xor, i64x4; a, b)
}
/// 1 when `a & b` is all zero, else 0.
#[inline(always)]
pub fn _mm256_testz_si256(a: __m256i, b: __m256i) -> i32 {
    // SAFETY: lane-wise and, then or-reduction.
    i32::from(unsafe { simd_reduce_or::<i64x4, i64>(simd_and(cast(a), cast(b))) } == 0)
}
#[inline(always)]
pub fn _mm256_add_epi16(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_add, i16x16; a, b)
}
#[inline(always)]
pub fn _mm256_add_epi32(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_add, i32x8; a, b)
}
#[inline(always)]
pub fn _mm256_sub_epi16(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_sub, i16x16; a, b)
}
#[inline(always)]
pub fn _mm256_sub_epi32(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_sub, i32x8; a, b)
}
#[inline(always)]
pub fn _mm256_adds_epi16(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_saturating_add, i16x16; a, b)
}
#[inline(always)]
pub fn _mm256_subs_epi16(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_saturating_sub, i16x16; a, b)
}
#[inline(always)]
pub fn _mm256_subs_epu16(a: __m256i, b: __m256i) -> __m256i {
    op!(simd_saturating_sub, u16x16; a, b)
}
/// High 16 bits of each signed 16×16 product.
#[inline(always)]
pub fn _mm256_mulhi_epi16(a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: plain vector instruction.
    cast(unsafe { pmulhw256(cast(a), cast(b)) })
}
#[inline(always)]
pub fn _mm256_abs_epi32(a: __m256i) -> __m256i {
    abs!(i32x8, ZERO_I32X8, a)
}
/// `a` negated where `b < 0`, zeroed where `b == 0`.
#[inline(always)]
pub fn _mm256_sign_epi32(a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: plain vector instruction.
    cast(unsafe { psignd256(cast(a), cast(b)) })
}
#[inline(always)]
pub fn _mm256_max_epi32(a: __m256i, b: __m256i) -> __m256i {
    minmax!(i32x8, a, b, max)
}
#[inline(always)]
pub fn _mm256_min_epi32(a: __m256i, b: __m256i) -> __m256i {
    minmax!(i32x8, a, b, min)
}
#[inline(always)]
pub fn _mm256_max_epu32(a: __m256i, b: __m256i) -> __m256i {
    minmax!(u32x8, a, b, max)
}
#[inline(always)]
pub fn _mm256_cmpeq_epi8(a: __m256i, b: __m256i) -> __m256i {
    cmp!(simd_eq, i8x32; a, b)
}
#[inline(always)]
pub fn _mm256_cmpeq_epi16(a: __m256i, b: __m256i) -> __m256i {
    cmp!(simd_eq, i16x16; a, b)
}
#[inline(always)]
pub fn _mm256_cmpeq_epi32(a: __m256i, b: __m256i) -> __m256i {
    cmp!(simd_eq, i32x8; a, b)
}
#[inline(always)]
pub fn _mm256_cmpeq_epi64(a: __m256i, b: __m256i) -> __m256i {
    cmp!(simd_eq, i64x4; a, b)
}
#[inline(always)]
pub fn _mm256_cmpgt_epi8(a: __m256i, b: __m256i) -> __m256i {
    cmp!(simd_gt, i8x32; a, b)
}
#[inline(always)]
pub fn _mm256_cmpgt_epi32(a: __m256i, b: __m256i) -> __m256i {
    cmp!(simd_gt, i32x8; a, b)
}
/// Byte from `b` where `mask`'s byte has its sign bit set.
#[inline(always)]
pub fn _mm256_blendv_epi8(a: __m256i, b: __m256i, mask: __m256i) -> __m256i {
    let m: i8x32 = cmp!(simd_lt, i8x32; mask, ZERO_I8X32);
    // SAFETY: lane-wise select.
    cast(unsafe { simd_select::<i8x32, i8x32>(m, cast(b), cast(a)) })
}
#[inline(always)]
pub fn _mm256_movemask_epi8(a: __m256i) -> i32 {
    movemask!(i8x32, ZERO_I8X32, u32, a)
}
/// Per 128-bit half: byte `i` = that half's byte `b[i] & 15`, zero where `b[i]`'s sign bit is set.
#[inline(always)]
pub fn _mm256_shuffle_epi8(a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: plain vector instruction.
    cast(unsafe { pshufb256(cast(a), cast(b)) })
}
#[inline(always)]
pub fn _mm256_permute4x64_epi64<const IMM8: i32>(a: __m256i) -> __m256i {
    shuffle!(a, a, imm4(IMM8))
}
/// Signed saturation to `i8`, per 128-bit half `a` then `b`.
#[inline(always)]
pub fn _mm256_packs_epi16(a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: plain vector instruction.
    cast(unsafe { packsswb256(cast(a), cast(b)) })
}
/// Signed saturation to `i16`, per 128-bit half `a` then `b`.
#[inline(always)]
pub fn _mm256_packs_epi32(a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: plain vector instruction.
    cast(unsafe { packssdw256(cast(a), cast(b)) })
}
/// Unsigned saturation to `u8`, per 128-bit half `a` then `b`.
#[inline(always)]
pub fn _mm256_packus_epi16(a: __m256i, b: __m256i) -> __m256i {
    // SAFETY: plain vector instruction.
    cast(unsafe { packuswb256(cast(a), cast(b)) })
}

/// Shift each lane by the constant `$imm`: zero (logical) or the sign (arithmetic) past the lane width.
macro_rules! shift_imm {
    ($f:ident, $v:ty, $lane:ty, $bits:literal, $imm:expr, $a:expr, logical) => {{
        if $imm as u32 >= $bits {
            cast(<$v>::from_bits(0))
        } else {
            op!($f, $v; $a, <$v>::splat($imm as $lane))
        }
    }};
    ($f:ident, $v:ty, $lane:ty, $bits:literal, $imm:expr, $a:expr, arith) => {{
        let n = if $imm as u32 >= $bits { $bits - 1 } else { $imm as u32 };
        op!($f, $v; $a, <$v>::splat(n as $lane))
    }};
}

impl i16x16 {
    #[inline(always)]
    const fn splat(x: i16) -> Self {
        Self([x; 16])
    }
    #[inline(always)]
    const fn from_bits(x: i16) -> Self {
        Self([x; 16])
    }
}
impl i32x8 {
    #[inline(always)]
    const fn splat(x: i32) -> Self {
        Self([x; 8])
    }
}
impl u32x8 {
    #[inline(always)]
    const fn splat(x: u32) -> Self {
        Self([x; 8])
    }
    #[inline(always)]
    const fn from_bits(x: u32) -> Self {
        Self([x; 8])
    }
}
impl i16x8 {
    #[inline(always)]
    const fn splat(x: i16) -> Self {
        Self([x; 8])
    }
}
impl u32x4 {
    #[inline(always)]
    const fn splat(x: u32) -> Self {
        Self([x; 4])
    }
    #[inline(always)]
    const fn from_bits(x: u32) -> Self {
        Self([x; 4])
    }
}
impl i64x2 {
    #[inline(always)]
    const fn splat(x: i64) -> Self {
        Self([x; 2])
    }
    #[inline(always)]
    const fn from_bits(x: i64) -> Self {
        Self([x; 2])
    }
}

#[inline(always)]
pub fn _mm256_slli_epi16<const IMM8: i32>(a: __m256i) -> __m256i {
    shift_imm!(simd_shl, i16x16, i16, 16, IMM8, a, logical)
}
#[inline(always)]
pub fn _mm256_slli_epi32<const IMM8: i32>(a: __m256i) -> __m256i {
    shift_imm!(simd_shl, u32x8, u32, 32, IMM8, a, logical)
}
#[inline(always)]
pub fn _mm256_srli_epi32<const IMM8: i32>(a: __m256i) -> __m256i {
    shift_imm!(simd_shr, u32x8, u32, 32, IMM8, a, logical)
}
#[inline(always)]
pub fn _mm256_srai_epi16<const IMM8: i32>(a: __m256i) -> __m256i {
    shift_imm!(simd_shr, i16x16, i16, 16, IMM8, a, arith)
}
#[inline(always)]
pub fn _mm256_srai_epi32<const IMM8: i32>(a: __m256i) -> __m256i {
    shift_imm!(simd_shr, i32x8, i32, 32, IMM8, a, arith)
}

// ================================================================== 128-bit

// -- construct, cast, extract

#[inline(always)]
pub fn _mm_setzero_ps() -> __m128 {
    __m128([0.0; 4])
}
#[inline(always)]
pub fn _mm_setzero_si128() -> __m128i {
    __m128i([0; 2])
}
#[inline(always)]
pub fn _mm_set1_ps(a: f32) -> __m128 {
    __m128([a; 4])
}
#[inline(always)]
pub fn _mm_set1_pd(a: f64) -> __m128d {
    __m128d([a; 2])
}
#[inline(always)]
pub fn _mm_set1_epi8(a: i8) -> __m128i {
    cast(i8x16([a; 16]))
}
#[inline(always)]
pub fn _mm_set1_epi16(a: i16) -> __m128i {
    cast(i16x8([a; 8]))
}
#[inline(always)]
pub fn _mm_set1_epi32(a: i32) -> __m128i {
    cast(i32x4([a; 4]))
}
#[inline(always)]
pub fn _mm_set1_epi64x(a: i64) -> __m128i {
    __m128i([a; 2])
}
/// Lanes high to low: lane 0 is `d`.
#[inline(always)]
pub fn _mm_set_ps(a: f32, b: f32, c: f32, d: f32) -> __m128 {
    __m128([d, c, b, a])
}
/// Lanes high to low: lane 0 is `b`.
#[inline(always)]
pub fn _mm_set_pd(a: f64, b: f64) -> __m128d {
    __m128d([b, a])
}
/// `[a, 0.0]`.
#[inline(always)]
pub fn _mm_set_sd(a: f64) -> __m128d {
    __m128d([a, 0.0])
}
/// Lanes high to low: lane 0 is `e0`.
#[inline(always)]
pub fn _mm_set_epi32(e3: i32, e2: i32, e1: i32, e0: i32) -> __m128i {
    cast(i32x4([e0, e1, e2, e3]))
}
/// Lanes high to low: lane 0 is `e0`.
#[inline(always)]
pub fn _mm_set_epi64x(e1: i64, e0: i64) -> __m128i {
    __m128i([e0, e1])
}
/// Lanes in argument order.
#[inline(always)]
pub fn _mm_setr_epi32(e0: i32, e1: i32, e2: i32, e3: i32) -> __m128i {
    cast(i32x4([e0, e1, e2, e3]))
}
/// Lanes in argument order.
#[inline(always)]
pub fn _mm_setr_epi8(
    e0: i8,
    e1: i8,
    e2: i8,
    e3: i8,
    e4: i8,
    e5: i8,
    e6: i8,
    e7: i8,
    e8: i8,
    e9: i8,
    e10: i8,
    e11: i8,
    e12: i8,
    e13: i8,
    e14: i8,
    e15: i8,
) -> __m128i {
    cast(i8x16([
        e0, e1, e2, e3, e4, e5, e6, e7, e8, e9, e10, e11, e12, e13, e14, e15,
    ]))
}
/// `[a, 0]`.
#[inline(always)]
pub fn _mm_cvtsi64_si128(a: i64) -> __m128i {
    __m128i([a, 0])
}
#[inline(always)]
pub fn _mm_castsi128_ps(a: __m128i) -> __m128 {
    cast(a)
}
#[inline(always)]
pub fn _mm_castsi128_pd(a: __m128i) -> __m128d {
    cast(a)
}
#[inline(always)]
pub fn _mm_castpd_si128(a: __m128d) -> __m128i {
    cast(a)
}
#[inline(always)]
pub fn _mm_cvtss_f32(a: __m128) -> f32 {
    // SAFETY: lane 0 of four.
    unsafe { simd_extract(a, 0) }
}
#[inline(always)]
pub fn _mm_cvtsd_f64(a: __m128d) -> f64 {
    // SAFETY: lane 0 of two.
    unsafe { simd_extract(a, 0) }
}
#[inline(always)]
pub fn _mm_cvtsi128_si32(a: __m128i) -> i32 {
    // SAFETY: lane 0 of four.
    unsafe { simd_extract(cast::<_, i32x4>(a), 0) }
}
#[inline(always)]
pub fn _mm_cvtsi128_si64(a: __m128i) -> i64 {
    // SAFETY: lane 0 of two.
    unsafe { simd_extract(a, 0) }
}
#[inline(always)]
pub fn _mm_extract_epi64<const IMM1: i32>(a: __m128i) -> i64 {
    // SAFETY: constant lane below two.
    unsafe { simd_extract(a, const { IMM1 as u32 & 1 }) }
}
/// `a` with 16-bit lane `IMM8 & 7` set to the low 16 bits of `i`.
#[inline(always)]
pub fn _mm_insert_epi16<const IMM8: i32>(a: __m128i, i: i32) -> __m128i {
    // SAFETY: constant lane below eight.
    cast(unsafe { simd_insert(cast::<_, i16x8>(a), const { IMM8 as u32 & 7 }, i as i16) })
}

// -- memory

#[inline(always)]
pub unsafe fn _mm_loadu_ps(p: *const f32) -> __m128 {
    // SAFETY: caller: 16 readable bytes.
    unsafe { read(p.cast()) }
}
#[inline(always)]
pub unsafe fn _mm_loadu_si128(p: *const __m128i) -> __m128i {
    // SAFETY: caller: 16 readable bytes.
    unsafe { read(p.cast()) }
}
/// 8 bytes into lane 0, lane 1 zero.
#[inline(always)]
pub unsafe fn _mm_loadl_epi64(p: *const __m128i) -> __m128i {
    // SAFETY: caller: 8 readable bytes.
    __m128i([unsafe { read::<i64>(p.cast()) }, 0])
}
/// 8 bytes into lane 0, lane 1 zero.
#[inline(always)]
pub unsafe fn _mm_loadu_si64(p: *const u8) -> __m128i {
    // SAFETY: caller: 8 readable bytes.
    __m128i([unsafe { read::<i64>(p) }, 0])
}
#[inline(always)]
pub unsafe fn _mm_storeu_ps(p: *mut f32, a: __m128) {
    // SAFETY: caller: 16 writable bytes.
    unsafe { write(p.cast(), a) }
}
#[inline(always)]
pub unsafe fn _mm_storeu_si128(p: *mut __m128i, a: __m128i) {
    // SAFETY: caller: 16 writable bytes.
    unsafe { write(p.cast(), a) }
}
/// Lane 0 (8 bytes).
#[inline(always)]
pub unsafe fn _mm_storel_epi64(p: *mut __m128i, a: __m128i) {
    // SAFETY: caller: 8 writable bytes.
    unsafe { write::<i64>(p.cast(), simd_extract(a, 0)) }
}

// -- float arithmetic

#[inline(always)]
pub fn _mm_add_ps(a: __m128, b: __m128) -> __m128 {
    op!(simd_add, __m128; a, b)
}
#[inline(always)]
pub fn _mm_sub_ps(a: __m128, b: __m128) -> __m128 {
    op!(simd_sub, __m128; a, b)
}
#[inline(always)]
pub fn _mm_mul_ps(a: __m128, b: __m128) -> __m128 {
    op!(simd_mul, __m128; a, b)
}
#[inline(always)]
pub fn _mm_div_ps(a: __m128, b: __m128) -> __m128 {
    op!(simd_div, __m128; a, b)
}
#[inline(always)]
pub fn _mm_sqrt_ps(a: __m128) -> __m128 {
    op!(simd_fsqrt, __m128; a)
}
#[inline(always)]
pub fn _mm_add_pd(a: __m128d, b: __m128d) -> __m128d {
    op!(simd_add, __m128d; a, b)
}
#[inline(always)]
pub fn _mm_sub_pd(a: __m128d, b: __m128d) -> __m128d {
    op!(simd_sub, __m128d; a, b)
}
#[inline(always)]
pub fn _mm_mul_pd(a: __m128d, b: __m128d) -> __m128d {
    op!(simd_mul, __m128d; a, b)
}
/// `[a0 + b0, a1, a2, a3]`.
#[inline(always)]
pub fn _mm_add_ss(a: __m128, b: __m128) -> __m128 {
    shuffle!(_mm_add_ps(a, b), a, [0, 5, 6, 7])
}
/// `a * b + c`, one rounding.
#[inline(always)]
pub fn _mm_fmadd_ps(a: __m128, b: __m128, c: __m128) -> __m128 {
    op!(simd_fma, __m128; a, b, c)
}
/// `a * b + c`, one rounding.
#[inline(always)]
pub fn _mm_fmadd_pd(a: __m128d, b: __m128d, c: __m128d) -> __m128d {
    op!(simd_fma, __m128d; a, b, c)
}
/// `[a0 * b0 + c0, a1]`, one rounding.
#[inline(always)]
pub fn _mm_fmadd_sd(a: __m128d, b: __m128d, c: __m128d) -> __m128d {
    shuffle!(_mm_fmadd_pd(a, b, c), a, [0, 3])
}
/// `a * b - c`, one rounding.
#[inline(always)]
pub fn _mm_fmsub_ps(a: __m128, b: __m128, c: __m128) -> __m128 {
    _mm_fmadd_ps(a, b, op!(simd_neg, __m128; c))
}
/// `a * b - c`, one rounding.
#[inline(always)]
pub fn _mm_fmsub_pd(a: __m128d, b: __m128d, c: __m128d) -> __m128d {
    _mm_fmadd_pd(a, b, op!(simd_neg, __m128d; c))
}
/// `-(a * b) + c`, one rounding.
#[inline(always)]
pub fn _mm_fnmadd_ps(a: __m128, b: __m128, c: __m128) -> __m128 {
    _mm_fmadd_ps(op!(simd_neg, __m128; a), b, c)
}
#[inline(always)]
pub fn _mm_cmpeq_ps(a: __m128, b: __m128) -> __m128 {
    cmp_f(a, b, 0)
}
#[inline(always)]
pub fn _mm_cmplt_ps(a: __m128, b: __m128) -> __m128 {
    cmp_f(a, b, 1)
}
#[inline(always)]
pub fn _mm_cmple_ps(a: __m128, b: __m128) -> __m128 {
    cmp_f(a, b, 2)
}
#[inline(always)]
pub fn _mm_cmpgt_ps(a: __m128, b: __m128) -> __m128 {
    cmp_f(b, a, 1)
}
/// Ordered compares (false where either lane is NaN): 0 `==`, 1 `<`, 2 `<=`. `op` is a constant after inlining.
#[inline(always)]
fn cmp_f(a: __m128, b: __m128, op: u32) -> __m128 {
    // SAFETY: lane-wise float compares into an integer mask.
    let m: i32x4 = unsafe {
        match op {
            0 => simd_eq(a, b),
            1 => simd_lt(a, b),
            _ => simd_le(a, b),
        }
    };
    cast(m)
}

// -- float bit ops, shuffles, conversions

#[inline(always)]
pub fn _mm_and_ps(a: __m128, b: __m128) -> __m128 {
    op!(simd_and, u32x4; a, b)
}
/// `!a & b`.
#[inline(always)]
pub fn _mm_andnot_ps(a: __m128, b: __m128) -> __m128 {
    let not_a: u32x4 = op!(simd_xor, u32x4; a, u32x4([!0; 4]));
    op!(simd_and, u32x4; not_a, b)
}
#[inline(always)]
pub fn _mm_xor_ps(a: __m128, b: __m128) -> __m128 {
    op!(simd_xor, u32x4; a, b)
}
#[inline(always)]
pub fn _mm_xor_pd(a: __m128d, b: __m128d) -> __m128d {
    op!(simd_xor, i64x2; a, b)
}
#[inline(always)]
pub fn _mm_movemask_ps(a: __m128) -> i32 {
    movemask!(i32x4, ZERO_I32X4, u8, a)
}
/// Lane `i` from `b` where bit `i` of `IMM4` is set.
#[inline(always)]
pub fn _mm_blend_ps<const IMM4: i32>(a: __m128, b: __m128) -> __m128 {
    shuffle!(a, b, {
        let mut idx = [0u32; 4];
        let mut i = 0;
        while i < 4 {
            idx[i] = if (IMM4 >> i) & 1 != 0 {
                4 + i as u32
            } else {
                i as u32
            };
            i += 1;
        }
        idx
    })
}
/// Lanes `MASK[1:0]`, `MASK[3:2]` of `a`, then `MASK[5:4]`, `MASK[7:6]` of `b`.
#[inline(always)]
pub fn _mm_shuffle_ps<const MASK: i32>(a: __m128, b: __m128) -> __m128 {
    shuffle!(a, b, {
        let m = imm4(MASK);
        [m[0], m[1], m[2] + 4, m[3] + 4]
    })
}
#[inline(always)]
pub fn _mm_permute_ps<const IMM8: i32>(a: __m128) -> __m128 {
    shuffle!(a, a, imm4(IMM8))
}
/// Lane `i` = `a[(b[i] >> 1) & 1]`.
#[inline(always)]
pub fn _mm_permutevar_pd(a: __m128d, b: __m128i) -> __m128d {
    // SAFETY: plain vector instruction.
    unsafe { vpermilvarpd(a, cast(b)) }
}
#[inline(always)]
pub fn _mm_unpacklo_ps(a: __m128, b: __m128) -> __m128 {
    shuffle!(a, b, [0, 4, 1, 5])
}
#[inline(always)]
pub fn _mm_unpackhi_ps(a: __m128, b: __m128) -> __m128 {
    shuffle!(a, b, [2, 6, 3, 7])
}
#[inline(always)]
pub fn _mm_unpacklo_pd(a: __m128d, b: __m128d) -> __m128d {
    shuffle!(a, b, [0, 2])
}
#[inline(always)]
pub fn _mm_unpackhi_pd(a: __m128d, b: __m128d) -> __m128d {
    shuffle!(a, b, [1, 3])
}
/// `[a0, a1, b0, b1]`.
#[inline(always)]
pub fn _mm_movelh_ps(a: __m128, b: __m128) -> __m128 {
    shuffle!(a, b, [0, 1, 4, 5])
}
/// `[b2, b3, a2, a3]`.
#[inline(always)]
pub fn _mm_movehl_ps(a: __m128, b: __m128) -> __m128 {
    shuffle!(a, b, [6, 7, 2, 3])
}
/// `[a1, a1, a3, a3]`.
#[inline(always)]
pub fn _mm_movehdup_ps(a: __m128) -> __m128 {
    shuffle!(a, a, [1, 1, 3, 3])
}
/// `[a0, a0]`.
#[inline(always)]
pub fn _mm_movedup_pd(a: __m128d) -> __m128d {
    shuffle!(a, a, [0, 0])
}
/// `[b0, a1]`.
#[inline(always)]
pub fn _mm_move_sd(a: __m128d, b: __m128d) -> __m128d {
    shuffle!(a, b, [2, 1])
}
/// Round per MXCSR (nearest); out of range and NaN give `i32::MIN`.
#[inline(always)]
pub fn _mm_cvtps_epi32(a: __m128) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { cvtps2dq(a) })
}
/// `[f32(a0), f32(a1), 0, 0]`, round to nearest.
#[inline(always)]
pub fn _mm_cvtpd_ps(a: __m128d) -> __m128 {
    // SAFETY: lane-wise narrowing.
    let n: f32x2 = unsafe { simd_cast(a) };
    shuffle!(n, f32x2([0.0; 2]), [0, 1, 2, 3])
}
/// Four `f32` to `f16` bits in the low 64 bits, upper zero; rounding by `IMM_ROUNDING` (`_MM_FROUND_*`).
#[inline(always)]
pub fn _mm_cvtps_ph<const IMM_ROUNDING: i32>(a: __m128) -> __m128i {
    // SAFETY: plain vector instruction, constant mode.
    cast(unsafe { vcvtps2ph(a, IMM_ROUNDING) })
}
/// Zero-extend the low 8 bytes to 8 `i16`.
#[inline(always)]
pub fn _mm_cvtepu8_epi16(a: __m128i) -> __m128i {
    let lo: u8x8 = shuffle!(
        cast::<_, u8x16>(a),
        cast::<_, u8x16>(a),
        [0, 1, 2, 3, 4, 5, 6, 7]
    );
    // SAFETY: lane-wise widening of unsigned lanes.
    cast(unsafe { simd_cast::<u8x8, i16x8>(lo) })
}

// -- integer

#[inline(always)]
pub fn _mm_and_si128(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_and, i64x2; a, b)
}
#[inline(always)]
pub fn _mm_or_si128(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_or, i64x2; a, b)
}
#[inline(always)]
pub fn _mm_xor_si128(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_xor, i64x2; a, b)
}
#[inline(always)]
pub fn _mm_add_epi16(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_add, i16x8; a, b)
}
#[inline(always)]
pub fn _mm_add_epi32(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_add, i32x4; a, b)
}
#[inline(always)]
pub fn _mm_add_epi64(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_add, i64x2; a, b)
}
#[inline(always)]
pub fn _mm_sub_epi8(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_sub, i8x16; a, b)
}
#[inline(always)]
pub fn _mm_sub_epi16(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_sub, i16x8; a, b)
}
#[inline(always)]
pub fn _mm_sub_epi32(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_sub, i32x4; a, b)
}
#[inline(always)]
pub fn _mm_adds_epi16(a: __m128i, b: __m128i) -> __m128i {
    op!(simd_saturating_add, i16x8; a, b)
}
/// `(a + b + 1) >> 1` per unsigned byte.
#[inline(always)]
pub fn _mm_avg_epu8(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { pavgb(cast(a), cast(b)) })
}
/// High 16 bits of each signed 16×16 product.
#[inline(always)]
pub fn _mm_mulhi_epi16(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { pmulhw(cast(a), cast(b)) })
}
/// `(a * b + 0x4000) >> 15` per signed 16-bit lane.
#[inline(always)]
pub fn _mm_mulhrs_epi16(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { pmulhrsw(cast(a), cast(b)) })
}
#[inline(always)]
pub fn _mm_abs_epi16(a: __m128i) -> __m128i {
    abs!(i16x8, ZERO_I16X8, a)
}
#[inline(always)]
pub fn _mm_abs_epi32(a: __m128i) -> __m128i {
    abs!(i32x4, ZERO_I32X4, a)
}
/// `a` negated where `b < 0`, zeroed where `b == 0`.
#[inline(always)]
pub fn _mm_sign_epi16(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { psignw(cast(a), cast(b)) })
}
#[inline(always)]
pub fn _mm_max_epi16(a: __m128i, b: __m128i) -> __m128i {
    minmax!(i16x8, a, b, max)
}
#[inline(always)]
pub fn _mm_max_epi32(a: __m128i, b: __m128i) -> __m128i {
    minmax!(i32x4, a, b, max)
}
#[inline(always)]
pub fn _mm_max_epu32(a: __m128i, b: __m128i) -> __m128i {
    minmax!(u32x4, a, b, max)
}
#[inline(always)]
pub fn _mm_cmpeq_epi8(a: __m128i, b: __m128i) -> __m128i {
    cmp!(simd_eq, i8x16; a, b)
}
#[inline(always)]
pub fn _mm_cmpeq_epi32(a: __m128i, b: __m128i) -> __m128i {
    cmp!(simd_eq, i32x4; a, b)
}
#[inline(always)]
pub fn _mm_cmpgt_epi8(a: __m128i, b: __m128i) -> __m128i {
    cmp!(simd_gt, i8x16; a, b)
}
#[inline(always)]
pub fn _mm_cmpgt_epi32(a: __m128i, b: __m128i) -> __m128i {
    cmp!(simd_gt, i32x4; a, b)
}
#[inline(always)]
pub fn _mm_movemask_epi8(a: __m128i) -> i32 {
    movemask!(i8x16, ZERO_I8X16, u16, a)
}
/// Byte `i` = `a[b[i] & 15]`, zero where `b[i]`'s sign bit is set.
#[inline(always)]
pub fn _mm_shuffle_epi8(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { pshufb(cast(a), cast(b)) })
}
#[inline(always)]
pub fn _mm_shuffle_epi32<const IMM8: i32>(a: __m128i) -> __m128i {
    let a = cast::<_, i32x4>(a);
    cast::<i32x4, _>(shuffle!(a, a, imm4(IMM8)))
}
/// Signed saturation to `i16`: `a` then `b`.
#[inline(always)]
pub fn _mm_packs_epi32(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { packssdw(cast(a), cast(b)) })
}
/// Unsigned saturation to `u8`: `a` then `b`.
#[inline(always)]
pub fn _mm_packus_epi16(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { packuswb(cast(a), cast(b)) })
}
/// Unsigned saturation to `u16`: `a` then `b`.
#[inline(always)]
pub fn _mm_packus_epi32(a: __m128i, b: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { packusdw(cast(a), cast(b)) })
}
#[inline(always)]
pub fn _mm_unpacklo_epi8(a: __m128i, b: __m128i) -> __m128i {
    let (a, b) = (cast::<_, i8x16>(a), cast::<_, i8x16>(b));
    cast::<i8x16, _>(shuffle!(
        a,
        b,
        [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23]
    ))
}
#[inline(always)]
pub fn _mm_unpackhi_epi8(a: __m128i, b: __m128i) -> __m128i {
    let (a, b) = (cast::<_, i8x16>(a), cast::<_, i8x16>(b));
    cast::<i8x16, _>(shuffle!(
        a,
        b,
        [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31]
    ))
}
#[inline(always)]
pub fn _mm_unpacklo_epi16(a: __m128i, b: __m128i) -> __m128i {
    let (a, b) = (cast::<_, i16x8>(a), cast::<_, i16x8>(b));
    cast::<i16x8, _>(shuffle!(a, b, [0, 8, 1, 9, 2, 10, 3, 11]))
}
#[inline(always)]
pub fn _mm_unpackhi_epi16(a: __m128i, b: __m128i) -> __m128i {
    let (a, b) = (cast::<_, i16x8>(a), cast::<_, i16x8>(b));
    cast::<i16x8, _>(shuffle!(a, b, [4, 12, 5, 13, 6, 14, 7, 15]))
}
#[inline(always)]
pub fn _mm_unpacklo_epi32(a: __m128i, b: __m128i) -> __m128i {
    let (a, b) = (cast::<_, i32x4>(a), cast::<_, i32x4>(b));
    cast::<i32x4, _>(shuffle!(a, b, [0, 4, 1, 5]))
}
#[inline(always)]
pub fn _mm_unpackhi_epi32(a: __m128i, b: __m128i) -> __m128i {
    let (a, b) = (cast::<_, i32x4>(a), cast::<_, i32x4>(b));
    cast::<i32x4, _>(shuffle!(a, b, [2, 6, 3, 7]))
}
#[inline(always)]
pub fn _mm_unpacklo_epi64(a: __m128i, b: __m128i) -> __m128i {
    shuffle!(a, b, [0, 2])
}
#[inline(always)]
pub fn _mm_unpackhi_epi64(a: __m128i, b: __m128i) -> __m128i {
    shuffle!(a, b, [1, 3])
}
#[inline(always)]
pub fn _mm_slli_epi32<const IMM8: i32>(a: __m128i) -> __m128i {
    shift_imm!(simd_shl, u32x4, u32, 32, IMM8, a, logical)
}
#[inline(always)]
pub fn _mm_slli_epi64<const IMM8: i32>(a: __m128i) -> __m128i {
    shift_imm!(simd_shl, i64x2, i64, 64, IMM8, a, logical)
}
#[inline(always)]
pub fn _mm_srai_epi16<const IMM8: i32>(a: __m128i) -> __m128i {
    shift_imm!(simd_shr, i16x8, i16, 16, IMM8, a, arith)
}
/// Per 32-bit lane `a << count`, zero where `count` (unsigned) is 32 or more.
#[inline(always)]
pub fn _mm_sllv_epi32(a: __m128i, count: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    cast(unsafe { psllvd(cast(a), cast(count)) })
}
/// The whole register shifted right by `IMM8` bytes, zero filled (all zero from 16).
#[inline(always)]
pub fn _mm_srli_si128<const IMM8: i32>(a: __m128i) -> __m128i {
    let a = cast::<_, i8x16>(a);
    cast::<i8x16, _>(shuffle!(a, ZERO_I8X16, {
        let s = IMM8 as u32 & 0xFF;
        let mut idx = [0u32; 16];
        let mut i = 0;
        while i < 16 {
            let j = s + i as u32;
            idx[i] = if j < 16 { j } else { 16 };
            i += 1;
        }
        idx
    }))
}

// -- scalar extensions (SSE4.2 CRC, AES-NI)

/// CRC-32C of the 8 bytes of `v`, continuing `crc` (upper 32 bits ignored, result zero-extended).
#[inline(always)]
pub fn _mm_crc32_u64(crc: u64, v: u64) -> u64 {
    // SAFETY: plain scalar instruction.
    unsafe { crc32_64(crc, v) }
}
/// One AES encryption round. AES-NI is outside x86-64-v3: call it from a function with
/// `#[target_feature(enable = "aes")]` (it inlines there).
#[inline]
#[target_feature(enable = "aes")]
pub fn _mm_aesenc_si128(a: __m128i, round_key: __m128i) -> __m128i {
    // SAFETY: plain vector instruction.
    unsafe { aesenc(a, round_key) }
}

/// Inline assembly.
#[rustc_builtin_macro]
pub macro asm("assembly template", $(operands,)* $(options($(option),*))?) {
    /* compiler built-in */
}

/// Module-level assembly.
#[rustc_builtin_macro]
pub macro global_asm("assembly template", $(operands,)* $(options($(option),*))?) {
    /* compiler built-in */
}

/// A naked function's body.
#[rustc_builtin_macro]
pub macro naked_asm("assembly template", $(operands,)* $(options($(option),*))?) {
    /* compiler built-in */
}
