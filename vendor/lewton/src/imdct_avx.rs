// ANVIL-PATCH: AVX2 + FMA inverse MDCT (new file; the scalar stb_vorbis translation in imdct.rs stays as the
// fallback for blocksizes below 256 and for builds without AVX2 + FMA, and as the reference).
//
// The IMDCT of N = 2^bs points (M = N/2 coefficients in, N samples out) is a length-M DCT-IV with the output
// mirrored out to N samples, and the DCT-IV is a P = M/2 point complex FFT between a pre- and a post-twiddle:
//
//   z[n] = (X[2n] + i X[M-1-2n]) * exp(-i pi (n + 1/4) / M)        n = 0..P
//   Z    = FFT_P(z)
//   c[k] = Z[k] * exp(-i pi k / M)                                  k = 0..P
//   Y[2k] = Re c[k],  Y[M-1-2k] = -Im c[k]                         (the DCT-IV of X)
//   y[i]  =  Y[i + M/2] (i < M/2),  -Y[3M/2 - 1 - i] (M/2 <= i < 3M/2),  -Y[i - 3M/2] (i >= 3M/2)
//
// The FFT runs on split real / imaginary arrays (8 lanes of f32 per AVX register) as a radix-8 first pass over
// vectors strided P/8 apart (fused with the pre-twiddle; its 8x8 transposed store is the Stockham autosort of the
// first three radix-2 stages) followed by radix-2 Stockham passes whose inner loops are contiguous. The output
// assembly is fused with the post-twiddle. Twiddles come from `FftTables` (f64 sin / cos at header time).
//
// Accuracy: all arithmetic is f32 (FMA contracted); the result differs from the scalar translation by rounding
// only, about 1e-6 relative to the largest output (a few ulp of the block's peak), far below 16-bit quantisation.
//
// Invariants: bs >= 8 (so P >= 64 and P/8 is a multiple of 8), `buffer.len() == 1 << bs`, the coefficients are in
// `buffer[..M]`, the result replaces all of `buffer`.

use alloc::vec::Vec;
use core::arch::x86_64::*;
use header_cached::{CachedBlocksizeDerived, FftTables};

#[inline(always)]
unsafe fn ld(p: *const f32) -> __m256 {
	_mm256_loadu_ps(p)
}

#[inline(always)]
unsafe fn st(p: *mut f32, v: __m256) {
	_mm256_storeu_ps(p, v)
}

/// Lane order 7..0.
#[inline(always)]
unsafe fn rev_idx() -> __m256i {
	_mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0)
}

/// (ar + i ai) * (wr + i wi).
#[inline(always)]
unsafe fn cmul(ar: __m256, ai: __m256, wr: __m256, wi: __m256) -> (__m256, __m256) {
	(
		_mm256_fmsub_ps(ar, wr, _mm256_mul_ps(ai, wi)),
		_mm256_fmadd_ps(ar, wi, _mm256_mul_ps(ai, wr)),
	)
}

/// z[n..n+8] of the pre-twiddled input: `x` is the M coefficients, `m` = M.
#[inline(always)]
unsafe fn pre(x: *const f32, m: usize, n: usize, wr: *const f32, wi: *const f32) -> (__m256, __m256) {
	let a = ld(x.add(2 * n));
	let b = ld(x.add(2 * n + 8));
	// X[2n], X[2n+2], .. ascending.
	let ev = _mm256_permute4x64_ps_(_mm256_shuffle_ps::<0x88>(a, b));
	let c = ld(x.add(m - 2 * n - 16));
	let d = ld(x.add(m - 2 * n - 8));
	// X[M-1-2n], X[M-3-2n], .. descending.
	let od = _mm256_permutevar8x32_ps(
		_mm256_shuffle_ps::<0xDD>(c, d),
		_mm256_setr_epi32(7, 6, 3, 2, 5, 4, 1, 0),
	);
	cmul(ev, od, ld(wr.add(n)), ld(wi.add(n)))
}

/// Qword order 0, 2, 1, 3.
#[inline(always)]
unsafe fn _mm256_permute4x64_ps_(v: __m256) -> __m256 {
	_mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(v)))
}

/// 8x8 transpose of `r`.
#[inline(always)]
unsafe fn transpose(r: [__m256; 8]) -> [__m256; 8] {
	let t0 = _mm256_unpacklo_ps(r[0], r[1]);
	let t1 = _mm256_unpackhi_ps(r[0], r[1]);
	let t2 = _mm256_unpacklo_ps(r[2], r[3]);
	let t3 = _mm256_unpackhi_ps(r[2], r[3]);
	let t4 = _mm256_unpacklo_ps(r[4], r[5]);
	let t5 = _mm256_unpackhi_ps(r[4], r[5]);
	let t6 = _mm256_unpacklo_ps(r[6], r[7]);
	let t7 = _mm256_unpackhi_ps(r[6], r[7]);
	let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
	let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
	let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
	let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
	let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
	let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
	let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
	let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);
	[
		_mm256_permute2f128_ps::<0x20>(s0, s4),
		_mm256_permute2f128_ps::<0x20>(s1, s5),
		_mm256_permute2f128_ps::<0x20>(s2, s6),
		_mm256_permute2f128_ps::<0x20>(s3, s7),
		_mm256_permute2f128_ps::<0x31>(s0, s4),
		_mm256_permute2f128_ps::<0x31>(s1, s5),
		_mm256_permute2f128_ps::<0x31>(s2, s6),
		_mm256_permute2f128_ps::<0x31>(s3, s7),
	]
}

/// The 8-point DFT across the eight vectors (`re[t]`, `im[t]`): returns d_r = sum_t x_t W8^(r t).
#[inline(always)]
unsafe fn dft8(re: [__m256; 8], im: [__m256; 8]) -> ([__m256; 8], [__m256; 8]) {
	let c = _mm256_set1_ps(::core::f32::consts::FRAC_1_SQRT_2);
	// Stage 1: a_t = x_t + x_{t+4}; b_t = (x_t - x_{t+4}) W8^t.
	let (mut ar, mut ai, mut br, mut bi) = ([re[0]; 4], [im[0]; 4], [re[0]; 4], [im[0]; 4]);
	for t in 0..4 {
		ar[t] = _mm256_add_ps(re[t], re[t + 4]);
		ai[t] = _mm256_add_ps(im[t], im[t + 4]);
		br[t] = _mm256_sub_ps(re[t], re[t + 4]);
		bi[t] = _mm256_sub_ps(im[t], im[t + 4]);
	}
	// W8^1 = c (1 - i), W8^2 = -i, W8^3 = c (-1 - i).
	let (r1, i1) = (br[1], bi[1]);
	br[1] = _mm256_mul_ps(c, _mm256_add_ps(r1, i1));
	bi[1] = _mm256_mul_ps(c, _mm256_sub_ps(i1, r1));
	let (r2, i2) = (br[2], bi[2]);
	br[2] = i2;
	bi[2] = _mm256_sub_ps(_mm256_setzero_ps(), r2);
	let (r3, i3) = (br[3], bi[3]);
	br[3] = _mm256_mul_ps(c, _mm256_sub_ps(i3, r3));
	bi[3] = _mm256_sub_ps(_mm256_setzero_ps(), _mm256_mul_ps(c, _mm256_add_ps(r3, i3)));
	let mut dr = [_mm256_setzero_ps(); 8];
	let mut di = [_mm256_setzero_ps(); 8];
	// Stage 2: a 4-point DFT of `a` (even r) and of `b` (odd r).
	for h in 0..2 {
		let (vr, vi) = if h == 0 { (&ar, &ai) } else { (&br, &bi) };
		let e0r = _mm256_add_ps(vr[0], vr[2]);
		let e0i = _mm256_add_ps(vi[0], vi[2]);
		let e1r = _mm256_sub_ps(vr[0], vr[2]);
		let e1i = _mm256_sub_ps(vi[0], vi[2]);
		let o0r = _mm256_add_ps(vr[1], vr[3]);
		let o0i = _mm256_add_ps(vi[1], vi[3]);
		// (v1 - v3) * -i
		let o1r = _mm256_sub_ps(vi[1], vi[3]);
		let o1i = _mm256_sub_ps(vr[3], vr[1]);
		dr[h] = _mm256_add_ps(e0r, o0r);
		di[h] = _mm256_add_ps(e0i, o0i);
		dr[h + 2] = _mm256_add_ps(e1r, o1r);
		di[h + 2] = _mm256_add_ps(e1i, o1i);
		dr[h + 4] = _mm256_sub_ps(e0r, o0r);
		di[h + 4] = _mm256_sub_ps(e0i, o0i);
		dr[h + 6] = _mm256_sub_ps(e1r, o1r);
		di[h + 6] = _mm256_sub_ps(e1i, o1i);
	}
	(dr, di)
}

/// First FFT pass: pre-twiddle + radix-8 across vectors P/8 apart + twiddle + transposed store; the output
/// (`out_re`, `out_im`: P each) is the Stockham state after three radix-2 passes (stride 8, P/8 points).
#[inline(always)]
unsafe fn front(x: *const f32, t: &FftTables, p: usize, out_re: *mut f32, out_im: *mut f32) {
	let q = p / 8;
	let m = 2 * p;
	let mut c = 0;
	while c < q {
		let mut zr = [_mm256_setzero_ps(); 8];
		let mut zi = [_mm256_setzero_ps(); 8];
		for k in 0..8 {
			let (r, i) = pre(x, m, k * q + c, t.pre_re.as_ptr(), t.pre_im.as_ptr());
			zr[k] = r;
			zi[k] = i;
		}
		let (mut dr, mut di) = dft8(zr, zi);
		for r in 1..8 {
			let o = (r - 1) * q + c;
			let (a, b) = cmul(
				dr[r],
				di[r],
				ld(t.front_re.as_ptr().add(o)),
				ld(t.front_im.as_ptr().add(o)),
			);
			dr[r] = a;
			di[r] = b;
		}
		let tr = transpose(dr);
		let ti = transpose(di);
		for l in 0..8 {
			st(out_re.add(8 * (c + l)), tr[l]);
			st(out_im.add(8 * (c + l)), ti[l]);
		}
		c += 8;
	}
}

/// One radix-2 Stockham pass over `n` points at stride `s` (n * s = P), s a multiple of 8.
#[inline(always)]
unsafe fn pass(
	p: usize,
	n: usize,
	s: usize,
	sr: *const f32,
	si: *const f32,
	dr: *mut f32,
	di: *mut f32,
	t: &FftTables,
) {
	let half = p / 2;
	let m = n / 2;
	for j in 0..m {
		let wr = _mm256_set1_ps(*t.tw_re.get_unchecked(j * s));
		let wi = _mm256_set1_ps(*t.tw_im.get_unchecked(j * s));
		let mut q = 0;
		while q < s {
			let i0 = s * j + q;
			let (ar, ai) = (ld(sr.add(i0)), ld(si.add(i0)));
			let (br, bi) = (ld(sr.add(i0 + half)), ld(si.add(i0 + half)));
			let o0 = 2 * s * j + q;
			st(dr.add(o0), _mm256_add_ps(ar, br));
			st(di.add(o0), _mm256_add_ps(ai, bi));
			let (xr, xi) = cmul(_mm256_sub_ps(ar, br), _mm256_sub_ps(ai, bi), wr, wi);
			st(dr.add(o0 + s), xr);
			st(di.add(o0 + s), xi);
			q += 8;
		}
	}
}

/// Interleaves `e` (even slots) and `o` (odd slots) into 16 floats at `dst`.
#[inline(always)]
unsafe fn weave(dst: *mut f32, e: __m256, o: __m256) {
	let lo = _mm256_unpacklo_ps(e, o);
	let hi = _mm256_unpackhi_ps(e, o);
	st(dst, _mm256_permute2f128_ps::<0x20>(lo, hi));
	st(dst.add(8), _mm256_permute2f128_ps::<0x31>(lo, hi));
}

/// Post-twiddle of the FFT result (`zr`, `zi`: P each) fused with the DCT-IV -> IMDCT output assembly into
/// `y` (N = 4P samples).
#[inline(always)]
unsafe fn post(zr: *const f32, zi: *const f32, t: &FftTables, p: usize, y: *mut f32) {
	let rv = rev_idx();
	let neg = _mm256_set1_ps(-0.0);
	let mut kb = 0;
	while kb < p / 2 {
		let kh = p - 8 - kb;
		let (clr, cli) = cmul(
			ld(zr.add(kb)),
			ld(zi.add(kb)),
			ld(t.post_re.as_ptr().add(kb)),
			ld(t.post_im.as_ptr().add(kb)),
		);
		let (chr, chi) = cmul(
			ld(zr.add(kh)),
			ld(zi.add(kh)),
			ld(t.post_re.as_ptr().add(kh)),
			ld(t.post_im.as_ptr().add(kh)),
		);
		let rchr = _mm256_permutevar8x32_ps(chr, rv);
		let rchi = _mm256_permutevar8x32_ps(chi, rv);
		let rclr = _mm256_permutevar8x32_ps(clr, rv);
		let rcli = _mm256_permutevar8x32_ps(cli, rv);
		weave(y.add(3 * p + 2 * kb), _mm256_xor_ps(clr, neg), rchi);
		weave(y.add(p + 2 * kb), cli, _mm256_xor_ps(rchr, neg));
		weave(y.add(p + 2 * kh), chi, _mm256_xor_ps(rclr, neg));
		weave(y.add(2 * kh - p), chr, _mm256_xor_ps(rcli, neg));
		kb += 8;
	}
}

pub fn inverse_mdct(cached_bd: &CachedBlocksizeDerived, buffer: &mut [f32], bs: u8, buf2: &mut Vec<f32>) {
	let n = buffer.len();
	assert_eq!(n, 1 << bs);
	assert!(bs >= 8);
	let p = n / 4;
	let t = &cached_bd.fft;
	debug_assert_eq!(t.pre_re.len(), p);
	debug_assert_eq!(t.tw_re.len(), p / 2);
	// The scratch is written before it is read, so it needs no clearing, only the length.
	if buf2.len() < n {
		buf2.resize(n, 0.0);
	}
	let x = buffer.as_mut_ptr();
	let s = buf2.as_mut_ptr();
	// SAFETY: every access below stays inside `buffer` (n floats), `buf2` (n floats = 4 arrays of P) or the
	// tables, whose lengths follow from bs >= 8 (see `compute_fft_tables`); AVX2 + FMA are enabled for the
	// whole build (the module is compiled only then).
	unsafe {
		let (mut sr, mut si) = (s, s.add(p));
		let (mut dr, mut di) = (s.add(2 * p), s.add(3 * p));
		front(x, t, p, sr, si);
		let mut len = p / 8;
		let mut stride = 8;
		while len >= 2 {
			pass(p, len, stride, sr, si, dr, di, t);
			::core::mem::swap(&mut sr, &mut dr);
			::core::mem::swap(&mut si, &mut di);
			len /= 2;
			stride *= 2;
		}
		post(sr, si, t, p, x);
	}
}
