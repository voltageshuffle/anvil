//! The mixer's AVX2 + FMA kernels (the x86-64-v3 baseline of `.cargo/config.toml`; the CPU must have
//! both, as the engine requires): 8-frame chunks of the linear-interpolating voice sum and the output clamp.
//!
//! No `vgather` anywhere: see `taps`.
//!
//! Precision: the gain ramp is evaluated as `gain + step * (k + 1)` per chunk (f32 FMA) instead of accumulated
//! frame by frame, and `lerp` is `a + (b - a) * t` fused; both differ from the scalar loops by a few ulp of the
//! sample (about 1e-7 relative), inaudible and far below 16-bit quantisation. Positions are f64 `pos + k * step`.

// Every function here is an AVX2 + FMA kernel called in a build and on a CPU that have them (the engine's baseline).
#![allow(unsafe_op_in_unsafe_fn)]

use core::arch::x86_64::*;

/// `dst[i] = src[i]` clamped to ±1; a NaN becomes -1.0 (`vmaxps` returns its second operand on NaN), so no NaN
/// reaches the device. `src.len() == dst.len()`.
#[inline]
pub(super) fn clamp_into(src: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len().min(dst.len());
    // SAFETY: every access is inside the first `n` floats of both slices; AVX2 is the build baseline.
    unsafe {
        let (lo, hi) = (_mm256_set1_ps(-1.0), _mm256_set1_ps(1.0));
        let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(s.add(i));
            _mm256_storeu_ps(
                d.add(i),
                anvil_platform::simd::min_ps256(anvil_platform::simd::max_ps256(v, lo), hi),
            );
            i += 8;
        }
        while i < n {
            // max/min, not clamp: a NaN sample becomes -1.0.
            #[allow(clippy::manual_clamp, reason = "max/min maps NaN to -1.0")]
            {
                *d.add(i) = (*s.add(i)).max(-1.0).min(1.0);
            }
            i += 1;
        }
    }
}

/// Interleaves `l` and `r` (8 each) into 16 floats and adds them to `out`.
#[inline(always)]
unsafe fn add_weave(out: *mut f32, l: __m256, r: __m256) {
    let lo = _mm256_unpacklo_ps(l, r);
    let hi = _mm256_unpackhi_ps(l, r);
    let a = _mm256_permute2f128_ps::<0x20>(lo, hi);
    let b = _mm256_permute2f128_ps::<0x31>(lo, hi);
    _mm256_storeu_ps(out, _mm256_add_ps(_mm256_loadu_ps(out), a));
    _mm256_storeu_ps(out.add(8), _mm256_add_ps(_mm256_loadu_ps(out.add(8)), b));
}

/// Adds `chunks * 8` output frames to `out` (interleaved stereo), frame k of the region reading the file at
/// `pos + k * step` linearly interpolated over `s` (`channels` interleaved; a mono file feeds both sides, a wider
/// one its first two) and scaled by the ramp (`gl + dl * (k + 1)`, `gr + dr * (k + 1)`).
///
/// Invariant (the caller's): each frame is in `s`, and for fractional dispatches its next frame is too;
/// `out.len() >= 16 * chunks`.
#[inline]
pub(super) fn interp(
    s: &[f32],
    channels: usize,
    pos: f64,
    step: f64,
    chunks: usize,
    out: &mut [f32],
    gl: f32,
    gr: f32,
    dl: f32,
    dr: f32,
) {
    debug_assert!(out.len() >= 16 * chunks);
    // SAFETY: the invariant above keeps every load inside `s` and every store inside `out`; AVX2 + FMA are the
    // build baseline.
    unsafe {
        let o = out.as_mut_ptr();
        let p = s.as_ptr();
        if step == 1.0 && pos == (pos as u64) as f64 {
            let i = pos as usize;
            // Whole frames: no second tap, the span only needs its own frames.
            debug_assert!((i + chunks * 8) * channels <= s.len());
            match channels {
                1 => unit_mono(p.add(i), chunks, o, gl, gr, dl, dr),
                2 => unit_stereo(p.add(2 * i), chunks, o, gl, gr, dl, dr),
                _ => unit_wide(p.add(i * channels), channels, chunks, o, gl, gr, dl, dr),
            }
        } else {
            debug_assert!(
                (last_lane(pos, step, chunks) as usize + 2) * channels <= s.len()
                    && last_lane(pos, step, chunks) < f64::from(i32::MAX)
            );
            match channels {
                1 => gather_mono(p, s.len(), pos, step, chunks, o, gl, gr, dl, dr),
                2 => gather_stereo::<false>(p, 2, pos, step, chunks, o, gl, gr, dl, dr),
                _ => gather_stereo::<true>(p, channels, pos, step, chunks, o, gl, gr, dl, dr),
            }
        }
    }
}

/// `a * b + c`, fused (the kernels' position arithmetic).
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    // SAFETY: FMA is the build baseline.
    unsafe { _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c))) }
}

/// The position of the last lane of the last chunk of a fractional dispatch of `chunks` (> 0) chunks from `pos`,
/// by the kernels' own two-level FMA expression: what a caller checks before the unsafe dispatch.
#[inline]
pub(super) fn last_lane(pos: f64, step: f64, chunks: usize) -> f64 {
    fma(7.0, step, fma(8.0 * (chunks - 1) as f64, step, pos))
}

/// Per-lane ramp gains: `g + d * [1, .., 8]`.
#[inline(always)]
unsafe fn ramp8(g: f32, d: f32) -> __m256 {
    let k = _mm256_setr_ps(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0);
    _mm256_fmadd_ps(_mm256_set1_ps(d), k, _mm256_set1_ps(g))
}

/// Whole-frame steps (`step == 1.0`, integral position): no interpolation, the file's stereo frames scaled and
/// added straight.
#[inline(always)]
unsafe fn unit_stereo(
    s: *const f32,
    chunks: usize,
    out: *mut f32,
    gl: f32,
    gr: f32,
    dl: f32,
    dr: f32,
) {
    // Interleaved gains of 4 frames: [gl + dl, gr + dr, gl + 2 dl, gr + 2 dr, ..].
    let base = _mm256_setr_ps(gl, gr, gl, gr, gl, gr, gl, gr);
    let d = _mm256_setr_ps(dl, dr, dl, dr, dl, dr, dl, dr);
    let k = _mm256_setr_ps(1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0);
    let mut g0 = _mm256_fmadd_ps(d, k, base);
    let d4 = _mm256_mul_ps(d, _mm256_set1_ps(4.0));
    let mut g1 = _mm256_add_ps(g0, d4);
    let d8 = _mm256_add_ps(d4, d4);
    for c in 0..chunks {
        let (sp, op) = (s.add(16 * c), out.add(16 * c));
        let o0 = _mm256_fmadd_ps(_mm256_loadu_ps(sp), g0, _mm256_loadu_ps(op));
        let o1 = _mm256_fmadd_ps(_mm256_loadu_ps(sp.add(8)), g1, _mm256_loadu_ps(op.add(8)));
        _mm256_storeu_ps(op, o0);
        _mm256_storeu_ps(op.add(8), o1);
        g0 = _mm256_add_ps(g0, d8);
        g1 = _mm256_add_ps(g1, d8);
    }
}

/// [`unit_stereo`] for a mono file: each sample feeds both sides.
#[inline(always)]
unsafe fn unit_mono(
    s: *const f32,
    chunks: usize,
    out: *mut f32,
    gl: f32,
    gr: f32,
    dl: f32,
    dr: f32,
) {
    let mut g0 = ramp_pairs(gl, gr, dl, dr, 0.0);
    let mut g1 = ramp_pairs(gl, gr, dl, dr, 4.0);
    let d8 = _mm256_setr_ps(
        8.0 * dl,
        8.0 * dr,
        8.0 * dl,
        8.0 * dr,
        8.0 * dl,
        8.0 * dr,
        8.0 * dl,
        8.0 * dr,
    );
    for c in 0..chunks {
        let m = _mm256_loadu_ps(s.add(8 * c));
        let lo = _mm256_unpacklo_ps(m, m);
        let hi = _mm256_unpackhi_ps(m, m);
        let a = _mm256_permute2f128_ps::<0x20>(lo, hi);
        let b = _mm256_permute2f128_ps::<0x31>(lo, hi);
        let op = out.add(16 * c);
        _mm256_storeu_ps(op, _mm256_fmadd_ps(a, g0, _mm256_loadu_ps(op)));
        _mm256_storeu_ps(
            op.add(8),
            _mm256_fmadd_ps(b, g1, _mm256_loadu_ps(op.add(8))),
        );
        g0 = _mm256_add_ps(g0, d8);
        g1 = _mm256_add_ps(g1, d8);
    }
}

/// Whole-frame steps in a wider file: load only the first two channels of each frame.
#[inline(always)]
unsafe fn unit_wide(
    s: *const f32,
    ch: usize,
    chunks: usize,
    out: *mut f32,
    gl: f32,
    gr: f32,
    dl: f32,
    dr: f32,
) {
    let mut g0 = ramp_pairs(gl, gr, dl, dr, 0.0);
    let mut g1 = ramp_pairs(gl, gr, dl, dr, 4.0);
    let d8 = _mm256_setr_ps(
        8.0 * dl,
        8.0 * dr,
        8.0 * dl,
        8.0 * dr,
        8.0 * dl,
        8.0 * dr,
        8.0 * dl,
        8.0 * dr,
    );
    for c in 0..chunks {
        let p = s.add(8 * c * ch);
        let group = |k: usize| {
            let pair = |i: usize| _mm_loadu_si64(p.add(i * ch) as *const u8);
            let a = _mm_castsi128_ps(_mm_unpacklo_epi64(pair(k), pair(k + 1)));
            let b = _mm_castsi128_ps(_mm_unpacklo_epi64(pair(k + 2), pair(k + 3)));
            _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(a), b)
        };
        let o = out.add(16 * c);
        _mm256_storeu_ps(o, _mm256_fmadd_ps(group(0), g0, _mm256_loadu_ps(o)));
        _mm256_storeu_ps(
            o.add(8),
            _mm256_fmadd_ps(group(4), g1, _mm256_loadu_ps(o.add(8))),
        );
        g0 = _mm256_add_ps(g0, d8);
        g1 = _mm256_add_ps(g1, d8);
    }
}

/// Interleaved ramp gains of the 4 frames after `skip` frames: [gl + (skip + 1) dl, gr + (skip + 1) dr, ..].
#[inline(always)]
unsafe fn ramp_pairs(gl: f32, gr: f32, dl: f32, dr: f32, skip: f32) -> __m256 {
    let base = _mm256_setr_ps(gl, gr, gl, gr, gl, gr, gl, gr);
    let d = _mm256_setr_ps(dl, dr, dl, dr, dl, dr, dl, dr);
    let k = _mm256_setr_ps(1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0);
    _mm256_fmadd_ps(d, _mm256_add_ps(k, _mm256_set1_ps(skip)), base)
}

/// The 8 positions `p + [0, .., 7] * step` of a chunk: their frames (i32 lanes) and fractions (f32 lanes). No
/// gathers anywhere below: `vgather*` is microcoded slow on Intel parts with the Downfall mitigation (about 4x)
/// and on Zen 2, while a load per frame plus shuffles is fast everywhere.
#[inline(always)]
unsafe fn taps(p: f64, step: f64) -> (__m256i, __m256) {
    let pv = _mm256_set1_pd(p);
    let stepv = _mm256_set1_pd(step);
    let p_lo = _mm256_fmadd_pd(_mm256_setr_pd(0.0, 1.0, 2.0, 3.0), stepv, pv);
    let p_hi = _mm256_fmadd_pd(_mm256_setr_pd(4.0, 5.0, 6.0, 7.0), stepv, pv);
    let f_lo = _mm256_floor_pd(p_lo);
    let f_hi = _mm256_floor_pd(p_hi);
    (
        _mm256_set_m128i(_mm256_cvttpd_epi32(f_hi), _mm256_cvttpd_epi32(f_lo)),
        _mm256_set_m128(
            _mm256_cvtpd_ps(_mm256_sub_pd(p_hi, f_hi)),
            _mm256_cvtpd_ps(_mm256_sub_pd(p_lo, f_lo)),
        ),
    )
}

#[inline(always)]
unsafe fn lanes(v: __m256i) -> [i32; 8] {
    let mut a = [0i32; 8];
    _mm256_storeu_si256(a.as_mut_ptr() as *mut __m256i, v);
    a
}

/// A mono file: while the 8 taps of a chunk lie in one 8-frame window (`step <= 1`, and the window's loads are in
/// `s`) two loads and two permutes, else the two taps of each frame by one 64-bit load.
#[inline(always)]
unsafe fn gather_mono(
    s: *const f32,
    len: usize,
    pos: f64,
    step: f64,
    chunks: usize,
    out: *mut f32,
    gl: f32,
    gr: f32,
    dl: f32,
    dr: f32,
) {
    let (mut gl_v, mut gr_v) = (ramp8(gl, dl), ramp8(gr, dr));
    let (dl8, dr8) = (_mm256_set1_ps(8.0 * dl), _mm256_set1_ps(8.0 * dr));
    // Lanes of `shuffle_ps(Q, R, ..)` below hold frames 0 1 4 5 2 3 6 7 (its own inverse).
    let swz = _mm256_setr_epi32(0, 1, 4, 5, 2, 3, 6, 7);
    for c in 0..chunks {
        let p = fma(8.0 * c as f64, step, pos);
        let (idx, t) = taps(p, step);
        let i0 = p as usize;
        let l = if step <= 1.0 && i0 + 9 <= len {
            // Every tap is in i0..i0 + 8 (a) or i0 + 1..i0 + 9 (b).
            let rel = _mm256_sub_epi32(idx, _mm256_set1_epi32(i0 as i32));
            let la = _mm256_permutevar8x32_ps(_mm256_loadu_ps(s.add(i0)), rel);
            let lb = _mm256_permutevar8x32_ps(_mm256_loadu_ps(s.add(i0 + 1)), rel);
            _mm256_fmadd_ps(_mm256_sub_ps(lb, la), t, la)
        } else {
            let ix = lanes(idx);
            let x = |k: usize| _mm_loadu_si64(s.add(ix[k] as usize) as *const u8);
            let pair = |a: usize| _mm_castsi128_ps(_mm_unpacklo_epi64(x(a), x(a + 1)));
            // [a0 b0 a1 b1 | a2 b2 a3 b3] and the same for frames 4..8.
            let q = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(pair(0)), pair(2));
            let r = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(pair(4)), pair(6));
            let la = _mm256_shuffle_ps::<0x88>(q, r);
            let lb = _mm256_shuffle_ps::<0xDD>(q, r);
            let t = _mm256_permutevar8x32_ps(t, swz);
            _mm256_permutevar8x32_ps(_mm256_fmadd_ps(_mm256_sub_ps(lb, la), t, la), swz)
        };
        add_weave(
            out.add(16 * c),
            _mm256_mul_ps(l, gl_v),
            _mm256_mul_ps(l, gr_v),
        );
        gl_v = _mm256_add_ps(gl_v, dl8);
        gr_v = _mm256_add_ps(gr_v, dr8);
    }
}

/// A stereo file (`ch == 2`: both taps of a frame in one 128-bit load) or a wider one (its first two channels, two
/// 64-bit loads): per frame the two taps' pairs, shuffled into whole-frame vectors already in the output's
/// interleaving.
#[inline(always)]
unsafe fn gather_stereo<const WIDE: bool>(
    s: *const f32,
    ch: usize,
    pos: f64,
    step: f64,
    chunks: usize,
    out: *mut f32,
    gl: f32,
    gr: f32,
    dl: f32,
    dr: f32,
) {
    let mut g0 = ramp_pairs(gl, gr, dl, dr, 0.0);
    let mut g1 = ramp_pairs(gl, gr, dl, dr, 4.0);
    let d8 = _mm256_setr_ps(
        8.0 * dl,
        8.0 * dr,
        8.0 * dl,
        8.0 * dr,
        8.0 * dl,
        8.0 * dr,
        8.0 * dl,
        8.0 * dr,
    );
    // After `unpack_pd` the frames of a group of four sit in the order 0 2 1 3.
    let dup = _mm256_setr_epi32(0, 0, 2, 2, 1, 1, 3, 3);
    for c in 0..chunks {
        let p = fma(8.0 * c as f64, step, pos);
        let (idx, t) = taps(p, step);
        let ix = lanes(idx);
        // [aL aR bL bR] of frame k.
        let x = |k: usize| {
            let i = ix[k] as usize;
            if WIDE {
                _mm_castsi128_ps(_mm_unpacklo_epi64(
                    _mm_loadu_si64(s.add(i * ch) as *const u8),
                    _mm_loadu_si64(s.add((i + 1) * ch) as *const u8),
                ))
            } else {
                _mm_loadu_ps(s.add(2 * i))
            }
        };
        let group = |k: usize, t: __m128, g: __m256, o: *mut f32| {
            let y01 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(x(k)), x(k + 1));
            let y23 = _mm256_insertf128_ps::<1>(_mm256_castps128_ps256(x(k + 2)), x(k + 3));
            let a = _mm256_castpd_ps(_mm256_unpacklo_pd(
                _mm256_castps_pd(y01),
                _mm256_castps_pd(y23),
            ));
            let b = _mm256_castpd_ps(_mm256_unpackhi_pd(
                _mm256_castps_pd(y01),
                _mm256_castps_pd(y23),
            ));
            let tv = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(t), dup);
            let v = _mm256_fmadd_ps(_mm256_sub_ps(b, a), tv, a);
            let v = _mm256_castpd_ps(_mm256_permute4x64_pd::<0xD8>(_mm256_castps_pd(v)));
            _mm256_storeu_ps(o, _mm256_fmadd_ps(v, g, _mm256_loadu_ps(o)));
        };
        group(0, _mm256_castps256_ps128(t), g0, out.add(16 * c));
        group(4, _mm256_extractf128_ps::<1>(t), g1, out.add(16 * c + 8));
        g0 = _mm256_add_ps(g0, d8);
        g1 = _mm256_add_ps(g1, d8);
    }
}
