//! The inverse MDCT of one block size: `y[n] = sum_k X[k] cos(2 pi / N (n + 1/2 + N/4) (k + 1/2))` for
//! `N / 2` coefficients to `N` samples, through a DCT-IV of size `M = N / 2` computed by a complex FFT of size
//! `M / 2` (twiddle before and after, radix-2 butterflies on split real / imaginary arrays), then the DCT-IV's
//! symmetries unfold the `M` values to the `N` outputs (`y[n] = C[n + M/2]` below `M/2`, `-C[3M/2 - 1 - n]` up to
//! `3M/2`, `-C[n - 3M/2]` above).

use anvil_platform::math::Float;
use anvil_platform::vec::Vec;

pub(super) struct Mdct {
    n: usize,
    /// Bit-reversal of `0..N/4`.
    rev: Vec<u16>,
    /// Pre- and post-twiddle `exp(-i pi (8k + 1) / (8M))`, k below `N/4`.
    tc: Vec<f32>,
    ts: Vec<f32>,
    /// FFT twiddles of the stage with butterfly span `half` (4 and up) at `half..2 * half`.
    wr: Vec<f32>,
    wi: Vec<f32>,
}

impl Mdct {
    pub fn new(n: usize) -> Mdct {
        let (m, l) = (n / 2, n / 4);
        let bits = l.trailing_zeros();
        let rev = (0..l)
            .map(|i| (i.reverse_bits() >> (usize::BITS - bits)) as u16)
            .collect();
        let pi = core::f64::consts::PI;
        let (mut tc, mut ts) = (Vec::with_capacity(l), Vec::with_capacity(l));
        for k in 0..l {
            let (s, c) = Float::sin_cos(pi * (8 * k + 1) as f64 / (8 * m) as f64);
            tc.push(c as f32);
            ts.push(-s as f32);
        }
        let (mut wr, mut wi) = (anvil_platform::vec![0.0; l], anvil_platform::vec![0.0; l]);
        let mut half = 4;
        while half < l {
            for k in 0..half {
                let (s, c) = Float::sin_cos(pi * k as f64 / half as f64);
                wr[half + k] = c as f32;
                wi[half + k] = -s as f32;
            }
            half *= 2;
        }
        Mdct {
            n,
            rev,
            tc,
            ts,
            wr,
            wi,
        }
    }

    /// `x`: the `N / 2` coefficients. `y`: the `N` samples. `re` / `im`: `N / 4` scratch each.
    pub fn inverse(&self, x: &[f32], y: &mut [f32], re: &mut [f32], im: &mut [f32]) {
        let (n, m) = (self.n, self.n / 2);
        let l = n / 4;
        debug_assert!(x.len() == m && y.len() == n && re.len() == l && im.len() == l);

        // Pre-twiddle into bit-reversed order.
        // SAFETY (this loop and the post-twiddle): `k < l`, so `2k` and `m - 1 - 2k` are below `m`, the tables
        // hold `l` values, `rev[k] < l`, and `re` / `im` hold `l` values (the assert above).
        for k in 0..l {
            unsafe {
                let (a, b) = (*x.get_unchecked(2 * k), *x.get_unchecked(m - 1 - 2 * k));
                let (c, s) = (*self.tc.get_unchecked(k), *self.ts.get_unchecked(k));
                let r = *self.rev.get_unchecked(k) as usize;
                *re.get_unchecked_mut(r) = a * c - b * s;
                *im.get_unchecked_mut(r) = a * s + b * c;
            }
        }

        // The first two stages (spans 1 and 2) in one pass: no multiplications.
        for (r, i) in re
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(im.as_chunks_mut::<4>().0)
        {
            let (b0r, b0i) = (r[0] + r[1], i[0] + i[1]);
            let (b1r, b1i) = (r[0] - r[1], i[0] - i[1]);
            let (b2r, b2i) = (r[2] + r[3], i[2] + i[3]);
            let (b3r, b3i) = (r[2] - r[3], i[2] - i[3]);
            r[0] = b0r + b2r;
            i[0] = b0i + b2i;
            r[2] = b0r - b2r;
            i[2] = b0i - b2i;
            // times -i
            r[1] = b1r + b3i;
            i[1] = b1i - b3r;
            r[3] = b1r - b3i;
            i[3] = b1i + b3r;
        }
        let mut half = 4;
        while half < l {
            let (wr, wi) = (&self.wr[half..2 * half], &self.wi[half..2 * half]);
            for (r, i) in re
                .chunks_exact_mut(2 * half)
                .zip(im.chunks_exact_mut(2 * half))
            {
                let (rl, rh) = r.split_at_mut(half);
                let (il, ih) = i.split_at_mut(half);
                for k in 0..half {
                    let tr = rh[k] * wr[k] - ih[k] * wi[k];
                    let ti = rh[k] * wi[k] + ih[k] * wr[k];
                    rh[k] = rl[k] - tr;
                    ih[k] = il[k] - ti;
                    rl[k] += tr;
                    il[k] += ti;
                }
            }
            half *= 2;
        }

        // Post-twiddle: C[2k] = Re, C[M - 1 - 2k] = -Im, each scattered to its places in `y`.
        let q = m / 2;
        let m3 = 3 * m / 2;
        // C[2k] with 2k < M/2 and C[M - 1 - 2k] = -yi with M - 1 - 2k >= M/2 for k < q/2; the other way round
        // above. The indices below are all in `0..n`: each of `2k`, `m3 - 1 - 2k`, `2k + m3` (k < q/2), `2k - q`
        // (k >= q/2), `m - 1 - 2k` and its images lies in the range the symmetries of the DCT-IV give.
        for k in 0..l {
            // SAFETY: see above; `k < l`.
            unsafe {
                let (c, s) = (*self.tc.get_unchecked(k), *self.ts.get_unchecked(k));
                let (rk, ik) = (*re.get_unchecked(k), *im.get_unchecked(k));
                let yr = rk * c - ik * s;
                let yi = rk * s + ik * c;
                let mm = m - 1 - 2 * k;
                *y.get_unchecked_mut(m3 - 1 - 2 * k) = -yr;
                *y.get_unchecked_mut(m3 - 1 - mm) = yi;
                if k < q / 2 {
                    *y.get_unchecked_mut(2 * k + m3) = -yr;
                    *y.get_unchecked_mut(mm - q) = -yi;
                } else {
                    *y.get_unchecked_mut(2 * k - q) = yr;
                    *y.get_unchecked_mut(mm + m3) = yi;
                }
            }
        }
    }
}
