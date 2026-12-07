// Vorbis decoder written in Rust
//
// Copyright (c) 2016 est31 <MTest31@outlook.com>
// and contributors. All rights reserved.
// Licensed under MIT license, or Apache 2 license,
// at your option. Please see the LICENSE file
// attached to this source distribution for details.

/*!
Audio packet decoding

This module decodes the audio packets given to it.
*/

use imdct;
// ANVIL-PATCH: std -> core/alloc
use alloc::vec::Vec;
use anvil_platform::math::Precise as _;
use bitpacking::BitpackCursor;
use core::cmp::min;
use core::error;
use core::fmt;
use header::{Codebook, Floor, FloorTypeOne, FloorTypeZero, HuffmanVqReadErr, IdentHeader, Residue, SetupHeader};
use ilog;
use tinyvec::TinyVec;
use F32Ext;

#[derive(Debug, PartialEq, Eq)]
pub enum AudioReadError {
	EndOfPacket,
	AudioBadFormat,
	AudioIsHeader,
	/// If the needed memory isn't addressable by us
	///
	/// This error is returned if a calculation yielded a higher value for
	/// an internal buffer size that doesn't fit into the platform's address range.
	/// Note that if we "simply" encounter an allocation failure (OOM, etc),
	/// we do what libstd does in these cases: crash.
	///
	/// This error is not automatically an error of the format,
	/// but rather is due to insufficient decoder hardware.
	BufferNotAddressable,
}

// For the () error type returned by the bitpacking layer
// TODO that type choice was a bit unfortunate,
// perhaps one day fix this
impl From<()> for AudioReadError {
	fn from(_: ()) -> AudioReadError {
		AudioReadError::EndOfPacket
	}
}

impl error::Error for AudioReadError {}

impl fmt::Display for AudioReadError {
	fn fmt(&self, fmt: &mut fmt::Formatter) -> Result<(), fmt::Error> {
		let description = match self {
			AudioReadError::EndOfPacket => "End of packet reached.",
			AudioReadError::AudioBadFormat => "Invalid audio packet",
			AudioReadError::AudioIsHeader => "The vorbis version is not supported",
			AudioReadError::BufferNotAddressable => "Requested to create buffer of non-addressable size",
		};
		write!(fmt, "{}", description)
	}
}

enum FloorSpecialCase {
	Unused,
	PacketUndecodable,
}

impl From<()> for FloorSpecialCase {
	fn from(_: ()) -> Self {
		// () always means end of packet condition in the places
		// the conversion is used.
		return FloorSpecialCase::Unused;
	}
}

impl From<HuffmanVqReadErr> for FloorSpecialCase {
	fn from(e: HuffmanVqReadErr) -> Self {
		use self::FloorSpecialCase::*;
		use header::HuffmanVqReadErr::*;
		match e {
			EndOfPacket => Unused,
			// Undecodable per spec, see paragraph about
			// VQ lookup type zero in section 3.3.
			NoVqLookupForCodebook => PacketUndecodable,
		}
	}
}

// Note that the coefficients vector contains the cosine values of the coefficients,
// not the bare values like in the spec. This is in order to optimize.
// ANVIL-PATCH: fills the caller's scratch `coefficients` instead of allocating, returns the amplitude.
fn floor_zero_decode(
	rdr: &mut BitpackCursor,
	codebooks: &[Codebook],
	fl: &FloorTypeZero,
	coefficients: &mut Vec<f32>,
) -> Result<u64, FloorSpecialCase> {
	let amplitude = try!(rdr.read_dyn_u64(fl.floor0_amplitude_bits));
	if amplitude <= 0 {
		// This channel is unused in this frame,
		// its all zeros.
		return Err(FloorSpecialCase::Unused);
	}

	let booknumber = try!(rdr.read_dyn_u32(::ilog(fl.floor0_number_of_books as u64)));
	match fl.floor0_book_list.get(booknumber as usize) {
		// Undecodable per spec
		None => try!(Err(FloorSpecialCase::PacketUndecodable)),
		Some(codebook_idx) => {
			coefficients.clear();
			let mut last = 0.0;
			let codebook = &codebooks[*codebook_idx as usize];
			loop {
				let mut last_new = last;
				let temp_vector = try!(rdr.read_huffman_vq(codebook));
				if temp_vector.len() + coefficients.len() < fl.floor0_order as usize {
					// Little optimisation: we don't have to care about the >= case here
					for &e in temp_vector {
						coefficients.push((last + e as f32).cos_precise());
						last_new = e as f32;
					}
				} else {
					for &e in temp_vector {
						coefficients.push((last + e as f32).cos_precise());
						last_new = e as f32;
						// This rule makes sure that coefficients doesn't get
						// larger than floor0_order
						if coefficients.len() == fl.floor0_order as usize {
							return Ok(amplitude);
						}
					}
				}
				last += last_new;
				if coefficients.len() >= fl.floor0_order as usize {
					return Ok(amplitude);
				}
			}
		}
	}
	unreachable!();
}

// ANVIL-PATCH: writes the curve into `output` (length n) instead of returning a new Vec.
fn floor_zero_compute_curve(
	cos_coefficients: &[f32],
	amplitude: u64,
	fl: &FloorTypeZero,
	blockflag: bool,
	output: &mut [f32],
) {
	let cached_bark_cos_omega = &fl.cached_bark_cos_omega[blockflag as usize];
	let mut i = 0;
	let n = output.len();
	let lfv_common_term = amplitude as f32 * fl.floor0_amplitude_scale;
	while i < n {
		let cos_omega = cached_bark_cos_omega[i];

		// Compute p and q
		let (p_upper_border, q_upper_border) = if fl.floor0_order & 1 == 1 {
			((fl.floor0_order as usize - 3) / 2, (fl.floor0_order as usize - 1) / 2)
		} else {
			let v = (fl.floor0_order as usize - 2) / 2;
			(v, v)
		};
		let (mut p, mut q) = if fl.floor0_order & 1 == 1 {
			(1.0 - cos_omega * cos_omega, 0.25)
		} else {
			((1.0 - cos_omega) / 2.0, (1.0 + cos_omega) / 2.0)
		};
		for j in 0..p_upper_border + 1 {
			let pm = cos_coefficients[2 * j + 1] - cos_omega;
			p *= 4.0 * pm * pm;
		}
		for j in 0..q_upper_border + 1 {
			let qm = cos_coefficients[2 * j] - cos_omega;
			q *= 4.0 * qm * qm;
		}

		// Compute linear_floor_value
		let linear_floor_value =
			(0.11512925 * (lfv_common_term / (p + q).sqrt() - fl.floor0_amplitude_offset as f32)).exp_precise();

		// Write into output
		let mut iteration_condition = cos_omega;
		while cos_omega == iteration_condition {
			output[i] = linear_floor_value;
			i += 1;
			iteration_condition = match cached_bark_cos_omega.get(i) {
				Some(v) => *v,
				None => break,
			};
		}
	}
}

// Returns Err if the floor is "unused"
// ANVIL-PATCH: fills the caller's scratch `floor1_y` instead of allocating.
fn floor_one_decode(
	rdr: &mut BitpackCursor,
	codebooks: &[Codebook],
	fl: &FloorTypeOne,
	floor1_y: &mut Vec<u32>,
) -> Result<(), FloorSpecialCase> {
	// TODO perhaps it means invalid audio packet if reading the nonzero
	// flag doesn't succeed bc end of packet. Perhaps it does not.
	if !try!(rdr.read_bit_flag()) {
		try!(Err(()));
	}
	floor1_y.clear();
	let v = &[256, 128, 86, 64];
	let range = v[(fl.floor1_multiplier - 1) as usize];
	let b = ::ilog(range - 1);
	floor1_y.push(try!(rdr.read_dyn_u8(b)) as u32);
	floor1_y.push(try!(rdr.read_dyn_u8(b)) as u32);

	for class in &fl.floor1_partition_class {
		let uclass = *class as usize;
		let cdim = fl.floor1_class_dimensions[uclass];
		let cbits = fl.floor1_class_subclasses[uclass];
		let csub = (1 << cbits) - 1;
		let mut cval = 0;
		if cbits > 0 {
			let cbook = fl.floor1_class_masterbooks[uclass] as usize;
			cval = try!(rdr.read_huffman(&codebooks[cbook].codebook_huffman_tree));
		}
		for _ in 0..cdim {
			let book = fl.floor1_subclass_books[uclass][(cval & csub) as usize];
			cval >>= cbits;
			if book >= 0 {
				let tree = &codebooks[book as usize].codebook_huffman_tree;
				floor1_y.push(try!(rdr.read_huffman(tree)));
			} else {
				floor1_y.push(0);
			}
		}
	}
	return Ok(());
}

fn extr_neighbor<F>(v: &[u32], max_idx: usize, compare: F, relation: &str) -> (usize, u32)
where
	F: Fn(u32, u32) -> core::cmp::Ordering,
{
	use core::cmp::Ordering;

	let bound = v[max_idx];
	let prefix = &v[..max_idx];
	let smaller = |a, b| compare(a, b) == Ordering::Less;

	// First find a first index that fulfills
	// the criterion of being "smaller" than bound
	let min_idx = prefix.iter().position(|&val| smaller(val, bound)).unwrap_or_else(|| {
		panic!(
			"No index y < {0} found where v[y] is {1} than v[{0}] = 0x{2:08x}!",
			max_idx, relation, bound
		)
	});

	// Now search for "bigger" entries
	let (offset, max_neighbor) = prefix[min_idx..]
		.iter()
		.cloned()
		.enumerate()
		// According to documentation of Iterator::max_by,
		// "If several elements are equally maximum, the last element is returned".
		// Thus, in order to find the *first* maximum element,
		// we need to search from the end of `prefix`
		.rev()
		.filter(|&(_i, val)| smaller(val, bound))
		.max_by(|&(_, a), &(_, b)| compare(a, b))
		.unwrap_or((0, v[min_idx]));

	(min_idx + offset, max_neighbor)
}

pub(crate) fn low_neighbor(v: &[u32], x: usize) -> (usize, u32) {
	extr_neighbor(v, x, |a, b| a.cmp(&b), "smaller")
}

pub(crate) fn high_neighbor(v: &[u32], x: usize) -> (usize, u32) {
	extr_neighbor(v, x, |a, b| b.cmp(&a), "bigger")
}

fn render_point(x0: u32, y0: u32, x1: u32, y1: u32, x: u32) -> u32 {
	// TODO find out whether the type choices in this method are okay
	// (esp. the i32 choice).
	let dy = y1 as i32 - y0 as i32;
	let adx = x1 - x0;
	let ady = dy.abs() as u32;
	let err = ady * (x - x0);
	let off = err / adx;
	if dy < 0 {
		return y0 - off;
	} else {
		return y0 + off;
	}
}

// ANVIL-PATCH: fills the caller's scratch vectors instead of allocating.
fn floor_one_curve_compute_amplitude(
	floor1_y: &[u32],
	fl: &FloorTypeOne,
	floor1_final_y: &mut Vec<u32>,
	floor1_step2_flag: &mut Vec<bool>,
) {
	let v = &[256, 128, 86, 64];
	let range = v[(fl.floor1_multiplier - 1) as usize] as i32;
	floor1_step2_flag.clear();
	floor1_step2_flag.push(true);
	floor1_step2_flag.push(true);
	floor1_final_y.clear();
	floor1_final_y.push(floor1_y[0]);
	floor1_final_y.push(floor1_y[1]);

	for (i, el) in fl.floor1_x_list.iter().enumerate().skip(2) {
		// ANVIL-PATCH: precomputed at header time.
		let (cur_low_neighbor, cur_high_neighbor) = fl.floor1_neighbors[i - 2];
		let predicted = render_point(
			cur_low_neighbor.1,
			floor1_final_y[cur_low_neighbor.0],
			cur_high_neighbor.1,
			floor1_final_y[cur_high_neighbor.0],
			*el,
		) as i32;
		let val = floor1_y[i] as i32;
		let highroom = range - predicted;
		let lowroom = predicted;
		let room = min(highroom, lowroom) * 2;
		if val > 0 {
			floor1_step2_flag[cur_low_neighbor.0] = true;
			floor1_step2_flag[cur_high_neighbor.0] = true;
			floor1_step2_flag.push(true);
			floor1_final_y.push(if val >= room {
				if highroom > lowroom {
					predicted + val - lowroom
				} else {
					predicted - val + highroom - 1
				}
			} else {
				predicted + (if val % 2 == 1 { -val - 1 } else { val } >> 1)
			} as u32);
		} else {
			floor1_final_y.push(predicted as u32);
			floor1_step2_flag.push(false);
		}
	}
	// Clamp all entries of floor1_final_y to range
	for el in floor1_final_y.iter_mut() {
		*el = min(range as u32 - 1, *el);
	}
}

// ANVIL-PATCH: a fixed-size array so that `& 255` indexes it without a bounds check.
static FLOOR1_INVERSE_DB_TABLE: [f32; 256] = [
	1.0649863e-07,
	1.1341951e-07,
	1.2079015e-07,
	1.2863978e-07,
	1.3699951e-07,
	1.4590251e-07,
	1.5538408e-07,
	1.6548181e-07,
	1.7623575e-07,
	1.8768855e-07,
	1.9988561e-07,
	2.1287530e-07,
	2.2670913e-07,
	2.4144197e-07,
	2.5713223e-07,
	2.7384213e-07,
	2.9163793e-07,
	3.1059021e-07,
	3.3077411e-07,
	3.5226968e-07,
	3.7516214e-07,
	3.9954229e-07,
	4.2550680e-07,
	4.5315863e-07,
	4.8260743e-07,
	5.1396998e-07,
	5.4737065e-07,
	5.8294187e-07,
	6.2082472e-07,
	6.6116941e-07,
	7.0413592e-07,
	7.4989464e-07,
	7.9862701e-07,
	8.5052630e-07,
	9.0579828e-07,
	9.6466216e-07,
	1.0273513e-06,
	1.0941144e-06,
	1.1652161e-06,
	1.2409384e-06,
	1.3215816e-06,
	1.4074654e-06,
	1.4989305e-06,
	1.5963394e-06,
	1.7000785e-06,
	1.8105592e-06,
	1.9282195e-06,
	2.0535261e-06,
	2.1869758e-06,
	2.3290978e-06,
	2.4804557e-06,
	2.6416497e-06,
	2.8133190e-06,
	2.9961443e-06,
	3.1908506e-06,
	3.3982101e-06,
	3.6190449e-06,
	3.8542308e-06,
	4.1047004e-06,
	4.3714470e-06,
	4.6555282e-06,
	4.9580707e-06,
	5.2802740e-06,
	5.6234160e-06,
	5.9888572e-06,
	6.3780469e-06,
	6.7925283e-06,
	7.2339451e-06,
	7.7040476e-06,
	8.2047000e-06,
	8.7378876e-06,
	9.3057248e-06,
	9.9104632e-06,
	1.0554501e-05,
	1.1240392e-05,
	1.1970856e-05,
	1.2748789e-05,
	1.3577278e-05,
	1.4459606e-05,
	1.5399272e-05,
	1.6400004e-05,
	1.7465768e-05,
	1.8600792e-05,
	1.9809576e-05,
	2.1096914e-05,
	2.2467911e-05,
	2.3928002e-05,
	2.5482978e-05,
	2.7139006e-05,
	2.8902651e-05,
	3.0780908e-05,
	3.2781225e-05,
	3.4911534e-05,
	3.7180282e-05,
	3.9596466e-05,
	4.2169667e-05,
	4.4910090e-05,
	4.7828601e-05,
	5.0936773e-05,
	5.4246931e-05,
	5.7772202e-05,
	6.1526565e-05,
	6.5524908e-05,
	6.9783085e-05,
	7.4317983e-05,
	7.9147585e-05,
	8.4291040e-05,
	8.9768747e-05,
	9.5602426e-05,
	0.00010181521,
	0.00010843174,
	0.00011547824,
	0.00012298267,
	0.00013097477,
	0.00013948625,
	0.00014855085,
	0.00015820453,
	0.00016848555,
	0.00017943469,
	0.00019109536,
	0.00020351382,
	0.00021673929,
	0.00023082423,
	0.00024582449,
	0.00026179955,
	0.00027881276,
	0.00029693158,
	0.00031622787,
	0.00033677814,
	0.00035866388,
	0.00038197188,
	0.00040679456,
	0.00043323036,
	0.00046138411,
	0.00049136745,
	0.00052329927,
	0.00055730621,
	0.00059352311,
	0.00063209358,
	0.00067317058,
	0.00071691700,
	0.00076350630,
	0.00081312324,
	0.00086596457,
	0.00092223983,
	0.00098217216,
	0.0010459992,
	0.0011139742,
	0.0011863665,
	0.0012634633,
	0.0013455702,
	0.0014330129,
	0.0015261382,
	0.0016253153,
	0.0017309374,
	0.0018434235,
	0.0019632195,
	0.0020908006,
	0.0022266726,
	0.0023713743,
	0.0025254795,
	0.0026895994,
	0.0028643847,
	0.0030505286,
	0.0032487691,
	0.0034598925,
	0.0036847358,
	0.0039241906,
	0.0041792066,
	0.0044507950,
	0.0047400328,
	0.0050480668,
	0.0053761186,
	0.0057254891,
	0.0060975636,
	0.0064938176,
	0.0069158225,
	0.0073652516,
	0.0078438871,
	0.0083536271,
	0.0088964928,
	0.009474637,
	0.010090352,
	0.010746080,
	0.011444421,
	0.012188144,
	0.012980198,
	0.013823725,
	0.014722068,
	0.015678791,
	0.016697687,
	0.017782797,
	0.018938423,
	0.020169149,
	0.021479854,
	0.022875735,
	0.024362330,
	0.025945531,
	0.027631618,
	0.029427276,
	0.031339626,
	0.033376252,
	0.035545228,
	0.037855157,
	0.040315199,
	0.042935108,
	0.045725273,
	0.048696758,
	0.051861348,
	0.055231591,
	0.058820850,
	0.062643361,
	0.066714279,
	0.071049749,
	0.075666962,
	0.080584227,
	0.085821044,
	0.091398179,
	0.097337747,
	0.10366330,
	0.11039993,
	0.11757434,
	0.12521498,
	0.13335215,
	0.14201813,
	0.15124727,
	0.16107617,
	0.17154380,
	0.18269168,
	0.19456402,
	0.20720788,
	0.22067342,
	0.23501402,
	0.25028656,
	0.26655159,
	0.28387361,
	0.30232132,
	0.32196786,
	0.34289114,
	0.36517414,
	0.38890521,
	0.41417847,
	0.44109412,
	0.46975890,
	0.50028648,
	0.53279791,
	0.56742212,
	0.60429640,
	0.64356699,
	0.68538959,
	0.72993007,
	0.77736504,
	0.82788260,
	0.88168307,
	0.9389798,
	1.,
];

// ANVIL-PATCH: writes the table values of the line straight into `out[x0..x1]` (clipped to out.len()) instead of
// pushing the integer curve to a Vec first. The y values stay in 0..=255 (floor1_final_y is clamped to range - 1
// before the multiplier), so `& 255` is a no-op that drops the bounds check. The line is y0 + sign * floor(ady * k /
// adx) at x0 + k; when it climbs less than once every 4 samples (the usual floor: a few levels over tens of bins)
// each level is a run of equal values written with `fill`, found by integer stepping (no per-sample dependency
// chain); steeper lines keep the per-sample error accumulation.
fn render_line(x0: u32, y0: u32, x1: u32, y1: u32, out: &mut [f32]) {
	// TODO find out whether the type choices in this method are okay
	let dy = y1 as i32 - y0 as i32;
	let adx = x1 as i32 - x0 as i32;
	let ady = dy.abs();
	let end = min(x1 as usize, out.len());
	let start = min(x0 as usize, end);
	let seg = &mut out[start..end];
	let len = seg.len();
	let mut y = y0 as i32;
	if ady == 0 {
		seg.fill(FLOOR1_INVERSE_DB_TABLE[(y & 255) as usize]);
		return;
	}
	if adx >= 4 * ady {
		let (adx, ady) = (adx as u32, ady as u32);
		let (q, rem) = (adx / ady, adx % ady);
		let sgn = if dy < 0 { -1 } else { 1 };
		// The first sample of level j is ceil(j * adx / ady) = a + (b > 0) with j * adx = a * ady + b.
		let (mut a, mut b) = (0u32, 0u32);
		let mut k = 0;
		while k < len {
			a += q;
			b += rem;
			if b >= ady {
				b -= ady;
				a += 1;
			}
			let next = min((a + (b > 0) as u32) as usize, len);
			seg[k..next].fill(FLOOR1_INVERSE_DB_TABLE[(y & 255) as usize]);
			k = next;
			y += sgn;
		}
		return;
	}
	let base = dy / adx;
	let mut err = 0;
	let sy = base + (if dy < 0 { -1 } else { 1 });
	let ady = ady - base.abs() * adx;
	if let Some((first, rest)) = seg.split_first_mut() {
		*first = FLOOR1_INVERSE_DB_TABLE[(y & 255) as usize];
		for o in rest {
			err += ady;
			if err >= adx {
				err -= adx;
				y += sy;
			} else {
				y += base;
			}
			*o = FLOOR1_INVERSE_DB_TABLE[(y & 255) as usize];
		}
	}
}

// ANVIL-PATCH: renders the curve straight into `output` (length n).
fn floor_one_curve_synthesis(
	floor1_final_y: &[u32],
	floor1_step2_flag: &[bool],
	fl: &FloorTypeOne,
	output: &mut [f32],
) {
	let n = output.len();
	let floor1_final_y_s = |i: usize| floor1_final_y[fl.floor1_x_list_sorted[i].0];
	let floor1_x_list_s = |i: usize| fl.floor1_x_list_sorted[i].1;
	let floor1_step2_flag_s = |i: usize| floor1_step2_flag[fl.floor1_x_list_sorted[i].0];
	let mut hx = 0;
	let mut lx = 0;
	let mut hy = 0;
	let mut ly = floor1_final_y_s(0) * fl.floor1_multiplier as u32;
	for i in 1..fl.floor1_x_list.len() {
		if floor1_step2_flag_s(i) {
			hy = floor1_final_y_s(i) * fl.floor1_multiplier as u32;
			hx = floor1_x_list_s(i);
			render_line(lx, ly, hx, hy, output);
			lx = hx;
			ly = hy;
		}
	}
	if hx < n as u32 {
		render_line(hx, hy, n as u32, hy, output);
	}
}

fn residue_packet_read_partition(
	rdr: &mut BitpackCursor,
	codebook: &Codebook,
	resid: &Residue,
	vec_v: &mut [f32],
) -> Result<(), HuffmanVqReadErr> {
	if resid.residue_type == 0 {
		let codebook_dimensions = codebook.codebook_dimensions as usize;
		let step = resid.residue_partition_size as usize / codebook_dimensions;
		for i in 0..step {
			let entry_temp = try!(rdr.read_huffman_vq(codebook));
			for (j, e) in entry_temp.iter().enumerate() {
				vec_v[i + j * step] += *e;
			}
		}
	} else {
		// Common for both format 1 and 2
		let partition_size = resid.residue_partition_size as usize;
		let mut i = 0;
		while i < partition_size {
			let entries = try!(rdr.read_huffman_vq(codebook));
			let vs = if let Some(vs) = vec_v.get_mut(i..(i + entries.len())) {
				vs
			} else {
				break;
			};

			for (v, e) in vs.iter_mut().zip(entries.iter()) {
				*v += *e;
			}

			i += entries.len();
		}
	}
	Ok(())
}

// ANVIL-PATCH: `cur_blocksize` is usize so `blocksize * channels` cannot overflow u16.
// ANVIL-PATCH: decodes into the caller's scratch `vectors` and `classifications` instead of allocating.
fn residue_packet_decode_inner(
	rdr: &mut BitpackCursor,
	cur_blocksize: usize,
	do_not_decode_flag: &[bool],
	resid: &Residue,
	codebooks: &[Codebook],
	vectors: &mut Vec<f32>,
	classifications: &mut Vec<u32>,
) -> Result<(), ()> {
	let ch = do_not_decode_flag.len();
	let actual_size = cur_blocksize / 2;

	// Older versions of the spec say max() here,
	// but there's been a bug in the spec.
	// It's been fixed since:
	// https://github.com/xiph/vorbis/pull/35
	let limit_residue_begin = min(resid.residue_begin as usize, actual_size);
	let limit_residue_end = min(resid.residue_end as usize, actual_size);

	let cur_codebook = &codebooks[resid.residue_classbook as usize];
	let classwords_per_codeword = cur_codebook.codebook_dimensions as usize;
	let n_to_read = limit_residue_end - limit_residue_begin;
	let partitions_to_read = n_to_read / resid.residue_partition_size as usize;
	let residue_classbok_ht = &cur_codebook.codebook_huffman_tree;

	// Zero all vectors that will be returned
	vectors.clear();
	vectors.resize(ch * actual_size, 0.);

	if n_to_read == 0 {
		// No residue to decode
		return Ok(());
	}

	if classwords_per_codeword == 0 {
		// A value of 0 would create an infinite loop.
		// Therefore, throw an error in this case.
		try!(Err(()));
	}

	'pseudo_return: loop {
		// ENdofpacketisnOrmal macro. Local replacement for try.
		macro_rules! eno {
			($expr:expr) => {
				match $expr {
					::core::result::Result::Ok(val) => val,
					::core::result::Result::Err(_) => break 'pseudo_return,
				}
			};
		}
		let cl_stride: usize = partitions_to_read + classwords_per_codeword;
		classifications.clear();
		classifications.resize(ch as usize * cl_stride, 0);
		for pass in 0..8 {
			let mut partition_count = 0;
			while partition_count < partitions_to_read {
				if pass == 0 {
					for (j, do_not_decode) in do_not_decode_flag.iter().enumerate() {
						if *do_not_decode {
							continue;
						}
						let mut temp = eno!(rdr.read_huffman(residue_classbok_ht));
						for i in (0..classwords_per_codeword).rev() {
							classifications[j * cl_stride + i + partition_count] =
								temp % resid.residue_classifications as u32;
							temp = temp / resid.residue_classifications as u32;
						}
					}
				}
				for _ in 0..classwords_per_codeword {
					if partition_count >= partitions_to_read {
						break;
					}
					for (j, do_not_decode) in do_not_decode_flag.iter().enumerate() {
						if *do_not_decode {
							continue;
						}
						let offs = limit_residue_begin + partition_count * resid.residue_partition_size as usize;
						let vec_j_offs = &mut vectors[(j * actual_size + offs)..((j + 1) * actual_size)];
						let vqclass = classifications[j * cl_stride + partition_count] as usize;
						let vqbook_opt = resid.residue_books[vqclass].get_val(pass);
						if let Some(vqbook) = vqbook_opt {
							let codebook = &codebooks[vqbook as usize];
							// codebook is checked by header decode to have a value mapping
							// Decode the partition into output vector number j (vec_j).
							match residue_packet_read_partition(rdr, codebook, resid, vec_j_offs) {
								Ok(_) => (),
								Err(err) => {
									use header::HuffmanVqReadErr::*;
									match err {
										EndOfPacket => break 'pseudo_return,
										NoVqLookupForCodebook => panic!("Codebook must have a value mapping"),
									}
								}
							}
						}
					}
					partition_count += 1;
				}
			}
		}
		break;
	}

	return Ok(());
}

// Ok means "fine" (or end of packet, but thats "fine" too!),
// Err means "not fine" -- the whole packet must be discarded
// ANVIL-PATCH: the decoded vectors (do_not_decode_flag.len() many, n/2 scalars each) land in `out`;
// `raw` and `classifications` are scratch.
fn residue_packet_decode(
	rdr: &mut BitpackCursor,
	cur_blocksize: usize,
	do_not_decode_flag: &[bool],
	resid: &Residue,
	codebooks: &[Codebook],
	out: &mut Vec<f32>,
	raw: &mut Vec<f32>,
	classifications: &mut Vec<u32>,
) -> Result<(), ()> {
	let ch = do_not_decode_flag.len();
	let vec_size = cur_blocksize / 2;

	if resid.residue_type == 2 {
		let mut to_decode_found = false;
		for do_not_decode in do_not_decode_flag {
			if !do_not_decode {
				to_decode_found = true;
				break;
			}
		}
		if !to_decode_found {
			// Don't attempt to decode, but return vectors,
			// as required per spec only residue 2 has this.
			out.clear();
			out.resize(ch * vec_size, 0.);
		} else {
			// Construct a do_not_decode flag array
			let c_do_not_decode_flag = [false];

			try!(residue_packet_decode_inner(
				rdr,
				cur_blocksize * ch,
				&c_do_not_decode_flag,
				resid,
				codebooks,
				raw,
				classifications
			));

			// Post decode step: channel j's coefficients are every ch-th scalar of `raw`.
			out.clear();
			out.resize(ch * vec_size, 0.);
			if ch == 2 {
				let (l, r) = out.split_at_mut(vec_size);
				for ((l, r), pair) in l.iter_mut().zip(r.iter_mut()).zip(raw.chunks_exact(2)) {
					*l = pair[0];
					*r = pair[1];
				}
			} else {
				for (i, frame) in raw.chunks_exact(ch).enumerate() {
					for (j, &v) in frame.iter().enumerate() {
						out[j * vec_size + i] = v;
					}
				}
			}
		}
		Ok(())
	} else {
		residue_packet_decode_inner(
			rdr,
			cur_blocksize,
			do_not_decode_flag,
			resid,
			codebooks,
			out,
			classifications,
		)
	}
}

// ANVIL-PATCH: branch-free (selects), so that the coupling loop vectorises.
#[inline]
fn inverse_couple(m: f32, a: f32) -> (f32, f32) {
	let a_pos = a > 0.;
	let new_m = if a_pos {
		m
	} else if m > 0. {
		m + a
	} else {
		m - a
	};
	let new_a = if m > 0. {
		if a_pos {
			m - a
		} else {
			m
		}
	} else {
		if a_pos {
			m + a
		} else {
			m
		}
	};
	(new_m, new_a)
}

// Two distinct rows of `v`, each `row` scalars long.
fn dual_rows_mut(v: &mut [f32], row: usize, idx_a: usize, idx_b: usize) -> (&mut [f32], &mut [f32]) {
	assert_ne!(idx_a, idx_b, "not allowed, indices must be different!");

	let (lo, hi) = if idx_a < idx_b { (idx_a, idx_b) } else { (idx_b, idx_a) };
	let (head, tail) = v.split_at_mut(hi * row);
	let lo_row = &mut head[lo * row..(lo + 1) * row];
	let hi_row = &mut tail[..row];
	if idx_a < idx_b {
		(lo_row, hi_row)
	} else {
		(hi_row, lo_row)
	}
}

/// The right part of the previous window, plus the scratch buffers of the decoder
///
/// This is the only state that needs to be changed
/// once the headers are read. ANVIL-PATCH: it also owns every buffer a packet
/// decode needs, so that decoding does not allocate once they have grown.
#[derive(Default)]
pub struct PreviousWindowRight {
	/// Right halves of the previous window, channel after channel, `prev_len` each.
	prev: Vec<f32>,
	/// Receives the right halves of the current window; swapped with `prev` afterwards.
	prev_next: Vec<f32>,
	prev_len: usize,
	has_prev: bool,
	/// Per channel `n` scalars: floor times residue, then the IMDCT.
	spectrum: Vec<f32>,
	/// Per channel `n/2` scalars.
	residue: Vec<f32>,
	residue_sub: Vec<f32>,
	residue_raw: Vec<f32>,
	classifications: Vec<u32>,
	imdct: Vec<f32>,
	floor_coeffs: Vec<f32>,
	floor_y: Vec<u32>,
	floor_final_y: Vec<u32>,
	floor_step2: Vec<bool>,
}

impl PreviousWindowRight {
	/// Initialisation for new streams
	pub fn new() -> Self {
		return Self::default();
	}
	// ANVIL-PATCH: forget the previous window (a stream restarted from its first packet), keeping capacity.
	pub fn reset(&mut self) {
		self.has_prev = false;
		self.prev_len = 0;
		self.prev.clear();
		self.prev_next.clear();
	}
	/// If the state is still uninitialized
	pub fn is_empty(&self) -> bool {
		!self.has_prev
	}
	// ANVIL-PATCH: reserve every scratch buffer for a stream of `channels` with long blocks of `n` samples,
	// so that the first packets decode without allocating.
	pub fn reserve(&mut self, channels: usize, n: usize) {
		let half = channels * n / 2;
		self.spectrum.reserve(channels * n);
		self.residue.reserve(half);
		self.residue_sub.reserve(half);
		self.residue_raw.reserve(half);
		self.classifications.reserve(half);
		self.prev.reserve(half);
		self.prev_next.reserve(half);
		self.imdct.reserve(n);
		self.floor_coeffs.reserve(256);
		self.floor_y.reserve(256);
		self.floor_final_y.reserve(256);
		self.floor_step2.reserve(256);
	}
}

/**
Returns the per-channel sample count of a packet if it were decoded.

This operation is very cheap and doesn't involve actual decoding of the packet.

Note: for the first packet in a stream, or in other instances when
the `PreviousWindowRight` is reset, the decoding functions will return
0 samples for that packet, while this function returns a different number.
Please use the `PreviousWindowRight::is_empty` function or other methods
to check for this case.
*/
pub fn get_decoded_sample_count(
	ident: &IdentHeader,
	setup: &SetupHeader,
	packet: &[u8],
) -> Result<usize, AudioReadError> {
	let mut rdr = BitpackCursor::new(packet);
	if try!(rdr.read_bit_flag()) {
		try!(Err(AudioReadError::AudioIsHeader));
	}
	let mode_number = try!(rdr.read_dyn_u8(ilog(setup.modes.len() as u64 - 1)));
	let mode = &setup.modes[mode_number as usize];
	let bs = if mode.mode_blockflag {
		ident.blocksize_1
	} else {
		ident.blocksize_0
	};
	let n: u16 = 1 << bs;
	let previous_next_window_flag = if mode.mode_blockflag {
		Some((try!(rdr.read_bit_flag()), try!(rdr.read_bit_flag())))
	} else {
		None
	};
	// Compute windowing info for left window
	let window_center = n >> 1;
	let (left_win_start, _left_win_end, _left_n, _left_n_use_bs1) =
		if previous_next_window_flag.map_or(true, |(prev_win_flag, _)| prev_win_flag) {
			(0, window_center, n >> 1, mode.mode_blockflag)
		} else {
			let bs_0_exp = 1 << ident.blocksize_0;
			((n - bs_0_exp) >> 2, (n + bs_0_exp) >> 2, bs_0_exp >> 1, false)
		};

	// Compute windowing info for right window
	let (right_win_start, _right_win_end) =
		if previous_next_window_flag.map_or(true, |(_, next_win_flag)| next_win_flag) {
			(window_center, n)
		} else {
			let bs_0_exp = 1 << ident.blocksize_0;
			((n * 3 - bs_0_exp) >> 2, (n * 3 + bs_0_exp) >> 2)
		};

	Ok((right_win_start - left_win_start) as usize)
}

/**
Main audio packet decoding function

Pass your info to this function to get your raw packet data decoded.
The interleaved f32 samples replace the contents of `out`.

Panics if the passed PreviousWindowRight struct doesn't match the info
from the ident header.
*/
pub fn read_audio_packet(
	ident: &IdentHeader,
	setup: &SetupHeader,
	packet: &[u8],
	pwr: &mut PreviousWindowRight,
	out: &mut Vec<f32>,
) -> Result<(), AudioReadError> {
	out.clear();
	let mut rdr = BitpackCursor::new(packet);
	if try!(rdr.read_bit_flag()) {
		try!(Err(AudioReadError::AudioIsHeader));
	}
	let mode_number = try!(rdr.read_dyn_u8(ilog(setup.modes.len() as u64 - 1)));
	let mode = if let Some(mode) = setup.modes.get(mode_number as usize) {
		mode
	} else {
		try!(Err(AudioReadError::AudioBadFormat))
	};
	let mapping = &setup.mappings[mode.mode_mapping as usize];
	let bs = if mode.mode_blockflag {
		ident.blocksize_1
	} else {
		ident.blocksize_0
	};
	let n: u16 = 1 << bs;
	let previous_next_window_flag = if mode.mode_blockflag {
		Some((try!(rdr.read_bit_flag()), try!(rdr.read_bit_flag())))
	} else {
		None
	};

	let PreviousWindowRight {
		prev,
		prev_next,
		prev_len,
		has_prev,
		spectrum,
		residue,
		residue_sub,
		residue_raw,
		classifications,
		imdct: imdct_scratch,
		floor_coeffs,
		floor_y,
		floor_final_y,
		floor_step2,
	} = pwr;
	let channels = ident.audio_channels as usize;
	let n_us = n as usize;
	let half = n_us / 2;

	// Decode the floors and write their curves into the first half of
	// each channel's spectrum row; the second half stays zero for the IMDCT.
	spectrum.clear();
	spectrum.resize(channels * n_us, 0.);
	let mut no_residue = TinyVec::<[bool; 32]>::new();
	for i in 0..channels {
		let submap_number = mapping.mapping_mux[i] as usize;
		let floor_number = mapping.mapping_submap_floors[submap_number];
		let floor = &setup.floors[floor_number as usize];
		let row = &mut spectrum[i * n_us..i * n_us + half];
		use self::FloorSpecialCase::*;
		let unused = match floor {
			Floor::TypeZero(fl) => match floor_zero_decode(&mut rdr, &setup.codebooks, fl, floor_coeffs) {
				Ok(amp) => {
					floor_zero_compute_curve(floor_coeffs, amp, fl, mode.mode_blockflag, row);
					false
				}
				Err(Unused) => true,
				Err(PacketUndecodable) => return Err(AudioReadError::EndOfPacket),
			},
			Floor::TypeOne(fl) => match floor_one_decode(&mut rdr, &setup.codebooks, fl, floor_y) {
				Ok(()) => {
					floor_one_curve_compute_amplitude(floor_y, fl, floor_final_y, floor_step2);
					floor_one_curve_synthesis(floor_final_y, floor_step2, fl, row);
					false
				}
				Err(Unused) => true,
				Err(PacketUndecodable) => return Err(AudioReadError::EndOfPacket),
			},
		};
		no_residue.push(unused);
	}
	// and also propagate
	for (&mag, &angle) in mapping.mapping_magnitudes.iter().zip(mapping.mapping_angles.iter()) {
		if !(no_residue[mag as usize] && no_residue[angle as usize]) {
			no_residue[mag as usize] = false;
			no_residue[angle as usize] = false;
		}
	}

	// Residue decode.
	residue.clear();
	residue.resize(channels * half, 0.);
	for (i, &residue_number) in mapping.mapping_submap_residues.iter().enumerate() {
		let mut do_not_decode_flag = TinyVec::<[bool; 32]>::new();
		for (j, &mapping_mux_j) in mapping.mapping_mux.iter().enumerate() {
			if mapping_mux_j as usize == i {
				do_not_decode_flag.push(no_residue[j]);
			}
		}
		let cur_residue = &setup.residues[residue_number as usize];
		if residue_packet_decode(
			&mut rdr,
			n as usize,
			&do_not_decode_flag,
			cur_residue,
			&setup.codebooks,
			residue_sub,
			residue_raw,
			classifications,
		)
		.is_err()
		{
			return Err(AudioReadError::AudioBadFormat);
		}
		// The residue_sub now contains the do_not_decode_flag.len()
		// many decoded residue vectors, each vector occupying n/2 scalars.
		let mut ch = 0;
		for (j, &mapping_mux_j) in mapping.mapping_mux.iter().enumerate() {
			if mapping_mux_j as usize == i {
				residue[half * j..half * (j + 1)].copy_from_slice(&residue_sub[half * ch..half * (ch + 1)]);
				ch += 1;
			}
		}
	}

	// Inverse coupling
	for (&mag, &angle) in mapping
		.mapping_magnitudes
		.iter()
		.rev()
		.zip(mapping.mapping_angles.iter().rev())
	{
		let (mag_vector, angle_vector) = dual_rows_mut(residue, half, mag as usize, angle as usize);
		for (m, a) in mag_vector.iter_mut().zip(angle_vector.iter_mut()) {
			// https://github.com/rust-lang/rfcs/issues/372
			// grumble grumble...
			let (new_m, new_a) = inverse_couple(*m, *a);
			*m = new_m;
			*a = new_a;
		}
	}

	// Dot product, then inverse MDCT
	let cached_bd = &ident.cached_bs_derived[mode.mode_blockflag as usize];
	for (spectrum_row, residue_row) in spectrum.chunks_exact_mut(n_us).zip(residue.chunks_exact(half)) {
		for (fl_sc, r_sc) in spectrum_row[..half].iter_mut().zip(residue_row.iter()) {
			*fl_sc *= *r_sc;
		}
		imdct::inverse_mdct(cached_bd, spectrum_row, bs, imdct_scratch);
	}

	// Compute windowing info for left window
	let window_center = n >> 1;
	let (left_win_start, left_win_end, left_n, left_n_use_bs1) =
		if previous_next_window_flag.map_or(true, |(prev_win_flag, _)| prev_win_flag) {
			(0, window_center, n >> 1, mode.mode_blockflag)
		} else {
			let bs_0_exp = 1 << ident.blocksize_0;
			((n - bs_0_exp) >> 2, (n + bs_0_exp) >> 2, bs_0_exp >> 1, false)
		};

	// Compute windowing info for right window
	let (right_win_start, right_win_end) = if previous_next_window_flag.map_or(true, |(_, next_win_flag)| next_win_flag)
	{
		(window_center, n)
	} else {
		let bs_0_exp = 1 << ident.blocksize_0;
		((n * 3 - bs_0_exp) >> 2, (n * 3 + bs_0_exp) >> 2)
	};
	let left_win_start = left_win_start as usize;
	let right_win_start = right_win_start as usize;
	let right_win_end = right_win_end as usize;

	// Overlap add and store last half
	// in PreviousWindowRight
	// Only add if prev has elements.
	prev_next.clear();
	if *has_prev {
		// A failed packet leaves the state empty.
		*has_prev = false;
		let plen = *prev_len;
		// TODO maybe check if prev_n matches blocksize_0 or blocksize_1.
		// Panic if no match.
		assert_eq!(channels * plen, prev.len());

		let win_slope = &ident.cached_bs_derived[left_n_use_bs1 as usize].window_slope;
		if win_slope.len() < plen {
			// According to fuzzing, code can trigger this case,
			// so let's error gracefully instead of panicing.
			try!(Err(AudioReadError::AudioBadFormat));
		}
		let win_slope = &win_slope[0..plen];

		for (prev_chan, chan) in prev.chunks_exact(plen).zip(spectrum.chunks_exact_mut(n_us)) {
			// Then do the actual overlap_add
			let range = left_win_start..left_win_start + plen;
			let lhs = win_slope.iter();
			let rhs = win_slope.iter().rev();
			for (((v, lhs), prev), rhs) in chan[range].iter_mut().zip(lhs).zip(prev_chan.iter()).zip(rhs) {
				*v = (*v * lhs) + (prev * rhs);
			}

			// and populate the future previous half
			prev_next.extend_from_slice(&chan[right_win_start..right_win_end]);
		}

		// The decoded packet is everything from the left window start up to
		// the right window start; interleave it.
		let len = right_win_start - left_win_start;
		out.resize(len * channels, 0.);
		if channels == 2 {
			let (c0, c1) = (
				&spectrum[left_win_start..right_win_start],
				&spectrum[n_us + left_win_start..n_us + right_win_start],
			);
			for ((o, &l), &r) in out.chunks_exact_mut(2).zip(c0).zip(c1) {
				o[0] = l;
				o[1] = r;
			}
		} else if channels == 1 {
			out.copy_from_slice(&spectrum[left_win_start..right_win_start]);
		} else {
			for (c, chan) in spectrum.chunks_exact(n_us).enumerate() {
				let src = &chan[left_win_start..right_win_start];
				for (o, &s) in out[c..].iter_mut().step_by(channels).zip(src) {
					*o = s;
				}
			}
		}
	} else {
		// If there is no previous window right, we have to discard
		// the whole packet.
		for chan in spectrum.chunks_exact(n_us) {
			prev_next.extend_from_slice(&chan[right_win_start..right_win_end]);
		}
	}

	core::mem::swap(prev, prev_next);
	*prev_len = right_win_end - right_win_start;
	*has_prev = true;

	Ok(())
}
