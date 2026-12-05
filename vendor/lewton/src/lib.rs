// Vorbis decoder written in Rust
//
// Copyright (c) 2016 est31 <MTest31@outlook.com>
// and contributors. All rights reserved.
// Licensed under MIT license, or Apache 2 license,
// at your option. Please see the LICENSE file
// attached to this source distribution for details.

// ANVIL-PATCH: no_std + alloc; capi (cargo_c) removed.
#![no_std]
#![forbid(unsafe_code)]
// ANVIL-PATCH: vendored upstream code: its warnings are not ours to fix.
#![allow(warnings)]
#![cfg_attr(test, deny(warnings))]

/*!
A `vorbis` decoder, written in Rust.

This vendored build is `no_std` + `alloc` and only offers the per-packet API
of the `audio` and `header` modules. Demux the Ogg container yourself.
*/

// ANVIL-PATCH: no_std; byteorder/ogg/futures/tokio-io removed, libm added.
extern crate alloc;
extern crate libm;
extern crate tinyvec;

// ANVIL-PATCH: std float methods over libm.
pub(crate) trait F32Ext {
	fn sin(self) -> f32;
	fn cos(self) -> f32;
	fn sqrt(self) -> f32;
	fn exp(self) -> f32;
	fn exp2(self) -> f32;
	fn floor(self) -> f32;
	fn atan(self) -> f32;
}

impl F32Ext for f32 {
	#[inline] fn sin(self) -> f32 { libm::sinf(self) }
	#[inline] fn cos(self) -> f32 { libm::cosf(self) }
	#[inline] fn sqrt(self) -> f32 { libm::sqrtf(self) }
	#[inline] fn exp(self) -> f32 { libm::expf(self) }
	#[inline] fn exp2(self) -> f32 { libm::exp2f(self) }
	#[inline] fn floor(self) -> f32 { libm::floorf(self) }
	#[inline] fn atan(self) -> f32 { libm::atanf(self) }
}

macro_rules! try {
	($expr:expr) => (match $expr {
		// ANVIL-PATCH: $crate::std -> core
		::core::result::Result::Ok(val) => val,
		::core::result::Result::Err(err) => {
			return Err(::core::convert::From::from(err));
		}
	})
}

/*
// This little thing is very useful.
macro_rules! try {
	($expr:expr) => (match $expr {
		$crate::std::result::Result::Ok(val) => val,
		$crate::std::result::Result::Err(err) => {
			panic!("Panic on Err turned on for debug reasons. Encountered Err: {:?}", err)
		}
	})
}
// */

// The following macros are super useful for debugging

macro_rules! record_residue_pre_inverse {
	($residue_vectors:expr) => {
// 		for v in $residue_vectors.iter() {
// 			for &re in v {
// 				println!("{}", re);
// 			}
// 		}
	}
}

macro_rules! record_residue_post_inverse {
	($residue_vectors:expr) => {
// 		for v in $residue_vectors.iter() {
// 			for &re in v {
// 				println!("{}", re);
// 			}
// 		}
	}
}

macro_rules! record_pre_mdct {
	($audio_spectri:expr) => {
// 		for v in $audio_spectri.iter() {
// 			for &s in v {
// 				println!("{:.5}", s);
// 			}
// 		}
	}
}

macro_rules! record_post_mdct {
	($audio_spectri:expr) => {
// 		for v in $audio_spectri.iter() {
// 			for &s in v {
// 				println!("{:.4}", s);
// 			}
// 		}
	}
}

pub mod header;
mod header_cached;
mod huffman_tree;
mod imdct;
#[cfg(test)]
mod imdct_test;
pub mod audio;
mod bitpacking;
pub mod samples;
// ANVIL-PATCH: inside_ogg, OggReadError and capi removed.

/// Errors that can occur during decoding
#[derive(Debug)]
pub enum VorbisError {
	BadAudio(audio::AudioReadError),
	BadHeader(header::HeaderReadError),
}

// ANVIL-PATCH: core paths
impl core::error::Error for VorbisError {}

impl core::fmt::Display for VorbisError {
	fn fmt(&self, fmt: &mut core::fmt::Formatter) -> Result<(), core::fmt::Error> {
		write!(fmt, "{}", match self {
			VorbisError::BadAudio(_) => "Vorbis bitstream audio decode problem",
			VorbisError::BadHeader(_) => "Vorbis bitstream header decode problem",
		})
	}
}

impl From<audio::AudioReadError> for VorbisError {
	fn from(err :audio::AudioReadError) -> VorbisError {
		VorbisError::BadAudio(err)
	}
}

impl From<header::HeaderReadError> for VorbisError {
	fn from(err :header::HeaderReadError) -> VorbisError {
		VorbisError::BadHeader(err)
	}
}


fn ilog(val :u64) -> u8 {
	64 - val.leading_zeros() as u8
}

#[test]
fn test_ilog() {
	// Uses the test vectors from the Vorbis I spec
	assert_eq!(ilog(0), 0);
	assert_eq!(ilog(1), 1);
	assert_eq!(ilog(2), 2);
	assert_eq!(ilog(3), 2);
	assert_eq!(ilog(4), 3);
	assert_eq!(ilog(7), 3);
}

fn bit_reverse(n :u32) -> u32 {
	// From the stb_vorbis implementation
	let mut nn = n;
	nn = ((nn & 0xAAAAAAAA) >> 1) | ((nn & 0x55555555) << 1);
	nn = ((nn & 0xCCCCCCCC) >> 2) | ((nn & 0x33333333) << 2);
	nn = ((nn & 0xF0F0F0F0) >> 4) | ((nn & 0x0F0F0F0F) << 4);
	nn = ((nn & 0xFF00FF00) >> 8) | ((nn & 0x00FF00FF) << 8);
	return (nn >> 16) | (nn << 16);
}


// ANVIL-PATCH: print_u8_slice / print_f64_slice (std println debug helpers) removed.
