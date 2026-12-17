//! Media codecs the engine decodes itself, written from the format specifications:
//!
//! - [`lz4`]: the LZ4 block format: a greedy compressor and a bounds-checked decoder.
//! - [`ogg`]: the Ogg container (RFC 3533): pages to packets, per logical stream.
//! - [`vorbis`]: Vorbis I audio: header packets to a decoder, audio packets to interleaved `f32` samples.
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

pub mod lz4;
pub mod ogg;
pub mod vorbis;

#[cfg(test)]
anvil_platform::test_entry!();
