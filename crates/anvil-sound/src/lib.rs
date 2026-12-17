//! The engine's sound core, without the ECS: the audio output devices ([`output`]: ALSA / PipeWire / WASAPI, opened at
//! run time), the wait-free voice queue ([`ring`]), the sound files the audio and decode threads read by id
//! ([`bank`]), WAV headers ([`wav`]), sound decoding ([`decode`]: WAV and Ogg Vorbis) and the mixer core ([`mix`]:
//! voices summed on the audio thread). Nothing is shared by reference count: the cross-thread state sits in
//! process-lifetime tables and leaked rings, addressed by id, and freed by the game thread once the other threads
//! have let go.
//!
//! Formats and backends are cargo features, none on by default, so a game pays only for what it lists: `wav`,
//! `vorbis`, and the output backends `pipewire` / `alsa` (Linux) and `wasapi` (Windows).
#![no_std]
#![cfg_attr(
    test,
    no_main,
    feature(custom_test_frameworks),
    reexport_test_harness_main = "test_main"
)]
#![cfg_attr(test, test_runner(anvil_platform::test::runner))]

pub mod bank;
pub mod decode;
pub mod mix;
pub mod output;
pub mod ring;
mod stream;
#[cfg(feature = "wav")]
pub mod wav;

#[cfg(test)]
anvil_platform::test_entry!();
