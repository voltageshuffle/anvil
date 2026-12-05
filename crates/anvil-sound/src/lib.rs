//! The engine's sound core, without the ECS: the audio output devices ([`output`]: ALSA / PipeWire / WASAPI, opened at
//! run time), the wait-free voice queue ([`ring`]), WAV headers ([`wav`]), sound decoding ([`decode`]: WAV and Ogg
//! Vorbis) and the mixer core ([`mix`]: voices summed on the audio thread).
//!
//! Formats and backends are cargo features, none on by default, so a game pays only for what it lists: `wav`,
//! `vorbis`, and the output backends `pipewire` / `alsa` (Linux) and `wasapi` (Windows).
#![no_std]
extern crate alloc;

pub mod decode;
pub mod mix;
pub mod output;
pub mod ring;
#[cfg(feature = "wav")]
pub mod wav;
