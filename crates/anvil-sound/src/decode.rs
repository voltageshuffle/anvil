//! Sound file decoding: a file's samples as interleaved f32 frames, one [`Decoder`] per playing stream. WAVs are
//! read straight out of the file's bytes ([`wav`]: integer PCM and float, as the stock files are); `.ogg`
//! files demux through `ogg_nrp` and decode through lewton, a packet at a time.
#[cfg(feature = "wav")]
use crate::wav::{self, Encoding};
use alloc::sync::Arc;
#[cfg(feature = "vorbis")]
use alloc::{boxed::Box, vec::Vec};
#[cfg(feature = "wav")]
use core::ops::Range;
#[cfg(feature = "vorbis")]
use lewton::audio::{PreviousWindowRight, read_audio_packet};
#[cfg(feature = "vorbis")]
use lewton::header::{
    IdentHeader, SetupHeader, read_header_comment, read_header_ident, read_header_setup,
};
#[cfg(feature = "vorbis")]
use ogg_nrp::{OggDemuxer, PacketOut};

/// Container bytes handed to the demuxer at a time.
#[cfg(feature = "vorbis")]
const CHUNK: usize = 16 << 10;

/// A sound file's bytes (the engine's RIFF WAVEs and `.ogg` streams). The bytes
/// sit behind an `Arc` and are decoded by [`Decoder`].
#[derive(Clone)]
pub struct SoundFile {
    pub bytes: Arc<[u8]>,
}

impl SoundFile {
    pub fn decoder(&self) -> Option<Decoder> {
        Decoder::new(self)
    }
}

pub struct Decoder {
    channels: u16,
    rate: u32,
    kind: Kind,
}

enum Kind {
    /// No format is compiled in (neither `wav` nor `vorbis`): a decoder never exists.
    #[cfg(not(any(feature = "wav", feature = "vorbis")))]
    #[allow(
        dead_code,
        reason = "no format is compiled in, so no decoder is ever built"
    )]
    None,
    #[cfg(feature = "wav")]
    Wav {
        bytes: Arc<[u8]>,
        encoding: Encoding,
        at: usize,
        end: usize,
    },
    #[cfg(feature = "vorbis")]
    Ogg {
        reader: Box<OggReader>,
        packet: Vec<f32>,
        at: usize,
    },
}

impl Decoder {
    pub fn new(file: &SoundFile) -> Option<Decoder> {
        #[cfg(feature = "wav")]
        if let Some(w) = wav::parse(&file.bytes) {
            let Range { start, end } = w.data;
            return Some(Decoder {
                channels: w.channels,
                rate: w.rate,
                kind: Kind::Wav {
                    bytes: file.bytes.clone(),
                    encoding: w.encoding,
                    at: start,
                    end,
                },
            });
        }
        #[cfg(feature = "vorbis")]
        return Self::ogg(file);
        #[cfg(not(feature = "vorbis"))]
        {
            let _ = file;
            None
        }
    }

    #[cfg(feature = "vorbis")]
    fn ogg(file: &SoundFile) -> Option<Decoder> {
        let mut reader = OggReader {
            bytes: file.bytes.clone(),
            pos: 0,
            eof: false,
            demux: OggDemuxer::new(),
            serial: None,
            ident: None,
            comment: false,
            setup: None,
            window: PreviousWindowRight::new(),
        };
        let mut headers = Vec::new();
        while reader.setup.is_none() {
            reader.step(&mut headers)?;
        }
        let ident = reader.ident.as_ref()?;
        let (channels, rate) = (ident.audio_channels as u16, ident.audio_sample_rate);
        let long = 1usize << ident.blocksize_1;
        let packet = Vec::with_capacity(channels as usize * long);
        reader.window.reserve(channels as usize, long);
        (channels > 0 && rate > 0).then(|| Decoder {
            channels,
            rate,
            kind: Kind::Ogg {
                reader: Box::new(reader),
                packet,
                at: 0,
            },
        })
    }

    pub fn channels(&self) -> u16 {
        self.channels
    }

    pub fn rate(&self) -> u32 {
        self.rate
    }

    /// Decodes up to `out.len() / 2` whole frames into `out`, interleaved stereo (a mono file on both sides, a
    /// wider one its first two channels); returns the frames written, fewer only at the end of the file. Read
    /// frames only through this or only through the iterator, not both: it starts at a frame boundary.
    pub fn read_stereo(&mut self, out: &mut [f32]) -> usize {
        let channels = self.channels as usize;
        let want = out.len() / 2;
        match &mut self.kind {
            #[cfg(not(any(feature = "wav", feature = "vorbis")))]
            Kind::None => {
                let _ = (channels, want);
                0
            }
            #[cfg(feature = "wav")]
            Kind::Wav {
                bytes,
                encoding,
                at,
                end,
            } => {
                let w = encoding.width();
                let frame = w * channels;
                let n = want.min((*end - *at) / frame);
                let src = &bytes[*at..*at + n * frame];
                let out = &mut out[..2 * n];
                match channels {
                    2 => encoding.convert(src, out),
                    1 => {
                        // Converted a stack buffer at a time, then on both sides.
                        let mut tmp = [0.0f32; 256];
                        for (s, o) in src.chunks(256 * w).zip(out.chunks_mut(512)) {
                            let m = o.len() / 2;
                            encoding.convert(s, &mut tmp[..m]);
                            for (o, &v) in o.as_chunks_mut::<2>().0.iter_mut().zip(&tmp[..m]) {
                                *o = [v, v];
                            }
                        }
                    }
                    _ => {
                        for (o, f) in out
                            .as_chunks_mut::<2>()
                            .0
                            .iter_mut()
                            .zip(src.chunks_exact(frame))
                        {
                            o[0] = encoding.sample(&f[..w]);
                            o[1] = encoding.sample(&f[w..2 * w]);
                        }
                    }
                }
                *at += n * frame;
                n
            }
            #[cfg(feature = "vorbis")]
            Kind::Ogg { reader, packet, at } => {
                let mut done = 0;
                while done < want {
                    if *at == packet.len() {
                        // A damaged packet ends the stream, like the end of the file.
                        *at = 0;
                        if reader.next_samples(packet).is_none() {
                            break;
                        }
                    }
                    let k = ((packet.len() - *at) / channels).min(want - done);
                    let src = &packet[*at..*at + k * channels];
                    let dst = &mut out[2 * done..2 * (done + k)];
                    match channels {
                        2 => dst.copy_from_slice(src),
                        1 => {
                            for (o, &v) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                                *o = [v, v];
                            }
                        }
                        _ => {
                            for (o, f) in dst
                                .as_chunks_mut::<2>()
                                .0
                                .iter_mut()
                                .zip(src.chunks_exact(channels))
                            {
                                o[0] = f[0];
                                o[1] = f[1];
                            }
                        }
                    }
                    *at += k * channels;
                    done += k;
                }
                done
            }
        }
    }
}

impl Iterator for Decoder {
    type Item = f32;

    #[inline]
    fn next(&mut self) -> Option<f32> {
        match &mut self.kind {
            #[cfg(not(any(feature = "wav", feature = "vorbis")))]
            Kind::None => None,
            #[cfg(feature = "wav")]
            Kind::Wav {
                bytes,
                encoding,
                at,
                end,
            } => {
                let w = encoding.width();
                if *at >= *end {
                    return None;
                }
                let s = encoding.sample(&bytes[*at..*at + w]);
                *at += w;
                Some(s)
            }
            #[cfg(feature = "vorbis")]
            Kind::Ogg { reader, packet, at } => {
                while *at == packet.len() {
                    // A damaged packet ends the stream, like the end of the file.
                    *at = 0;
                    reader.next_samples(packet)?;
                }
                let s = packet[*at];
                *at += 1;
                Some(s)
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        match &self.kind {
            #[cfg(not(any(feature = "wav", feature = "vorbis")))]
            Kind::None => (0, Some(0)),
            #[cfg(feature = "wav")]
            Kind::Wav {
                encoding, at, end, ..
            } => {
                let n = (end - at) / encoding.width();
                (n, Some(n))
            }
            #[cfg(feature = "vorbis")]
            Kind::Ogg { .. } => (0, None),
        }
    }
}

/// An Ogg Vorbis stream read out of the file's bytes: the first Vorbis stream's three headers, then its audio.
#[cfg(feature = "vorbis")]
struct OggReader {
    bytes: Arc<[u8]>,
    pos: usize,
    eof: bool,
    demux: OggDemuxer,
    serial: Option<i32>,
    ident: Option<IdentHeader>,
    comment: bool,
    setup: Option<SetupHeader>,
    window: PreviousWindowRight,
}

#[cfg(feature = "vorbis")]
impl OggReader {
    /// Handles the next packet into `out`: its samples for an audio packet (none for a header or the first
    /// audio packet), `None` at the end of the stream or on a broken header.
    fn step(&mut self, out: &mut Vec<f32>) -> Option<()> {
        out.clear();
        loop {
            let Some((serial, packet_out)) = self.demux.next_packet() else {
                if self.pos < self.bytes.len() {
                    let end = (self.pos + CHUNK).min(self.bytes.len());
                    self.demux.write(&self.bytes[self.pos..end]);
                    self.pos = end;
                    if end == self.bytes.len() {
                        self.demux.mark_eof();
                        self.eof = true;
                    }
                } else if !self.eof {
                    self.demux.mark_eof();
                    self.eof = true;
                } else {
                    return None;
                }
                continue;
            };
            let PacketOut::Packet(p) = packet_out else {
                continue;
            };
            let bytes = p.packet;
            if self.serial.is_none() && p.bos() && bytes.starts_with(b"\x01vorbis") {
                self.serial = Some(serial);
            }
            if self.serial != Some(serial) {
                continue;
            }
            let Some(ident) = &self.ident else {
                self.ident = Some(read_header_ident(bytes).ok()?);
                return Some(());
            };
            if !self.comment {
                read_header_comment(bytes).ok()?;
                self.comment = true;
                return Some(());
            }
            let Some(setup) = &self.setup else {
                let blocks = (ident.blocksize_0, ident.blocksize_1);
                self.setup = Some(read_header_setup(bytes, ident.audio_channels, blocks).ok()?);
                return Some(());
            };
            if bytes.is_empty() {
                continue;
            }
            // A damaged packet ends the stream, like the end of the file.
            read_audio_packet(ident, setup, bytes, &mut self.window, out).ok()?;
            return Some(());
        }
    }

    fn next_samples(&mut self, out: &mut Vec<f32>) -> Option<()> {
        loop {
            self.step(out)?;
            if !out.is_empty() {
                return Some(());
            }
        }
    }
}

#[cfg(all(test, feature = "vorbis"))]
mod tests;
