//! Sound file decoding: a file's samples as interleaved f32 frames, one [`Decoder`] per playing stream. WAVs are
//! read straight out of the file's bytes ([`wav`]: integer PCM and float, as the stock files are); `.ogg`
//! files demux through `ogg_nrp` and decode through lewton, a packet at a time.
use crate::bank::Reader;
#[cfg(feature = "wav")]
use crate::wav::{self, Encoding};
#[cfg(feature = "vorbis")]
use alloc::boxed::Box;
#[cfg(any(feature = "wav", feature = "vorbis"))]
use alloc::vec::Vec;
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

/// A WAV's samples, all of them as stored (`channels` interleaved per frame), with its channels and rate: what a
/// small file is decoded to once, up front, from `bytes` it does not need to keep. `None` for anything but a
/// parsable WAV.
#[cfg(feature = "wav")]
pub fn wav_samples(bytes: &[u8]) -> Option<(Vec<f32>, u16, u32)> {
    let w = wav::parse(bytes)?;
    let data = &bytes[w.data];
    let mut samples = alloc::vec![0.0; data.len() / w.encoding.width()];
    w.encoding.convert(data, &mut samples);
    Some((samples, w.channels, w.rate))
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
        file: Reader,
        encoding: Encoding,
        start: usize,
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
    /// A decoder over the file `file` reads (a WAV or an Ogg Vorbis stream); it keeps the reader until dropped.
    pub fn new(file: Reader) -> Option<Decoder> {
        #[cfg(feature = "wav")]
        if let Some(w) = wav::parse(file.bytes()) {
            let Range { start, end } = w.data;
            return Some(Decoder {
                channels: w.channels,
                rate: w.rate,
                kind: Kind::Wav {
                    file,
                    encoding: w.encoding,
                    start,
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
    fn ogg(file: Reader) -> Option<Decoder> {
        let mut reader = OggReader {
            file,
            pos: 0,
            eof: false,
            demux: OggDemuxer::new(),
            serial: None,
            ident: None,
            comment: false,
            setup: None,
            window: PreviousWindowRight::new(),
            pcm_end: None,
            logical_end: false,
            clean_end: false,
            skip_headers: 0,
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

    /// Whether this decoder reads a WAV (which [`Decoder::rewind_wav`] can loop in place).
    #[cfg(feature = "vorbis")]
    pub(crate) fn is_wav(&self) -> bool {
        #[cfg(feature = "wav")]
        return matches!(self.kind, Kind::Wav { .. });
        #[cfg(not(feature = "wav"))]
        false
    }

    /// Back to the first frame of a WAV; the caller checked it is one.
    #[cfg_attr(
        not(feature = "vorbis"),
        allow(irrefutable_let_patterns, reason = "a WAV is the only kind")
    )]
    pub(crate) fn rewind_wav(&mut self) {
        #[cfg(feature = "wav")]
        if let Kind::Wav { start, at, .. } = &mut self.kind {
            *at = *start;
            return;
        }
        unreachable!("rewind_wav on a non-WAV decoder");
    }

    /// Back to the start of an Ogg Vorbis file that ended cleanly (its end-of-stream packet), keeping the parsed
    /// headers and every buffer. False for any other decoder or after damage / a truncated file.
    #[cfg(feature = "vorbis")]
    pub(crate) fn rewind_vorbis(&mut self) -> bool {
        match &mut self.kind {
            Kind::Ogg { reader, packet, at } if reader.clean_end => {
                reader.rewind();
                packet.clear();
                *at = 0;
                true
            }
            _ => false,
        }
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
                file,
                encoding,
                at,
                end,
                ..
            } => {
                let w = encoding.width();
                let frame = w * channels;
                let n = want.min((*end - *at) / frame);
                let src = &file.bytes()[*at..*at + n * frame];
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

/// Every sample as stored, one at a time (a test's reference; mixing reads whole frames through `read_stereo`).
#[cfg(test)]
impl Iterator for Decoder {
    type Item = f32;

    #[inline]
    fn next(&mut self) -> Option<f32> {
        match &mut self.kind {
            #[cfg(not(any(feature = "wav", feature = "vorbis")))]
            Kind::None => None,
            #[cfg(feature = "wav")]
            Kind::Wav {
                file,
                encoding,
                at,
                end,
                ..
            } => {
                let w = encoding.width();
                if *at >= *end {
                    return None;
                }
                let s = encoding.sample(&file.bytes()[*at..*at + w]);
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
    file: Reader,
    pos: usize,
    eof: bool,
    demux: OggDemuxer,
    serial: Option<i32>,
    ident: Option<IdentHeader>,
    comment: bool,
    setup: Option<SetupHeader>,
    window: PreviousWindowRight,
    /// The stream position (frames) the next audio packet starts at, once the first packet that produced frames
    /// fixed it.
    pcm_end: Option<i64>,
    /// The selected stream's last packet was handled (or reading failed): no more frames, ever.
    logical_end: bool,
    /// `logical_end` came from the stream's end-of-stream packet, not from damage: the file may be rewound.
    clean_end: bool,
    /// Headers of the selected serial still to skip after a rewind.
    skip_headers: u8,
}

#[cfg(feature = "vorbis")]
impl OggReader {
    /// Skips the headers again and starts the first packet's timing over; the demuxer and window restart.
    fn rewind(&mut self) {
        self.demux.reset();
        self.pos = 0;
        self.eof = false;
        self.pcm_end = None;
        self.logical_end = false;
        self.clean_end = false;
        self.skip_headers = 3;
        self.window.reset();
    }

    /// Handles the next packet into `out`: its samples for an audio packet (none for a header or the first
    /// audio packet), `None` at the end of the stream or on a broken header.
    fn step(&mut self, out: &mut Vec<f32>) -> Option<()> {
        out.clear();
        if self.logical_end {
            return None;
        }
        loop {
            let Some((serial, packet_out)) = self.demux.next_packet() else {
                let len = self.file.bytes().len();
                if self.pos < len {
                    let end = (self.pos + CHUNK).min(len);
                    self.demux.write(&self.file.bytes()[self.pos..end]);
                    self.pos = end;
                    if end == len {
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
            let (granule, eos) = (p.granulepos, p.eos());
            if self.serial.is_none() && p.bos() && bytes.starts_with(b"\x01vorbis") {
                self.serial = Some(serial);
            }
            if self.serial != Some(serial) {
                continue;
            }
            if self.skip_headers > 0 {
                self.skip_headers -= 1;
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
                if eos {
                    self.logical_end = true;
                    self.clean_end = true;
                    return Some(());
                }
                continue;
            }
            // A damaged packet ends the stream, like the end of the file.
            read_audio_packet(ident, setup, bytes, &mut self.window, out).ok()?;
            let channels = ident.audio_channels as usize;
            let mut frames = out.len() / channels;
            if frames == 0 && !eos {
                // Only primed the overlap: no position yet.
                return Some(());
            }
            if self.pcm_end.is_none() && !eos && granule >= 0 {
                // The first packet that produced frames: its granule fixes the stream's start. A negative
                // start discards that many leading frames.
                let start = granule.saturating_sub(frames as i64);
                if start < 0 {
                    let cut = (start.unsigned_abs() as usize).min(frames);
                    out.drain(..cut * channels);
                    frames -= cut;
                }
                let _ = frames;
                self.pcm_end = Some(granule);
            } else {
                let pos = self.pcm_end.unwrap_or(0);
                if eos {
                    if granule >= 0 {
                        let keep = (granule.saturating_sub(pos).max(0) as usize).min(frames);
                        out.truncate(keep * channels);
                    }
                } else {
                    let nominal = pos.saturating_add(frames as i64);
                    self.pcm_end = Some(if granule >= 0 { granule } else { nominal });
                }
            }
            if eos {
                self.logical_end = true;
                self.clean_end = true;
            }
            return Some(());
        }
    }

    /// The next non-empty packet of samples; `None` at the end, which also latches (a damaged or truncated file
    /// does not resume on a later read).
    fn next_samples(&mut self, out: &mut Vec<f32>) -> Option<()> {
        loop {
            if self.step(out).is_none() {
                self.logical_end = true;
                out.clear();
                return None;
            }
            if !out.is_empty() {
                return Some(());
            }
        }
    }
}

#[cfg(all(test, feature = "vorbis"))]
mod tests;
