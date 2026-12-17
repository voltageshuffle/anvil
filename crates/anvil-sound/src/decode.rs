//! Sound file decoding: a file's samples as interleaved f32 frames, one [`Decoder`] per playing stream. WAVs are
//! read straight out of the file's bytes ([`wav`]: integer PCM and float, as the stock files are); `.ogg`
//! files demux through `anvil_codec::ogg` straight out of the same bytes (no copy) and decode through
//! `anvil_codec::vorbis`, a packet at a time.
//!
//! Ogg Vorbis: the first stream whose first packet is a Vorbis identification header is the one played; other
//! streams and chained links after its end are ignored. Frames follow the Vorbis spec's accounting (each packet
//! returns the frames from the centre of the previous window to its own centre), and the granule positions fix the
//! stream's start (a negative start discards that many leading frames) and the end (the last packet is cut to the
//! granule position of its page). A damaged or non-audio packet ends the stream, like the end of the file; only an
//! end-of-stream packet allows a loop's rewind.
use crate::bank::Reader;
#[cfg(feature = "wav")]
use crate::wav::{self, Encoding};
#[cfg(feature = "vorbis")]
use anvil_codec::{ogg, vorbis};
#[cfg(feature = "vorbis")]
use anvil_platform::boxed::Box;
#[cfg(any(feature = "wav", feature = "vorbis"))]
use anvil_platform::vec::Vec;
#[cfg(any(feature = "wav", feature = "vorbis"))]
use core::ops::Range;

/// A WAV's samples, all of them as stored (`channels` interleaved per frame), with its channels and rate: what a
/// small file is decoded to once, up front, from `bytes` it does not need to keep. `None` for anything but a
/// parsable WAV.
#[cfg(feature = "wav")]
pub fn wav_samples(bytes: &[u8]) -> Option<(Vec<f32>, u16, u32)> {
    let w = wav::parse(bytes)?;
    let data = &bytes[w.data];
    let mut samples = anvil_platform::vec![0.0; data.len() / w.encoding.width()];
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
        /// The decoded packet, `at..end` not yet read.
        packet: Vec<f32>,
        at: usize,
        end: usize,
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
            demux: ogg::Demux::new(),
            serial: None,
            dec: None,
            pcm_end: None,
            logical_end: false,
            clean_end: false,
            skip_headers: 0,
        };
        reader.read_headers()?;
        let dec = reader.dec.as_ref()?;
        let (channels, rate) = (dec.channels(), dec.rate());
        // The buffer holds the most frames a packet decodes to.
        let packet = anvil_platform::vec![0.0; dec.max_frames() * channels];
        Some(Decoder {
            channels: channels as u16,
            rate,
            kind: Kind::Ogg {
                reader: Box::new(reader),
                packet,
                at: 0,
                end: 0,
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
        unreachable!();
    }

    /// Back to the start of an Ogg Vorbis file that ended cleanly (its end-of-stream packet), keeping the parsed
    /// headers and every buffer. False for any other decoder or after damage / a truncated file.
    #[cfg(feature = "vorbis")]
    pub(crate) fn rewind_vorbis(&mut self) -> bool {
        match &mut self.kind {
            Kind::Ogg {
                reader, at, end, ..
            } if reader.clean_end => {
                reader.rewind();
                *at = 0;
                *end = 0;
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
            Kind::Ogg {
                reader,
                packet,
                at,
                end,
            } => {
                let mut done = 0;
                while done < want {
                    if *at == *end {
                        // A damaged packet ends the stream, like the end of the file.
                        let Some(r) = reader.next_samples(packet) else {
                            *at = 0;
                            *end = 0;
                            break;
                        };
                        (*at, *end) = (r.start, r.end);
                    }
                    let k = ((*end - *at) / channels).min(want - done);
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
            Kind::Ogg {
                reader,
                packet,
                at,
                end,
            } => {
                while *at == *end {
                    // A damaged packet ends the stream, like the end of the file.
                    let r = reader.next_samples(packet)?;
                    (*at, *end) = (r.start, r.end);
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
    demux: ogg::Demux,
    /// The stream played: the first one that opens with a Vorbis identification header.
    serial: Option<u32>,
    dec: Option<vorbis::Decoder>,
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
    /// Skips the headers again and starts the first packet's timing over; the demuxer and decoder restart.
    fn rewind(&mut self) {
        self.demux.reset();
        self.pcm_end = None;
        self.logical_end = false;
        self.clean_end = false;
        self.skip_headers = 3;
        if let Some(d) = &mut self.dec {
            d.reset();
        }
    }

    /// Reads the identification, comment and setup headers into `dec`; `None` for a stream without them.
    fn read_headers(&mut self) -> Option<()> {
        loop {
            let bytes = self.file.bytes();
            let p = self.demux.next_packet(bytes)?;
            if self.serial.is_none() && p.bos && vorbis::is_ident(p.data) {
                self.serial = Some(p.serial);
            }
            if self.serial != Some(p.serial) {
                continue;
            }
            match &mut self.dec {
                None => self.dec = Some(vorbis::Decoder::new(p.data).ok()?),
                Some(d) => {
                    if d.header(p.data).ok()? {
                        return Some(());
                    }
                }
            }
        }
    }

    /// Handles the next packet into `out`: the frames it completes as a range of samples (empty for the first
    /// audio packet, which only primes the overlap), `None` at the end of the stream or on a damaged packet.
    fn step(&mut self, out: &mut [f32]) -> Option<Range<usize>> {
        if self.logical_end {
            return None;
        }
        loop {
            let file = self.file.bytes();
            let p = self.demux.next_packet(file)?;
            if self.serial != Some(p.serial) {
                continue;
            }
            if self.skip_headers > 0 {
                self.skip_headers -= 1;
                continue;
            }
            let (granule, eos) = (p.granule, p.eos);
            if p.data.is_empty() {
                if eos {
                    self.logical_end = true;
                    self.clean_end = true;
                    return Some(0..0);
                }
                continue;
            }
            let dec = self.dec.as_mut()?;
            let channels = dec.channels();
            // A damaged packet ends the stream, like the end of the file.
            let frames = dec.decode(p.data, out).ok()?;
            let mut from = 0;
            let mut to = frames;
            if frames == 0 && !eos {
                // Only primed the overlap: no position yet.
                return Some(0..0);
            }
            if self.pcm_end.is_none() && !eos && granule >= 0 {
                // The first packet that produced frames: its granule fixes the stream's start. A negative
                // start discards that many leading frames.
                let start = granule.saturating_sub(frames as i64);
                if start < 0 {
                    from = (start.unsigned_abs() as usize).min(frames);
                }
                self.pcm_end = Some(granule);
            } else {
                let pos = self.pcm_end.unwrap_or(0);
                if eos {
                    if granule >= 0 {
                        to = (granule.saturating_sub(pos).max(0) as usize).min(frames);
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
            return Some(from * channels..to * channels);
        }
    }

    /// The next non-empty range of samples of `out`; `None` at the end, which also latches (a damaged or
    /// truncated file does not resume on a later read).
    fn next_samples(&mut self, out: &mut [f32]) -> Option<Range<usize>> {
        loop {
            match self.step(out) {
                Some(r) if !r.is_empty() => return Some(r),
                Some(_) => {}
                None => {
                    self.logical_end = true;
                    return None;
                }
            }
        }
    }
}

#[cfg(all(test, feature = "vorbis"))]
mod tests;
