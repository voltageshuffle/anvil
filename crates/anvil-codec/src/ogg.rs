//! The Ogg container (RFC 3533): pages to packets, for every logical stream of a multiplexed file.
//!
//! Two ways in, one machine:
//! - [`Demux::next_packet`] reads packets straight out of a byte slice the caller holds (a whole file in memory). A packet
//!   that sits inside one page is a sub-slice of the input (no copy); only a packet continued across pages is
//!   gathered in the stream's own staging buffer.
//! - [`Reader`] owns the input buffer for a file read in chunks: [`Reader::spare`] hands out room to read into,
//!   [`Reader::wrote`] commits it, [`Reader::next_packet`] returns packets and drops what it consumed. `None` from
//!   [`Reader::next_packet`] means "feed more" until the caller has seen the end of the file.
//!
//! A [`Packet`] carries the stream's serial number, its BOS / EOS flags and a granule position. The granule
//! position is the page's, and goes on the last packet that finishes on that page (`-1` on the others, as in the
//! RFC); BOS marks the first packet of a stream's first page, EOS the last packet finishing on an end-of-stream
//! page. Streams are told apart by serial number only, in any interleaving; a packet continued on the next page of
//! its stream is reassembled while pages of other streams come in between.
//!
//! Decisions:
//! - **No CRC check.** The input is trusted install data (or a file the player put there): a corrupt page does
//!   not decode to anything worse than a damaged packet, which every consumer already drops, and the CRC is a pass
//!   over every byte of the file. Structure is validated instead: capture pattern, version 0, a body that fits the
//!   input.
//! - **Fail closed.** A packet over [`MAX_PACKET`] bytes is dropped, at most [`MAX_STREAMS`] streams are followed
//!   at once (pages of further serials are ignored), and bytes that are not a page are skipped up to the next
//!   `OggS`.
//! - **Holes.** A page whose sequence number does not follow its stream's last one, or a page that does not
//!   continue a packet the stream left open (or continues one that was never opened), drops the damaged packet
//!   instead of splicing unrelated bytes.
//! - A stream's state ends with its EOS page; a serial that starts again later is a new stream (chained files).
//!   Granule positions are taken as written: no monotonic check.

use anvil_platform::vec::Vec;

/// Packets above this many bytes are dropped (the demuxer skips to the end of such a packet).
pub const MAX_PACKET: usize = 16 << 20;

/// Logical streams followed at once.
pub const MAX_STREAMS: usize = 64;

const HEADER: usize = 27;
const CONTINUED: u8 = 1;
const BOS: u8 = 2;
const EOS: u8 = 4;

/// One packet of one logical stream.
#[derive(Clone, Copy)]
pub struct Packet<'a> {
    pub serial: u32,
    pub data: &'a [u8],
    /// The granule position of the page this packet finishes on if it is the last packet finishing there, else
    /// `-1`.
    pub granule: i64,
    pub bos: bool,
    pub eos: bool,
}

/// What a logical stream has in progress between pages.
struct Stream {
    serial: u32,
    /// Sequence number the next page must carry (`None` before the first page).
    seq: Option<u32>,
    /// The bytes of a packet that continues on the next page.
    stage: Vec<u8>,
    /// `stage` holds the start of an unfinished packet (it can be empty only for that reason: a segment run of 255
    /// never is).
    open: bool,
    /// The unfinished packet grew past [`MAX_PACKET`]: its bytes are skipped up to its end.
    skipping: bool,
}

/// The page being unpacked.
struct Page {
    active: bool,
    stream: u32,
    flags: u8,
    granule: i64,
    /// Next lacing value to read, and how many there are.
    seg: u8,
    nseg: u8,
    /// Index of the last lacing value below 255 (the last packet to finish on this page); `nseg` when none.
    last_end: u8,
    /// The packet being finished in `Demux::streams[stream].stage` is to be returned (it was gathered from
    /// earlier pages): clear it before reading on.
    staged: bool,
    /// Skip the first (continued) fragment: there is no start of it.
    drop_first: bool,
    first_packet: bool,
    lacing: [u8; 255],
}

/// Packet reader over a byte slice (module doc). One per file; [`Demux::reset`] starts over for a rewind.
pub struct Demux {
    /// Offset in the input of the next unparsed byte: the next page's header, or inside an active page the next
    /// unread body byte.
    pos: usize,
    page: Page,
    streams: Vec<Stream>,
}

impl Default for Demux {
    fn default() -> Self {
        Self::new()
    }
}

impl Demux {
    pub fn new() -> Self {
        Demux {
            pos: 0,
            page: Page {
                active: false,
                stream: 0,
                flags: 0,
                granule: -1,
                seg: 0,
                nseg: 0,
                last_end: 0,
                staged: false,
                drop_first: false,
                first_packet: false,
                lacing: [0; 255],
            },
            streams: Vec::new(),
        }
    }

    /// Forgets every stream and the position: the next [`Demux::next_packet`] starts at the head of the input again.
    pub fn reset(&mut self) {
        self.pos = 0;
        self.page.active = false;
        self.page.staged = false;
        self.streams.clear();
    }

    /// Bytes of the input before this offset are no longer read (a caller owning a sliding buffer may drop them;
    /// subtract it from [`Demux::shift`]).
    pub fn consumed(&self) -> usize {
        self.pos
    }

    /// The caller dropped the first `n` input bytes (`n <= consumed()`).
    pub fn shift(&mut self, n: usize) {
        debug_assert!(n <= self.pos);
        self.pos -= n;
    }

    /// The next packet of `input` (every byte the caller has, from the position this demuxer was last given:
    /// the same slice, grown at its end, on each call). `None`: no complete packet is left in `input`; with the
    /// whole file that is the end, with chunks it means to read more. Pages cut short at the end of `input` are
    /// not started.
    pub fn next_packet<'a>(&'a mut self, input: &'a [u8]) -> Option<Packet<'a>> {
        if self.page.staged {
            // The staged packet returned last time is spent.
            let s = &mut self.streams[self.page.stream as usize];
            s.stage.clear();
            s.open = false;
            self.page.staged = false;
        }
        // The packet found, as (serial, granule, bos, eos) and where its bytes are: a range of `input`, or the
        // stream's staging buffer.
        let (serial, granule, bos, eos, range) = 'found: loop {
            if !self.page.active && !self.open_page(input) {
                return None;
            }
            let page = &mut self.page;
            let stream = &mut self.streams[page.stream as usize];
            let nseg = page.nseg as usize;
            while (page.seg as usize) < nseg {
                // One packet's worth of segments: up to a lacing value below 255 or the end of the page.
                let first = page.seg as usize;
                let (end, finished) = match page.lacing[first..nseg].iter().position(|&l| l < 255) {
                    Some(i) => (first + i + 1, true),
                    None => (nseg, false),
                };
                let len: usize = page.lacing[first..end].iter().map(|&l| l as usize).sum();
                let at = self.pos;
                self.pos += len;
                page.seg = end as u8;
                if core::mem::take(&mut page.drop_first) {
                    // The tail of a packet whose start was never seen.
                    continue;
                }
                if stream.skipping {
                    if finished {
                        stream.skipping = false;
                        stream.stage.clear();
                        stream.open = false;
                    }
                    continue;
                }
                if !finished {
                    if stream.stage.len() + len > MAX_PACKET {
                        stream.skipping = true;
                        stream.stage.clear();
                        stream.open = false;
                    } else {
                        stream.stage.extend_from_slice(&input[at..at + len]);
                        stream.open = true;
                    }
                    continue;
                }
                let last = end - 1 == page.last_end as usize;
                let eos = last && page.flags & EOS != 0;
                let bos = page.first_packet && page.flags & BOS != 0;
                page.first_packet = false;
                let granule = if last { page.granule } else { -1 };
                let range = if stream.open {
                    if stream.stage.len() + len > MAX_PACKET {
                        stream.stage.clear();
                        stream.open = false;
                        continue;
                    }
                    stream.stage.extend_from_slice(&input[at..at + len]);
                    page.staged = true;
                    None
                } else {
                    Some((at, at + len))
                };
                break 'found (stream.serial, granule, bos, eos, range);
            }
            // Page done. An end-of-stream page closes its stream.
            page.active = false;
            if page.flags & EOS != 0 {
                self.streams.swap_remove(page.stream as usize);
            }
        };
        let data = match range {
            Some((a, b)) => &input[a..b],
            None => &self.streams[self.page.stream as usize].stage[..],
        };
        Some(Packet {
            serial,
            data,
            granule,
            bos,
            eos,
        })
    }

    /// Finds and starts the next page at `self.pos`; false when `input` ends before a whole page does.
    fn open_page(&mut self, input: &[u8]) -> bool {
        loop {
            let rest = &input[self.pos..];
            let have = rest.len().min(4);
            if rest[..have] != b"OggS"[..have] {
                // Not a page: on to the next capture pattern.
                self.resync(input);
                continue;
            }
            if rest.len() < HEADER {
                return false;
            }
            let nseg = rest[26] as usize;
            if rest[4] != 0 {
                self.pos += 1;
                continue;
            }
            let Some(lacing) = rest.get(HEADER..HEADER + nseg) else {
                return false;
            };
            let body: usize = lacing.iter().map(|&l| l as usize).sum();
            let total = HEADER + nseg + body;
            if rest.len() < total {
                return false;
            }
            let flags = rest[5];
            let granule = i64::from_le_bytes(rest[6..14].try_into().unwrap());
            let serial = u32::from_le_bytes(rest[14..18].try_into().unwrap());
            let seq = u32::from_le_bytes(rest[18..22].try_into().unwrap());
            let Some(si) = self.stream_of(serial, flags) else {
                // Too many streams: the page is not followed.
                self.pos += total;
                continue;
            };
            let s = &mut self.streams[si];
            let in_order = s.seq.is_none_or(|n| n == seq);
            s.seq = Some(seq.wrapping_add(1));
            let continued = flags & CONTINUED != 0;
            // A packet left open is continued only by the next page in sequence that says so.
            let keeps = in_order && continued && (s.open || s.skipping);
            if !keeps {
                s.stage.clear();
                s.open = false;
                s.skipping = false;
            }
            let page = &mut self.page;
            page.active = true;
            page.stream = si as u32;
            page.flags = flags;
            page.granule = granule;
            page.seg = 0;
            page.nseg = nseg as u8;
            page.last_end = lacing.iter().rposition(|&l| l < 255).unwrap_or(nseg) as u8;
            page.drop_first = continued && !keeps;
            page.first_packet = true;
            page.lacing[..nseg].copy_from_slice(lacing);
            self.pos += HEADER + nseg;
            return true;
        }
    }

    /// The index of `serial`'s stream, started if new (and room); `None` when the table is full.
    fn stream_of(&mut self, serial: u32, flags: u8) -> Option<usize> {
        if let Some(i) = self.streams.iter().position(|s| s.serial == serial) {
            if flags & BOS != 0 && self.streams[i].seq.is_some() {
                // The serial starts over (a chained file whose previous link never closed): a fresh stream.
                self.streams[i].seq = None;
                self.streams[i].stage.clear();
                self.streams[i].open = false;
                self.streams[i].skipping = false;
            }
            return Some(i);
        }
        if self.streams.len() >= MAX_STREAMS {
            return None;
        }
        self.streams.push(Stream {
            serial,
            seq: None,
            stage: Vec::new(),
            open: false,
            skipping: false,
        });
        Some(self.streams.len() - 1)
    }

    /// Moves `pos` past the current byte to the next place a capture pattern starts, or may start (cut by the end
    /// of the input), or to the end.
    fn resync(&mut self, input: &[u8]) {
        let mut at = self.pos + 1;
        while let Some(i) = input[at.min(input.len())..].iter().position(|&b| b == b'O') {
            at += i;
            let n = (input.len() - at).min(4);
            if input[at..at + n] == b"OggS"[..n] {
                self.pos = at;
                return;
            }
            at += 1;
        }
        self.pos = input.len();
    }
}

/// An Ogg stream read in chunks: owns the input buffer and the [`Demux`] over it.
pub struct Reader {
    demux: Demux,
    buf: Vec<u8>,
    filled: usize,
}

impl Default for Reader {
    fn default() -> Self {
        Self::new()
    }
}

impl Reader {
    pub fn new() -> Self {
        Reader {
            demux: Demux::new(),
            buf: Vec::new(),
            filled: 0,
        }
    }

    /// Room for `n` more bytes at the end of the input: read into it, then call [`Reader::wrote`] with the count.
    /// Drops the bytes already consumed first (so this invalidates nothing the caller may hold: packets borrow
    /// the reader).
    pub fn spare(&mut self, n: usize) -> &mut [u8] {
        let gone = self.demux.consumed();
        if gone > 0 {
            self.buf.copy_within(gone..self.filled, 0);
            self.filled -= gone;
            self.demux.shift(gone);
        }
        if self.buf.len() < self.filled + n {
            self.buf.resize(self.filled + n, 0);
        }
        &mut self.buf[self.filled..self.filled + n]
    }

    /// The first `n` bytes of the last [`Reader::spare`] hold input.
    pub fn wrote(&mut self, n: usize) {
        debug_assert!(self.filled + n <= self.buf.len());
        self.filled += n;
    }

    /// The next packet, `None` when the input read so far has no complete one left.
    pub fn next_packet(&mut self) -> Option<Packet<'_>> {
        self.demux.next_packet(&self.buf[..self.filled])
    }

    /// Forgets everything read: the next bytes start a new file.
    pub fn reset(&mut self) {
        self.demux.reset();
        self.filled = 0;
    }
}
