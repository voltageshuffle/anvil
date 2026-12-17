//! A minimal Ogg page writer for the tests' streams (one logical stream, valid CRCs).

use anvil_platform::vec::Vec;

const SERIAL: u32 = 0x5EED;
/// A page closes once its body holds this many bytes (a packet continues on the next page when it is longer).
const NOMINAL: usize = 4096;

struct Page {
    lacing: Vec<u8>,
    body: Vec<u8>,
    granule: i64,
    continued: bool,
}

fn crc(bytes: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &b in bytes {
        crc ^= u32::from(b) << 24;
        for _ in 0..8 {
            crc = if crc & 0x8000_0000 != 0 {
                crc << 1 ^ 0x04c1_1db7
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// `packets` as an Ogg file (the first three are the headers, each closing its page) and the end offset of every
/// page. `one_per_page` closes a page after every packet; otherwise pages fill to [`NOMINAL`] body bytes, so
/// packets continue across pages. A page's granule position is that of the last packet finishing on it.
pub fn ogg(packets: &[Vec<u8>], granules: &[i64], one_per_page: bool) -> (Vec<u8>, Vec<usize>) {
    let mut pages: Vec<Page> = Vec::new();
    let mut cur = Page {
        lacing: Vec::new(),
        body: Vec::new(),
        granule: -1,
        continued: false,
    };
    for (i, p) in packets.iter().enumerate() {
        let mut rest = &p[..];
        loop {
            let n = rest.len().min(255);
            cur.lacing.push(n as u8);
            cur.body.extend_from_slice(&rest[..n]);
            rest = &rest[n..];
            // A packet of a multiple of 255 bytes ends in a zero-length segment.
            let finished = n < 255;
            if finished {
                cur.granule = granules[i];
            }
            let full = cur.lacing.len() == 255 || cur.body.len() >= NOMINAL;
            if finished && (i < 3 || one_per_page) || full {
                let continued = !finished;
                pages.push(core::mem::replace(
                    &mut cur,
                    Page {
                        lacing: Vec::new(),
                        body: Vec::new(),
                        granule: -1,
                        continued,
                    },
                ));
            }
            if finished {
                break;
            }
        }
    }
    if !cur.lacing.is_empty() {
        pages.push(cur);
    }
    let (mut file, mut ends) = (Vec::new(), Vec::new());
    let count = pages.len();
    for (seq, page) in pages.iter().enumerate() {
        let start = file.len();
        let flags =
            page.continued as u8 | ((seq == 0) as u8) << 1 | ((seq + 1 == count) as u8) << 2;
        file.extend_from_slice(b"OggS\0");
        file.push(flags);
        file.extend_from_slice(&page.granule.to_le_bytes());
        file.extend_from_slice(&SERIAL.to_le_bytes());
        file.extend_from_slice(&(seq as u32).to_le_bytes());
        file.extend_from_slice(&[0; 4]);
        file.push(page.lacing.len() as u8);
        file.extend_from_slice(&page.lacing);
        file.extend_from_slice(&page.body);
        let c = crc(&file[start..]);
        file[start + 22..start + 26].copy_from_slice(&c.to_le_bytes());
        ends.push(file.len());
    }
    (file, ends)
}
