//! The Vorbis bitpacker (spec section 2): little-endian bit order, a 64-bit window refilled eight bytes at a time.
//! Reading past the end yields zero bits and is noted ([`Bits::overrun`]): the decoder checks at the points where
//! an end of packet matters instead of after every read.

pub(super) struct Bits<'a> {
    data: &'a [u8],
    /// Next byte to load into `acc`.
    pos: usize,
    /// Unread bits, lowest first; above `n` it may hold the bits of the following bytes (the refill ORs
    /// the same bytes in again).
    acc: u64,
    n: u32,
    /// Zero bits appended past the end of `data` (all of them sit at the top of the window).
    pad: u32,
}

impl<'a> Bits<'a> {
    #[inline]
    pub fn new(data: &'a [u8]) -> Self {
        Bits {
            data,
            pos: 0,
            acc: 0,
            n: 0,
            pad: 0,
        }
    }

    /// Makes at least 56 bits available.
    #[inline(always)]
    pub fn refill(&mut self) {
        if let Some(w) = self.data.get(self.pos..self.pos + 8) {
            let w = u64::from_le_bytes(w.try_into().unwrap());
            self.acc |= w << self.n;
            self.pos += ((63 - self.n) >> 3) as usize;
            self.n |= 56;
        } else {
            self.refill_tail();
        }
    }

    #[cold]
    #[inline(never)]
    fn refill_tail(&mut self) {
        while self.n < 56 {
            let b = match self.data.get(self.pos) {
                Some(&b) => {
                    self.pos += 1;
                    b
                }
                None => {
                    self.pad += 8;
                    0
                }
            };
            self.acc |= u64::from(b) << self.n;
            self.n += 8;
        }
    }

    /// The next `bits` (at most 32) bits as a number.
    #[inline(always)]
    pub fn read(&mut self, bits: u32) -> u32 {
        debug_assert!(bits <= 32);
        if self.n < bits {
            self.refill();
        }
        let v = (self.acc & ((1u64 << bits) - 1)) as u32;
        self.acc >>= bits;
        self.n -= bits;
        v
    }

    #[inline(always)]
    pub fn bit(&mut self) -> bool {
        self.read(1) != 0
    }

    /// The next 32 bits without taking them (after [`Bits::ensure`]).
    #[inline(always)]
    pub fn peek(&self) -> u32 {
        self.acc as u32
    }

    /// At least 32 bits are in the window.
    #[inline(always)]
    pub fn ensure(&mut self) {
        if self.n < 32 {
            self.refill();
        }
    }

    /// Takes `n` bits that [`Bits::peek`] showed.
    #[inline(always)]
    pub fn skip(&mut self, n: u32) {
        debug_assert!(n <= self.n);
        self.acc >>= n;
        self.n -= n;
    }

    /// More bits were read than the packet holds.
    #[inline(always)]
    pub fn overrun(&self) -> bool {
        self.pad > self.n
    }
}
