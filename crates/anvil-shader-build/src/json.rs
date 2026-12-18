//! A reader for slangc's `-reflection-json` output into one flat tape of nodes (no allocation per value).
//!
//! The text is slangc's own and well formed: the parser takes its structure on trust and panics only where it cannot
//! continue (an unexpected byte, an unterminated string). Strings are spans of the text and must hold no escape
//! sequences (the reflection's names and kinds are identifiers, so a backslash panics). A number is kept only when
//! it is a non-negative integer that fits `u64` (any other number, and any bool, has no `as_u64`). A repeated object
//! key resolves to its first member.
//!
//! The tape holds every value in document order, an object's keys (string nodes) between its values, each node
//! knowing where its subtree ends; node 0 is a `null` that stands for every missing member.

use anvil_platform::string::String;
use anvil_platform::vec::Vec;

/// Tape tags.
const NULL: u32 = 0;
const UINT: u32 = 1;
/// A bool, a negative or fractional number.
const OTHER: u32 = 2;
const STR: u32 = 3;
const ARR: u32 = 4;
const OBJ: u32 = 5;

#[derive(Clone, Copy)]
struct Node {
    tag: u32,
    /// The tape index just past this node's subtree.
    end: u32,
    /// `UINT`: the value. `STR`: start | length << 32. Containers: unused.
    data: u64,
}

pub(crate) struct Doc {
    text: String,
    tape: Vec<Node>,
}

/// A value of a [`Doc`]: a cheap handle, `Copy`.
#[derive(Clone, Copy)]
pub(crate) struct Value<'d> {
    doc: &'d Doc,
    i: u32,
}

/// The values of an array, or of an object (its keys skipped).
pub(crate) struct Children<'d> {
    doc: &'d Doc,
    next: u32,
    end: u32,
    keyed: bool,
}

impl<'d> Iterator for Children<'d> {
    type Item = Value<'d>;

    #[inline]
    fn next(&mut self) -> Option<Value<'d>> {
        if self.next >= self.end {
            return None;
        }
        let i = self.next + u32::from(self.keyed);
        self.next = self.doc.tape[i as usize].end;
        Some(Value { doc: self.doc, i })
    }
}

impl Doc {
    pub(crate) fn root(&self) -> Value<'_> {
        Value { doc: self, i: 1 }
    }

    fn str_at(&self, n: Node) -> &str {
        let (start, len) = (n.data as u32 as usize, (n.data >> 32) as usize);
        &self.text[start..start + len]
    }
}

impl<'d> Value<'d> {
    fn node(self) -> Node {
        self.doc.tape[self.i as usize]
    }

    pub(crate) fn as_str(self) -> Option<&'d str> {
        let n = self.node();
        (n.tag == STR).then(|| self.doc.str_at(n))
    }

    pub(crate) fn as_u64(self) -> Option<u64> {
        let n = self.node();
        (n.tag == UINT).then_some(n.data)
    }

    pub(crate) fn is_object(self) -> bool {
        self.node().tag == OBJ
    }

    /// The member `key` of an object; `null` for a missing key or a non-object, so chains of lookups need no checks.
    pub(crate) fn get(self, key: &str) -> Value<'d> {
        let n = self.node();
        let mut at = self.i + 1;
        if n.tag == OBJ {
            while at < n.end {
                let k = self.doc.tape[at as usize];
                let v = at + 1;
                if self.doc.str_at(k) == key {
                    return Value {
                        doc: self.doc,
                        i: v,
                    };
                }
                at = self.doc.tape[v as usize].end;
            }
        }
        Value {
            doc: self.doc,
            i: 0,
        }
    }

    /// The elements of an array, or the member values of an object; none for anything else.
    pub(crate) fn children(self) -> Children<'d> {
        let n = self.node();
        let container = matches!(n.tag, ARR | OBJ);
        Children {
            doc: self.doc,
            next: self.i + 1,
            end: if container { n.end } else { 0 },
            keyed: n.tag == OBJ,
        }
    }

    /// The elements of an array; none for anything else.
    pub(crate) fn items(self) -> Children<'d> {
        if self.node().tag == ARR {
            self.children()
        } else {
            Children {
                doc: self.doc,
                next: 0,
                end: 0,
                keyed: false,
            }
        }
    }
}

/// Parses `text` as one JSON value.
pub(crate) fn parse(text: String) -> Doc {
    assert!(text.len() < u32::MAX as usize);
    // About one node per 24 bytes of the pretty-printed reflection.
    let mut tape = Vec::with_capacity(text.len() / 24 + 2);
    tape.push(Node {
        tag: NULL,
        end: 1,
        data: 0,
    });
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
        tape,
    };
    p.value();
    p.ws();
    assert!(p.i == p.s.len());
    let tape = p.tape;
    Doc { text, tape }
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
    tape: Vec<Node>,
}

impl Parser<'_> {
    /// Skips the spaces at the cursor.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn skip_spaces(&mut self) {
        use anvil_platform::arch::*;
        let (s, mut j) = (self.s, self.i);
        // SAFETY: SSE2 is part of x86-64; each 16-byte load lies inside `s` (`j + 16 <= len`).
        unsafe {
            let spaces = _mm_set1_epi8(b' ' as i8);
            while j + 16 <= s.len() {
                let v = _mm_loadu_si128(s.as_ptr().add(j).cast());
                let blank = !_mm_movemask_epi8(_mm_cmpeq_epi8(v, spaces)) as u32 & 0xffff;
                if blank != 0 {
                    self.i = j + blank.trailing_zeros() as usize;
                    return;
                }
                j += 16;
            }
        }
        while s.get(j) == Some(&b' ') {
            j += 1;
        }
        self.i = j;
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    fn skip_spaces(&mut self) {
        while self.s.get(self.i) == Some(&b' ') {
            self.i += 1;
        }
    }

    #[inline]
    fn ws(&mut self) {
        loop {
            match self.s.get(self.i) {
                Some(b' ') => self.skip_spaces(),
                Some(b'\n' | b'\t' | b'\r') => self.i += 1,
                _ => return,
            }
        }
    }

    #[inline]
    fn eat(&mut self, c: u8) {
        assert!(self.s.get(self.i) == Some(&c));
        self.i += 1;
    }

    #[inline]
    fn push(&mut self, tag: u32, data: u64) {
        let end = self.tape.len() as u32 + 1;
        self.tape.push(Node { tag, end, data });
    }

    /// Parses the value at the cursor (after whitespace) onto the tape.
    fn value(&mut self) {
        self.ws();
        match self.s.get(self.i) {
            Some(b'{') => {
                self.i += 1;
                let at = self.tape.len();
                self.push(OBJ, 0);
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                } else {
                    loop {
                        self.ws();
                        self.string();
                        self.ws();
                        self.eat(b':');
                        self.value();
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                break;
                            }
                            _ => die!("JSON: expected `,` or `", '}', "` at byte ", self.i),
                        }
                    }
                }
                self.tape[at].end = self.tape.len() as u32;
            }
            Some(b'[') => {
                self.i += 1;
                let at = self.tape.len();
                self.push(ARR, 0);
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                } else {
                    loop {
                        self.value();
                        self.ws();
                        match self.s.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b']') => {
                                self.i += 1;
                                break;
                            }
                            _ => die!("JSON: expected `,` or `", ']', "` at byte ", self.i),
                        }
                    }
                }
                self.tape[at].end = self.tape.len() as u32;
            }
            Some(b'"') => self.string(),
            Some(b't') => self.literal(4, OTHER),
            Some(b'f') => self.literal(5, OTHER),
            Some(b'n') => self.literal(4, NULL),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => die!("JSON: unexpected input at byte ", self.i),
        }
    }

    fn literal(&mut self, len: usize, tag: u32) {
        self.i += len;
        self.push(tag, 0);
    }

    fn number(&mut self) {
        let start = self.i;
        let mut n = 0u64;
        let mut plain = self.s[start] != b'-';
        while let Some(&c) = self.s.get(self.i) {
            if c.is_ascii_digit() {
                if plain {
                    match n
                        .checked_mul(10)
                        .and_then(|n| n.checked_add(u64::from(c - b'0')))
                    {
                        Some(next) => n = next,
                        None => plain = false,
                    }
                }
            } else if matches!(c, b'-' | b'+' | b'.' | b'e' | b'E') {
                plain = false;
            } else {
                break;
            }
            self.i += 1;
        }
        if plain {
            self.push(UINT, n);
        } else {
            self.push(OTHER, 0);
        }
    }

    /// Pushes the string at the cursor (its quotes excluded from the span).
    fn string(&mut self) {
        self.eat(b'"');
        let start = self.i;
        let end = self.find_end();
        self.i = end + 1;
        self.push(STR, start as u64 | ((end - start) as u64) << 32);
    }

    /// The position of the closing quote of the string starting at the cursor.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn find_end(&self) -> usize {
        use anvil_platform::arch::*;
        let (s, mut j) = (self.s, self.i);
        // SAFETY: SSE2 is part of x86-64; each 16-byte load lies inside `s` (`j + 16 <= len`).
        unsafe {
            let (quotes, slashes) = (_mm_set1_epi8(b'"' as i8), _mm_set1_epi8(b'\\' as i8));
            while j + 16 <= s.len() {
                let v = _mm_loadu_si128(s.as_ptr().add(j).cast());
                let hit = (_mm_movemask_epi8(_mm_cmpeq_epi8(v, quotes))
                    | _mm_movemask_epi8(_mm_cmpeq_epi8(v, slashes)))
                    as u32;
                if hit != 0 {
                    return self.checked_end(j + hit.trailing_zeros() as usize);
                }
                j += 16;
            }
        }
        while j < s.len() && s[j] != b'"' && s[j] != b'\\' {
            j += 1;
        }
        self.checked_end(j)
    }

    #[cfg(not(target_arch = "x86_64"))]
    #[inline]
    fn find_end(&self) -> usize {
        let mut j = self.i;
        while j < self.s.len() && self.s[j] != b'"' && self.s[j] != b'\\' {
            j += 1;
        }
        self.checked_end(j)
    }

    #[inline]
    fn checked_end(&self, at: usize) -> usize {
        if self.s.get(at) != Some(&b'"') {
            die!(
                "JSON: unterminated string or escape sequence at byte ",
                self.i
            );
        }
        at
    }
}
