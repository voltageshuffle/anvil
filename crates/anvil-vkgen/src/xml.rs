//! Read-only XML tree for `vk.xml`: elements, attributes and text.
//!
//! The registry is a well-formed UTF-8 document without a DTD, namespaces, CDATA or numeric character
//! references; comments and processing instructions are skipped (they produce no nodes). Text is kept
//! verbatim, whitespace-only runs between elements included. The five predefined entities are decoded.
//!
//! Nodes live in one flat vector linked by first-child / next-sibling indices; names, text and attribute
//! values are spans of the input, or of one side buffer when the value held an entity.
//!
//! Text and attribute values are scanned for their end and for `&` in one pass, 16 bytes at a time with SSE2 on x86-64.

use anvil_platform::format;
use anvil_platform::string::String;
use anvil_platform::vec::Vec;
use core::str;

const NONE: u32 = u32::MAX;
/// Span start bit: the bytes are in [`Doc::decoded`], not in the input.
const DECODED: u32 = 1 << 31;

#[derive(Clone, Copy)]
struct Span {
    start: u32,
    len: u32,
}

struct NodeData {
    /// Element name or text.
    text: Span,
    first_child: u32,
    next: u32,
    first_attr: u32,
    attr_count: u32,
    is_text: bool,
}

struct Attr {
    name: Span,
    value: Span,
}

pub struct Doc<'x> {
    src: &'x str,
    decoded: String,
    nodes: Vec<NodeData>,
    attrs: Vec<Attr>,
}

/// An element or text node of a [`Doc`].
#[derive(Clone, Copy)]
pub struct Node<'a> {
    doc: &'a Doc<'a>,
    id: u32,
}

pub struct Children<'a> {
    doc: &'a Doc<'a>,
    next: u32,
}

impl<'a> Iterator for Children<'a> {
    type Item = Node<'a>;

    fn next(&mut self) -> Option<Node<'a>> {
        if self.next == NONE {
            return None;
        }
        let id = self.next;
        self.next = self.doc.nodes[id as usize].next;
        Some(Node { doc: self.doc, id })
    }
}

impl<'a> Node<'a> {
    fn data(self) -> &'a NodeData {
        &self.doc.nodes[self.id as usize]
    }

    pub fn is_element(self) -> bool {
        !self.data().is_text
    }

    pub fn is_text(self) -> bool {
        self.data().is_text
    }

    /// The element name; empty for a text node.
    pub fn name(self) -> &'a str {
        if self.data().is_text {
            ""
        } else {
            self.doc.span(self.data().text)
        }
    }

    pub fn has_tag_name(self, name: &str) -> bool {
        self.name() == name
    }

    /// A text node's text, or an element's first child when that is text.
    pub fn text(self) -> Option<&'a str> {
        let d = self.data();
        if d.is_text {
            return Some(self.doc.span(d.text));
        }
        let first = self.children().next()?;
        first.is_text().then(|| self.doc.span(first.data().text))
    }

    pub fn children(self) -> Children<'a> {
        Children {
            doc: self.doc,
            next: self.data().first_child,
        }
    }

    fn attributes(self) -> &'a [Attr] {
        let d = self.data();
        &self.doc.attrs[d.first_attr as usize..(d.first_attr + d.attr_count) as usize]
    }

    pub fn attribute(self, name: &str) -> Option<&'a str> {
        self.attributes()
            .iter()
            .find(|a| self.doc.span(a.name) == name)
            .map(|a| self.doc.span(a.value))
    }

    pub fn has_attribute(self, name: &str) -> bool {
        self.attribute(name).is_some()
    }
}

impl<'x> Doc<'x> {
    fn span(&self, s: Span) -> &str {
        let (base, start) = if s.start & DECODED != 0 {
            (self.decoded.as_str(), s.start & !DECODED)
        } else {
            (self.src, s.start)
        };
        &base[start as usize..(start + s.len) as usize]
    }

    pub fn root_element(&self) -> Node<'_> {
        Node { doc: self, id: 0 }
    }

    /// Parses `src`; the first element is the root.
    pub fn parse(src: &'x str) -> Result<Doc<'x>, String> {
        assert!(src.len() < DECODED as usize);
        let mut p = Parser {
            src,
            b: src.as_bytes(),
            i: 0,
        };
        // vk.xml holds about one node per 16 bytes and one attribute per 48.
        let mut doc = Doc {
            src,
            decoded: String::new(),
            nodes: Vec::with_capacity(src.len() / 16),
            attrs: Vec::with_capacity(src.len() / 48),
        };
        // Open elements: (node, its last child so far).
        let mut open: Vec<(u32, u32)> = Vec::new();
        let mut root_done = false;
        while p.i < p.b.len() {
            if p.b[p.i] != b'<' {
                let (end, amp) = p.scan(b'<');
                if !open.is_empty() {
                    let text = doc.value(p.i, end, amp).map_err(|e| p.error(e))?;
                    doc.push(&mut open, text, true, 0, 0);
                } else if !p.src[p.i..end].trim().is_empty() {
                    return Err(p.error("text outside the root element"));
                }
                p.i = end;
                continue;
            }
            match p.b.get(p.i + 1) {
                Some(b'/') => {
                    let name = p.name_after(2).ok_or_else(|| p.error("bad end tag"))?;
                    let (id, _) = open.pop().ok_or_else(|| p.error("unbalanced end tag"))?;
                    if doc.span(doc.nodes[id as usize].text) != &src[name.0..name.1] {
                        return Err(p.error("mismatched end tag"));
                    }
                    p.i = name.1;
                    p.skip_ws();
                    p.expect(b'>')?;
                    root_done |= open.is_empty();
                }
                Some(b'!') => {
                    if !p.src[p.i..].starts_with("<!--") {
                        return Err(p.error("only comments are supported after `<!`"));
                    }
                    p.skip_past("-->")?;
                }
                Some(b'?') => p.skip_past("?>")?,
                _ => {
                    if root_done {
                        return Err(p.error("second root element"));
                    }
                    let name = p.name_after(1).ok_or_else(|| p.error("bad start tag"))?;
                    p.i = name.1;
                    let first_attr = doc.attrs.len() as u32;
                    loop {
                        p.skip_ws();
                        match p.b.get(p.i) {
                            Some(b'>' | b'/') => break,
                            None => return Err(p.error("unterminated start tag")),
                            _ => {}
                        }
                        let an = p
                            .name_after(0)
                            .ok_or_else(|| p.error("bad attribute name"))?;
                        p.i = an.1;
                        p.skip_ws();
                        p.expect(b'=')?;
                        p.skip_ws();
                        let quote = match p.b.get(p.i) {
                            Some(&q @ (b'"' | b'\'')) => q,
                            _ => return Err(p.error("attribute value is not quoted")),
                        };
                        p.i += 1;
                        let (end, amp) = p.scan(quote);
                        if end == p.b.len() {
                            return Err(p.error("unterminated attribute value"));
                        }
                        let value = doc.value(p.i, end, amp).map_err(|e| p.error(e))?;
                        doc.attrs.push(Attr {
                            name: span_of(an.0, an.1),
                            value,
                        });
                        p.i = end + 1;
                    }
                    let self_closing = p.b[p.i] == b'/';
                    if self_closing {
                        p.i += 1;
                    }
                    p.expect(b'>')?;
                    let attr_count = doc.attrs.len() as u32 - first_attr;
                    let id = doc.push(
                        &mut open,
                        span_of(name.0, name.1),
                        false,
                        first_attr,
                        attr_count,
                    );
                    if self_closing {
                        root_done |= open.is_empty();
                    } else {
                        open.push((id, NONE));
                    }
                }
            }
        }
        if !open.is_empty() || doc.nodes.is_empty() {
            return Err(p.error("unexpected end of input"));
        }
        Ok(doc)
    }

    /// Appends a node as the last child of the innermost open element (or as the root); returns its index.
    fn push(
        &mut self,
        open: &mut [(u32, u32)],
        text: Span,
        is_text: bool,
        first_attr: u32,
        attr_count: u32,
    ) -> u32 {
        let id = self.nodes.len() as u32;
        self.nodes.push(NodeData {
            text,
            first_child: NONE,
            next: NONE,
            first_attr,
            attr_count,
            is_text,
        });
        if let Some((parent, last)) = open.last_mut() {
            if *last == NONE {
                self.nodes[*parent as usize].first_child = id;
            } else {
                self.nodes[*last as usize].next = id;
            }
            *last = id;
        }
        id
    }

    /// `src[start..end]` with entities decoded; `amp` says whether the range holds a `&`.
    fn value(&mut self, start: usize, end: usize, amp: bool) -> Result<Span, &'static str> {
        if !amp {
            return Ok(span_of(start, end));
        }
        let raw = &self.src[start..end];
        let at = self.decoded.len();
        let mut rest = raw;
        while let Some(amp) = rest.find('&') {
            self.decoded.push_str(&rest[..amp]);
            let after = &rest[amp + 1..];
            let semi = after.find(';').ok_or("unterminated entity")?;
            self.decoded.push(match &after[..semi] {
                "lt" => '<',
                "gt" => '>',
                "amp" => '&',
                "quot" => '"',
                "apos" => '\'',
                _ => return Err("unsupported entity"),
            });
            rest = &after[semi + 1..];
        }
        self.decoded.push_str(rest);
        Ok(Span {
            start: at as u32 | DECODED,
            len: (self.decoded.len() - at) as u32,
        })
    }
}

fn span_of(start: usize, end: usize) -> Span {
    Span {
        start: start as u32,
        len: (end - start) as u32,
    }
}

struct Parser<'x> {
    src: &'x str,
    b: &'x [u8],
    i: usize,
}

impl Parser<'_> {
    /// The first `stop` byte at or after the cursor (the input's end when none), and whether a `&` precedes it.
    #[cfg(target_arch = "x86_64")]
    fn scan(&self, stop: u8) -> (usize, bool) {
        use anvil_platform::arch::*;
        let (b, mut j) = (self.b, self.i);
        // SAFETY: SSE2 is part of x86-64; each 16-byte load lies inside `b` (`j + 16 <= len`).
        unsafe {
            let (stops, amps) = (_mm_set1_epi8(stop as i8), _mm_set1_epi8(b'&' as i8));
            let mut amp = false;
            while j + 16 <= b.len() {
                let v = _mm_loadu_si128(b.as_ptr().add(j).cast());
                let hit = _mm_movemask_epi8(_mm_cmpeq_epi8(v, stops)) as u32;
                let found = _mm_movemask_epi8(_mm_cmpeq_epi8(v, amps)) as u32;
                if hit != 0 {
                    let at = hit.trailing_zeros();
                    amp |= found & ((1 << at) - 1) != 0;
                    return (j + at as usize, amp);
                }
                amp |= found != 0;
                j += 16;
            }
            while j < b.len() && b[j] != stop {
                amp |= b[j] == b'&';
                j += 1;
            }
            (j, amp)
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn scan(&self, stop: u8) -> (usize, bool) {
        let mut amp = false;
        let mut j = self.i;
        while j < self.b.len() && self.b[j] != stop {
            amp |= self.b[j] == b'&';
            j += 1;
        }
        (j, amp)
    }

    fn skip_ws(&mut self) {
        while self.b.get(self.i).is_some_and(u8::is_ascii_whitespace) {
            self.i += 1;
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), String> {
        if self.b.get(self.i) == Some(&byte) {
            self.i += 1;
            Ok(())
        } else {
            Err(self.error(&format!("expected `", byte as char, "`")))
        }
    }

    /// The name starting `skip` bytes past the cursor, as (start, end); `None` when empty.
    fn name_after(&self, skip: usize) -> Option<(usize, usize)> {
        let start = self.i + skip;
        let len = self.b[start.min(self.b.len())..]
            .iter()
            .take_while(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b':' | b'-' | b'.'))
            .count();
        (len != 0).then_some((start, start + len))
    }

    fn skip_past(&mut self, end: &str) -> Result<(), String> {
        let at = self.src[self.i..]
            .find(end)
            .ok_or_else(|| self.error(&format!("missing `", end, "`")))?;
        self.i += at + end.len();
        Ok(())
    }

    fn error(&self, what: &str) -> String {
        let line = 1 + self.b[..self.i.min(self.b.len())]
            .iter()
            .filter(|&&c| c == b'\n')
            .count();
        format!("xml line ", line, ": ", what)
    }
}
