//! Paths as UTF-8 `&str`: the handful of string operations the engine needs, with `/` as the separator we write.
//! On Windows splitting also accepts `\`.

use alloc::string::String;

#[inline]
fn is_sep(c: char) -> bool {
    c == '/' || (cfg!(windows) && c == '\\')
}

/// `base` and `rel` joined by one `/` (none when `base` is empty or already ends in a separator).
pub fn join(base: &str, rel: &str) -> String {
    let mut s = String::with_capacity(base.len() + rel.len() + 1);
    s.push_str(base);
    if !base.is_empty() && !base.ends_with(is_sep) {
        s.push('/');
    }
    s.push_str(rel);
    s
}

/// The path without its last component (trailing separators ignored); `None` when there is no separator.
pub fn parent(p: &str) -> Option<&str> {
    let t = p.trim_end_matches(is_sep);
    let i = t.rfind(is_sep)?;
    let head = t[..i].trim_end_matches(is_sep);
    // "/a" has the parent "/".
    Some(if head.is_empty() { &t[..=i] } else { head })
}

/// The last component (trailing separators ignored).
pub fn file_name(p: &str) -> &str {
    let t = p.trim_end_matches(is_sep);
    t.rfind(is_sep).map_or(t, |i| &t[i + 1..])
}

/// [`file_name`] without its extension (a leading dot is part of the name).
pub fn file_stem(p: &str) -> &str {
    let n = file_name(p);
    match n.rfind('.') {
        Some(i) if i > 0 => &n[..i],
        _ => n,
    }
}

/// The text after the last dot of the file name (none for `.hidden` or a name without a dot).
pub fn extension(p: &str) -> Option<&str> {
    let n = file_name(p);
    match n.rfind('.') {
        Some(i) if i > 0 => Some(&n[i + 1..]),
        _ => None,
    }
}

/// The path with its extension replaced by `ext` (appended when there is none).
pub fn with_extension(p: &str, ext: &str) -> String {
    let t = p.trim_end_matches(is_sep);
    let stem_len = t.len() - extension(t).map_or(0, |e| e.len() + 1);
    let mut s = String::with_capacity(stem_len + ext.len() + 1);
    s.push_str(&t[..stem_len]);
    if !ext.is_empty() {
        s.push('.');
        s.push_str(ext);
    }
    s
}
