//! The local time zone on Linux without the C library: the TZif file (RFC 8536) that `TZ` names, else
//! `/etc/localtime`, read once. An instant's UTC offset is the type of the last transition at or before it; past
//! the last transition (slim files list none ahead) the footer's POSIX TZ rule decides, as does a `TZ` that names
//! no file (`CET-1CEST,M3.5.0,M10.5.0/3`). No zone found: UTC.

use crate::vec::Vec;

/// A POSIX TZ rule: standard offset, and optionally a daylight offset with its start and end.
#[derive(Clone, Copy)]
struct Rule {
    std: i64,
    dst: Option<(i64, Date, i64, Date, i64)>,
}

/// A rule date: `Jn` (1-365, no leap day), `n` (0-365), `Mm.w.d`.
#[derive(Clone, Copy)]
enum Date {
    Julian1(u16),
    Julian0(u16),
    Month(u8, u8, u8),
}

pub struct Zone {
    /// Transition instants (Unix seconds), ascending, and the offset (seconds east of UTC) from each on.
    times: Vec<i64>,
    offsets: Vec<i64>,
    /// The offset before the first transition.
    first: i64,
    rule: Option<Rule>,
}

impl Zone {
    pub fn load() -> Zone {
        let tz = crate::env::var(c"TZ");
        let name = tz.as_deref().map(|t| t.strip_prefix(':').unwrap_or(t));
        let utc = Zone {
            times: Vec::new(),
            offsets: Vec::new(),
            first: 0,
            rule: None,
        };
        let file = match name {
            None => crate::fs::read("/etc/localtime").ok(),
            Some("") => return utc,
            Some(n) if n.starts_with('/') => crate::fs::read(n).ok(),
            Some(n) => {
                let dir = crate::env::var(c"TZDIR");
                let dir = dir.as_deref().unwrap_or("/usr/share/zoneinfo");
                crate::fs::read(&crate::format!(dir, "/", n)).ok()
            }
        };
        if let Some(z) = file.as_deref().and_then(parse_tzif) {
            return z;
        }
        match name.and_then(|n| parse_rule(n.as_bytes())) {
            Some(rule) => Zone {
                first: rule.std,
                rule: Some(rule),
                ..utc
            },
            None => utc,
        }
    }

    /// Seconds east of UTC at the Unix instant `t`.
    pub fn offset(&self, t: i64) -> i64 {
        let i = self.times.partition_point(|&x| x <= t);
        if i == 0 && !self.times.is_empty() || self.times.is_empty() && self.rule.is_none() {
            return self.first;
        }
        if i == self.times.len()
            && let Some(rule) = &self.rule
        {
            return rule.offset(t);
        }
        self.offsets[i - 1]
    }
}

fn be32(b: &[u8], at: usize) -> Option<u32> {
    Some(u32::from_be_bytes(b.get(at..at + 4)?.try_into().ok()?))
}

/// The six counts of a TZif header at `at`: `(isutcnt, isstdcnt, leapcnt, timecnt, typecnt, charcnt)`.
fn counts(b: &[u8], at: usize) -> Option<[usize; 6]> {
    if b.get(at..at + 4)? != b"TZif" {
        return None;
    }
    let mut c = [0usize; 6];
    for (k, v) in c.iter_mut().enumerate() {
        *v = be32(b, at + 20 + 4 * k)? as usize;
    }
    Some(c)
}

/// A TZif file (untrusted bytes: every read is bounds-checked).
fn parse_tzif(b: &[u8]) -> Option<Zone> {
    let c = counts(b, 0)?;
    let v1 = 44 + c[3] * 5 + c[4] * 6 + c[5] + c[2] * 8 + c[1] + c[0];
    // Version 2+: the 64-bit block follows the 32-bit one.
    let (at, wide, c) = if *b.get(4)? >= b'2' {
        (v1, true, counts(b, v1)?)
    } else {
        (0, false, c)
    };
    let tsize = if wide { 8 } else { 4 };
    let (timecnt, typecnt, charcnt) = (c[3], c[4], c[5]);
    let times_at = at + 44;
    let idx_at = times_at + timecnt * tsize;
    let types_at = idx_at + timecnt;
    let end = types_at + typecnt * 6 + charcnt + c[2] * (tsize + 4) + c[1] + c[0];
    if typecnt == 0 || b.len() < end {
        return None;
    }
    let utoff = |k: usize| -> Option<i64> { Some(i64::from(be32(b, types_at + 6 * k)? as i32)) };
    let mut times = Vec::with_capacity(timecnt);
    let mut offsets = Vec::with_capacity(timecnt);
    for i in 0..timecnt {
        let p = times_at + i * tsize;
        let t = if wide {
            i64::from_be_bytes(b[p..p + 8].try_into().ok()?)
        } else {
            i64::from(be32(b, p)? as i32)
        };
        let k = b[idx_at + i] as usize;
        if k >= typecnt {
            return None;
        }
        times.push(t);
        offsets.push(utoff(k)?);
    }
    // The footer: "\n<rule>\n" (version 2+).
    let rule = if wide {
        let f = b.get(end..)?;
        let f = f.strip_prefix(b"\n")?;
        let n = f.iter().position(|&x| x == b'\n')?;
        parse_rule(&f[..n])
    } else {
        None
    };
    Some(Zone {
        times,
        offsets,
        first: utoff(0)?,
        rule,
    })
}

/// A POSIX TZ string: `std offset [dst [offset] [,start[/time],end[/time]]]`.
fn parse_rule(s: &[u8]) -> Option<Rule> {
    let mut p = Parser { s, i: 0 };
    p.name()?;
    // POSIX offsets are west of UTC.
    let std = -p.hms()?;
    if p.done() {
        return Some(Rule { std, dst: None });
    }
    p.name()?;
    let dst = if p.peek() == Some(b',') || p.done() {
        std + 3600
    } else {
        -p.hms()?
    };
    // No rule: the US rule POSIX names as the default.
    let (start, st, end, et) = if p.done() {
        (Date::Month(3, 2, 0), 7200, Date::Month(11, 1, 0), 7200)
    } else {
        p.eat(b',')?;
        let start = p.date()?;
        let st = if p.eat(b'/').is_some() {
            p.hms()?
        } else {
            7200
        };
        p.eat(b',')?;
        let end = p.date()?;
        let et = if p.eat(b'/').is_some() {
            p.hms()?
        } else {
            7200
        };
        (start, st, end, et)
    };
    Some(Rule {
        std,
        dst: Some((dst, start, st, end, et)),
    })
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn done(&self) -> bool {
        self.i >= self.s.len()
    }

    fn eat(&mut self, c: u8) -> Option<()> {
        (self.peek()? == c).then(|| self.i += 1)
    }

    /// A zone abbreviation: three or more letters, or `<...>`.
    fn name(&mut self) -> Option<()> {
        if self.eat(b'<').is_some() {
            while self.peek()? != b'>' {
                self.i += 1;
            }
            self.i += 1;
            return Some(());
        }
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_alphabetic()) {
            self.i += 1;
        }
        (self.i - start >= 3).then_some(())
    }

    /// Up to 6 digits (the largest field, a day of the year or hours up to 167, has 3): a longer run is no rule.
    fn num(&mut self) -> Option<i64> {
        let start = self.i;
        let mut v = 0i64;
        while let Some(c) = self.peek().filter(u8::is_ascii_digit) {
            if self.i - start == 6 {
                return None;
            }
            v = v * 10 + i64::from(c - b'0');
            self.i += 1;
        }
        (self.i > start).then_some(v)
    }

    /// `[+-]hh[:mm[:ss]]` in seconds.
    fn hms(&mut self) -> Option<i64> {
        let sign = match self.peek()? {
            b'-' => {
                self.i += 1;
                -1
            }
            b'+' => {
                self.i += 1;
                1
            }
            _ => 1,
        };
        let mut v = self.num()? * 3600;
        if self.eat(b':').is_some() {
            v += self.num()? * 60;
            if self.eat(b':').is_some() {
                v += self.num()?;
            }
        }
        Some(sign * v)
    }

    fn date(&mut self) -> Option<Date> {
        match self.peek()? {
            b'J' => {
                self.i += 1;
                let n = self.num()?;
                (1..=365).contains(&n).then_some(Date::Julian1(n as u16))
            }
            b'M' => {
                self.i += 1;
                let m = self.num()? as u8;
                self.eat(b'.')?;
                let w = self.num()? as u8;
                self.eat(b'.')?;
                let d = self.num()? as u8;
                ((1..=12).contains(&m) && (1..=5).contains(&w) && d <= 6)
                    .then_some(Date::Month(m, w, d))
            }
            _ => {
                let n = self.num()?;
                (n <= 365).then_some(Date::Julian0(n as u16))
            }
        }
    }
}

impl Rule {
    fn offset(&self, t: i64) -> i64 {
        let Some((dst, start, st, end, et)) = self.dst else {
            return self.std;
        };
        let year = civil(days(t + self.std)).0;
        // The start is given in standard time, the end in daylight time.
        let on = start.day(year) * 86400 + st - self.std;
        let off = end.day(year) * 86400 + et - dst;
        let in_dst = if on < off {
            on <= t && t < off
        } else {
            !(off <= t && t < on)
        };
        if in_dst { dst } else { self.std }
    }
}

impl Date {
    /// The day (days since the Unix epoch) this date falls on in `year`.
    fn day(self, year: i64) -> i64 {
        let jan1 = from_civil(year, 1, 1);
        match self {
            Date::Julian1(n) => {
                let n = i64::from(n);
                jan1 + n - 1 + i64::from(leap(year) && n >= 60)
            }
            Date::Julian0(n) => jan1 + i64::from(n),
            Date::Month(m, w, d) => {
                let first = from_civil(year, i64::from(m), 1);
                // 1970-01-01 was a Thursday (4).
                let wd = (first + 4).rem_euclid(7);
                let mut day = (i64::from(d) - wd).rem_euclid(7) + (i64::from(w) - 1) * 7;
                if day >= month_len(year, i64::from(m)) {
                    day -= 7;
                }
                first + day
            }
        }
    }
}

fn leap(y: i64) -> bool {
    y % 4 == 0 && (y % 100 != 0 || y % 400 == 0)
}

fn month_len(y: i64, m: i64) -> i64 {
    match m {
        2 => 28 + i64::from(leap(y)),
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Days since the epoch of a Unix instant.
pub fn days(t: i64) -> i64 {
    t.div_euclid(86400)
}

/// Days since the epoch of a civil date (proleptic Gregorian; Hinnant's algorithm).
fn from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = y.div_euclid(400);
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

/// The civil date `(year, month, day)` of a day since the epoch.
pub fn civil(z: i64) -> (i64, u8, u8) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u8;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u8;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}
