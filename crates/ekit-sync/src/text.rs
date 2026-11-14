//! `EKIT-SYNC-TEXT 1`: a line-based text form of a `.ekitsync` file, for
//! importing other tools' per-tick data (Tickwise state dumps and hashes,
//! GGRS checksums, Photon Quantum per-system checksums, a game's own
//! debug dumps) and for reading a file by eye.
//!
//! ```text
//! ekit-sync-text 1
//! # a comment; blank lines are ignored
//! flags 1                                   optional, FLAG_* of the file
//! channel <id|*> <name|-> [<fields>]        declare a channel before use
//! tick <n> [dropped]                        ticks in ascending order
//! r <channel> <entity|-> <kind> <values>    one record, in recording order
//! sum <channel> <count> <hash>              a channel's summary only
//! ```
//!
//! * The first line is the header `ekit-sync-text 1`, in any case
//!   (`EKIT-SYNC-TEXT 1` reads the same); [`SyncFile::to_text`] writes it
//!   in lower case.
//! * `<id>`: a number, or `*` for the id [`channel_id_for`] derives from
//!   the name (the same on every machine, so two exports line up).
//! * `<name>`: 1 to [`crate::MAX_NAME_LEN`] bytes, no whitespace, not `-`
//!   and not a number (decimal or `0x` hex: `r` and `sum` lines would read
//!   it as an id); `-` for none. At most [`crate::MAX_CHANNELS`] channels.
//!   A log may name a channel anything of 1 to 63 bytes: [`SyncFile::to_text`]
//!   writes a name the text form cannot carry (or one already written) as
//!   `-`, and the `r` and `sum` lines it writes use ids.
//! * `<fields>`: element names joined by commas (`x,y,vx,vy`), no
//!   whitespace. They name the differing element in a report
//!   ([`SyncFile::field_names`]); a `.ekitsync` file does not store them.
//! * `<channel>` in `r` and `sum`: the id or the name.
//! * `<entity>`: a number, or `-` for [`crate::NO_ENTITY`].
//! * Numbers: ASCII decimal digits, or `0x` and ASCII hex digits; no `+`.
//! * `<kind>` and its values: `u32`, `u64`, `i32`, `i64` (decimal, a leading
//!   `-` for `i32` and `i64`, or `0x` hex bits); `f32`, `f64` (decimal as
//!   Rust prints and parses it but no leading `+`, `inf`, `-inf`, `nan`, or
//!   `0x` hex bits, which a NaN must use to keep its payload); `bytes` (hex
//!   digits, any number of tokens, none for empty); `decision`
//!   (five values a row: verb, action, target, waypoint as u32 or `-` for
//!   none, then the score as an f32); `aihash` (exactly one u64).
//! * `flags 2` ([`crate::FLAG_CANONICAL_NAN`]): every f32 and f64 NaN, and
//!   every decision score NaN, is stored and hashed as the canonical NaN,
//!   as a log with that flag does.
//! * `sum` lines stand in for a tick's records when only checksums are
//!   known (a hash-only file, `flags 1`, or a tick marked `dropped`); a
//!   tick has `r` lines or `sum` lines, not both. A `sum` hash is the
//!   EKIT-SYNCHASH v1 channel hash.
//!
//! The tick and channel hashes of `r` lines are computed on import exactly
//! as a [`crate::SyncLog`] computes them, so [`SyncFile::from_text`] then
//! [`SyncFile::to_vec`] gives a file every `.ekitsync` reader takes, and a
//! log's file written out with [`SyncFile::to_text`] reads back to the same
//! ticks, records and hashes (a channel name the text form cannot carry
//! comes back unnamed). There is no role column: a channel's role (game state or the
//! AI) is inferred from its records ([`crate::Culprit`]).

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::fmt::Write as _;

use crate::file::{ChannelSum, Record, SyncFile, Tick};
use crate::log::{canon_f32, canon_f64};
use crate::{
    fnv1a, kind_name, FLAG_CANONICAL_NAN, FLAG_HASH_ONLY, FNV_OFFSET, KIND_AIHASH, KIND_BYTES,
    KIND_DECISION, KIND_F32, KIND_F64, KIND_I32, KIND_I64, KIND_U32, KIND_U64, KNOWN_FLAGS,
    MAX_CHANNELS, MAX_NAME_LEN, NO_ENTITY, TICK_RECORDS_DROPPED,
};

/// The first line of every `EKIT-SYNC-TEXT 1` file, as written (reading
/// ignores case).
pub const TEXT_HEADER: &str = "ekit-sync-text 1";

/// Whether `line` is the header: `ekit-sync-text 1` in any case, words
/// separated by any whitespace.
fn is_header(line: &str) -> bool {
    let mut words = line.split_whitespace();
    matches!(
        (words.next(), words.next(), words.next()),
        (Some(w), Some("1"), None) if w.eq_ignore_ascii_case("ekit-sync-text")
    )
}

/// The channel id `channel * <name>` gets: the low 32 bits of the
/// FNV-1a 64 hash of the name's bytes.
pub fn channel_id_for(name: &[u8]) -> u32 {
    fnv1a(FNV_OFFSET, name) as u32
}

/// Why a text file was refused: the line (from 1) and what is wrong.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextError {
    /// The line, counted from 1.
    pub line: usize,
    /// What is wrong with it.
    pub message: String,
}

impl fmt::Display for TextError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ekit-sync text, line {}: {}", self.line, self.message)
    }
}

/// `t` is non-empty and every byte passes `f` (no sign, no `+`).
fn all(t: &str, f: fn(&u8) -> bool) -> bool {
    !t.is_empty() && t.bytes().all(|b| f(&b))
}

/// A decimal or `0x` hex `u64`: ASCII digits only, no sign.
fn parse_u64(t: &str) -> Option<u64> {
    match t.strip_prefix("0x") {
        Some(h) if all(h, u8::is_ascii_hexdigit) => u64::from_str_radix(h, 16).ok(),
        Some(_) => None,
        None if all(t, u8::is_ascii_digit) => t.parse().ok(),
        None => None,
    }
}

/// A decimal `i64` (ASCII digits, an optional leading `-`), or `0x` hex
/// bits.
fn parse_i64(t: &str) -> Option<u64> {
    if t.starts_with("0x") {
        return parse_u64(t);
    }
    if !all(t.strip_prefix('-').unwrap_or(t), u8::is_ascii_digit) {
        return None;
    }
    t.parse::<i64>().ok().map(|v| v as u64)
}

fn parse_u32(t: &str) -> Option<u32> {
    parse_u64(t).and_then(|v| u32::try_from(v).ok())
}

/// One record's data from its value tokens.
fn values(kind: u16, toks: &[&str]) -> Result<Vec<u8>, String> {
    let bad = |t: &str| format!("'{t}' is not a {} value", kind_name(kind));
    let mut d = Vec::new();
    match kind {
        KIND_BYTES => {
            for t in toks {
                if !t.len().is_multiple_of(2) {
                    return Err(bad(t));
                }
                if !t.bytes().all(|b| b.is_ascii_hexdigit()) {
                    return Err(bad(t));
                }
                for p in t.as_bytes().as_chunks::<2>().0 {
                    let hex = |b: u8| (b as char).to_digit(16).unwrap_or(0) as u8;
                    d.push(hex(p[0]) << 4 | hex(p[1]));
                }
            }
        }
        KIND_U32 => {
            for t in toks {
                d.extend_from_slice(&parse_u32(t).ok_or_else(|| bad(t))?.to_le_bytes());
            }
        }
        KIND_U64 | KIND_AIHASH => {
            if kind == KIND_AIHASH && toks.len() != 1 {
                return Err(String::from("an aihash record holds exactly one value"));
            }
            for t in toks {
                d.extend_from_slice(&parse_u64(t).ok_or_else(|| bad(t))?.to_le_bytes());
            }
        }
        KIND_I32 => {
            for t in toks {
                let v = match t.strip_prefix("0x") {
                    Some(_) => parse_u32(t),
                    None => parse_i64(t)
                        .and_then(|v| i32::try_from(v as i64).ok())
                        .map(|v| v as u32),
                };
                d.extend_from_slice(&v.ok_or_else(|| bad(t))?.to_le_bytes());
            }
        }
        KIND_I64 => {
            for t in toks {
                d.extend_from_slice(&parse_i64(t).ok_or_else(|| bad(t))?.to_le_bytes());
            }
        }
        KIND_F32 => {
            for t in toks {
                d.extend_from_slice(&f32_bits(t).ok_or_else(|| bad(t))?.to_le_bytes());
            }
        }
        KIND_F64 => {
            for t in toks {
                let v = match t.strip_prefix("0x") {
                    Some(_) => parse_u64(t),
                    None if t.starts_with('+') => None,
                    None => t.parse::<f64>().ok().map(f64::to_bits),
                };
                d.extend_from_slice(&v.ok_or_else(|| bad(t))?.to_le_bytes());
            }
        }
        KIND_DECISION => {
            if !toks.len().is_multiple_of(5) {
                return Err(String::from(
                    "a decision record holds five values a row: verb action target waypoint score",
                ));
            }
            for row in toks.as_chunks::<5>().0 {
                for t in &row[..4] {
                    let v = if *t == "-" {
                        Some(u32::MAX)
                    } else {
                        parse_u32(t)
                    };
                    d.extend_from_slice(&v.ok_or_else(|| bad(t))?.to_le_bytes());
                }
                d.extend_from_slice(&f32_bits(row[4]).ok_or_else(|| bad(row[4]))?.to_le_bytes());
            }
        }
        _ => return Err(String::from("unknown kind")),
    }
    Ok(d)
}

fn f32_bits(t: &str) -> Option<u32> {
    match t.strip_prefix("0x") {
        Some(_) => parse_u32(t),
        None if t.starts_with('+') => None,
        None => t.parse::<f32>().ok().map(f32::to_bits),
    }
}

/// Every NaN of a typed float record (and of a decision's score) as the
/// canonical NaN, as a log with [`crate::FLAG_CANONICAL_NAN`] stores it.
fn canonicalise(kind: u16, d: &mut [u8]) {
    match kind {
        KIND_F32 => {
            for e in d.as_chunks_mut::<4>().0 {
                *e = canon_f32(u32::from_le_bytes(*e)).to_le_bytes();
            }
        }
        KIND_F64 => {
            for e in d.as_chunks_mut::<8>().0 {
                *e = canon_f64(u64::from_le_bytes(*e)).to_le_bytes();
            }
        }
        KIND_DECISION => {
            for e in d.as_chunks_mut::<20>().0 {
                let s = u32::from_le_bytes([e[16], e[17], e[18], e[19]]);
                e[16..].copy_from_slice(&canon_f32(s).to_le_bytes());
            }
        }
        _ => {}
    }
}

/// Whether the text form can carry `name` as a channel name: 1 to
/// [`MAX_NAME_LEN`] bytes, no whitespace, not `-`, and not a number (decimal
/// or `0x` hex), which `r` and `sum` lines would read as an id.
fn text_name_ok(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= MAX_NAME_LEN
        && name != "-"
        && !name.contains(char::is_whitespace)
        && parse_u64(name).is_none()
}

fn kind_of(t: &str) -> Option<u16> {
    (KIND_BYTES..=KIND_AIHASH).find(|&k| kind_name(k) == t)
}

/// A field list: names joined by commas, none empty, no whitespace.
fn split_fields(fields: &str) -> Option<Vec<String>> {
    fields
        .split(',')
        .map(|f| (!f.is_empty() && !f.contains(char::is_whitespace)).then(|| String::from(f)))
        .collect()
}

/// One tick being read.
struct Open {
    tick: u64,
    dropped: bool,
    records: Vec<Record>,
    sums: Vec<ChannelSum>,
}

fn finish(o: Open, hash_only: bool) -> Result<Tick, String> {
    let mut channels: Vec<ChannelSum>;
    let mut flags = 0;
    if !o.sums.is_empty() || o.dropped || hash_only {
        if !hash_only {
            flags = TICK_RECORDS_DROPPED;
        }
        channels = o.sums;
        channels.sort_by_key(|c| c.channel);
        if channels.windows(2).any(|w| w[0].channel == w[1].channel) {
            return Err(format!("tick {}: a channel has two sum lines", o.tick));
        }
    } else {
        let mut by: BTreeMap<u32, (u64, u32)> = BTreeMap::new();
        for r in &o.records {
            let (h, n) = by.entry(r.channel).or_insert((FNV_OFFSET, 0));
            *h = fnv1a(*h, &r.entity.to_le_bytes());
            *h = fnv1a(*h, &r.kind.to_le_bytes());
            *h = fnv1a(*h, &(r.data.len() as u32).to_le_bytes());
            *h = fnv1a(*h, &r.data);
            *n += 1;
        }
        channels = by
            .into_iter()
            .map(|(channel, (hash, count))| ChannelSum {
                channel,
                count,
                hash,
            })
            .collect();
    }
    let mut hash = fnv1a(FNV_OFFSET, &o.tick.to_le_bytes());
    for c in &channels {
        hash = fnv1a(hash, &c.channel.to_le_bytes());
        hash = fnv1a(hash, &c.count.to_le_bytes());
        hash = fnv1a(hash, &c.hash.to_le_bytes());
    }
    Ok(Tick {
        tick: o.tick,
        hash,
        flags,
        channels,
        records: o.records,
    })
}

impl SyncFile {
    /// Read an `EKIT-SYNC-TEXT 1` file (see [`crate::text`]): the import of
    /// another tool's per-tick data. Hashes are computed as a log computes
    /// them; write the result with [`SyncFile::to_vec`] (which drops the
    /// field names).
    pub fn from_text(text: &str) -> Result<Self, TextError> {
        let mut lines = text.lines().enumerate().map(|(i, l)| (i + 1, l));
        let err = |line: usize, m: &str| TextError {
            line,
            message: String::from(m),
        };
        let first = lines
            .by_ref()
            .find(|(_, l)| !l.trim().is_empty() && !l.trim_start().starts_with('#'));
        match first {
            Some((_, l)) if is_header(l) => {}
            Some((n, _)) => {
                return Err(err(
                    n,
                    "not an EKIT-SYNC-TEXT 1 file (the first line must be `ekit-sync-text 1`)",
                ))
            }
            None => return Err(err(1, "empty: the first line must be `ekit-sync-text 1`")),
        }
        let mut flags = 0u32;
        let mut names: BTreeMap<u32, String> = BTreeMap::new();
        let mut field_names: Vec<(u32, Vec<String>)> = Vec::new();
        let mut by_name: BTreeMap<String, u32> = BTreeMap::new();
        let mut ticks: Vec<Tick> = Vec::new();
        let mut open: Option<Open> = None;
        for (n, line) in lines {
            let toks: Vec<&str> = line.split_whitespace().collect();
            let Some(&head) = toks.first() else { continue };
            if head.starts_with('#') {
                continue;
            }
            let fail = |m: String| TextError {
                line: n,
                message: m,
            };
            let channel_ref = |t: &str| -> Result<u32, TextError> {
                let id = match parse_u32(t) {
                    Some(id) => id,
                    None => *by_name
                        .get(t)
                        .ok_or_else(|| fail(format!("channel '{t}' is not declared")))?,
                };
                if names.contains_key(&id) {
                    Ok(id)
                } else {
                    Err(fail(format!("channel {t} is not declared")))
                }
            };
            match head {
                "flags" if toks.len() == 2 => {
                    if !ticks.is_empty() || open.is_some() {
                        return Err(fail(String::from("flags must come before the first tick")));
                    }
                    flags = parse_u32(toks[1])
                        .filter(|f| f & !KNOWN_FLAGS == 0)
                        .ok_or_else(|| fail(String::from("unknown flags")))?;
                }
                "channel" if (3..=4).contains(&toks.len()) => {
                    let name = toks[2];
                    if name != "-" && !text_name_ok(name) {
                        return Err(fail(format!(
                            "'{name}' cannot be a channel name: names are 1 to {MAX_NAME_LEN} \
                             bytes and not a number"
                        )));
                    }
                    if names.len() == MAX_CHANNELS {
                        return Err(fail(format!("more than {MAX_CHANNELS} channels")));
                    }
                    let id = if toks[1] == "*" {
                        if name == "-" {
                            return Err(fail(String::from("`*` needs a channel name")));
                        }
                        channel_id_for(name.as_bytes())
                    } else {
                        parse_u32(toks[1])
                            .ok_or_else(|| fail(format!("'{}' is not a channel id", toks[1])))?
                    };
                    let fields = match toks.get(3) {
                        None => None,
                        Some(f) => Some(
                            split_fields(f)
                                .ok_or_else(|| fail(format!("'{f}' is not a field list")))?,
                        ),
                    };
                    if names.contains_key(&id) {
                        return Err(fail(format!("channel {id} is declared twice")));
                    }
                    let name = if name == "-" { "" } else { name };
                    if !name.is_empty() && by_name.insert(String::from(name), id).is_some() {
                        return Err(fail(format!("channel name '{name}' is declared twice")));
                    }
                    names.insert(id, String::from(name));
                    if let Some(f) = fields {
                        field_names.push((id, f));
                    }
                }
                "tick" if (2..=3).contains(&toks.len()) => {
                    let tick = parse_u64(toks[1])
                        .ok_or_else(|| fail(format!("'{}' is not a tick", toks[1])))?;
                    let dropped = match toks.get(2) {
                        None => false,
                        Some(&"dropped") => true,
                        Some(t) => return Err(fail(format!("unknown tick option '{t}'"))),
                    };
                    let prev = open
                        .as_ref()
                        .map(|o| o.tick)
                        .or(ticks.last().map(|t| t.tick));
                    if prev.is_some_and(|p| tick <= p) {
                        return Err(fail(String::from("ticks must increase")));
                    }
                    if let Some(o) = open.take() {
                        ticks.push(finish(o, flags & FLAG_HASH_ONLY != 0).map_err(fail)?);
                    }
                    open = Some(Open {
                        tick,
                        dropped,
                        records: Vec::new(),
                        sums: Vec::new(),
                    });
                }
                "r" if toks.len() >= 4 => {
                    let channel = channel_ref(toks[1])?;
                    let entity = if toks[2] == "-" {
                        NO_ENTITY
                    } else {
                        parse_u64(toks[2])
                            .ok_or_else(|| fail(format!("'{}' is not an entity", toks[2])))?
                    };
                    let kind = kind_of(toks[3])
                        .ok_or_else(|| fail(format!("'{}' is not a record kind", toks[3])))?;
                    let mut data = values(kind, &toks[4..]).map_err(fail)?;
                    if flags & FLAG_CANONICAL_NAN != 0 {
                        canonicalise(kind, &mut data);
                    }
                    let o = open
                        .as_mut()
                        .ok_or_else(|| fail(String::from("a record before the first tick")))?;
                    if flags & FLAG_HASH_ONLY != 0 || o.dropped || !o.sums.is_empty() {
                        return Err(fail(String::from(
                            "a tick has records or sum lines, not both (hash-only files and \
                             dropped ticks have sum lines)",
                        )));
                    }
                    o.records.push(Record {
                        channel,
                        kind,
                        entity,
                        data,
                    });
                }
                "sum" if toks.len() == 4 => {
                    let channel = channel_ref(toks[1])?;
                    let count = parse_u32(toks[2])
                        .ok_or_else(|| fail(format!("'{}' is not a count", toks[2])))?;
                    let hash = parse_u64(toks[3])
                        .ok_or_else(|| fail(format!("'{}' is not a hash", toks[3])))?;
                    let o = open
                        .as_mut()
                        .ok_or_else(|| fail(String::from("a sum before the first tick")))?;
                    if !o.records.is_empty() {
                        return Err(fail(String::from(
                            "a tick has records or sum lines, not both",
                        )));
                    }
                    o.sums.push(ChannelSum {
                        channel,
                        count,
                        hash,
                    });
                }
                _ => return Err(fail(format!("cannot read `{}`", line.trim()))),
            }
        }
        if let Some(o) = open.take() {
            let n = text.lines().count();
            ticks.push(finish(o, flags & FLAG_HASH_ONLY != 0).map_err(|m| err(n, &m))?);
        }
        field_names.sort_by_key(|c| c.0);
        let ticks_truncated = ticks
            .iter()
            .filter(|t| t.flags & TICK_RECORDS_DROPPED != 0)
            .count() as u64;
        Ok(Self {
            flags,
            ring_ticks: 0,
            ticks_dropped: 0,
            ticks_truncated,
            channels: names.into_iter().collect(),
            field_names,
            ticks,
        })
    }

    /// The file as `EKIT-SYNC-TEXT 1` (see [`crate::text`]): every channel
    /// (with its [`SyncFile::field_names`]), tick and record, readable by
    /// eye and by [`SyncFile::from_text`]. A channel name the text form
    /// cannot carry (whitespace, `-`, a number, or a name already written)
    /// is written as `-` (unnamed); so are field lists it cannot carry.
    pub fn to_text(&self) -> String {
        let mut s = String::from(TEXT_HEADER);
        s.push('\n');
        if self.flags != 0 {
            let _ = writeln!(s, "flags {}", self.flags);
        }
        let mut written: Vec<&str> = Vec::new();
        for (id, name) in &self.channels {
            let name = if text_name_ok(name) && !written.contains(&name.as_str()) {
                written.push(name);
                name.as_str()
            } else {
                "-"
            };
            let _ = write!(s, "channel {id} {name}");
            let fields = self.fields(*id).join(",");
            if !fields.is_empty() && split_fields(&fields).is_some() {
                let _ = write!(s, " {fields}");
            }
            s.push('\n');
        }
        for t in &self.ticks {
            let dropped = t.flags & TICK_RECORDS_DROPPED != 0;
            let _ = writeln!(
                s,
                "tick {}{}",
                t.tick,
                if dropped { " dropped" } else { "" }
            );
            if self.flags & FLAG_HASH_ONLY != 0 || dropped {
                for c in &t.channels {
                    let _ = writeln!(s, "sum {} {} {:#x}", c.channel, c.count, c.hash);
                }
                continue;
            }
            for r in &t.records {
                let _ = write!(s, "r {} ", r.channel);
                if r.entity == NO_ENTITY {
                    s.push('-');
                } else {
                    let _ = write!(s, "{}", r.entity);
                }
                let _ = write!(s, " {}", kind_name(r.kind));
                write_values(&mut s, r.kind, &r.data);
                s.push('\n');
            }
        }
        s
    }
}

fn write_values(s: &mut String, kind: u16, d: &[u8]) {
    // Whole elements only: a record whose length is not a whole number of
    // elements (only a hand-built `SyncFile` has one) loses its tail.
    let u32s = || d.as_chunks::<4>().0.iter().map(|e| u32::from_le_bytes(*e));
    let u64s = || d.as_chunks::<8>().0.iter().map(|e| u64::from_le_bytes(*e));
    let f32_text = |s: &mut String, b: u32| {
        let v = f32::from_bits(b);
        if v.is_nan() {
            let _ = write!(s, " {b:#x}");
        } else {
            let _ = write!(s, " {v:?}");
        }
    };
    match kind {
        KIND_BYTES => {
            if !d.is_empty() {
                s.push(' ');
                for b in d {
                    let _ = write!(s, "{b:02x}");
                }
            }
        }
        KIND_U32 => u32s().for_each(|v| {
            let _ = write!(s, " {v}");
        }),
        KIND_I32 => u32s().for_each(|v| {
            let _ = write!(s, " {}", v as i32);
        }),
        KIND_U64 | KIND_AIHASH => u64s().for_each(|v| {
            let _ = write!(s, " {v}");
        }),
        KIND_I64 => u64s().for_each(|v| {
            let _ = write!(s, " {}", v as i64);
        }),
        KIND_F32 => u32s().for_each(|b| f32_text(s, b)),
        KIND_F64 => u64s().for_each(|b| {
            let v = f64::from_bits(b);
            if v.is_nan() {
                let _ = write!(s, " {b:#x}");
            } else {
                let _ = write!(s, " {v:?}");
            }
        }),
        KIND_DECISION => {
            for row in d.as_chunks::<20>().0 {
                let at =
                    |o: usize| u32::from_le_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]);
                for f in 0..4 {
                    match at(f * 4) {
                        u32::MAX => s.push_str(" -"),
                        v => {
                            let _ = write!(s, " {v}");
                        }
                    }
                }
                f32_text(s, at(16));
            }
        }
        _ => {}
    }
}
