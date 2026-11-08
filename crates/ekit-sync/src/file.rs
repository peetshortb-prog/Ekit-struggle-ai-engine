//! The `.ekitsync` file: what [`crate::SyncLog::write`] writes and
//! [`SyncFile::parse`] reads.
//!
//! Its own container with its own magic and version, unrelated to the
//! `.ekreplay` format. Every integer is little-endian; there is no padding.
//! Version 2 is version 1 with each channel's role and field names in the
//! channel table; a log writes it only when a channel is described.
//!
//! ```text
//! file header, 48 bytes
//!   0  magic            8   "EKITSYNC"
//!   8  version          u32 1, or 2 when a channel is described
//!  12  flags            u32 FLAG_HASH_ONLY (1) | FLAG_CANONICAL_NAN (2)
//!  16  ring_ticks       u32 the log's ring (0: kept from the start)
//!  20  channel_count    u32
//!  24  tick_count       u32
//!  28  reserved         u32 0
//!  32  ticks_dropped    u64 ticks begun but not in the file
//!  40  ticks_truncated  u64 ticks whose records did not fit (session total)
//! channel table, channel_count entries, by ascending id
//!   id u32, name_len u32 (0: unnamed), name (name_len UTF-8 bytes)
//!   version 2 only: role u32 (ROLE_*), fields_len u32, fields (fields_len
//!   UTF-8 bytes: names joined by commas, empty for none)
//! ticks, tick_count blocks, by ascending tick
//!   tick header, 32 bytes
//!     0  tick           u64
//!     8  hash           u64 EKIT-SYNCHASH v1 tick hash
//!    16  flags          u32 TICK_RECORDS_DROPPED (1)
//!    20  summary_count  u32 channels with records this tick
//!    24  record_count   u32 records stored below (0 in hash-only mode)
//!    28  records_bytes  u32 bytes of the records below
//!   records, record_count entries, in the order recorded
//!     channel u32, kind u16, reserved u16 (0), entity u64, len u32, data (len bytes)
//!   channel summaries, summary_count entries, by ascending channel id
//!     channel u32, count u32 (records this tick), hash u64
//! trailer
//!   checksum u64        FNV-1a 64 of every byte before it
//! ```

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::{
    fnv1a, FLAG_HASH_ONLY, FNV_OFFSET, FORMAT_VERSION, FORMAT_VERSION_DESCRIBED, KIND_AIHASH,
    KIND_DECISION, MAGIC, ROLE_AI, ROLE_AUTO, TICK_RECORDS_DROPPED,
};

/// Bytes of the file header.
pub const FILE_HEADER: usize = 48;
/// Bytes of a tick header.
pub const TICK_HEADER: usize = 32;
/// Bytes of a channel summary.
pub const SUMMARY: usize = 16;
/// Bytes of a record header.
pub const RECORD_HEADER: usize = 20;
/// Bytes of the trailer.
pub const TRAILER: usize = 8;

/// Bytes of a tick block, from its header.
pub(crate) fn block_len(h: &[u8; TICK_HEADER]) -> usize {
    let summaries = u32::from_le_bytes([h[20], h[21], h[22], h[23]]) as usize;
    let records = u32::from_le_bytes([h[28], h[29], h[30], h[31]]) as usize;
    TICK_HEADER + records + summaries * SUMMARY
}

/// One channel's part of a tick.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChannelSum {
    /// The channel id.
    pub channel: u32,
    /// Records on the channel this tick.
    pub count: u32,
    /// The channel hash.
    pub hash: u64,
}

/// A described channel's role and field names
/// ([`crate::SyncLog::describe_channel`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChannelInfo {
    /// The channel id.
    pub channel: u32,
    /// `ROLE_*`.
    pub role: u32,
    /// The names of its records' elements, in order (may be empty).
    pub fields: Vec<String>,
}

/// One record.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Record {
    /// The channel id.
    pub channel: u32,
    /// `KIND_*`.
    pub kind: u16,
    /// The entity id ([`crate::NO_ENTITY`] for none).
    pub entity: u64,
    /// The data, little-endian elements for typed kinds.
    pub data: Vec<u8>,
}

/// One tick of a file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tick {
    /// The tick number.
    pub tick: u64,
    /// EKIT-SYNCHASH v1 of the tick.
    pub hash: u64,
    /// `TICK_*` flags.
    pub flags: u32,
    /// Channels with records this tick, by ascending id.
    pub channels: Vec<ChannelSum>,
    /// Records in the order recorded (empty in hash-only mode or when
    /// dropped).
    pub records: Vec<Record>,
}

impl Tick {
    /// The summary of `channel`, if it recorded anything this tick.
    pub fn channel(&self, channel: u32) -> Option<&ChannelSum> {
        self.channels
            .binary_search_by_key(&channel, |c| c.channel)
            .ok()
            .map(|i| &self.channels[i])
    }

    /// Whether the records of this tick are in the file.
    pub fn has_records(&self) -> bool {
        self.flags & TICK_RECORDS_DROPPED == 0
            && (self.channels.is_empty() || !self.records.is_empty())
    }
}

/// A parsed `.ekitsync` file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SyncFile {
    /// The log's flags.
    pub flags: u32,
    /// The log's ring (0: kept from the start).
    pub ring_ticks: u32,
    /// Ticks begun but not in the file.
    pub ticks_dropped: u64,
    /// Ticks whose records did not fit (session total).
    pub ticks_truncated: u64,
    /// Channel ids and names (empty when unnamed), by ascending id.
    pub channels: Vec<(u32, String)>,
    /// Described channels (a role or field names), by ascending id. Empty
    /// in a version 1 file.
    pub described: Vec<ChannelInfo>,
    /// Ticks, by ascending number.
    pub ticks: Vec<Tick>,
}

/// Why a file was refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FileError {
    /// Not a `.ekitsync` file.
    BadMagic,
    /// A version this build does not read.
    UnsupportedVersion(u32),
    /// The file ends early.
    Truncated,
    /// The checksum does not match: the file is damaged.
    Checksum,
    /// Something inside is inconsistent (the message says what).
    Corrupt(&'static str),
}

impl fmt::Display for FileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic => write!(f, "not an .ekitsync file (bad magic)"),
            Self::UnsupportedVersion(v) => write!(
                f,
                ".ekitsync version {v}; this build reads version {FORMAT_VERSION}"
            ),
            Self::Truncated => write!(f, "the .ekitsync file ends early"),
            Self::Checksum => write!(f, "the .ekitsync checksum does not match (damaged file)"),
            Self::Corrupt(m) => write!(f, "corrupt .ekitsync file: {m}"),
        }
    }
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], FileError> {
        let end = self.p.checked_add(n).ok_or(FileError::Truncated)?;
        let s = self.b.get(self.p..end).ok_or(FileError::Truncated)?;
        self.p = end;
        Ok(s)
    }
    fn u16(&mut self) -> Result<u16, FileError> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Result<u32, FileError> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, FileError> {
        let s = self.take(8)?;
        let mut w = [0u8; 8];
        w.copy_from_slice(s);
        Ok(u64::from_le_bytes(w))
    }
}

impl SyncFile {
    /// Whether `bytes` start like a `.ekitsync` file.
    pub fn is_sync_file(bytes: &[u8]) -> bool {
        bytes.starts_with(&MAGIC)
    }

    /// Parse and check a file: magic, version, checksum, and every tick and
    /// channel hash recomputed from what the file holds.
    pub fn parse(bytes: &[u8]) -> Result<Self, FileError> {
        if bytes.len() < 8 || !Self::is_sync_file(bytes) {
            return Err(FileError::BadMagic);
        }
        if bytes.len() < FILE_HEADER + TRAILER {
            return Err(FileError::Truncated);
        }
        let mut r = Reader { b: bytes, p: 8 };
        let version = r.u32()?;
        if version != FORMAT_VERSION && version != FORMAT_VERSION_DESCRIBED {
            return Err(FileError::UnsupportedVersion(version));
        }
        let body = bytes.len() - TRAILER;
        let mut sum = [0u8; 8];
        sum.copy_from_slice(&bytes[body..]);
        if fnv1a(FNV_OFFSET, &bytes[..body]) != u64::from_le_bytes(sum) {
            return Err(FileError::Checksum);
        }
        let mut r = Reader {
            b: &bytes[..body],
            p: 12,
        };
        let flags = r.u32()?;
        let ring_ticks = r.u32()?;
        let channel_count = r.u32()?;
        let tick_count = r.u32()?;
        let _reserved = r.u32()?;
        let ticks_dropped = r.u64()?;
        let ticks_truncated = r.u64()?;

        let mut channels: Vec<(u32, String)> = Vec::new();
        let mut described: Vec<ChannelInfo> = Vec::new();
        for _ in 0..channel_count {
            let id = r.u32()?;
            let len = r.u32()? as usize;
            let name = core::str::from_utf8(r.take(len)?)
                .map_err(|_| FileError::Corrupt("a channel name is not UTF-8"))?;
            if channels.last().is_some_and(|(p, _)| *p >= id) {
                return Err(FileError::Corrupt(
                    "channel table not in ascending id order",
                ));
            }
            channels.push((id, String::from(name)));
            if version == FORMAT_VERSION_DESCRIBED {
                let role = r.u32()?;
                let len = r.u32()? as usize;
                let fields = core::str::from_utf8(r.take(len)?)
                    .map_err(|_| FileError::Corrupt("a field list is not UTF-8"))?;
                if role > ROLE_AI || !crate::fields_ok(fields) {
                    return Err(FileError::Corrupt("a channel has a bad role or field list"));
                }
                if role != ROLE_AUTO || !fields.is_empty() {
                    described.push(ChannelInfo {
                        channel: id,
                        role,
                        fields: split_fields(fields),
                    });
                }
            }
        }

        let mut ticks: Vec<Tick> = Vec::new();
        for _ in 0..tick_count {
            let tick = r.u64()?;
            let hash = r.u64()?;
            let tflags = r.u32()?;
            let summary_count = r.u32()?;
            let record_count = r.u32()?;
            let records_bytes = r.u32()? as usize;
            if ticks.last().is_some_and(|t| t.tick >= tick) {
                return Err(FileError::Corrupt("ticks not in ascending order"));
            }
            let rec_end = r.p.checked_add(records_bytes).ok_or(FileError::Truncated)?;
            let mut records = Vec::new();
            for _ in 0..record_count {
                let channel = r.u32()?;
                let kind = r.u16()?;
                let _reserved = r.u16()?;
                let entity = r.u64()?;
                let len = r.u32()? as usize;
                let data = r.take(len)?.to_vec();
                if kind > KIND_AIHASH || !len.is_multiple_of(crate::element_size(kind)) {
                    return Err(FileError::Corrupt("a record has an unknown kind or length"));
                }
                records.push(Record {
                    channel,
                    kind,
                    entity,
                    data,
                });
            }
            if r.p != rec_end {
                return Err(FileError::Corrupt("records do not fill records_bytes"));
            }
            let mut sums: Vec<ChannelSum> = Vec::new();
            for _ in 0..summary_count {
                let s = ChannelSum {
                    channel: r.u32()?,
                    count: r.u32()?,
                    hash: r.u64()?,
                };
                if sums.last().is_some_and(|p| p.channel >= s.channel) {
                    return Err(FileError::Corrupt(
                        "channel summaries not in ascending order",
                    ));
                }
                sums.push(s);
            }
            let t = Tick {
                tick,
                hash,
                flags: tflags,
                channels: sums,
                records,
            };
            check_tick(&t, flags)?;
            ticks.push(t);
        }
        if r.p != body {
            return Err(FileError::Corrupt("bytes after the last tick"));
        }
        Ok(Self {
            flags,
            ring_ticks,
            ticks_dropped,
            ticks_truncated,
            channels,
            described,
            ticks,
        })
    }

    /// Bytes of the file [`SyncFile::to_vec`] writes.
    fn encoded_len(&self) -> usize {
        let v2 = !self.described.is_empty();
        let mut n = FILE_HEADER + TRAILER;
        for (id, name) in &self.channels {
            n += 8 + name.len();
            if v2 {
                n += 8 + self.info(*id).map_or(0, |i| i.fields.join(",").len());
            }
        }
        for t in &self.ticks {
            n += TICK_HEADER + t.channels.len() * SUMMARY;
            n += t
                .records
                .iter()
                .map(|r| RECORD_HEADER + r.data.len())
                .sum::<usize>();
        }
        n
    }

    /// The `.ekitsync` bytes of this file: what the log that wrote it wrote
    /// (version 1, or 2 when a channel is described), or a new file for an
    /// import ([`SyncFile::from_text`]). Every channel a record or summary
    /// uses must be in [`SyncFile::channels`], and the hashes must be right
    /// (as [`SyncFile::parse`] checks them).
    pub fn to_vec(&self) -> Vec<u8> {
        let v2 = !self.described.is_empty();
        let mut o: Vec<u8> = Vec::with_capacity(self.encoded_len());
        o.extend_from_slice(&MAGIC);
        let version = if v2 {
            FORMAT_VERSION_DESCRIBED
        } else {
            FORMAT_VERSION
        };
        for v in [
            version,
            self.flags,
            self.ring_ticks,
            self.channels.len() as u32,
            self.ticks.len() as u32,
            0,
        ] {
            o.extend_from_slice(&v.to_le_bytes());
        }
        o.extend_from_slice(&self.ticks_dropped.to_le_bytes());
        o.extend_from_slice(&self.ticks_truncated.to_le_bytes());
        for (id, name) in &self.channels {
            o.extend_from_slice(&id.to_le_bytes());
            o.extend_from_slice(&(name.len() as u32).to_le_bytes());
            o.extend_from_slice(name.as_bytes());
            if v2 {
                let (role, fields) = self
                    .info(*id)
                    .map_or((ROLE_AUTO, String::new()), |i| (i.role, i.fields.join(",")));
                o.extend_from_slice(&role.to_le_bytes());
                o.extend_from_slice(&(fields.len() as u32).to_le_bytes());
                o.extend_from_slice(fields.as_bytes());
            }
        }
        for t in &self.ticks {
            let records_bytes: usize = t.records.iter().map(|r| RECORD_HEADER + r.data.len()).sum();
            o.extend_from_slice(&t.tick.to_le_bytes());
            o.extend_from_slice(&t.hash.to_le_bytes());
            for v in [
                t.flags,
                t.channels.len() as u32,
                t.records.len() as u32,
                records_bytes as u32,
            ] {
                o.extend_from_slice(&v.to_le_bytes());
            }
            for r in &t.records {
                o.extend_from_slice(&r.channel.to_le_bytes());
                o.extend_from_slice(&r.kind.to_le_bytes());
                o.extend_from_slice(&0u16.to_le_bytes());
                o.extend_from_slice(&r.entity.to_le_bytes());
                o.extend_from_slice(&(r.data.len() as u32).to_le_bytes());
                o.extend_from_slice(&r.data);
            }
            for c in &t.channels {
                o.extend_from_slice(&c.channel.to_le_bytes());
                o.extend_from_slice(&c.count.to_le_bytes());
                o.extend_from_slice(&c.hash.to_le_bytes());
            }
        }
        let sum = fnv1a(FNV_OFFSET, &o);
        o.extend_from_slice(&sum.to_le_bytes());
        o
    }

    /// Channel `id`'s description, if it has one.
    pub fn info(&self, id: u32) -> Option<&ChannelInfo> {
        self.described
            .binary_search_by_key(&id, |c| c.channel)
            .ok()
            .map(|i| &self.described[i])
    }

    /// Channel `id`'s role as given (`ROLE_AUTO` when not described).
    pub fn channel_role(&self, id: u32) -> u32 {
        self.info(id).map_or(ROLE_AUTO, |i| i.role)
    }

    /// Channel `id`'s role as reports use it, and whether it was inferred:
    /// the described role; else `ROLE_AI` for a channel holding decision or
    /// AI-hash records, `ROLE_HOST` for any other channel with records, and
    /// `ROLE_AUTO` (unknown) for a channel with no records in the file.
    pub fn effective_role(&self, id: u32) -> (u32, bool) {
        let role = self.channel_role(id);
        if role != ROLE_AUTO {
            return (role, false);
        }
        let mut any = false;
        for r in self.ticks.iter().flat_map(|t| &t.records) {
            if r.channel == id {
                if r.kind == KIND_DECISION || r.kind == KIND_AIHASH {
                    return (ROLE_AI, true);
                }
                any = true;
            }
        }
        (if any { crate::ROLE_HOST } else { ROLE_AUTO }, true)
    }

    /// Channel `id`'s name, if it was given one.
    pub fn channel_name(&self, id: u32) -> Option<&str> {
        self.channels
            .binary_search_by_key(&id, |c| c.0)
            .ok()
            .map(|i| self.channels[i].1.as_str())
            .filter(|s| !s.is_empty())
    }

    /// `positions` for a named channel, `channel 7` otherwise.
    pub fn channel_label(&self, id: u32) -> String {
        match self.channel_name(id) {
            Some(n) => String::from(n),
            None => alloc::format!("channel {id}"),
        }
    }

    /// The tick numbered `tick`.
    pub fn tick(&self, tick: u64) -> Option<&Tick> {
        self.ticks
            .binary_search_by_key(&tick, |t| t.tick)
            .ok()
            .map(|i| &self.ticks[i])
    }
}

/// `"x,y"` as `["x", "y"]`, `""` as none.
pub(crate) fn split_fields(fields: &str) -> Vec<String> {
    if fields.is_empty() {
        return Vec::new();
    }
    fields.split(',').map(String::from).collect()
}

/// The tick hash from its summaries, and every channel hash from the
/// records when they are there.
fn check_tick(t: &Tick, file_flags: u32) -> Result<(), FileError> {
    let mut h = fnv1a(FNV_OFFSET, &t.tick.to_le_bytes());
    for s in &t.channels {
        h = fnv1a(h, &s.channel.to_le_bytes());
        h = fnv1a(h, &s.count.to_le_bytes());
        h = fnv1a(h, &s.hash.to_le_bytes());
    }
    if h != t.hash {
        return Err(FileError::Corrupt(
            "a tick hash does not match its channels",
        ));
    }
    if file_flags & FLAG_HASH_ONLY != 0 || t.flags & TICK_RECORDS_DROPPED != 0 {
        if !t.records.is_empty() {
            return Err(FileError::Corrupt("records in a tick that keeps none"));
        }
        return Ok(());
    }
    let mut acc: Vec<(u64, u32)> = t.channels.iter().map(|_| (FNV_OFFSET, 0)).collect();
    for rec in &t.records {
        let i = t
            .channels
            .binary_search_by_key(&rec.channel, |c| c.channel)
            .map_err(|_| FileError::Corrupt("a record on a channel with no summary"))?;
        let (h, n) = &mut acc[i];
        *h = fnv1a(*h, &rec.entity.to_le_bytes());
        *h = fnv1a(*h, &rec.kind.to_le_bytes());
        *h = fnv1a(*h, &(rec.data.len() as u32).to_le_bytes());
        *h = fnv1a(*h, &rec.data);
        *n = n.wrapping_add(1);
    }
    if t.channels
        .iter()
        .zip(&acc)
        .any(|(s, &(h, n))| s.hash != h || s.count != n)
    {
        return Err(FileError::Corrupt(
            "a channel hash does not match its records",
        ));
    }
    Ok(())
}
