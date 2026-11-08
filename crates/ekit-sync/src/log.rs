//! The recorder: [`SyncLog`].

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::file::{FILE_HEADER, RECORD_HEADER, SUMMARY, TICK_HEADER, TRAILER};
use crate::{
    fnv1a, SyncError, FLAG_CANONICAL_NAN, FLAG_HASH_ONLY, FNV_OFFSET, FORMAT_VERSION,
    FORMAT_VERSION_DESCRIBED, KIND_BYTES, KIND_DECISION, KIND_F32, KIND_F64, KIND_I32, KIND_I64,
    KIND_U32, KIND_U64, KNOWN_FLAGS, MAGIC, MAX_CHANNELS, MAX_FIELDS_LEN, MAX_NAME_LEN, ROLE_AI,
    TICK_RECORDS_DROPPED,
};

/// How a [`SyncLog`] keeps what it records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncOptions {
    /// Bytes of tick storage, allocated once by [`SyncLog::new`]. A tick
    /// takes 32 bytes, 16 per channel it touched and, in full-bytes mode,
    /// 20 per record plus the record's data. At least 256.
    pub capacity_bytes: usize,
    /// 0: keep the first ticks until the storage is full, then keep hashing
    /// without storing (a bounded debugging session). N > 0: a ring of the
    /// last N ticks (fewer when the storage fills first); the oldest go
    /// first (always-on capture: save it when a peer reports a mismatch or
    /// the game crashes).
    pub ring_ticks: u32,
    /// [`FLAG_HASH_ONLY`], [`FLAG_CANONICAL_NAN`].
    pub flags: u32,
}

impl Default for SyncOptions {
    /// 4 MiB, keep from the start, full bytes, NaN bits as they are.
    fn default() -> Self {
        Self {
            capacity_bytes: 4 << 20,
            ring_ticks: 0,
            flags: 0,
        }
    }
}

/// What a [`SyncLog`] holds and has dropped.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SyncStats {
    /// Ticks begun since the log was opened (or cleared).
    pub ticks_begun: u64,
    /// Ended ticks in storage now (what a file written now holds).
    pub ticks_stored: u64,
    /// Ticks begun but not in storage: evicted by the ring, or not stored
    /// once a log without a ring was full.
    pub ticks_dropped: u64,
    /// Ticks stored whose records did not fit (their hashes are complete).
    pub ticks_truncated: u64,
    /// Bytes of storage in use.
    pub bytes_used: u64,
    /// Bytes of storage ([`SyncOptions::capacity_bytes`]).
    pub capacity_bytes: u64,
    /// Channels known (recorded or named).
    pub channels: u32,
    /// 1 while a tick is open.
    pub tick_open: u32,
}

#[derive(Clone, Copy)]
struct Channel {
    id: u32,
    name_len: u8,
    name: [u8; MAX_NAME_LEN],
    /// `ROLE_*`.
    role: u8,
    fields_len: u8,
    /// Field names joined by commas.
    fields: [u8; MAX_FIELDS_LEN],
    /// This tick's hash and record count (valid when `gen == log.gen`).
    hash: u64,
    count: u32,
    gen: u64,
    /// The last ended tick's (valid when `last_gen == log.ended_gen`).
    last_hash: u64,
    last_count: u32,
    last_gen: u64,
}

const INDEX_SLOTS: usize = MAX_CHANNELS * 2;

/// A per-tick recorder of game state: hashes per tick and per channel, and
/// (unless [`FLAG_HASH_ONLY`]) the records themselves, in storage allocated
/// once at [`SyncLog::new`]. Not synchronised: record from one thread, or
/// give each thread its own log.
pub struct SyncLog {
    flags: u32,
    ring_ticks: u32,
    buf: Box<[u8]>,
    /// Oldest stored block.
    tail: usize,
    /// Bytes of ended blocks from `tail`.
    used: usize,
    /// Ended blocks stored.
    ticks: u64,

    open: bool,
    cur_tick: u64,
    /// Bytes of the open block written so far (its header reserved first);
    /// 0 when the open tick is not being stored.
    cur_len: usize,
    cur_stored: bool,
    cur_dropped: bool,
    cur_records: u32,
    /// A log without a ring that filled up stores nothing more.
    full: bool,
    began: Option<u64>,
    gen: u64,
    ended_gen: u64,
    last_hash: u64,

    channels: Box<[Channel]>,
    n_channels: usize,
    index: Box<[u16]>,
    active: Box<[u16]>,
    n_active: usize,
    last_ci: usize,

    ticks_begun: u64,
    ticks_dropped: u64,
    ticks_truncated: u64,
}

impl SyncLog {
    /// Open a log: every byte it will use is allocated here.
    pub fn new(opt: SyncOptions) -> Result<Self, SyncError> {
        if opt.capacity_bytes < 256 {
            return Err(SyncError::InvalidOptions(
                "capacity_bytes must be at least 256",
            ));
        }
        if opt.flags & !KNOWN_FLAGS != 0 {
            return Err(SyncError::InvalidOptions("unknown flag bits"));
        }
        let empty = Channel {
            id: 0,
            name_len: 0,
            name: [0; MAX_NAME_LEN],
            role: 0,
            fields_len: 0,
            fields: [0; MAX_FIELDS_LEN],
            hash: 0,
            count: 0,
            gen: 0,
            last_hash: 0,
            last_count: 0,
            last_gen: 0,
        };
        Ok(Self {
            flags: opt.flags,
            ring_ticks: opt.ring_ticks,
            buf: vec![0u8; opt.capacity_bytes].into_boxed_slice(),
            tail: 0,
            used: 0,
            ticks: 0,
            open: false,
            cur_tick: 0,
            cur_len: 0,
            cur_stored: false,
            cur_dropped: false,
            cur_records: 0,
            full: false,
            began: None,
            gen: 0,
            ended_gen: 0,
            last_hash: 0,
            channels: vec![empty; MAX_CHANNELS].into_boxed_slice(),
            n_channels: 0,
            index: vec![0u16; INDEX_SLOTS].into_boxed_slice(),
            active: vec![0u16; MAX_CHANNELS].into_boxed_slice(),
            n_active: 0,
            last_ci: usize::MAX,
            ticks_begun: 0,
            ticks_dropped: 0,
            ticks_truncated: 0,
        })
    }

    /// The options' flags.
    pub fn flags(&self) -> u32 {
        self.flags
    }

    /// The open tick's number, `None` between ticks.
    pub fn current_tick(&self) -> Option<u64> {
        self.open.then_some(self.cur_tick)
    }

    // ------------------------------------------------------------ channels

    fn slot(id: u32) -> usize {
        (id.wrapping_mul(0x9e37_79b1) >> 23) as usize % INDEX_SLOTS
    }

    fn find(&self, id: u32) -> Option<usize> {
        let mut s = Self::slot(id);
        loop {
            match self.index[s] {
                0 => return None,
                i if self.channels[usize::from(i) - 1].id == id => return Some(usize::from(i) - 1),
                _ => s = (s + 1) % INDEX_SLOTS,
            }
        }
    }

    /// The channel's index, registering it on first use.
    fn channel(&mut self, id: u32) -> Result<usize, SyncError> {
        if self.last_ci < self.n_channels && self.channels[self.last_ci].id == id {
            return Ok(self.last_ci);
        }
        let ci = match self.find(id) {
            Some(ci) => ci,
            None => {
                if self.n_channels == MAX_CHANNELS {
                    return Err(SyncError::TooManyChannels);
                }
                let ci = self.n_channels;
                self.channels[ci].id = id;
                self.channels[ci].name_len = 0;
                self.channels[ci].role = 0;
                self.channels[ci].fields_len = 0;
                self.channels[ci].gen = 0;
                self.channels[ci].last_gen = 0;
                self.n_channels += 1;
                let mut s = Self::slot(id);
                while self.index[s] != 0 {
                    s = (s + 1) % INDEX_SLOTS;
                }
                self.index[s] = (ci + 1) as u16;
                ci
            }
        };
        self.last_ci = ci;
        Ok(ci)
    }

    /// Name channel `id` (shown by reports instead of the number). Names are
    /// 1 to [`MAX_NAME_LEN`] UTF-8 bytes; naming again renames. Allowed at
    /// any time, also inside a tick; it does not change any hash.
    pub fn name_channel(&mut self, id: u32, name: &str) -> Result<(), SyncError> {
        if name.is_empty() || name.len() > MAX_NAME_LEN {
            return Err(SyncError::BadName);
        }
        let ci = self.channel(id)?;
        let c = &mut self.channels[ci];
        c.name[..name.len()].copy_from_slice(name.as_bytes());
        c.name_len = name.len() as u8;
        Ok(())
    }

    /// Describe channel `id`: its role ([`crate::ROLE_HOST`] game state,
    /// [`crate::ROLE_INPUT`] inputs, [`crate::ROLE_AI`] decisions,
    /// [`crate::ROLE_AUTO`] to infer it) and the names of its records'
    /// elements, joined by commas (`"x,y,vx,vy"`: element 3 of a record is
    /// `vy`; `""` for none). Reports then say whether the first difference is
    /// the AI and name the field. Up to [`MAX_FIELDS_LEN`] bytes, no empty
    /// name, no whitespace. Allowed at any time; changes no hash. A log with
    /// a described channel writes `.ekitsync` version 2.
    pub fn describe_channel(&mut self, id: u32, role: u32, fields: &str) -> Result<(), SyncError> {
        if role > ROLE_AI {
            return Err(SyncError::BadRole);
        }
        if !crate::fields_ok(fields) {
            return Err(SyncError::BadFields);
        }
        let ci = self.channel(id)?;
        let c = &mut self.channels[ci];
        c.role = role as u8;
        c.fields[..fields.len()].copy_from_slice(fields.as_bytes());
        c.fields_len = fields.len() as u8;
        Ok(())
    }

    /// The role given to channel `id` (`ROLE_AUTO` when only named or
    /// recorded), `None` for a channel the log does not know.
    pub fn channel_role(&self, id: u32) -> Option<u32> {
        Some(u32::from(self.channels[self.find(id)?].role))
    }

    fn described(&self) -> bool {
        self.channels[..self.n_channels]
            .iter()
            .any(|c| c.role != 0 || c.fields_len != 0)
    }

    /// The name given to channel `id`, if any.
    pub fn channel_name(&self, id: u32) -> Option<&str> {
        let c = &self.channels[self.find(id)?];
        core::str::from_utf8(&c.name[..usize::from(c.name_len)])
            .ok()
            .filter(|s| !s.is_empty())
    }

    // ------------------------------------------------------------ storage

    fn cap(&self) -> usize {
        self.buf.len()
    }

    fn free(&self) -> usize {
        self.cap() - self.used - self.cur_len
    }

    fn head(&self) -> usize {
        (self.tail + self.used) % self.cap()
    }

    fn write_at(&mut self, pos: usize, data: &[u8]) {
        let cap = self.cap();
        let pos = pos % cap;
        let first = data.len().min(cap - pos);
        self.buf[pos..pos + first].copy_from_slice(&data[..first]);
        self.buf[..data.len() - first].copy_from_slice(&data[first..]);
    }

    fn read_at(&self, pos: usize, out: &mut [u8]) {
        let cap = self.cap();
        let pos = pos % cap;
        let first = out.len().min(cap - pos);
        out[..first].copy_from_slice(&self.buf[pos..pos + first]);
        let rest = out.len() - first;
        out[first..].copy_from_slice(&self.buf[..rest]);
    }

    /// Append to the open block.
    fn put(&mut self, data: &[u8]) {
        let pos = self.head() + self.cur_len;
        self.write_at(pos, data);
        self.cur_len += data.len();
    }

    fn evict_oldest(&mut self) -> bool {
        if self.ticks == 0 {
            return false;
        }
        let mut h = [0u8; TICK_HEADER];
        self.read_at(self.tail, &mut h);
        let size = crate::file::block_len(&h);
        self.tail = (self.tail + size) % self.cap();
        self.used -= size;
        self.ticks -= 1;
        self.ticks_dropped += 1;
        true
    }

    /// Free `n` bytes for the open block, evicting the oldest ticks of a ring.
    fn make_room(&mut self, n: usize) -> bool {
        while self.free() < n {
            if self.ring_ticks == 0 || !self.evict_oldest() {
                return false;
            }
        }
        true
    }

    /// The open tick's records do not fit: keep its header (and later its
    /// hashes) only. A log without a ring stores nothing after this tick.
    fn drop_records(&mut self) {
        if !self.cur_dropped {
            self.cur_dropped = true;
            self.ticks_truncated += 1;
        }
        self.cur_len = self.cur_len.min(TICK_HEADER);
        self.cur_records = 0;
        if self.ring_ticks == 0 {
            self.full = true;
        }
    }

    // ------------------------------------------------------------ ticks

    /// Begin tick `tick`. Tick numbers must increase (a rollback game records
    /// its confirmed ticks). Every record until [`SyncLog::end_tick`] belongs
    /// to it.
    pub fn begin_tick(&mut self, tick: u64) -> Result<(), SyncError> {
        if self.open {
            return Err(SyncError::TickOpen);
        }
        if let Some(previous) = self.began {
            if tick <= previous {
                return Err(SyncError::TickOrder { previous, tick });
            }
        }
        self.began = Some(tick);
        self.open = true;
        self.cur_tick = tick;
        self.cur_len = 0;
        self.cur_records = 0;
        self.cur_dropped = false;
        self.cur_stored = false;
        self.gen += 1;
        self.n_active = 0;
        self.ticks_begun += 1;
        if self.ring_ticks > 0 {
            while self.ticks >= u64::from(self.ring_ticks) {
                self.evict_oldest();
            }
        }
        if !self.full {
            if self.make_room(TICK_HEADER) {
                self.cur_stored = true;
                self.cur_len = TICK_HEADER;
            } else {
                self.full = true;
            }
        }
        Ok(())
    }

    /// Start a record: register the channel, count it, feed its header to
    /// the channel hash, and reserve storage. Returns the channel index and
    /// whether the data is stored.
    fn start(
        &mut self,
        channel: u32,
        entity: u64,
        kind: u16,
        len: usize,
    ) -> Result<(usize, bool), SyncError> {
        if !self.open {
            return Err(SyncError::NoTick);
        }
        let len32 = u32::try_from(len).map_err(|_| SyncError::BadLength)?;
        let ci = self.channel(channel)?;
        let gen = self.gen;
        let c = &mut self.channels[ci];
        if c.gen != gen {
            c.gen = gen;
            c.hash = FNV_OFFSET;
            c.count = 0;
            self.active[self.n_active] = ci as u16;
            self.n_active += 1;
        }
        let mut h = c.hash;
        h = fnv1a(h, &entity.to_le_bytes());
        h = fnv1a(h, &kind.to_le_bytes());
        h = fnv1a(h, &len32.to_le_bytes());
        c.hash = h;
        c.count = c.count.wrapping_add(1);

        let mut store = self.cur_stored && !self.cur_dropped && self.flags & FLAG_HASH_ONLY == 0;
        if store {
            if self.make_room(RECORD_HEADER + len) {
                let mut rh = [0u8; RECORD_HEADER];
                rh[0..4].copy_from_slice(&channel.to_le_bytes());
                rh[4..6].copy_from_slice(&kind.to_le_bytes());
                rh[8..16].copy_from_slice(&entity.to_le_bytes());
                rh[16..20].copy_from_slice(&len32.to_le_bytes());
                self.put(&rh);
                self.cur_records += 1;
            } else {
                self.drop_records();
                store = false;
            }
        }
        Ok((ci, store))
    }

    #[inline]
    fn data(&mut self, ci: usize, store: bool, bytes: &[u8]) {
        let c = &mut self.channels[ci];
        c.hash = fnv1a(c.hash, bytes);
        if store {
            self.put(bytes);
        }
    }

    fn canon(&self) -> bool {
        self.flags & FLAG_CANONICAL_NAN != 0
    }

    /// Record raw bytes for `entity` on `channel`, hashed and stored as given.
    pub fn record(&mut self, channel: u32, entity: u64, bytes: &[u8]) -> Result<(), SyncError> {
        let (ci, store) = self.start(channel, entity, KIND_BYTES, bytes.len())?;
        self.data(ci, store, bytes);
        Ok(())
    }

    /// Record `bytes` as a record of `kind` (a `KIND_*`), the elements
    /// already little-endian: what a binding that holds the value as bytes
    /// calls. Typed float kinds get the canonical NaN under
    /// [`FLAG_CANONICAL_NAN`]. The length must be a whole number of elements.
    pub fn record_kind(
        &mut self,
        channel: u32,
        entity: u64,
        kind: u16,
        bytes: &[u8],
    ) -> Result<(), SyncError> {
        let size = crate::element_size(kind);
        if !bytes.len().is_multiple_of(size) || kind > crate::KIND_AIHASH {
            return Err(SyncError::BadLength);
        }
        let (ci, store) = self.start(channel, entity, kind, bytes.len())?;
        let canon = self.canon();
        match kind {
            KIND_F32 if canon => {
                for e in bytes.chunks_exact(4) {
                    let v = u32::from_le_bytes([e[0], e[1], e[2], e[3]]);
                    self.data(ci, store, &canon_f32(v).to_le_bytes());
                }
            }
            KIND_F64 if canon => {
                for e in bytes.chunks_exact(8) {
                    let mut w = [0u8; 8];
                    w.copy_from_slice(e);
                    self.data(ci, store, &canon_f64(u64::from_le_bytes(w)).to_le_bytes());
                }
            }
            KIND_DECISION if canon => {
                for e in bytes.chunks_exact(20) {
                    let s = u32::from_le_bytes([e[16], e[17], e[18], e[19]]);
                    self.data(ci, store, &e[..16]);
                    self.data(ci, store, &canon_f32(s).to_le_bytes());
                }
            }
            _ => self.data(ci, store, bytes),
        }
        Ok(())
    }

    /// Record one `u32`.
    pub fn record_u32(&mut self, channel: u32, entity: u64, v: u32) -> Result<(), SyncError> {
        self.record_u32s(channel, entity, &[v])
    }

    /// Record one `u64`.
    pub fn record_u64(&mut self, channel: u32, entity: u64, v: u64) -> Result<(), SyncError> {
        self.record_u64s(channel, entity, &[v])
    }

    /// Record one `f32` (by its bits).
    pub fn record_f32(&mut self, channel: u32, entity: u64, v: f32) -> Result<(), SyncError> {
        self.record_f32s(channel, entity, &[v])
    }

    /// Record one `f64` (by its bits).
    pub fn record_f64(&mut self, channel: u32, entity: u64, v: f64) -> Result<(), SyncError> {
        self.record_f64s(channel, entity, &[v])
    }

    /// Record `u32`s as one record (a whole state row, say).
    pub fn record_u32s(&mut self, channel: u32, entity: u64, v: &[u32]) -> Result<(), SyncError> {
        let (ci, store) = self.start(channel, entity, KIND_U32, v.len() * 4)?;
        for x in v {
            self.data(ci, store, &x.to_le_bytes());
        }
        Ok(())
    }

    /// Record `u64`s as one record.
    pub fn record_u64s(&mut self, channel: u32, entity: u64, v: &[u64]) -> Result<(), SyncError> {
        let (ci, store) = self.start(channel, entity, KIND_U64, v.len() * 8)?;
        for x in v {
            self.data(ci, store, &x.to_le_bytes());
        }
        Ok(())
    }

    /// Record `i32`s as one record.
    pub fn record_i32s(&mut self, channel: u32, entity: u64, v: &[i32]) -> Result<(), SyncError> {
        let (ci, store) = self.start(channel, entity, KIND_I32, v.len() * 4)?;
        for x in v {
            self.data(ci, store, &x.to_le_bytes());
        }
        Ok(())
    }

    /// Record `i64`s as one record.
    pub fn record_i64s(&mut self, channel: u32, entity: u64, v: &[i64]) -> Result<(), SyncError> {
        let (ci, store) = self.start(channel, entity, KIND_I64, v.len() * 8)?;
        for x in v {
            self.data(ci, store, &x.to_le_bytes());
        }
        Ok(())
    }

    /// Record `f32`s (a position, a velocity) as one record, by their bits.
    pub fn record_f32s(&mut self, channel: u32, entity: u64, v: &[f32]) -> Result<(), SyncError> {
        let (ci, store) = self.start(channel, entity, KIND_F32, v.len() * 4)?;
        let canon = self.canon();
        for x in v {
            let b = if canon {
                canon_f32(x.to_bits())
            } else {
                x.to_bits()
            };
            self.data(ci, store, &b.to_le_bytes());
        }
        Ok(())
    }

    /// Record `f64`s as one record, by their bits.
    pub fn record_f64s(&mut self, channel: u32, entity: u64, v: &[f64]) -> Result<(), SyncError> {
        let (ci, store) = self.start(channel, entity, KIND_F64, v.len() * 8)?;
        let canon = self.canon();
        for x in v {
            let b = if canon {
                canon_f64(x.to_bits())
            } else {
                x.to_bits()
            };
            self.data(ci, store, &b.to_le_bytes());
        }
        Ok(())
    }

    /// End the open tick: its hash (EKIT-SYNCHASH v1), to compare with the
    /// peers. The tick is stored (if it fits) for a file written later.
    pub fn end_tick(&mut self) -> Result<u64, SyncError> {
        if !self.open {
            return Err(SyncError::NoTick);
        }
        // Channels by ascending id: the order of first use may differ
        // between machines that record the same values.
        let n = self.n_active;
        for i in 1..n {
            let mut j = i;
            while j > 0
                && self.channels[usize::from(self.active[j - 1])].id
                    > self.channels[usize::from(self.active[j])].id
            {
                self.active.swap(j - 1, j);
                j -= 1;
            }
        }
        let mut h = fnv1a(FNV_OFFSET, &self.cur_tick.to_le_bytes());
        self.ended_gen = self.gen;
        for i in 0..n {
            let c = &mut self.channels[usize::from(self.active[i])];
            h = fnv1a(h, &c.id.to_le_bytes());
            h = fnv1a(h, &c.count.to_le_bytes());
            h = fnv1a(h, &c.hash.to_le_bytes());
            c.last_hash = c.hash;
            c.last_count = c.count;
            c.last_gen = self.gen;
        }

        if self.cur_stored {
            let need = n * SUMMARY;
            if !self.make_room(need) {
                self.drop_records();
                if !self.make_room(need) {
                    self.cur_stored = false;
                    self.cur_len = 0;
                    self.full |= self.ring_ticks == 0;
                }
            }
        }
        if self.cur_stored {
            let records_bytes = self.cur_len - TICK_HEADER;
            for i in 0..n {
                let c = self.channels[usize::from(self.active[i])];
                let mut s = [0u8; SUMMARY];
                s[0..4].copy_from_slice(&c.id.to_le_bytes());
                s[4..8].copy_from_slice(&c.count.to_le_bytes());
                s[8..16].copy_from_slice(&c.hash.to_le_bytes());
                self.put(&s);
            }
            let mut th = [0u8; TICK_HEADER];
            th[0..8].copy_from_slice(&self.cur_tick.to_le_bytes());
            th[8..16].copy_from_slice(&h.to_le_bytes());
            let flags = if self.cur_dropped {
                TICK_RECORDS_DROPPED
            } else {
                0
            };
            th[16..20].copy_from_slice(&flags.to_le_bytes());
            th[20..24].copy_from_slice(&(n as u32).to_le_bytes());
            th[24..28].copy_from_slice(&self.cur_records.to_le_bytes());
            th[28..32].copy_from_slice(&(records_bytes as u32).to_le_bytes());
            let start = self.head();
            self.write_at(start, &th);
            self.used += self.cur_len;
            self.ticks += 1;
        } else {
            self.ticks_dropped += 1;
        }
        self.cur_len = 0;
        self.cur_stored = false;
        self.open = false;
        self.last_hash = h;
        Ok(h)
    }

    /// The hash the last [`SyncLog::end_tick`] returned (0 before the first).
    pub fn last_tick_hash(&self) -> u64 {
        self.last_hash
    }

    /// Channel `id`'s hash and record count in the last ended tick, `None`
    /// when it recorded nothing in that tick.
    pub fn channel_hash(&self, id: u32) -> Option<(u64, u32)> {
        let c = &self.channels[self.find(id)?];
        (self.ended_gen != 0 && c.last_gen == self.ended_gen).then_some((c.last_hash, c.last_count))
    }

    /// Counters.
    pub fn stats(&self) -> SyncStats {
        SyncStats {
            ticks_begun: self.ticks_begun,
            ticks_stored: self.ticks,
            ticks_dropped: self.ticks_dropped,
            ticks_truncated: self.ticks_truncated,
            bytes_used: self.used as u64,
            capacity_bytes: self.cap() as u64,
            channels: self.n_channels as u32,
            tick_open: u32::from(self.open),
        }
    }

    /// Forget every stored tick and counter (channel names stay). The next
    /// tick may have any number.
    pub fn clear(&mut self) {
        self.tail = 0;
        self.used = 0;
        self.ticks = 0;
        self.open = false;
        self.cur_len = 0;
        self.cur_stored = false;
        self.full = false;
        self.began = None;
        self.ended_gen = 0;
        self.last_hash = 0;
        self.ticks_begun = 0;
        self.ticks_dropped = 0;
        self.ticks_truncated = 0;
    }

    // ------------------------------------------------------------ files

    /// Bytes of the `.ekitsync` file [`SyncLog::write`] writes now.
    pub fn encoded_len(&self) -> usize {
        let info = if self.described() { 8 } else { 0 };
        let names: usize = self.channels[..self.n_channels]
            .iter()
            .map(|c| {
                8 + usize::from(c.name_len)
                    + if info > 0 {
                        info + usize::from(c.fields_len)
                    } else {
                        0
                    }
            })
            .sum();
        FILE_HEADER + names + self.used + TRAILER
    }

    /// Write the `.ekitsync` file (every ended tick in storage; an open tick
    /// is not included) into `out`; returns its length. Allocates nothing.
    pub fn write(&self, out: &mut [u8]) -> Result<usize, SyncError> {
        let needed = self.encoded_len();
        if out.len() < needed {
            return Err(SyncError::BufferTooSmall { needed });
        }
        let out = &mut out[..needed];
        out[0..8].copy_from_slice(&MAGIC);
        let described = self.described();
        let version = if described {
            FORMAT_VERSION_DESCRIBED
        } else {
            FORMAT_VERSION
        };
        out[8..12].copy_from_slice(&version.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out[16..20].copy_from_slice(&self.ring_ticks.to_le_bytes());
        out[20..24].copy_from_slice(&(self.n_channels as u32).to_le_bytes());
        out[24..28].copy_from_slice(&(self.ticks as u32).to_le_bytes());
        out[28..32].copy_from_slice(&0u32.to_le_bytes());
        out[32..40].copy_from_slice(&self.ticks_dropped.to_le_bytes());
        out[40..48].copy_from_slice(&self.ticks_truncated.to_le_bytes());
        let mut p = FILE_HEADER;
        // Channels by ascending id, without sorting into new memory.
        let mut prev: Option<u32> = None;
        for _ in 0..self.n_channels {
            let next = self.channels[..self.n_channels]
                .iter()
                .filter(|c| prev.is_none_or(|p| c.id > p))
                .min_by_key(|c| c.id)
                .expect("one channel per pass");
            prev = Some(next.id);
            let nl = usize::from(next.name_len);
            out[p..p + 4].copy_from_slice(&next.id.to_le_bytes());
            out[p + 4..p + 8].copy_from_slice(&(nl as u32).to_le_bytes());
            out[p + 8..p + 8 + nl].copy_from_slice(&next.name[..nl]);
            p += 8 + nl;
            if described {
                let fl = usize::from(next.fields_len);
                out[p..p + 4].copy_from_slice(&u32::from(next.role).to_le_bytes());
                out[p + 4..p + 8].copy_from_slice(&(fl as u32).to_le_bytes());
                out[p + 8..p + 8 + fl].copy_from_slice(&next.fields[..fl]);
                p += 8 + fl;
            }
        }
        self.read_at(self.tail, &mut out[p..p + self.used]);
        p += self.used;
        let sum = fnv1a(FNV_OFFSET, &out[..p]);
        out[p..p + TRAILER].copy_from_slice(&sum.to_le_bytes());
        Ok(needed)
    }

    /// The `.ekitsync` file as a new vector.
    pub fn to_vec(&self) -> Vec<u8> {
        let mut v = vec![0u8; self.encoded_len()];
        let n = self.write(&mut v).expect("sized by encoded_len");
        v.truncate(n);
        v
    }
}

/// The canonical f32 NaN for any NaN; other values unchanged.
pub(crate) fn canon_f32(bits: u32) -> u32 {
    if f32::from_bits(bits).is_nan() {
        0x7fc0_0000
    } else {
        bits
    }
}

/// The canonical f64 NaN for any NaN; other values unchanged.
pub(crate) fn canon_f64(bits: u64) -> u64 {
    if f64::from_bits(bits).is_nan() {
        0x7ff8_0000_0000_0000
    } else {
        bits
    }
}
