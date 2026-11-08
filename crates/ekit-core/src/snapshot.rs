//! Rollback snapshots: everything a re-think depends on, in a caller-owned
//! buffer, written and read without allocating.
//!
//! A rollback netcode game keeps the last few frames' state, and on a late
//! input rewinds and re-simulates. The AI state it has to rewind is what a
//! think call carries from one tick to the next: the life table (goals,
//! plans, event memory, planner state), the perception memory table and
//! the thinker's last checked tick ([`crate::ThinkArgs::checked`]). The
//! NPCs' own clocks (`last_verb_id`, `verb_age_pulses`, mode state) live in
//! the game's rows and roll back with them. The thinker's other buffers are
//! per-call scratch: nothing of them reaches the next call.
//!
//! # Format (version 1, little-endian)
//!
//! ```text
//! magic "EKSNAP01" (8 bytes)
//! u32 version (1), u32 parts (1 thinker | 2 life | 4 memory),
//! u32 total length in bytes, u32 reserved (0)
//! thinker: u32 has_tick (0/1), u32 reserved (0), u64 tick
//! life:    u32 residents, u32 words per resident (LIFE_ROW_WORDS),
//!          then each resident's LifeTable::row_words
//! memory:  u32 rows, u32 words per row, u32 config words, the
//!          MemoryConfig as words, then each row's state words
//! u64 FNV-1a 64 of every byte before it
//! ```
//!
//! Only the parts given are present. [`restore`] takes the same parts as
//! the snapshot, of the same sizes (and memory tuning), checks the whole
//! buffer first and changes nothing when it refuses.

use crate::error::{CoreError, Result};
use crate::life::{LifeTable, LIFE_ROW_WORDS};
use crate::perception::{self, MemoryTable};
use crate::thinker::CpuThinker;

/// First bytes of every snapshot.
pub const SNAPSHOT_MAGIC: [u8; 8] = *b"EKSNAP01";
/// The format [`snapshot`] writes.
pub const SNAPSHOT_VERSION: u32 = 1;
/// `parts` bit: the thinker's last tick.
pub const SNAPSHOT_THINKER: u32 = 1;
/// `parts` bit: the life table.
pub const SNAPSHOT_LIFE: u32 = 2;
/// `parts` bit: the perception memory table.
pub const SNAPSHOT_MEMORY: u32 = 4;

const HEADER: usize = 24;
const THINKER: usize = 16;
const TRAILER: usize = 8;
const ROW_WORDS: usize = perception::ROW_WORDS;
const CONFIG_WORDS: usize = perception::CONFIG_WORDS;

fn bad(msg: &'static str) -> CoreError {
    CoreError::InvalidInput(msg)
}

/// Bytes [`snapshot`] writes for these parts.
pub fn snapshot_size(
    thinker: Option<&CpuThinker>,
    life: Option<&LifeTable>,
    memory: Option<&MemoryTable>,
) -> usize {
    HEADER
        + thinker.map_or(0, |_| THINKER)
        + life.map_or(0, |l| 8 + l.max_residents() as usize * LIFE_ROW_WORDS * 4)
        + memory.map_or(0, |m| {
            12 + (CONFIG_WORDS + m.rows() as usize * ROW_WORDS) * 4
        })
        + TRAILER
}

fn fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct Writer<'a> {
    buf: &'a mut [u8],
    at: usize,
}

impl Writer<'_> {
    fn bytes(&mut self, b: &[u8]) {
        self.buf[self.at..self.at + b.len()].copy_from_slice(b);
        self.at += b.len();
    }
    fn u32(&mut self, v: u32) {
        self.bytes(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes(&v.to_le_bytes());
    }
}

/// Write the given parts into `buf` (at least [`snapshot_size`] bytes);
/// returns the bytes written. At least one part. Allocates nothing.
pub fn snapshot(
    thinker: Option<&CpuThinker>,
    life: Option<&LifeTable>,
    memory: Option<&MemoryTable>,
    buf: &mut [u8],
) -> Result<usize> {
    if thinker.is_none() && life.is_none() && memory.is_none() {
        return Err(CoreError::InvalidInput(
            "a snapshot needs at least one part",
        ));
    }
    let n = snapshot_size(thinker, life, memory);
    if buf.len() < n {
        return Err(CoreError::CapacityExceeded(
            "snapshot buffer is smaller than snapshot_size",
        ));
    }
    let len =
        u32::try_from(n).map_err(|_| CoreError::CapacityExceeded("snapshot larger than 4 GiB"))?;
    let parts = thinker.map_or(0, |_| SNAPSHOT_THINKER)
        | life.map_or(0, |_| SNAPSHOT_LIFE)
        | memory.map_or(0, |_| SNAPSHOT_MEMORY);
    let mut w = Writer { buf, at: 0 };
    w.bytes(&SNAPSHOT_MAGIC);
    w.u32(SNAPSHOT_VERSION);
    w.u32(parts);
    w.u32(len);
    w.u32(0);
    if let Some(t) = thinker {
        let tick = t.last_tick();
        w.u32(u32::from(tick.is_some()));
        w.u32(0);
        w.u64(tick.unwrap_or(0));
    }
    if let Some(l) = life {
        w.u32(l.max_residents());
        w.u32(LIFE_ROW_WORDS as u32);
        for r in 0..l.max_residents() {
            for x in l.row_words(r)? {
                w.u32(x);
            }
        }
    }
    if let Some(m) = memory {
        w.u32(m.rows());
        w.u32(ROW_WORDS as u32);
        w.u32(CONFIG_WORDS as u32);
        for &x in perception::words_of(m.config()) {
            w.u32(x);
        }
        for r in 0..m.rows() as usize {
            for &x in m.row_state(r) {
                w.u32(x);
            }
        }
    }
    let sum = fnv(&w.buf[..w.at]);
    w.u64(sum);
    debug_assert_eq!(w.at, n);
    Ok(n)
}

struct Reader<'a> {
    buf: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn u32(&mut self) -> u32 {
        let v = u32::from_le_bytes(self.buf[self.at..self.at + 4].try_into().unwrap_or([0; 4]));
        self.at += 4;
        v
    }
    fn u64(&mut self) -> u64 {
        let lo = u64::from(self.u32());
        lo | u64::from(self.u32()) << 32
    }
    /// The next `N` words.
    fn words<const N: usize>(&mut self) -> [u32; N] {
        let mut out = [0u32; N];
        for x in &mut out {
            *x = self.u32();
        }
        out
    }
}

/// Put the parts back from a [`snapshot`] of the same parts. The whole
/// buffer is checked (magic, version, length, checksum, sizes, the memory
/// tuning, every row's words) before anything changes; on an error nothing
/// has. Allocates nothing.
pub fn restore(
    mut thinker: Option<&mut CpuThinker>,
    mut life: Option<&mut LifeTable>,
    mut memory: Option<&mut MemoryTable>,
    buf: &[u8],
) -> Result<()> {
    let want = snapshot_size(thinker.as_deref(), life.as_deref(), memory.as_deref());
    if buf.len() < HEADER + TRAILER || buf[..8] != SNAPSHOT_MAGIC {
        return Err(bad("not a snapshot"));
    }
    let mut r = Reader { buf, at: 8 };
    if r.u32() != SNAPSHOT_VERSION {
        return Err(bad("snapshot version this library does not read"));
    }
    let parts = r.u32();
    let len = r.u32() as usize;
    if r.u32() != 0 {
        return Err(bad("snapshot reserved word is set"));
    }
    let given = thinker.as_ref().map_or(0, |_| SNAPSHOT_THINKER)
        | life.as_ref().map_or(0, |_| SNAPSHOT_LIFE)
        | memory.as_ref().map_or(0, |_| SNAPSHOT_MEMORY);
    if parts != given {
        return Err(bad("snapshot holds other parts than the ones given"));
    }
    if len != want || buf.len() < len {
        return Err(bad("snapshot size does not match the tables given"));
    }
    let body = len - TRAILER;
    let sum = u64::from_le_bytes(buf[body..len].try_into().unwrap_or([0; 8]));
    if fnv(&buf[..body]) != sum {
        return Err(bad("snapshot checksum does not match (corrupt)"));
    }
    // Pass 1 checks, pass 2 applies.
    for apply in [false, true] {
        let mut r = Reader {
            buf: &buf[..body],
            at: HEADER,
        };
        if let Some(t) = thinker.as_deref_mut() {
            let has = r.u32();
            let reserved = r.u32();
            let tick = r.u64();
            if has > 1 || reserved != 0 || (has == 0 && tick != 0) {
                return Err(bad("snapshot thinker part is malformed"));
            }
            if apply {
                t.set_last_tick((has == 1).then_some(tick));
            }
        }
        if let Some(l) = life.as_deref_mut() {
            if r.u32() != l.max_residents() || r.u32() != LIFE_ROW_WORDS as u32 {
                return Err(bad("snapshot life table has another size"));
            }
            for res in 0..l.max_residents() {
                let w = r.words::<LIFE_ROW_WORDS>();
                if apply {
                    l.set_row_words(res, &w)?;
                } else {
                    LifeTable::check_row_words(&w)?;
                }
            }
        }
        if let Some(m) = memory.as_deref_mut() {
            if r.u32() != m.rows() || r.u32() != ROW_WORDS as u32 || r.u32() != CONFIG_WORDS as u32
            {
                return Err(bad("snapshot memory table has another size"));
            }
            let cfg = r.words::<CONFIG_WORDS>();
            if cfg[..] != *perception::words_of(m.config()) {
                return Err(bad("snapshot memory table has another tuning"));
            }
            for row in 0..m.rows() as usize {
                let w = r.words::<ROW_WORDS>();
                let state = perception::check_row_words(&w)?;
                if apply {
                    m.set_row_state(row, state);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// spec/snapshot-v1.md states these numbers; keep the two in step.
    #[test]
    fn the_spec_numbers_are_the_code_numbers() {
        assert_eq!((HEADER, THINKER, TRAILER), (24, 16, 8));
        let spec = include_str!("../../../spec/snapshot-v1.md");
        let l = LIFE_ROW_WORDS;
        let (m, c) = (ROW_WORDS, CONFIG_WORDS);
        for want in [
            format!("`LIFE_ROW_WORDS` ({l}) words"),
            format!("words per resident ({l})"),
            format!("residents x {l} u32"),
            format!("`EktMemoryConfig` ({c} words)"),
            format!("perception memory ({m} words"),
            format!("words per row ({m})"),
            format!("config words ({c})"),
            format!("{c} u32 config, rows x {m} u32"),
        ] {
            assert!(spec.contains(&want), "spec/snapshot-v1.md lacks {want:?}");
        }
    }
}
