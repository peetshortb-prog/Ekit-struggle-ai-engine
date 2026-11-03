//! Replay log (build-order step 8): the bug-report path.
//!
//! A [`ReplayLog`] records every CPU decision call of one brain + adapter
//! pair (the game's `state_version`, raw rows, candidates, the decisions
//! before and after, and the report) into a ring of bytes sized at creation.
//! Recording copies plain data and allocates nothing; when the ring is full
//! the oldest records go, so the log always holds the latest calls. Off the
//! pulse, [`ReplayLog::write`] saves the ring with the brain and the adapter
//! into one self-contained file.
//!
//! [`replay_file`] opens such a file anywhere, re-decides every record with
//! the embedded pair on the deterministic CPU thinker, and compares bit for
//! bit. A mismatch names the record and the row. Same file, same ids: that is
//! what makes a bug report reproducible without the game. Learning never
//! happens here; a training log is a separate, out-of-band job.

use std::path::Path;

use crate::brain::Brain;
use crate::brain::NO_ID;
use crate::error::{CoreError, Result};
use crate::modes::ModeState;
use crate::perception::{
    from_words, words_of, MemoryConfig, MemoryTable, NoiseEvent, PerceiveInput, PerceptionBinding,
    BINDING_WORDS, CONFIG_WORDS, INPUT_WORDS, NOISE_WORDS, ROW_WORDS,
};
use crate::routine::{OrderBoard, OrderSlot, RoutineRow};
use crate::thinker::{CpuThinker, Decision, NpcCandidates, ObservationAdapter, ThinkReport};

/// File magic: `UAEREPL1`.
pub const REPLAY_MAGIC: u64 = 0x314c_5045_5245_4155;
/// Format version of the replay file. Version 2 added the decision-math
/// version ([`crate::dmath::DECISION_MATH_VERSION`]) after the format
/// version; version 1 files are still read, as math version 1. Version 3
/// records the ABI 10 candidate fields (`verb_age_pulses`, `prev_verb_id`);
/// older files read them as `0` and `NO_ID`. Version 4 (ABI 11) stores
/// 32 target slots and 64 legal verbs per row; older files (8 and 16) are
/// widened on read, the new slots empty. Version 5 (ABI 12) adds the
/// candidates' reserved words (always 0); format 4 rows read without them.
/// Version 6 (brain modes) may store each row's [`ModeState`] after the
/// decisions (a record written by [`ReplayLog::record_modes`]); the mode a
/// row was in is already in its candidates (`mode_id`, `mode_age_pulses`,
/// once reserved words), so a format-5 file reads as format 6 without
/// recorded modes. Version 7 (perception and memory) may hold perception
/// records ([`crate::MemoryTable::perceive_recorded`]) before a decision
/// call; a log without any is still written as format 6.
///
/// Version 9 (routines, brain format 16) adds records written by
/// [`ReplayLog::record_routine`]: the call's pulse, every row's
/// [`RoutineRow`] before and after, the order board before the call and
/// each row's mode. Only a log holding such a record is written as format
/// 9. (Format 8 is taken by life records.)
pub const REPLAY_FORMAT_VERSION: u32 = 7;
/// Format written when the log holds a routine record.
pub const REPLAY_FORMAT_ROUTINE: u32 = 9;
/// Largest ring a log may be given (1 GiB).
pub const MAX_REPLAY_BYTES: usize = 1 << 30;

/// `u32` words of one [`NpcCandidates`] / [`Decision`] / [`ThinkReport`].
const CAND_WORDS: usize = std::mem::size_of::<NpcCandidates>() / 4;
/// Candidate words of format 1 and 2 files (8 targets, 16 legal verbs, no
/// verb clock) and of format 3 files (the same plus the clock).
const CAND_WORDS_V2: usize = 91;
const CAND_WORDS_V3: usize = 93;
/// Candidate words of format 4 files: today's struct without `reserved`.
const CAND_WORDS_V4: usize = CAND_WORDS - 4;
const DEC_WORDS: usize = std::mem::size_of::<Decision>() / 4;
/// Words of the recorded [`ThinkReport`]: its fields before `reserved_tail`
/// (which is always 0 and not stored).
const REPORT_WORDS: usize = 10;
const _: () = assert!(std::mem::offset_of!(ThinkReport, reserved_tail) == REPORT_WORDS * 4);
/// Record header words: marker, rows, row_stride, raw_len, state_version (2).
const HEAD_WORDS: usize = 6;
const RECORD_MARKER: u32 = 0x5245_4344; // "RECD"
/// A record that also stores each row's [`ModeState`] (format 6).
const RECORD_MARKER_MODES: u32 = 0x5245_434d; // "RECM"
/// Words of one recorded [`ModeState`]: its fields before `reserved_tail`.
const MODE_WORDS: usize = 4;
/// A perception record (format 7): one perceive call's inputs and the
/// memory of its rows before it, for the decision call that follows.
const RECORD_MARKER_PERCEPTION: u32 = 0x5245_4350; // "RECP"
/// Perception record header words: marker, inputs, noises, first_row.
const PHEAD_WORDS: usize = 4;

/// Words of a perception record of `inputs` inputs and `noises` noises.
fn perception_words(inputs: usize, noises: usize) -> usize {
    PHEAD_WORDS
        + CONFIG_WORDS
        + BINDING_WORDS
        + inputs * (ROW_WORDS + INPUT_WORDS)
        + noises * NOISE_WORDS
}

/// A routine record (format 9): pulse, board, routine rows and modes.
const RECORD_MARKER_ROUTINE: u32 = 0x5245_4352; // "RECR"
/// Extra header words of a routine record: pulse (2), board groups.
const ROUTINE_HEAD_WORDS: usize = 3;
/// Words of one [`RoutineRow`].
const RROW_WORDS: usize = std::mem::size_of::<RoutineRow>() / 4;
/// Words of one [`OrderSlot`].
const SLOT_WORDS: usize = std::mem::size_of::<OrderSlot>() / 4;
const _: () = assert!(RROW_WORDS == 20 && SLOT_WORDS == 8);

/// Words of a record from its header words: marker, rows (word 1),
/// raw_len (word 3) and, for a routine record, the board's group count
/// (word 8). A perception record passes its inputs and noises (words 1
/// and 2) as `rows` and `raw_len`.
fn record_len(marker: u32, rows: usize, raw_len: usize, groups: usize, cw: usize) -> usize {
    let per_row = cw + 2 * DEC_WORDS;
    match marker {
        RECORD_MARKER_PERCEPTION => perception_words(rows, raw_len),
        RECORD_MARKER_MODES => HEAD_WORDS + raw_len + rows * (per_row + MODE_WORDS) + REPORT_WORDS,
        RECORD_MARKER_ROUTINE => {
            HEAD_WORDS
                + ROUTINE_HEAD_WORDS
                + raw_len
                + rows * (per_row + MODE_WORDS + 2 * RROW_WORDS)
                + groups * SLOT_WORDS
                + REPORT_WORDS
        }
        _ => HEAD_WORDS + raw_len + rows * per_row + REPORT_WORDS,
    }
}

fn rrow_words(r: &RoutineRow) -> &[u32] {
    // SAFETY: `RoutineRow` is `#[repr(C)]` of 4-byte `f32`/`u32` fields only
    // (no padding), so its bytes are valid `u32`s, 4-aligned.
    unsafe { std::slice::from_raw_parts((r as *const RoutineRow).cast::<u32>(), RROW_WORDS) }
}

fn rrow_from_words(w: &[u32]) -> RoutineRow {
    let mut r = RoutineRow::default();
    // SAFETY: as `rrow_words`, writing every word; any bits are valid.
    unsafe {
        std::ptr::copy_nonoverlapping(
            w[..RROW_WORDS].as_ptr(),
            (&mut r as *mut RoutineRow).cast::<u32>(),
            RROW_WORDS,
        );
    }
    r
}

fn slot_words(s: &OrderSlot) -> [u32; SLOT_WORDS] {
    [
        s.order_code,
        s.priority,
        s.issuer,
        s.reserved,
        s.issued_pulse as u32,
        (s.issued_pulse >> 32) as u32,
        s.expires_pulse as u32,
        (s.expires_pulse >> 32) as u32,
    ]
}

fn slot_from_words(w: &[u32]) -> OrderSlot {
    OrderSlot {
        order_code: w[0],
        priority: w[1],
        issuer: w[2],
        reserved: w[3],
        issued_pulse: u64::from(w[4]) | (u64::from(w[5]) << 32),
        expires_pulse: u64::from(w[6]) | (u64::from(w[7]) << 32),
    }
}

/// What a routine record adds: pulse, rows before and after, board before.
type RoutineIn<'a> = (u64, &'a [RoutineRow], &'a [RoutineRow], &'a [OrderSlot]);

/// The routine part of a recorded call (format 9).
#[derive(Clone, Debug)]
pub struct RoutineRecord {
    /// The call's pulse.
    pub pulse: u64,
    /// The order board when the call started (empty: the call had none).
    pub board: Vec<OrderSlot>,
    /// Every row's routine state as sent.
    pub rows_in: Vec<RoutineRow>,
    /// Every row's routine state after the call.
    pub rows_out: Vec<RoutineRow>,
}

/// Fixed ring of recorded decision calls for one brain + adapter pair.
#[derive(Clone, Debug)]
pub struct ReplayLog {
    brain: Vec<u8>,
    adapter: String,
    /// Ring storage, `capacity` words, allocated once.
    ring: Vec<u32>,
    /// Index of the oldest word.
    head: usize,
    /// Words in use.
    len: usize,
    records: u64,
    dropped: u64,
    /// Perception records held (they are not counted in `records`).
    perceptions: u64,
}

/// What [`replay_file`] found.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReplayReport {
    /// Records in the file.
    pub records: u32,
    /// Rows re-decided in total.
    pub rows: u32,
    /// Records whose decisions or report differ from the file.
    pub mismatched_records: u32,
    /// First differing record (`u32::MAX` if none).
    pub first_mismatch_record: u32,
    /// First differing row of that record (`u32::MAX` if none, or if the
    /// report differed).
    pub first_mismatch_row: u32,
    /// Records the log dropped before the file was written (ring full).
    pub dropped_before: u32,
    /// Wall-clock nanoseconds of the replay.
    pub wall_ns: u64,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

impl ReplayLog {
    /// A log for `brain` + `adapter` with a ring of `capacity_bytes`
    /// (at least one record of `max_rows` rows must fit).
    pub fn new(
        brain: &Brain,
        adapter: &ObservationAdapter,
        capacity_bytes: usize,
        max_rows: u32,
    ) -> Result<Self> {
        if capacity_bytes > MAX_REPLAY_BYTES {
            return Err(CoreError::CapacityExceeded("replay ring over 1 GiB"));
        }
        let words = capacity_bytes / 4;
        let need = record_words(max_rows as usize, adapter.num_fields() as usize);
        if words < need {
            return Err(CoreError::CapacityExceeded(
                "replay ring too small for one record of max_rows rows",
            ));
        }
        let mut ring = Vec::new();
        ring.try_reserve_exact(words)
            .map_err(|_| CoreError::CapacityExceeded("not enough memory for the replay ring"))?;
        ring.resize(words, 0);
        Ok(Self {
            brain: brain.to_bytes(),
            adapter: adapter.to_text(brain),
            ring,
            head: 0,
            len: 0,
            records: 0,
            dropped: 0,
            perceptions: 0,
        })
    }

    /// Records held now.
    pub fn records(&self) -> u64 {
        self.records
    }

    /// Records dropped because the ring was full.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Bytes in use.
    pub fn bytes_used(&self) -> usize {
        self.len * 4
    }

    /// Record one CPU decision call: its inputs (`raw` of `row_stride` floats
    /// per row, `candidates`, the `before` decisions the call started from)
    /// and its outputs (`after`, `report`). Drops the oldest records to make
    /// room; a call larger than the whole ring is refused. Allocates nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        state_version: u64,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        before: &[Decision],
        after: &[Decision],
        report: &ThinkReport,
    ) -> Result<()> {
        self.record_impl(
            state_version,
            raw,
            row_stride,
            candidates,
            before,
            after,
            report,
            None,
            None,
        )
    }

    /// [`Self::record`] plus each row's mode after the call
    /// ([`CpuThinker::row_modes`], one per row), so the replay checks the
    /// modes bit for bit too. Use it for a brain with modes.
    #[allow(clippy::too_many_arguments)]
    pub fn record_modes(
        &mut self,
        state_version: u64,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        before: &[Decision],
        after: &[Decision],
        report: &ThinkReport,
        modes: &[ModeState],
    ) -> Result<()> {
        if modes.len() != candidates.len() {
            return Err(CoreError::LengthMismatch {
                expected: candidates.len(),
                got: modes.len(),
            });
        }
        self.record_impl(
            state_version,
            raw,
            row_stride,
            candidates,
            before,
            after,
            report,
            Some(modes),
            None,
        )
    }

    /// Record one [`CpuThinker::think_batch_routine`] call: what
    /// [`Self::record_modes`] stores, plus the `pulse`, the order board as
    /// it was when the call started (`board_before`, every slot; empty for
    /// a call without a board) and every row's [`RoutineRow`] before
    /// (`rows_in`) and after (`rows_out`). The replay restores the board
    /// and re-decides decisions, modes and routine rows bit for bit.
    /// Writes the file as format 9.
    #[allow(clippy::too_many_arguments)]
    pub fn record_routine(
        &mut self,
        state_version: u64,
        pulse: u64,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        before: &[Decision],
        after: &[Decision],
        report: &ThinkReport,
        modes: &[ModeState],
        rows_in: &[RoutineRow],
        rows_out: &[RoutineRow],
        board_before: &[OrderSlot],
    ) -> Result<()> {
        let rows = candidates.len();
        for n in [modes.len(), rows_in.len(), rows_out.len()] {
            if n != rows {
                return Err(CoreError::LengthMismatch {
                    expected: rows,
                    got: n,
                });
            }
        }
        if board_before.len() > u32::MAX as usize {
            return Err(CoreError::InvalidShape("order board too large to record"));
        }
        self.record_impl(
            state_version,
            raw,
            row_stride,
            candidates,
            before,
            after,
            report,
            Some(modes),
            Some((pulse, rows_in, rows_out, board_before)),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_impl(
        &mut self,
        state_version: u64,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        before: &[Decision],
        after: &[Decision],
        report: &ThinkReport,
        modes: Option<&[ModeState]>,
        routine: Option<RoutineIn<'_>>,
    ) -> Result<()> {
        let rows = candidates.len();
        if before.len() != rows || after.len() != rows {
            return Err(CoreError::LengthMismatch {
                expected: rows,
                got: before.len().min(after.len()),
            });
        }
        if rows == 0 || rows > u32::MAX as usize || row_stride > u32::MAX as usize {
            return Err(CoreError::InvalidShape("replay record of 0 rows"));
        }
        let marker = match (modes.is_some(), routine.is_some()) {
            (_, true) => RECORD_MARKER_ROUTINE,
            (true, false) => RECORD_MARKER_MODES,
            _ => RECORD_MARKER,
        };
        let groups = routine.map_or(0, |r| r.3.len());
        let need = record_len(marker, rows, raw.len(), groups, CAND_WORDS);
        let cap = self.ring.len();
        if need > cap {
            return Err(CoreError::CapacityExceeded(
                "one decision call is larger than the replay ring",
            ));
        }
        while cap - self.len < need {
            self.drop_oldest();
        }
        let mut pos = (self.head + self.len) % cap;
        let mut put = |v: u32| {
            self.ring[pos] = v;
            pos = (pos + 1) % cap;
        };
        put(marker);
        put(rows as u32);
        put(row_stride as u32);
        put(raw.len() as u32);
        put(state_version as u32);
        put((state_version >> 32) as u32);
        if let Some((pulse, _, _, board)) = routine {
            put(pulse as u32);
            put((pulse >> 32) as u32);
            put(board.len() as u32);
        }
        for &f in raw {
            put(f.to_bits());
        }
        for c in candidates {
            for &w in cand_words(c) {
                put(w);
            }
        }
        for d in before.iter().chain(after) {
            for &w in dec_words(d) {
                put(w);
            }
        }
        for m in modes.unwrap_or(&[]) {
            put(m.mode_id);
            put(m.mode_age_pulses);
            put(m.from_mode_id);
            put(m.transition);
        }
        if let Some((_, rows_in, rows_out, board)) = routine {
            for r in rows_in.iter().chain(rows_out) {
                for &w in rrow_words(r) {
                    put(w);
                }
            }
            for sl in board {
                for w in slot_words(sl) {
                    put(w);
                }
            }
        }
        for &w in report_words(report) {
            put(w);
        }
        self.len += need;
        self.records += 1;
        Ok(())
    }

    /// Store one perceive call (see [`MemoryTable::perceive_recorded`],
    /// which has checked the inputs). Allocates nothing.
    pub(crate) fn record_perception(
        &mut self,
        memory: &MemoryTable,
        binding: &PerceptionBinding,
        first_row: u32,
        inputs: &[PerceiveInput],
        noises: &[NoiseEvent],
    ) -> Result<()> {
        if inputs.len() > u32::MAX as usize || noises.len() > u32::MAX as usize {
            return Err(CoreError::InvalidShape("perception record too large"));
        }
        let need = perception_words(inputs.len(), noises.len());
        let cap = self.ring.len();
        if need > cap {
            return Err(CoreError::CapacityExceeded(
                "one perceive call is larger than the replay ring",
            ));
        }
        while cap - self.len < need {
            self.drop_oldest();
        }
        let mut pos = (self.head + self.len) % cap;
        let mut put = |v: u32| {
            self.ring[pos] = v;
            pos = (pos + 1) % cap;
        };
        put(RECORD_MARKER_PERCEPTION);
        put(inputs.len() as u32);
        put(noises.len() as u32);
        put(first_row);
        words_of(memory.config()).iter().for_each(|&w| put(w));
        words_of(binding).iter().for_each(|&w| put(w));
        for inp in inputs {
            memory.row_words(inp.row)?.iter().for_each(|&w| put(w));
            words_of(inp).iter().for_each(|&w| put(w));
        }
        for ev in noises {
            words_of(ev).iter().for_each(|&w| put(w));
        }
        self.len += need;
        self.perceptions += 1;
        Ok(())
    }

    fn drop_oldest(&mut self) {
        let cap = self.ring.len();
        if self.ring[self.head] == RECORD_MARKER_PERCEPTION {
            let n = perception_words(
                self.ring[(self.head + 1) % cap] as usize,
                self.ring[(self.head + 2) % cap] as usize,
            );
            self.head = (self.head + n) % cap;
            self.len -= n;
            self.perceptions -= 1;
            return;
        }
        let n = self.len_at(self.head);
        self.head = (self.head + n) % cap;
        self.len -= n;
        self.records -= 1;
        self.dropped += 1;
    }

    /// Words of the record starting at ring index `at`.
    fn len_at(&self, at: usize) -> usize {
        let cap = self.ring.len();
        let w = |i: usize| self.ring[(at + i) % cap] as usize;
        let m = w(0) as u32;
        if m == RECORD_MARKER_PERCEPTION {
            return record_len(m, w(1), w(2), 0, CAND_WORDS);
        }
        record_len(m, w(1), w(3), w(8), CAND_WORDS)
    }

    /// Does the ring hold a routine record?
    fn has_routine(&self) -> bool {
        let mut p = 0;
        while p < self.len {
            let at = (self.head + p) % self.ring.len();
            if self.ring[at] == RECORD_MARKER_ROUTINE {
                return true;
            }
            p += self.len_at(at);
        }
        false
    }

    /// The whole log as one file: brain bytes, adapter text, then the records
    /// oldest first. Call it off the pulse; it allocates the file image.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 + self.brain.len() + self.adapter.len() + self.len * 4);
        out.extend_from_slice(&REPLAY_MAGIC.to_le_bytes());
        // Format 7 only when it holds perception records: older readers
        // still read every other log.
        let version = if self.has_routine() {
            REPLAY_FORMAT_ROUTINE
        } else if self.perceptions > 0 {
            REPLAY_FORMAT_VERSION
        } else {
            6
        };
        out.extend_from_slice(&version.to_le_bytes());
        out.extend_from_slice(&crate::dmath::DECISION_MATH_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.brain.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.adapter.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.records as u32).to_le_bytes());
        out.extend_from_slice(&(self.dropped.min(u64::from(u32::MAX)) as u32).to_le_bytes());
        out.extend_from_slice(&(self.len as u32).to_le_bytes());
        out.extend_from_slice(&self.brain);
        out.extend_from_slice(self.adapter.as_bytes());
        let cap = self.ring.len();
        for i in 0..self.len {
            out.extend_from_slice(&self.ring[(self.head + i) % cap].to_le_bytes());
        }
        out
    }

    /// Write [`Self::to_bytes`] to `path`.
    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_bytes())
            .map_err(|e| CoreError::Replay(format!("replay write {}: {e}", path.display())))
    }
}

/// Words one record of `rows` rows with `stride` raw floats per row takes.
fn record_words(rows: usize, stride: usize) -> usize {
    HEAD_WORDS + rows * stride + rows * (CAND_WORDS + 2 * DEC_WORDS) + REPORT_WORDS
}

fn cand_words(c: &NpcCandidates) -> &[u32] {
    // SAFETY: `NpcCandidates` is `#[repr(C)]` of `u32`/`f32` fields and
    // arrays only (no padding: every field is 4 bytes wide), so its bytes are
    // valid `u32`s and the reference is 4-aligned.
    unsafe { std::slice::from_raw_parts((c as *const NpcCandidates).cast::<u32>(), CAND_WORDS) }
}

fn dec_words(d: &Decision) -> &[u32] {
    // SAFETY: as `cand_words`; `Decision` is four `u32` and one `f32`.
    unsafe { std::slice::from_raw_parts((d as *const Decision).cast::<u32>(), DEC_WORDS) }
}

fn report_words(r: &ThinkReport) -> &[u32] {
    // SAFETY: `ThinkReport` is `#[repr(C)]`: six `u32` then two `u64` at an
    // 8-aligned offset, no padding, then the reserved tail; reading its first
    // `REPORT_WORDS` words as `u32` is sound.
    unsafe { std::slice::from_raw_parts((r as *const ThinkReport).cast::<u32>(), REPORT_WORDS) }
}

/// Candidates from one row of `n` words: `CAND_WORDS` (this format), or
/// `CAND_WORDS_V2` / `CAND_WORDS_V3` for an older file, widened field by
/// field (8 target slots of 32, 16 legal verbs of 64; the rest empty).
fn cand_from_words(w: &[u32], n: usize) -> NpcCandidates {
    let mut c = NpcCandidates::default();
    if n == CAND_WORDS {
        // SAFETY: as `cand_words`, writing every word of the struct from
        // `w`; any bit pattern is a valid value.
        unsafe {
            std::ptr::copy_nonoverlapping(
                w[..CAND_WORDS].as_ptr(),
                (&mut c as *mut NpcCandidates).cast::<u32>(),
                CAND_WORDS,
            );
        }
        return c;
    }
    if n == CAND_WORDS_V4 {
        // SAFETY: as above, the struct's first `CAND_WORDS_V4` words (every
        // field but the trailing `reserved`, which stays 0).
        unsafe {
            std::ptr::copy_nonoverlapping(
                w[..n].as_ptr(),
                (&mut c as *mut NpcCandidates).cast::<u32>(),
                n,
            );
        }
        return c;
    }
    let f = |i: usize| f32::from_bits(w[i]);
    c.npc_id = w[0];
    c.interrupt = w[1];
    c.trace_sample = w[2];
    c.goal_id = w[3];
    c.plan_step = w[4];
    c.goal_age_pulses = w[5];
    c.style_id = w[6];
    c.last_verb_id = w[7];
    for t in 0..8 {
        c.target_ids[t] = w[8 + t];
        c.target_scores[t] = f(16 + t);
    }
    c.target_mask = w[24] & 0xff;
    for p in 0..8 {
        c.waypoint_ids[p] = w[25 + p];
        c.waypoint_costs[p] = f(33 + p);
    }
    c.waypoint_mask = w[41];
    c.legal_count = w[42];
    c.legal_verbs[..16].copy_from_slice(&w[43..59]);
    for k in 0..32 {
        c.target_features[k] = f(59 + k);
    }
    if n == CAND_WORDS_V3 {
        c.verb_age_pulses = w[91];
        c.prev_verb_id = w[92];
    }
    c
}

fn dec_from_words(w: &[u32]) -> Decision {
    Decision {
        verb_id: w[0],
        action_id: w[1],
        target_id: w[2],
        waypoint_id: w[3],
        score: f32::from_bits(w[4]),
    }
}

fn report_from_words(w: &[u32]) -> ThinkReport {
    ThinkReport {
        reserved_tail: Default::default(),
        rows_processed: w[0],
        rows_failed: w[1],
        rows_no_legal: w[2],
        trace_count: w[3],
        used_gpu: w[4],
        reserved: w[5],
        measured_cpu_ns: u64::from(w[6]) | (u64::from(w[7]) << 32),
        state_version: u64::from(w[8]) | (u64::from(w[9]) << 32),
    }
}

/// One recorded call, decoded.
#[derive(Clone, Debug)]
pub struct ReplayRecord {
    /// The game's `state_version` of the call.
    pub state_version: u64,
    /// Raw rows as given (`row_stride` floats each).
    pub raw: Vec<f32>,
    /// Floats per raw row.
    pub row_stride: usize,
    /// One per row.
    pub candidates: Vec<NpcCandidates>,
    /// The decisions the call started from.
    pub before: Vec<Decision>,
    /// The decisions the call produced.
    pub after: Vec<Decision>,
    /// The call's report.
    pub report: ThinkReport,
    /// Each row's mode after the call, when the record stored them
    /// ([`ReplayLog::record_modes`]).
    pub modes: Option<Vec<ModeState>>,
    /// The perceive calls recorded before this call, in order (format 7).
    pub perception: Vec<PerceptionRecord>,
    /// The routine part, when the record stored it
    /// ([`ReplayLog::record_routine`], format 9).
    pub routine: Option<RoutineRecord>,
}

/// One recorded perceive call ([`MemoryTable::perceive_recorded`]).
#[derive(Clone, Debug)]
pub struct PerceptionRecord {
    /// The memory table's tuning.
    pub config: MemoryConfig,
    /// Where the outputs were written.
    pub binding: PerceptionBinding,
    /// The decision call's row `inputs[0]` fed, or [`NO_ID`].
    pub first_row: u32,
    /// Each input's memory row before the call, as stored words (opaque).
    pub memory_words: Vec<u32>,
    /// The call's inputs.
    pub inputs: Vec<PerceiveInput>,
    /// The call's noises.
    pub noises: Vec<NoiseEvent>,
}

impl PerceptionRecord {
    /// Re-run the call: a table with the stored rows, perceived with the
    /// stored inputs.
    pub fn rerun(&self) -> Result<MemoryTable> {
        let rows = self.inputs.iter().map(|i| i.row).max().map_or(1, |m| m + 1);
        let mut mem = MemoryTable::new(&self.config, rows)?;
        for (i, inp) in self.inputs.iter().enumerate() {
            mem.set_row_words(inp.row, &self.memory_words[i * ROW_WORDS..])?;
        }
        mem.perceive(&self.inputs, &self.noises)?;
        Ok(mem)
    }

    /// Re-run the call and write its outputs over `raw` (`row_stride`
    /// floats per row) and `cands` the way the game did: decision row
    /// `first_row + i` from `inputs[i]`. Nothing is written for
    /// `first_row == NO_ID`.
    pub fn apply(
        &self,
        raw: &mut [f32],
        row_stride: usize,
        cands: &mut [NpcCandidates],
    ) -> Result<()> {
        let mem = self.rerun()?;
        if self.first_row == NO_ID || self.inputs.is_empty() {
            return Ok(());
        }
        let a = self.first_row as usize;
        let b = a + self.inputs.len();
        if b > cands.len() || b * row_stride > raw.len() {
            return Err(CoreError::Replay(
                "perception record feeds rows past the decision call".into(),
            ));
        }
        let rows: Vec<u32> = self.inputs.iter().map(|i| i.row).collect();
        mem.write_features(
            &self.binding,
            &rows,
            &mut raw[a * row_stride..b * row_stride],
            row_stride,
        )?;
        mem.write_target_features(&self.binding, &rows, &mut cands[a..b])
    }
}

/// A replay file, decoded: the pair and the records, oldest first.
#[derive(Clone, Debug)]
pub struct ReplayFile {
    /// The brain the calls were decided with.
    pub brain: Brain,
    /// Its adapter.
    pub adapter: ObservationAdapter,
    /// The recorded calls, oldest first.
    pub records: Vec<ReplayRecord>,
    /// Records the log dropped before the file was written (ring full).
    pub dropped_before: u32,
    /// The decision-math version the calls were decided with
    /// ([`crate::dmath::DECISION_MATH_VERSION`]; `1` for a format-1 file).
    /// A file from other math is not expected to re-decide bit for bit.
    pub math_version: u32,
}

impl ReplayFile {
    /// Decode a replay file. Truncated, trailing or malformed bytes are
    /// refused with a plain error, never a panic.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        let bad = |m: &'static str| CoreError::Replay(format!("replay file: {m}"));
        if buf.len() < 32 {
            return Err(bad("too short"));
        }
        let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        if u64::from_le_bytes(buf[..8].try_into().unwrap()) != REPLAY_MAGIC {
            return Err(bad("bad magic"));
        }
        // Format 1 has no math version (it was the platform's exp); format 2
        // has it right after the format version.
        let (math_version, h, cw) = match u32_at(8) {
            1 => (1, 12, CAND_WORDS_V2),
            2 if buf.len() >= 36 => (u32_at(12), 16, CAND_WORDS_V2),
            3 if buf.len() >= 36 => (u32_at(12), 16, CAND_WORDS_V3),
            4 if buf.len() >= 36 => (u32_at(12), 16, CAND_WORDS_V4),
            5..=7 | REPLAY_FORMAT_ROUTINE if buf.len() >= 36 => (u32_at(12), 16, CAND_WORDS),
            _ => return Err(bad("unsupported format version")),
        };
        let brain_len = u32_at(h) as usize;
        let ad_len = u32_at(h + 4) as usize;
        let n_records = u32_at(h + 8) as usize;
        let dropped_before = u32_at(h + 12);
        let words = u32_at(h + 16) as usize;
        let mut off = h + 20;
        let brain_bytes = off
            .checked_add(brain_len)
            .and_then(|e| buf.get(off..e))
            .ok_or_else(|| bad("brain bytes cut short"))?;
        off += brain_len;
        let ad_bytes = off
            .checked_add(ad_len)
            .and_then(|e| buf.get(off..e))
            .ok_or_else(|| bad("adapter text cut short"))?;
        off += ad_len;
        let brain = Brain::from_bytes(brain_bytes)?;
        let adapter = ObservationAdapter::from_text(
            std::str::from_utf8(ad_bytes).map_err(|_| bad("adapter text is not UTF-8"))?,
            &brain,
        )?;
        let body = buf.get(off..).ok_or_else(|| bad("records cut short"))?;
        if body.len() != words * 4 {
            return Err(bad("record bytes do not match the header"));
        }
        let w: Vec<u32> = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let mut records = Vec::with_capacity(n_records.min(1 << 20));
        let mut p = 0usize;
        let mut pending: Vec<PerceptionRecord> = Vec::new();
        while p < w.len() {
            if w[p] == RECORD_MARKER_PERCEPTION && u32_at(8) >= 7 {
                let head = w
                    .get(p..p + PHEAD_WORDS)
                    .ok_or_else(|| bad("perception record cut short"))?;
                let (n, m) = (head[1] as usize, head[2] as usize);
                let total = n
                    .checked_mul(ROW_WORDS + INPUT_WORDS)
                    .and_then(|x| m.checked_mul(NOISE_WORDS).and_then(|y| x.checked_add(y)))
                    .and_then(|x| x.checked_add(PHEAD_WORDS + CONFIG_WORDS + BINDING_WORDS))
                    .ok_or_else(|| bad("perception record cut short"))?;
                let rec = p
                    .checked_add(total)
                    .and_then(|e| w.get(p..e))
                    .ok_or_else(|| bad("perception record cut short"))?;
                let mut q = PHEAD_WORDS;
                let config: MemoryConfig = from_words(&rec[q..]);
                q += CONFIG_WORDS;
                let binding: PerceptionBinding = from_words(&rec[q..]);
                q += BINDING_WORDS;
                let mut memory_words = Vec::with_capacity(n * ROW_WORDS);
                let mut inputs = Vec::with_capacity(n);
                for _ in 0..n {
                    memory_words.extend_from_slice(&rec[q..q + ROW_WORDS]);
                    q += ROW_WORDS;
                    inputs.push(from_words::<PerceiveInput>(&rec[q..]));
                    q += INPUT_WORDS;
                }
                let noises = (0..m)
                    .map(|i| from_words::<NoiseEvent>(&rec[q + i * NOISE_WORDS..]))
                    .collect();
                pending.push(PerceptionRecord {
                    config,
                    binding,
                    first_row: head[3],
                    memory_words,
                    inputs,
                    noises,
                });
                p += total;
                continue;
            }
            let head = w
                .get(p..p + HEAD_WORDS)
                .ok_or_else(|| bad("record header cut short"))?;
            let with_routine =
                head[0] == RECORD_MARKER_ROUTINE && u32_at(8) >= REPLAY_FORMAT_ROUTINE;
            let with_modes = (head[0] == RECORD_MARKER_MODES && u32_at(8) >= 6) || with_routine;
            if head[0] != RECORD_MARKER && !with_modes {
                return Err(bad("record marker missing"));
            }
            let mw = if with_modes { MODE_WORDS } else { 0 };
            let rows = head[1] as usize;
            let row_stride = head[2] as usize;
            let raw_len = head[3] as usize;
            let state_version = u64::from(head[4]) | (u64::from(head[5]) << 32);
            if rows == 0 {
                return Err(bad("record of 0 rows"));
            }
            let (rh, rw, groups, pulse) = if with_routine {
                let x = w
                    .get(p + HEAD_WORDS..p + HEAD_WORDS + ROUTINE_HEAD_WORDS)
                    .ok_or_else(|| bad("record header cut short"))?;
                (
                    ROUTINE_HEAD_WORDS,
                    2 * RROW_WORDS,
                    x[2] as usize,
                    u64::from(x[0]) | (u64::from(x[1]) << 32),
                )
            } else {
                (0, 0, 0, 0)
            };
            let total = rows
                .checked_mul(cw + 2 * DEC_WORDS + mw + rw)
                .and_then(|n| n.checked_add(HEAD_WORDS + rh + REPORT_WORDS))
                .and_then(|n| n.checked_add(raw_len))
                .and_then(|n| n.checked_add(groups.checked_mul(SLOT_WORDS)?))
                .ok_or_else(|| bad("record cut short"))?;
            let rec = p
                .checked_add(total)
                .and_then(|e| w.get(p..e))
                .ok_or_else(|| bad("record cut short"))?;
            let mut q = HEAD_WORDS + rh;
            let raw: Vec<f32> = rec[q..q + raw_len]
                .iter()
                .map(|&b| f32::from_bits(b))
                .collect();
            q += raw_len;
            let candidates: Vec<NpcCandidates> = (0..rows)
                .map(|i| cand_from_words(&rec[q + i * cw..], cw))
                .collect();
            q += rows * cw;
            let before: Vec<Decision> = (0..rows)
                .map(|i| dec_from_words(&rec[q + i * DEC_WORDS..]))
                .collect();
            q += rows * DEC_WORDS;
            let after: Vec<Decision> = (0..rows)
                .map(|i| dec_from_words(&rec[q + i * DEC_WORDS..]))
                .collect();
            q += rows * DEC_WORDS;
            let modes = with_modes.then(|| {
                (0..rows)
                    .map(|i| {
                        let m = &rec[q + i * MODE_WORDS..];
                        ModeState {
                            mode_id: m[0],
                            mode_age_pulses: m[1],
                            from_mode_id: m[2],
                            transition: m[3],
                            reserved_tail: [0; 4],
                        }
                    })
                    .collect()
            });
            q += rows * mw;
            let routine = with_routine.then(|| {
                let rows_in: Vec<RoutineRow> = (0..rows)
                    .map(|i| rrow_from_words(&rec[q + i * RROW_WORDS..]))
                    .collect();
                let q2 = q + rows * RROW_WORDS;
                let rows_out: Vec<RoutineRow> = (0..rows)
                    .map(|i| rrow_from_words(&rec[q2 + i * RROW_WORDS..]))
                    .collect();
                let q3 = q2 + rows * RROW_WORDS;
                let board = (0..groups)
                    .map(|g| slot_from_words(&rec[q3 + g * SLOT_WORDS..]))
                    .collect();
                RoutineRecord {
                    pulse,
                    board,
                    rows_in,
                    rows_out,
                }
            });
            q += rows * rw + groups * SLOT_WORDS;
            let report = report_from_words(&rec[q..q + REPORT_WORDS]);
            records.push(ReplayRecord {
                state_version,
                raw,
                row_stride,
                candidates,
                before,
                after,
                report,
                modes,
                perception: std::mem::take(&mut pending),
                routine,
            });
            p += total;
        }
        if records.len() != n_records {
            return Err(bad("record count does not match the header"));
        }
        Ok(Self {
            brain,
            adapter,
            records,
            dropped_before,
            math_version,
        })
    }

    /// Re-decide every record with the embedded pair and compare bit for bit
    /// (decisions, and the report's counts and `state_version`; the measured
    /// time is not compared). The first mismatch is named in the report.
    pub fn replay(&self) -> Result<ReplayReport> {
        self.replay_with_digest().map(|(rep, _)| rep)
    }

    /// [`Self::replay`], and the [`decisions_digest`] of every decision it
    /// re-decided, oldest record first. When the report has no mismatch this
    /// is also the digest of the file's recorded decisions; the desync-check
    /// kit compares it with the committed golden digest.
    pub fn replay_with_digest(&self) -> Result<(ReplayReport, u64)> {
        let t0 = crate::clock::Instant::now();
        let mut digest = Digest::new();
        let mut rep = ReplayReport {
            records: self.records.len() as u32,
            first_mismatch_record: u32::MAX,
            first_mismatch_row: u32::MAX,
            dropped_before: self.dropped_before,
            ..ReplayReport::default()
        };
        let max_rows = self
            .records
            .iter()
            .map(|r| r.candidates.len())
            .max()
            .unwrap_or(1) as u32;
        let mut th = CpuThinker::new(&self.brain, max_rows, 0)?;
        for (i, r) in self.records.iter().enumerate() {
            let rows = r.candidates.len() as u32;
            rep.rows += rows;
            let mut dec = r.before.clone();
            // Perception first: re-run each recorded perceive call and
            // write its outputs the way the game did; they must come out
            // the same bits as the recorded rows.
            let mut raw = std::borrow::Cow::Borrowed(&r.raw[..]);
            let mut cands = std::borrow::Cow::Borrowed(&r.candidates[..]);
            let mut bad_perception = None;
            if !r.perception.is_empty() {
                let (rw, cw) = (raw.to_mut(), cands.to_mut());
                for p in &r.perception {
                    if p.apply(rw, r.row_stride, cw).is_err() {
                        bad_perception = Some(0);
                    }
                }
                let stride = r.row_stride.max(1);
                let raw_row = rw
                    .iter()
                    .zip(&r.raw)
                    .position(|(a, b)| a.to_bits() != b.to_bits())
                    .map(|i| i / stride);
                let cand_row = cw.iter().zip(&r.candidates).position(|(a, b)| {
                    a.target_features
                        .iter()
                        .zip(&b.target_features)
                        .any(|(x, y)| x.to_bits() != y.to_bits())
                });
                bad_perception = [bad_perception, raw_row, cand_row]
                    .into_iter()
                    .flatten()
                    .min();
            }
            let mut rt_rows = Vec::new();
            let got = match &r.routine {
                None => th.think_batch(
                    &self.brain,
                    r.state_version,
                    Some(&self.adapter),
                    &raw,
                    r.row_stride,
                    &cands,
                    &mut dec,
                    rows,
                ),
                Some(rt) => {
                    let mut board = if rt.board.is_empty() {
                        None
                    } else {
                        let mut b = OrderBoard::new(rt.board.len() as u32)?;
                        for (g, sl) in rt.board.iter().enumerate() {
                            b.set(g as u32, *sl)?;
                        }
                        Some(b)
                    };
                    rt_rows = rt.rows_in.clone();
                    th.think_batch_routine(
                        &self.brain,
                        &mut rt_rows,
                        board.as_mut(),
                        rt.pulse,
                        r.state_version,
                        Some(&self.adapter),
                        &raw,
                        r.row_stride,
                        &cands,
                        &mut dec,
                        rows,
                    )
                }
            };
            let same_report = match got {
                Ok(g) => {
                    g.rows_processed == r.report.rows_processed
                        && g.rows_failed == r.report.rows_failed
                        && g.rows_no_legal == r.report.rows_no_legal
                        && g.state_version == r.report.state_version
                }
                Err(_) => false,
            };
            dec.iter().for_each(|d| digest.eat(d));
            let mut first_row = dec.iter().zip(&r.after).position(|(a, b)| !same_bits(a, b));
            first_row = [first_row, bad_perception].into_iter().flatten().min();
            // Recorded modes must come out the same too.
            if let Some(m) = &r.modes {
                let got = th.row_modes();
                let bad_mode = (0..m.len()).find(|&i| got.get(i) != Some(&m[i]));
                first_row = match (first_row, bad_mode) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (x, y) => x.or(y),
                };
            }
            // And recorded routine rows, word for word.
            if let Some(rt) = &r.routine {
                let bad_row = (0..rt.rows_out.len())
                    .find(|&i| rt_rows.get(i).map(rrow_words) != Some(rrow_words(&rt.rows_out[i])));
                first_row = match (first_row, bad_row) {
                    (Some(x), Some(y)) => Some(x.min(y)),
                    (x, y) => x.or(y),
                };
            }
            if !same_report || first_row.is_some() {
                rep.mismatched_records += 1;
                if rep.first_mismatch_record == u32::MAX {
                    rep.first_mismatch_record = i as u32;
                    rep.first_mismatch_row = if same_report {
                        first_row.map_or(u32::MAX, |r| r as u32)
                    } else {
                        u32::MAX
                    };
                }
            }
        }
        rep.wall_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok((rep, digest.0))
    }
}

/// FNV-1a 64 over decisions: per decision `verb_id`, `action_id`,
/// `target_id`, `waypoint_id` and the score's bits, each as 4 little-endian
/// bytes. One number any platform can compare; the golden battles'
/// digests (`tests/golden/digests.txt`) are this over every re-decided row.
pub fn decisions_digest<'a>(decisions: impl IntoIterator<Item = &'a Decision>) -> u64 {
    let mut h = Digest::new();
    decisions.into_iter().for_each(|d| h.eat(d));
    h.0
}

struct Digest(u64);

impl Digest {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn eat(&mut self, d: &Decision) {
        for w in [
            d.verb_id,
            d.action_id,
            d.target_id,
            d.waypoint_id,
            d.score.to_bits(),
        ] {
            for b in w.to_le_bytes() {
                self.0 ^= u64::from(b);
                self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
    }
}

fn same_bits(a: &Decision, b: &Decision) -> bool {
    a.verb_id == b.verb_id
        && a.action_id == b.action_id
        && a.target_id == b.target_id
        && a.waypoint_id == b.waypoint_id
        && a.score.to_bits() == b.score.to_bits()
}

/// Open a replay file and [`ReplayFile::replay`] it.
pub fn replay_file(path: &Path) -> Result<ReplayReport> {
    replay_file_with_digest(path).map(|(rep, _)| rep)
}

/// Open a replay file and [`ReplayFile::replay_with_digest`] it.
pub fn replay_file_with_digest(path: &Path) -> Result<(ReplayReport, u64)> {
    let bytes = std::fs::read(path)
        .map_err(|e| CoreError::Replay(format!("replay read {}: {e}", path.display())))?;
    ReplayFile::from_bytes(&bytes)?.replay_with_digest()
}
