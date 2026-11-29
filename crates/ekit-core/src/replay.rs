//! Replay log: the bug-report path.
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

mod frames;
use frames::{Bases, FrameReader, FrameWriter};

use crate::brain::{Brain, MAX_SIDE_TARGET_FEATURES, MAX_TARGETS, NO_ID};
use crate::coord::{SharedTokenBoard, SquadRow};
use crate::error::{CoreError, Result};
use crate::life::{LifeTable, ResidentInfo, LIFE_ROW_WORDS, LIFE_ROW_WORDS_V8};
use crate::modes::ModeState;
use crate::perception::{
    check_row_words, from_words, words_of, MemoryConfig, MemoryTable, NoiseEvent, PerceiveInput,
    PerceptionBinding, BINDING_WORDS, CONFIG_WORDS, INPUT_WORDS, NOISE_WORDS, ROW_WORDS,
};
use crate::routine::{OrderBoard, OrderSlot, RoutineRow};
use crate::thinker::{
    q16_16_to_f32, q48_16_to_f32, Candidate, CandidateRun, CandidateSet, CpuThinker, Decision,
    ExtraTargetFeatures, Inputs, NpcCandidates, ObservationAdapter, ThinkArgs, ThinkOut,
    ThinkReport,
};

/// File magic: the eight bytes `UAEREPL1` (from the engine's first name,
/// kept so every recorded file still opens). Replay files use the
/// `.ekreplay` extension; older ones `.uaereplay`. Format changes bump
/// the version, not the magic.
pub const REPLAY_MAGIC: u64 = 0x314c_5045_5245_4155;
/// Format version of the replay file. Version 2 added the decision-math
/// version ([`crate::dmath::DECISION_MATH_VERSION`]) after the format
/// version; version 1 files are still read, as math version 1. Version 3
/// records the verb-clock candidate fields (`verb_age_pulses`, `prev_verb_id`);
/// older files read them as `0` and `NO_ID`. Version 4 stores
/// 32 target slots and 64 legal verbs per row; older files (8 and 16) are
/// widened on read, the new slots empty. Version 5 adds the
/// candidates' reserved words (always 0); format 4 rows read without them.
/// Version 6 (brain modes) may store each row's [`ModeState`] after the
/// decisions (a record written by [`ReplayLog::record_modes`]); the mode a
/// row was in is already in its candidates (`mode_id`, `mode_age_pulses`,
/// once reserved words), so a format-5 file reads as format 6 without
/// recorded modes. Version 7 (perception and memory) may hold perception
/// records ([`crate::MemoryTable::perceive_recorded`]) before a decision
/// call; a log without any is still written as format 6. Version 8 (life)
/// may hold life records ([`ReplayLog::record_life`]): a decision call on
/// the life path with each row's resident, the game's pulse and every touched
/// resident's whole state ([`LifeTable::row_words`]) before and after the
/// call, and life events ([`LifeTable::push_event_recorded`],
/// [`LifeTable::clear_recorded`]) between calls. Every life record carries
/// the state it starts from, so any window of records re-decides on its own
/// (a trimmed crash dump, a live stream that dropped frames); a log without
/// life is still written as format 7 or 6. Version 9 (squad coordination)
/// may hold squad records ([`ReplayLog::record_squad`]): each row's
/// [`SquadRow`] before and after the call, re-decided with
/// [`CpuThinker::think_squad`]; only a log that holds one is written as
/// format 9. Version 10 (routines, brain format 17) may hold routine
/// records ([`ReplayLog::record_routine`]): the call's pulse, every row's
/// [`RoutineRow`] before and after, the order board before the call and
/// each row's mode; only a log that holds one is written as format 10.
/// Version 11 (the planner, brain format 18) widens life records: each
/// resident's state carries the planner words too ([`LIFE_ROW_WORDS`]; 34
/// words in formats 8 to 10, read with the planner words 0), a life record
/// carries the planner node budget the call ran with
/// ([`ReplayLog::set_plan_budget`]), and a life event may set a resident's
/// facts ([`LifeTable::set_facts_recorded`]). A log with life records or
/// events is written as format 11. Version 12 (the 1.0 think call) may hold
/// think records ([`ReplayLog::record_think`]): a [`CpuThinker::think`]
/// call with its options as given (candidate runs and the candidate list,
/// action outcomes, fixed-point rows as their integers, the chosen
/// candidates, the checks flag), with each row's mode and the life call
/// (resident states before and after, pulse, node budget) when it had
/// them; only a log that holds one is written as format 12. Version 13
/// (`spec/replay-v13.md`) keeps every record of format 12 but stores each
/// in a compact frame: XORed with the previous record of its kind and coded
/// sparsely, with a key frame every 32 calls. Version 14
/// (`spec/replay-v14.md`) extends `RECT` with `THINK_SQUAD` and
/// `THINK_ROUTINE` (`ThinkCall::squad`, `ThinkCall::routine`) using a
/// 16-word extended head; logs without squad/routine think records still
/// write format 13 ([`expand_replay`] gives back the older format for
/// formats <= 13, [`upgrade_replay`] turns an older file into format 13).
/// Version 15 (`spec/replay-v15.md`) extends `RECT` with `THINK_TARGET_SIDE`
/// (`ThinkCall::extra_target_features`) using an 18-word extended head and
/// up to 18 frame sections; logs without `THINK_TARGET_SIDE` still write
/// format 14 or 13.
pub const REPLAY_FORMAT_VERSION: u32 = 15;
/// Format of a compact file (frames) with format-14 `THINK_SQUAD` / `THINK_ROUTINE`
/// extensions but without `THINK_TARGET_SIDE`.
const SQUAD_ROUTINE_FORMAT: u32 = 14;
/// Format of a compact file (frames) without format-14/15 `RECT` extensions.
const COMPACT_FORMAT: u32 = 13;
/// The writer starts a key frame after this many decision records.
const KEY_EVERY: u32 = 32;
/// Format written when the log holds a routine record.
pub const REPLAY_FORMAT_ROUTINE: u32 = 10;
/// First replay format that may hold life records and events.
const LIFE_FORMAT: u32 = 8;
/// First replay format that may hold squad records.
const SQUAD_FORMAT: u32 = 9;
/// First replay format whose life records carry the planner words and the
/// node budget, and whose life events may set facts.
const LIFE_PLAN_FORMAT: u32 = 11;
/// First replay format that may hold think records.
const THINK_FORMAT: u32 = 12;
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
/// Words of the recorded [`ThinkReport`]: its fields before `used_threads`
/// (`used_threads`, `think_options` and `reserved_tail2` are not stored).
const REPORT_WORDS: usize = 10;
const _: () = assert!(std::mem::offset_of!(ThinkReport, used_threads) == REPORT_WORDS * 4);
/// Record header words: marker, rows, row_stride, raw_len, state_version (2).
const HEAD_WORDS: usize = 6;
const RECORD_MARKER: u32 = 0x5245_4344; // "RECD"
/// A record that also stores each row's [`ModeState`] (format 6).
const RECORD_MARKER_MODES: u32 = 0x5245_434d; // "RECM"
/// Words of one recorded [`ModeState`]: its fields before `reserved_tail`.
const MODE_WORDS: usize = 4;
/// A squad record: each row's [`SquadRow`] before and after (format 9).
const RECORD_MARKER_SQUAD: u32 = 0x5245_4353; // "RECS"
/// Words of one recorded [`SquadRow`]: its fields before `reserved`.
const SQUAD_WORDS: usize = 6;
const _: () = assert!(std::mem::offset_of!(SquadRow, reserved) == SQUAD_WORDS * 4);
/// A perception record (format 7): one perceive call's inputs and the
/// memory of its rows before it, for the decision call that follows.
const RECORD_MARKER_PERCEPTION: u32 = 0x5245_4350; // "RECP"
/// Perception record header words: marker, inputs, noises, first_row.
const PHEAD_WORDS: usize = 4;
/// A decision call on the life path (format 8): the plain record's fields,
/// then the call's flags and pulse, each row's resident and every row's
/// resident state before and after the call.
const RECORD_MARKER_LIFE: u32 = 0x5245_434c; // "RECL"
/// Life record header words: the plain header, flags, pulse (2), planner
/// node budget (format 11).
const LHEAD_WORDS: usize = HEAD_WORDS + 4;
/// Life record header words in formats 8 to 10 (no node budget).
const LHEAD_WORDS_V8: usize = HEAD_WORDS + 3;
/// Life record flag: each row's [`ModeState`] follows the decisions.
const LIFE_FLAG_MODES: u32 = 1;
/// A life event between calls (format 8): marker, op, resident, value
/// (and, for [`OP_SET_FACTS`], the facts' high word).
const RECORD_MARKER_LIFE_OP: u32 = 0x5245_434f; // "RECO"
const OP_WORDS: usize = 4;
pub(crate) const OP_REMEMBER: u32 = 1;
pub(crate) const OP_FORGET: u32 = 2;
/// Set a resident's facts (format 11): five words, the facts low then high.
pub(crate) const OP_SET_FACTS: u32 = 3;
/// A [`CpuThinker::think`] call with its options (format 12).
const RECORD_MARKER_THINK: u32 = 0x5245_4354; // "RECT"
/// Think record header words: the plain header, flags, input format,
/// candidate list length, pulse (2), planner node budget.
const THINK_HEAD_WORDS: usize = HEAD_WORDS + 6;
/// Think record flag: each row's [`ModeState`] follows the decisions.
const THINK_MODES: u32 = 1;
/// Think record flag: a life call (residents and their states follow).
const THINK_LIFE: u32 = 2;
/// Think record flag: candidate runs and the candidate list follow.
const THINK_CANDIDATES: u32 = 4;
/// Think record flag: each row's action outcome follows.
const THINK_OUTCOMES: u32 = 8;
/// Think record flag: each row's chosen candidate index follows.
const THINK_OUT_CANDIDATE: u32 = 16;
/// Think record flag: the call ran with the determinism checks.
const THINK_CHECKED: u32 = 32;
/// Allowed `RECT` flags in formats 12 and 13.
const THINK_FLAGS_V12: u32 = 63;
/// Think record flag (format 14): squad rows and optional shared token board claims follow.
const THINK_SQUAD: u32 = 64;
/// Think record flag (format 14): routine rows, order board, and pulse follow.
const THINK_ROUTINE: u32 = 128;
/// Allowed `RECT` flags in format 14.
const THINK_FLAGS_V14: u32 = 255;
/// Think record flag (format 15): side-array extra target features (`4..16`).
const THINK_TARGET_SIDE: u32 = 256;
const THINK_FLAGS: u32 = 511;
/// Side-array section presence mask in format-15 extended word `w[17]`.
const SIDE_HAS_ROW: u32 = 1;
const SIDE_HAS_CAND: u32 = 2;
/// Think record input formats (as the C ABI's `EKT_INPUT_*`).
const INPUT_F32: u32 = 0;
const INPUT_Q16_16: u32 = 1;
const INPUT_Q48_16: u32 = 2;
/// Words of one [`Candidate`] / [`CandidateRun`].
const CANDIDATE_WORDS: usize = std::mem::size_of::<Candidate>() / 4;
const RUN_WORDS: usize = std::mem::size_of::<CandidateRun>() / 4;
const _: () = assert!(CANDIDATE_WORDS == 8 && RUN_WORDS == 2);

/// Words of a think record: `rows` rows, `n_in` input values of
/// `input_format`, `list` candidates, the parts `flags` names (plus format-14
/// `THINK_SQUAD` `n_claims` shared board claims, `THINK_ROUTINE` `n_board`
/// order board slots, and format-15 `THINK_TARGET_SIDE` side target features).
/// `None` on overflow.
#[allow(clippy::too_many_arguments)]
fn think_record_words_ex(
    rows: usize,
    n_in: usize,
    flags: u32,
    input_format: u32,
    list: usize,
    n_claims: usize,
    n_board: usize,
    extra_count: usize,
    side_mask: u32,
) -> Option<usize> {
    let per_in = if input_format == INPUT_Q48_16 { 2 } else { 1 };
    let mut per_row = CAND_WORDS + 2 * DEC_WORDS;
    let has = |f: u32| flags & f != 0;
    if has(THINK_MODES) {
        per_row += MODE_WORDS;
    }
    if has(THINK_CANDIDATES) {
        per_row += RUN_WORDS;
    }
    if has(THINK_OUT_CANDIDATE) {
        per_row += 1;
    }
    if has(THINK_OUTCOMES) {
        per_row += 1;
    }
    if has(THINK_LIFE) {
        per_row += 1 + 2 * LIFE_ROW_WORDS;
    }
    if has(THINK_SQUAD) {
        per_row += 2 * SQUAD_WORDS;
    }
    if has(THINK_ROUTINE) {
        per_row += 2 * RROW_WORDS;
    }
    let ext_head = if has(THINK_TARGET_SIDE) {
        6
    } else if has(THINK_SQUAD | THINK_ROUTINE) {
        4
    } else {
        0
    };
    let list_words = if has(THINK_CANDIDATES) {
        list.checked_mul(CANDIDATE_WORDS)?
    } else {
        0
    };
    let claim_words = if has(THINK_SQUAD) {
        n_claims.checked_mul(4)?
    } else {
        0
    };
    let board_words = if has(THINK_ROUTINE) {
        n_board.checked_mul(SLOT_WORDS)?
    } else {
        0
    };
    let row_side_words = if has(THINK_TARGET_SIDE) && side_mask & SIDE_HAS_ROW != 0 {
        rows.checked_mul(MAX_TARGETS)?.checked_mul(extra_count)?
    } else {
        0
    };
    let cand_side_words = if has(THINK_TARGET_SIDE) && side_mask & SIDE_HAS_CAND != 0 {
        list.checked_mul(extra_count)?
    } else {
        0
    };
    rows.checked_mul(per_row)?
        .checked_add(n_in.checked_mul(per_in)?)?
        .checked_add(list_words)?
        .checked_add(claim_words)?
        .checked_add(board_words)?
        .checked_add(row_side_words)?
        .checked_add(cand_side_words)?
        .checked_add(THINK_HEAD_WORDS + ext_head + REPORT_WORDS)
}

/// The words of the format-12/14/15 record that `w` starts, once `w` holds the
/// record's head (`None` before, and for a marker that is not a record's).
/// For every record the parser accepts this is its exact length (the same
/// sums), so a frame reader refuses a frame that would decode past it before
/// it decodes it (`spec/replay-v13.md` section 3, "Bounds"). In `u64`: the
/// counts are any `u32`; a sum that overflows a `usize` is one the parser
/// refuses too.
fn head_record_words(w: &[u32]) -> Option<u64> {
    let at = |k: usize| w.get(k).map(|&x| u64::from(x));
    let c = |k: usize| k as u64;
    let marker = *w.first()?;
    match marker {
        RECORD_MARKER_LIFE_OP => Some(c(op_words(*w.get(1)?))),
        RECORD_MARKER_PERCEPTION => {
            let h = w.get(..PHEAD_WORDS)?;
            Some(
                u64::from(h[1]) * c(ROW_WORDS + INPUT_WORDS)
                    + u64::from(h[2]) * c(NOISE_WORDS)
                    + c(PHEAD_WORDS + CONFIG_WORDS + BINDING_WORDS),
            )
        }
        RECORD_MARKER_THINK => {
            let h = w.get(..THINK_HEAD_WORDS)?;
            let flags = h[6];
            let (n_claims, n_board, extra_count, side_mask) = if flags & THINK_TARGET_SIDE != 0 {
                let e = w.get(..THINK_HEAD_WORDS + 6)?;
                (e[12] as usize, e[15] as usize, e[16] as usize, e[17])
            } else if flags & (THINK_SQUAD | THINK_ROUTINE) != 0 {
                let e = w.get(..THINK_HEAD_WORDS + 4)?;
                (e[12] as usize, e[15] as usize, 0, 0)
            } else {
                (0, 0, 0, 0)
            };
            let n = think_record_words_ex(
                h[1] as usize,
                h[3] as usize,
                flags,
                h[7],
                h[8] as usize,
                n_claims,
                n_board,
                extra_count,
                side_mask,
            );
            Some(n.map_or(u64::MAX, |n| n as u64))
        }
        RECORD_MARKER
        | RECORD_MARKER_MODES
        | RECORD_MARKER_SQUAD
        | RECORD_MARKER_LIFE
        | RECORD_MARKER_ROUTINE => {
            let life = marker == RECORD_MARKER_LIFE;
            let routine = marker == RECORD_MARKER_ROUTINE;
            let head = if routine {
                HEAD_WORDS + ROUTINE_HEAD_WORDS
            } else if life {
                LHEAD_WORDS
            } else {
                HEAD_WORDS
            };
            let h = w.get(..head)?;
            let modes = marker == RECORD_MARKER_MODES
                || routine
                || (life && h[HEAD_WORDS] & LIFE_FLAG_MODES != 0);
            let mw = if modes {
                MODE_WORDS
            } else if marker == RECORD_MARKER_SQUAD {
                2 * SQUAD_WORDS
            } else {
                0
            };
            let lw = if life {
                1 + 2 * LIFE_ROW_WORDS
            } else if routine {
                2 * RROW_WORDS
            } else {
                0
            };
            let groups = if routine { at(HEAD_WORDS + 2)? } else { 0 };
            Some(
                at(1)? * c(CAND_WORDS + 2 * DEC_WORDS + mw + lw)
                    + c(head + REPORT_WORDS)
                    + at(3)?
                    + groups * c(SLOT_WORDS),
            )
        }
        _ => None,
    }
}

/// Words of a life event with op `op`.
fn op_words(op: u32) -> usize {
    if op == OP_SET_FACTS {
        OP_WORDS + 1
    } else {
        OP_WORDS
    }
}

/// What differed first in a replay ([`ReplayReport::first_mismatch_kind`]).
pub mod mismatch {
    /// Nothing differed.
    pub const NONE: u32 = 0;
    /// A decision (verb, action, target, waypoint or score bits).
    pub const DECISION: u32 = 1;
    /// The call's report (counts or `state_version`).
    pub const REPORT: u32 = 2;
    /// A row's mode after the call.
    pub const MODE: u32 = 3;
    /// The features a recorded perceive call wrote.
    pub const PERCEPTION: u32 = 4;
    /// A resident's state after the call (goal, plan step, progress,
    /// memory ...): life re-ran differently.
    pub const RESIDENT: u32 = 5;
    /// A row's squad state after the call (role, token, target or their
    /// ages).
    pub const SQUAD: u32 = 6;
    /// A row's routine state after the call (needs, block, order fields).
    pub const ROUTINE: u32 = 7;
    /// A row's chosen candidate index (a think record that stored them,
    /// format 12).
    pub const CANDIDATE: u32 = 8;
}

/// Where a recorded life call's resident states after the call come from.
#[derive(Clone, Copy, Debug)]
pub enum LifeAfter<'a> {
    /// Read each resident from the game's table.
    Table(&'a LifeTable),
    /// Given as words, `LIFE_ROW_WORDS` per row.
    Words(&'a [u32]),
}

/// Words of a life record of `rows` rows, `raw_len` raw floats, with or
/// without modes.
fn life_record_words(rows: usize, raw_len: usize, modes: bool) -> usize {
    let mw = if modes { MODE_WORDS } else { 0 };
    LHEAD_WORDS
        + raw_len
        + rows * (CAND_WORDS + 2 * DEC_WORDS + mw + 1 + 2 * LIFE_ROW_WORDS)
        + REPORT_WORDS
}

/// Words of a perception record of `inputs` inputs and `noises` noises.
fn perception_words(inputs: usize, noises: usize) -> usize {
    PHEAD_WORDS
        + CONFIG_WORDS
        + BINDING_WORDS
        + inputs * (ROW_WORDS + INPUT_WORDS)
        + noises * NOISE_WORDS
}

/// A routine record (format 10): pulse, board, routine rows and modes.
const RECORD_MARKER_ROUTINE: u32 = 0x5245_4352; // "RECR"
/// Extra header words of a routine record: pulse (2), board groups.
const ROUTINE_HEAD_WORDS: usize = 3;
/// Words of one [`RoutineRow`].
const RROW_WORDS: usize = std::mem::size_of::<RoutineRow>() / 4;
/// Words of one [`OrderSlot`].
const SLOT_WORDS: usize = std::mem::size_of::<OrderSlot>() / 4;
const _: () = assert!(RROW_WORDS == 20 && SLOT_WORDS == 8);

/// Words of a routine record of `rows` rows, `raw_len` raw floats and a
/// board of `groups` slots.
fn routine_record_words(rows: usize, raw_len: usize, groups: usize) -> usize {
    HEAD_WORDS
        + ROUTINE_HEAD_WORDS
        + raw_len
        + rows * (CAND_WORDS + 2 * DEC_WORDS + MODE_WORDS + 2 * RROW_WORDS)
        + groups * SLOT_WORDS
        + REPORT_WORDS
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

/// The routine part of a recorded call (format 10).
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

/// One [`CpuThinker::think`] call to record ([`ReplayLog::record_think`]):
/// its inputs as it was given them and what it wrote. Build it with
/// [`ThinkCall::new`] and the setters; each option starts off.
#[derive(Clone, Copy, Debug)]
pub struct ThinkCall<'a> {
    /// The call's `state_version`.
    pub state_version: u64,
    /// The rows as given: `f32`, or fixed point (stored as the integers).
    pub inputs: Inputs<'a>,
    /// Raw fields per row (the log's adapter's field count).
    pub row_stride: usize,
    /// One per row.
    pub npcs: &'a [NpcCandidates],
    /// The candidate runs and list, when the call scored candidates.
    pub candidates: Option<CandidateSet<'a>>,
    /// Each row's action outcome, when the call was given them.
    pub outcomes: Option<&'a [u32]>,
    /// Whether the call ran with the determinism checks (stored; the
    /// replay re-decides each call on its own, unchecked).
    pub checked: bool,
    /// The life call, when it was one.
    pub life: Option<ThinkCallLife<'a>>,
    /// The squad coordination part, when it was a squad call.
    pub squad: Option<ThinkCallSquad<'a>>,
    /// The routine part, when it was a routine call.
    pub routine: Option<ThinkCallRoutine<'a>>,
    /// Side-array extra target features (`4..16`), when the call passed them.
    pub target_features_extra: Option<ExtraTargetFeatures<'a>>,
    /// The decisions the call started from.
    pub before: &'a [Decision],
    /// The decisions it produced.
    pub after: &'a [Decision],
    /// Each row's chosen candidate index, when the call wrote them.
    pub out_candidate: Option<&'a [u32]>,
    /// Each row's mode after the call ([`CpuThinker::row_modes`]), to
    /// check them too.
    pub modes: Option<&'a [ModeState]>,
    /// The call's report.
    pub report: &'a ThinkReport,
}

/// The life side of a recorded think call (as [`ReplayLog::record_life`]).
#[derive(Clone, Copy, Debug)]
pub struct ThinkCallLife<'a> {
    /// The call's pulse.
    pub pulse: u64,
    /// Each row's resident index in the game's table.
    pub residents: &'a [u32],
    /// Each row's resident state before the call ([`LIFE_ROW_WORDS`] words
    /// per row, [`LifeTable::row_words`], taken before the call).
    pub before: &'a [u32],
    /// The states after the call.
    pub after: LifeAfter<'a>,
}

impl ThinkCallLife<'_> {
    /// Whether the states are ones the reader accepts ([`life_rows_ok`]).
    fn states_ok(&self) -> bool {
        life_rows_ok(self.before)
            && match self.after {
                LifeAfter::Words(w) => life_rows_ok(w),
                // A table holds only states it accepted.
                LifeAfter::Table(_) => true,
            }
    }
}

/// The squad side of a recorded think call (as [`ReplayLog::record_squad`]).
#[derive(Clone, Copy, Debug)]
pub struct ThinkCallSquad<'a> {
    /// Each row's squad state before the call.
    pub before: &'a [SquadRow],
    /// Each row's squad state after the call.
    pub after: &'a [SquadRow],
    /// Claims held on a [`SharedTokenBoard`] before the call (`&[]` when none or empty).
    pub shared_claims_before: &'a [(u64, u32, u32)],
}

impl<'a> ThinkCallSquad<'a> {
    /// Squad state before and after the call, with no pre-existing shared board claims.
    pub fn new(before: &'a [SquadRow], after: &'a [SquadRow]) -> Self {
        Self {
            before,
            after,
            shared_claims_before: &[],
        }
    }

    /// Attach the [`SharedTokenBoard::claims`] snapshot taken before the call.
    pub fn shared_claims(mut self, claims: &'a [(u64, u32, u32)]) -> Self {
        self.shared_claims_before = claims;
        self
    }
}

/// The routine side of a recorded think call (as [`ReplayLog::record_routine`]).
#[derive(Clone, Copy, Debug)]
pub struct ThinkCallRoutine<'a> {
    /// The call's pulse.
    pub pulse: u64,
    /// Each row's routine state before the call.
    pub before: &'a [RoutineRow],
    /// Each row's routine state after the call.
    pub after: &'a [RoutineRow],
    /// Order board slots before the call (empty when none).
    pub board: &'a [OrderSlot],
}

impl<'a> ThinkCall<'a> {
    /// A call with no option: these inputs, rows, decisions and report.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        state_version: u64,
        inputs: impl Into<Inputs<'a>>,
        row_stride: usize,
        npcs: &'a [NpcCandidates],
        before: &'a [Decision],
        after: &'a [Decision],
        report: &'a ThinkReport,
    ) -> Self {
        Self {
            state_version,
            inputs: inputs.into(),
            row_stride,
            npcs,
            candidates: None,
            outcomes: None,
            checked: false,
            life: None,
            squad: None,
            routine: None,
            target_features_extra: None,
            before,
            after,
            out_candidate: None,
            modes: None,
            report,
        }
    }

    /// The call scored each row against its run of `list`.
    pub fn candidates(mut self, runs: &'a [CandidateRun], list: &'a [Candidate]) -> Self {
        self.candidates = Some(CandidateSet { runs, list });
        self
    }

    /// The call was given these action outcomes.
    pub fn outcomes(mut self, outcomes: &'a [u32]) -> Self {
        self.outcomes = Some(outcomes);
        self
    }

    /// The call wrote these chosen candidate indices (checked by the
    /// replay).
    pub fn out_candidate(mut self, chosen: &'a [u32]) -> Self {
        self.out_candidate = Some(chosen);
        self
    }

    /// Each row's mode after the call (checked by the replay).
    pub fn modes(mut self, modes: &'a [ModeState]) -> Self {
        self.modes = Some(modes);
        self
    }

    /// The call ran with the determinism checks.
    pub fn checked(mut self, on: bool) -> Self {
        self.checked = on;
        self
    }

    /// The call was on the life path.
    pub fn life(mut self, life: ThinkCallLife<'a>) -> Self {
        self.life = Some(life);
        self
    }

    /// The call coordinated a squad.
    pub fn squad(mut self, squad: ThinkCallSquad<'a>) -> Self {
        self.squad = Some(squad);
        self
    }

    /// The call ran routines.
    pub fn routine(mut self, routine: ThinkCallRoutine<'a>) -> Self {
        self.routine = Some(routine);
        self
    }

    /// Extra side-array target features (`4..16`) passed to the call.
    pub fn extra_target_features(mut self, extra: ExtraTargetFeatures<'a>) -> Self {
        self.target_features_extra = Some(extra);
        self
    }

    /// Whether it used an option only a think record can hold.
    fn has_options(&self) -> bool {
        self.candidates.is_some()
            || self.outcomes.is_some()
            || self.out_candidate.is_some()
            || self.squad.is_some()
            || self.routine.is_some()
            || self.target_features_extra.is_some_and(|e| e.count > 0)
            || !matches!(self.inputs, Inputs::F32(_))
    }
}

/// Fixed-point rows of a think record, as the call was given them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FixedRows {
    /// Q16.16 `int32` values.
    Q16_16(Vec<i32>),
    /// Raw Q48.16 `int64` values.
    Q48_16(Vec<i64>),
}

/// The options of a recorded think call (format 12, format 14 with
/// `THINK_SQUAD` / `THINK_ROUTINE`, or format 15 with `THINK_TARGET_SIDE`).
#[derive(Clone, Debug, PartialEq)]
pub struct ThinkRecord {
    /// The rows as their integers, for a fixed-point call (the record's
    /// `raw` then holds them converted as the engine converts them).
    pub fixed: Option<FixedRows>,
    /// Each row's candidate run, when the call scored candidates.
    pub candidate_runs: Option<Vec<CandidateRun>>,
    /// The candidate list the runs point into.
    pub candidate_list: Vec<Candidate>,
    /// Each row's action outcome, when the call was given them.
    pub outcomes: Option<Vec<u32>>,
    /// Each row's chosen candidate index, when they were recorded.
    pub out_candidate: Option<Vec<u32>>,
    /// Shared token board claims before the call, when recorded (`THINK_SQUAD`).
    pub shared_claims: Option<Vec<(u64, u32, u32)>>,
    /// Number of extra target features (`0..=12`) when `THINK_TARGET_SIDE` was recorded.
    pub extra_target_count: usize,
    /// Per-row, per-slot side target features (`rows * 4 * extra_target_count`).
    pub row_extra_features: Option<Vec<f32>>,
    /// Per-candidate side target features (`candidate_list.len() * extra_target_count`).
    pub cand_extra_features: Option<Vec<f32>>,
    /// The call ran with the determinism checks.
    pub checked: bool,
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
    /// Squad records held (the file is format 9 only with one).
    squad_records: u64,
    /// Routine records held (the file is format 10 only with one).
    routines: u64,
    /// The planner node budget life records are stored with
    /// ([`Self::set_plan_budget`]).
    plan_budget: u32,
    /// Life records held (counted in `records` too) and life events held
    /// (not counted in `records`).
    lives: u64,
    life_ops: u64,
    /// Think records held (the file is format 12 only with one).
    thinks: u64,
    /// The adapter's raw fields per row: every recorded call's `row_stride`.
    fields: usize,
    /// Number of target features declared by `brain`.
    target_features: usize,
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
    /// What differed first ([`mismatch`]: decision, report, mode,
    /// perception or resident state after the call); [`mismatch::NONE`] when
    /// nothing did.
    pub first_mismatch_kind: u32,
    /// Life records in the file (decision calls on the life path).
    pub life_records: u32,
    /// Life records whose residents started from a state the previous
    /// records and the recorded life events do not explain: the game changed
    /// the table between calls without recording it (`push_event` instead
    /// of `push_event_recorded`), or calls are missing in between (a live
    /// buffer with gaps). Not a mismatch: each call re-decides from the
    /// state it carries.
    pub unrecorded_life_records: u32,
    /// The first such record (`u32::MAX` if none).
    pub first_unrecorded_life_record: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail2: [u32; 4],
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
            squad_records: 0,
            routines: 0,
            plan_budget: 0,
            lives: 0,
            life_ops: 0,
            thinks: 0,
            fields: adapter.num_fields() as usize,
            target_features: brain.target_feature_names().len(),
        })
    }

    /// The planner node budget the life calls recorded from now on ran with:
    /// set it to the thinker's ([`CpuThinker::set_plan_budget`]) so the
    /// replay defers the same rows. `0` (the default) = none.
    pub fn set_plan_budget(&mut self, nodes: u32) {
        self.plan_budget = nodes;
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

    /// Every record's `row_stride`: the adapter's field count. The replay
    /// re-decides with its adapter, and a think call with any other stride
    /// is refused, so no other stride is a call that returned OK.
    fn check_stride(&self, row_stride: usize) -> Result<()> {
        if row_stride != self.fields {
            return Err(CoreError::LengthMismatch {
                expected: self.fields,
                got: row_stride,
            });
        }
        Ok(())
    }

    /// A think record's input shape, checked before anything is stored:
    /// [`Self::check_stride`] and exactly `rows * row_stride` values
    /// (overflow-checked), as `ekt_think` takes them. (The older records
    /// store the inputs as given, `raw_len` and all: the older think calls
    /// fail the rows a short input does not cover, and the replay re-decides
    /// them the same way.)
    fn check_think_inputs(&self, rows: usize, n_in: usize, row_stride: usize) -> Result<()> {
        self.check_stride(row_stride)?;
        if rows.checked_mul(row_stride) != Some(n_in) {
            return Err(CoreError::InvalidShape(
                "record inputs must be exactly rows * row_stride values",
            ));
        }
        Ok(())
    }

    /// Record one CPU decision call: its inputs (`raw` of `row_stride` floats
    /// per row, `candidates`, the `before` decisions the call started from)
    /// and its outputs (`after`, `report`). `row_stride` must be the
    /// adapter's field count (refused otherwise, for every record call);
    /// `raw` is stored as given (rows it does not cover failed in the call
    /// and fail again when re-decided). Drops the oldest records to make
    /// room; a call larger than the whole ring is refused. Allocates
    /// nothing.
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
            None,
            None,
        )
    }

    /// [`Self::record`] for a [`CpuThinker::think_squad`] call: also each
    /// row's squad state before and after it, so the replay re-decides the
    /// tokens, roles and target hysteresis bit for bit. Allocates nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn record_squad(
        &mut self,
        state_version: u64,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        before: &[Decision],
        after: &[Decision],
        squad_before: &[SquadRow],
        squad_after: &[SquadRow],
        report: &ThinkReport,
    ) -> Result<()> {
        let rows = candidates.len();
        if squad_before.len() != rows || squad_after.len() != rows {
            return Err(CoreError::LengthMismatch {
                expected: rows,
                got: squad_before.len().min(squad_after.len()),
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
            None,
            Some((squad_before, squad_after)),
            None,
            None,
        )
    }

    /// Record one [`CpuThinker::think_batch_routine`] call: what
    /// [`Self::record_modes`] stores, plus the `pulse`, the order board as
    /// it was when the call started (`board_before`, every slot; empty for
    /// a call without a board) and every row's [`RoutineRow`] before
    /// (`rows_in`) and after (`rows_out`). The replay restores the board
    /// and re-decides decisions, modes and routine rows bit for bit.
    /// Writes the file as format 10.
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
            None,
            None,
            Some((pulse, rows_in, rows_out, board_before)),
        )
    }

    /// Record one decision call on the life path
    /// ([`CpuThinker::think_batch_life`]) after it ran: what
    /// [`Self::record`] stores, each row's mode after the call (`modes`, for
    /// a brain with modes, else `None`), the call's `pulse` and `residents`,
    /// and each row's resident state before the call (`life_before`,
    /// [`LIFE_ROW_WORDS`] words per row from [`LifeTable::row_words`], taken
    /// before the think call) and after it (read from `life` now). The replay
    /// re-decides the call from `life_before` and checks the decisions, the
    /// modes and every resident's state after the call bit for bit, so the
    /// record needs nothing before it: a window that starts here re-decides.
    /// Allocates nothing. The file becomes replay format 11.
    #[allow(clippy::too_many_arguments)]
    pub fn record_life(
        &mut self,
        state_version: u64,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        before: &[Decision],
        after: &[Decision],
        report: &ThinkReport,
        modes: Option<&[ModeState]>,
        pulse: u64,
        residents: &[u32],
        life_before: &[u32],
        life: &LifeTable,
    ) -> Result<()> {
        let rows = candidates.len();
        if let Some(m) = modes {
            if m.len() != rows {
                return Err(CoreError::LengthMismatch {
                    expected: rows,
                    got: m.len(),
                });
            }
        }
        if residents.len() != rows {
            return Err(CoreError::LengthMismatch {
                expected: rows,
                got: residents.len(),
            });
        }
        if life_before.len() != rows * LIFE_ROW_WORDS {
            return Err(CoreError::LengthMismatch {
                expected: rows * LIFE_ROW_WORDS,
                got: life_before.len(),
            });
        }
        if residents.iter().any(|&r| r >= life.max_residents()) {
            return Err(CoreError::InvalidId("resident index out of range"));
        }
        self.record_impl(
            state_version,
            raw,
            row_stride,
            candidates,
            before,
            after,
            report,
            modes,
            None,
            Some((pulse, residents, life_before, LifeAfter::Table(life))),
            None,
        )
    }

    /// [`Self::record_life`] with the residents' state after the call given
    /// as words too (`life_after`, [`LIFE_ROW_WORDS`] per row) instead of
    /// read from a table: for tools that re-encode or stream a recorded call
    /// ([`ReplayRecord::life`] holds both). Allocates nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn record_life_words(
        &mut self,
        state_version: u64,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        before: &[Decision],
        after: &[Decision],
        report: &ThinkReport,
        modes: Option<&[ModeState]>,
        pulse: u64,
        residents: &[u32],
        life_before: &[u32],
        life_after: &[u32],
    ) -> Result<()> {
        let rows = candidates.len();
        if let Some(m) = modes {
            if m.len() != rows {
                return Err(CoreError::LengthMismatch {
                    expected: rows,
                    got: m.len(),
                });
            }
        }
        if residents.len() != rows {
            return Err(CoreError::LengthMismatch {
                expected: rows,
                got: residents.len(),
            });
        }
        for w in [life_before, life_after] {
            if w.len() != rows * LIFE_ROW_WORDS {
                return Err(CoreError::LengthMismatch {
                    expected: rows * LIFE_ROW_WORDS,
                    got: w.len(),
                });
            }
        }
        self.record_impl(
            state_version,
            raw,
            row_stride,
            candidates,
            before,
            after,
            report,
            modes,
            None,
            Some((pulse, residents, life_before, LifeAfter::Words(life_after))),
            None,
        )
    }

    /// Record one [`CpuThinker::think`] call after it ran, with every
    /// option it used: candidate runs and list, action outcomes,
    /// fixed-point rows (as their integers), the chosen candidates, each
    /// row's mode and the life call ([`ThinkCall`]). The replay re-decides
    /// it the same way and checks the decisions, report, modes, chosen
    /// candidates and resident states bit for bit. A why snapshot changes
    /// no decision and is not stored. A call that used none of candidates,
    /// outcomes, chosen candidates or fixed-point rows is stored as the
    /// older record ([`Self::record`], [`Self::record_modes`],
    /// [`Self::record_life`]), so its file keeps the older format; any
    /// other makes the file format 12. `row_stride` must be the adapter's
    /// field count (`LengthMismatch` otherwise) and the inputs exactly
    /// `rows * row_stride` values (`InvalidShape` otherwise; a reader
    /// refuses any other `in_len`), also when it is stored as an older
    /// record. Drops the oldest records to make room; a call larger than the whole ring is refused.
    /// Allocates nothing.
    ///
    /// For a batch split with [`CpuThinker::think_range`], record the whole
    /// batch once, with a report whose counts are the ranges' sums.
    pub fn record_think(&mut self, call: &ThinkCall<'_>) -> Result<()> {
        let rows = call.npcs.len();
        self.check_think_inputs(rows, call.inputs.len(), call.row_stride)?;
        let len_ok = |got: usize, want: usize| {
            if got == want {
                Ok(())
            } else {
                Err(CoreError::LengthMismatch {
                    expected: want,
                    got,
                })
            }
        };
        for n in [call.before.len(), call.after.len()]
            .into_iter()
            .chain(call.modes.map(<[ModeState]>::len))
            .chain(call.outcomes.map(<[u32]>::len))
            .chain(call.out_candidate.map(<[u32]>::len))
        {
            len_ok(n, rows)?;
        }
        if let Some(l) = &call.life {
            len_ok(l.residents.len(), rows)?;
            len_ok(l.before.len(), rows * LIFE_ROW_WORDS)?;
            match l.after {
                LifeAfter::Words(w) => len_ok(w.len(), rows * LIFE_ROW_WORDS)?,
                LifeAfter::Table(t) => {
                    if l.residents.iter().any(|&r| r >= t.max_residents()) {
                        return Err(CoreError::InvalidId("resident index out of range"));
                    }
                }
            }
        }
        if let Some(sq) = &call.squad {
            len_ok(sq.before.len(), rows)?;
            len_ok(sq.after.len(), rows)?;
            if sq.shared_claims_before.len() > u32::MAX as usize {
                return Err(CoreError::InvalidShape(
                    "shared token board too large to record",
                ));
            }
        }
        if let Some(rt) = &call.routine {
            len_ok(rt.before.len(), rows)?;
            len_ok(rt.after.len(), rows)?;
            if rt.board.len() > u32::MAX as usize {
                return Err(CoreError::InvalidShape("order board too large to record"));
            }
        }
        let need_extra = self
            .target_features
            .saturating_sub(crate::brain::MAX_TARGET_FEATURES);
        if let Some(ex) = call.target_features_extra {
            if ex.count > MAX_SIDE_TARGET_FEATURES {
                return Err(CoreError::InvalidShape(
                    "extra target_features count exceeds MAX_SIDE_TARGET_FEATURES (12)",
                ));
            }
            if ex.count == 0 && (!ex.row_features.is_empty() || !ex.cand_features.is_empty()) {
                return Err(CoreError::InvalidShape(
                    "extra target_features count is 0 with non-empty feature slices",
                ));
            }
            if ex.count < need_extra {
                return Err(CoreError::InvalidShape(
                    "extra target_features count is smaller than the brain needs",
                ));
            }
            if !ex.row_features.is_empty() {
                let expected = rows
                    .checked_mul(MAX_TARGETS)
                    .and_then(|n| n.checked_mul(ex.count))
                    .ok_or(CoreError::CapacityExceeded(
                        "extra row_features length overflow",
                    ))?;
                len_ok(ex.row_features.len(), expected)?;
            } else if call.candidates.is_none() && need_extra > 0 && rows > 0 {
                return Err(CoreError::InvalidShape(
                    "extra row_features required when brain has > 4 target features without candidates",
                ));
            }
            if !ex.cand_features.is_empty() {
                let Some(c) = call.candidates else {
                    return Err(CoreError::InvalidShape(
                        "extra cand_features provided without CandidateSet",
                    ));
                };
                let expected =
                    c.list
                        .len()
                        .checked_mul(ex.count)
                        .ok_or(CoreError::CapacityExceeded(
                            "extra cand_features length overflow",
                        ))?;
                len_ok(ex.cand_features.len(), expected)?;
            } else if let Some(c) = call.candidates {
                if need_extra > 0 && !c.list.is_empty() {
                    return Err(CoreError::InvalidShape(
                        "extra cand_features required when brain has > 4 target features with candidate_list",
                    ));
                }
            }
        } else if need_extra > 0 {
            return Err(CoreError::InvalidShape(
                "brain declares more than 4 target features: pass ExtraTargetFeatures",
            ));
        }
        if !call.has_options() {
            let raw = match call.inputs {
                Inputs::F32(x) => x,
                _ => unreachable!("has_options: f32 rows"),
            };
            return self.record_impl(
                call.state_version,
                raw,
                call.row_stride,
                call.npcs,
                call.before,
                call.after,
                &ThinkReport {
                    think_options: 0,
                    ..*call.report
                },
                call.modes,
                None,
                call.life.map(|l| (l.pulse, l.residents, l.before, l.after)),
                None,
            );
        }
        if let Some(c) = &call.candidates {
            c.check(rows, call.squad.is_some())?;
        }
        if call.life.as_ref().is_some_and(|l| !l.states_ok()) {
            return Err(CoreError::InvalidInput(BAD_LIFE_ROWS));
        }
        // Checked on entry: `n_in == rows * row_stride`.
        let n_in = call.inputs.len();
        let list = call.candidates.map_or(0, |c| c.list.len());
        if rows == 0
            || rows > u32::MAX as usize
            || n_in > u32::MAX as usize
            || list > u32::MAX as usize
            || call.row_stride > u32::MAX as usize
        {
            return Err(CoreError::InvalidShape(
                "think record of 0 rows, or a count past u32",
            ));
        }
        let fmt = match call.inputs {
            Inputs::F32(_) => INPUT_F32,
            Inputs::Q16_16(_) => INPUT_Q16_16,
            Inputs::Q48_16(_) => INPUT_Q48_16,
        };
        let flag = |on: bool, f: u32| if on { f } else { 0 };
        let (extra_count, side_mask) = match call.target_features_extra {
            Some(ex) if ex.count > 0 => (
                ex.count,
                flag(!ex.row_features.is_empty(), SIDE_HAS_ROW)
                    | flag(!ex.cand_features.is_empty(), SIDE_HAS_CAND),
            ),
            _ => (0, 0),
        };
        let flags = flag(call.modes.is_some(), THINK_MODES)
            | flag(call.life.is_some(), THINK_LIFE)
            | flag(call.candidates.is_some(), THINK_CANDIDATES)
            | flag(call.outcomes.is_some(), THINK_OUTCOMES)
            | flag(call.out_candidate.is_some(), THINK_OUT_CANDIDATE)
            | flag(call.checked, THINK_CHECKED)
            | flag(call.squad.is_some(), THINK_SQUAD)
            | flag(call.routine.is_some(), THINK_ROUTINE)
            | flag(extra_count > 0, THINK_TARGET_SIDE);
        let n_claims = call.squad.map_or(0, |sq| sq.shared_claims_before.len());
        let n_board = call.routine.map_or(0, |rt| rt.board.len());
        let cap = self.ring.len();
        let need = think_record_words_ex(
            rows,
            n_in,
            flags,
            fmt,
            list,
            n_claims,
            n_board,
            extra_count,
            side_mask,
        )
        .filter(|&n| n <= cap)
        .ok_or(CoreError::CapacityExceeded(
            "one think call is larger than the replay ring",
        ))?;
        while cap - self.len < need {
            self.drop_oldest();
        }
        let pos = (self.head + self.len) % cap;
        let sv = call.state_version;
        let (pulse, budget) = call.life.map_or((0, 0), |l| (l.pulse, self.plan_budget));
        let mut w = RingWriter::new(&mut self.ring, pos);
        w.put_all(&[
            RECORD_MARKER_THINK,
            rows as u32,
            call.row_stride as u32,
            n_in as u32,
            sv as u32,
            (sv >> 32) as u32,
            flags,
            fmt,
            list as u32,
            pulse as u32,
            (pulse >> 32) as u32,
            budget,
        ]);
        if flags & (THINK_SQUAD | THINK_ROUTINE | THINK_TARGET_SIDE) != 0 {
            let rt_pulse = call.routine.map_or(0, |rt| rt.pulse);
            w.put_all(&[
                n_claims as u32,
                rt_pulse as u32,
                (rt_pulse >> 32) as u32,
                n_board as u32,
            ]);
            if flags & THINK_TARGET_SIDE != 0 {
                w.put_all(&[extra_count as u32, side_mask]);
            }
        }
        match call.inputs {
            Inputs::F32(x) => w.put_all(bytemuck::cast_slice(x)),
            Inputs::Q16_16(x) => w.put_all(bytemuck::cast_slice(x)),
            Inputs::Q48_16(x) => x.iter().for_each(|&v| {
                w.put(v as u32);
                w.put((v as u64 >> 32) as u32);
            }),
        }
        w.put_all(bytemuck::cast_slice(call.npcs));
        w.put_all(bytemuck::cast_slice(call.before));
        w.put_all(bytemuck::cast_slice(call.after));
        for m in call.modes.unwrap_or(&[]) {
            w.put_all(&[m.mode_id, m.mode_age_pulses, m.from_mode_id, m.transition]);
        }
        if let Some(c) = &call.candidates {
            w.put_all(bytemuck::cast_slice(c.runs));
            w.put_all(bytemuck::cast_slice(c.list));
        }
        w.put_all(call.out_candidate.unwrap_or(&[]));
        w.put_all(call.outcomes.unwrap_or(&[]));
        if let Some(l) = &call.life {
            w.put_all(l.residents);
            w.put_all(l.before);
            match l.after {
                LifeAfter::Table(table) => {
                    for &r in l.residents {
                        // Checked above: every resident is in range.
                        w.put_all(&table.row_words(r).unwrap_or([0; LIFE_ROW_WORDS]));
                    }
                }
                LifeAfter::Words(words) => w.put_all(words),
            }
        }
        if let Some(sq) = &call.squad {
            for q in sq.before.iter().chain(sq.after) {
                w.put_all(&[
                    q.squad_id,
                    q.role_id,
                    q.role_age_pulses,
                    q.token_id,
                    q.target_id,
                    q.target_age_pulses,
                ]);
            }
            for &(pool_hash, target_id, count) in sq.shared_claims_before {
                w.put_all(&[pool_hash as u32, (pool_hash >> 32) as u32, target_id, count]);
            }
        }
        if let Some(rt) = &call.routine {
            for r in rt.before.iter().chain(rt.after) {
                w.put_all(rrow_words(r));
            }
            for sl in rt.board {
                w.put_all(&slot_words(sl));
            }
        }
        if let Some(ex) = call.target_features_extra.filter(|e| e.count > 0) {
            w.put_all(bytemuck::cast_slice(ex.row_features));
            w.put_all(bytemuck::cast_slice(ex.cand_features));
        }
        w.put_all(&report_words(call.report));
        self.len += need;
        self.records += 1;
        self.thinks += 1;
        if call.life.is_some() {
            self.lives += 1;
        }
        if call.squad.is_some() {
            self.squad_records += 1;
        }
        if call.routine.is_some() {
            self.routines += 1;
        }
        Ok(())
    }

    /// Store one life event (see [`LifeTable::push_event_recorded`] and
    /// [`LifeTable::clear_recorded`], which have checked it). Allocates
    /// nothing.
    pub(crate) fn record_life_op(&mut self, op: u32, resident: u32, value: u64) -> Result<()> {
        let cap = self.ring.len();
        let n = op_words(op);
        if n > cap {
            return Err(CoreError::CapacityExceeded(
                "a life event is larger than the replay ring",
            ));
        }
        while cap - self.len < n {
            self.drop_oldest();
        }
        let pos = (self.head + self.len) % cap;
        let words = [
            RECORD_MARKER_LIFE_OP,
            op,
            resident,
            value as u32,
            (value >> 32) as u32,
        ];
        RingWriter::new(&mut self.ring, pos).put_all(&words[..n]);
        self.len += n;
        self.life_ops += 1;
        Ok(())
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
        squad: Option<(&[SquadRow], &[SquadRow])>,
        life: Option<(u64, &[u32], &[u32], LifeAfter<'_>)>,
        routine: Option<RoutineIn<'_>>,
    ) -> Result<()> {
        if report.think_options != 0 {
            return Err(CoreError::InvalidInput(
                "this record cannot hold the call's think options (candidates, outcomes, \
                 fixed-point rows): record it with record_think",
            ));
        }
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
        self.check_stride(row_stride)?;
        if let Some((pulse, residents, before, after)) = life {
            let l = ThinkCallLife {
                pulse,
                residents,
                before,
                after,
            };
            if !l.states_ok() {
                return Err(CoreError::InvalidInput(BAD_LIFE_ROWS));
            }
        }
        let mode_words = if modes.is_some() {
            MODE_WORDS
        } else if squad.is_some() {
            2 * SQUAD_WORDS
        } else {
            0
        };
        let need = if let Some(rt) = routine {
            routine_record_words(rows, raw.len(), rt.3.len())
        } else if life.is_some() {
            life_record_words(rows, raw.len(), modes.is_some())
        } else {
            HEAD_WORDS + raw.len() + rows * (CAND_WORDS + 2 * DEC_WORDS + mode_words) + REPORT_WORDS
        };
        let cap = self.ring.len();
        if need > cap {
            return Err(CoreError::CapacityExceeded(
                "one decision call is larger than the replay ring",
            ));
        }
        while cap - self.len < need {
            self.drop_oldest();
        }
        let pos = (self.head + self.len) % cap;
        let plan_budget = self.plan_budget;
        let mut w = RingWriter::new(&mut self.ring, pos);
        w.put(match (&life, modes.is_some(), squad.is_some()) {
            _ if routine.is_some() => RECORD_MARKER_ROUTINE,
            (Some(_), ..) => RECORD_MARKER_LIFE,
            (None, true, _) => RECORD_MARKER_MODES,
            (None, false, true) => RECORD_MARKER_SQUAD,
            (None, false, false) => RECORD_MARKER,
        });
        w.put_all(&[
            rows as u32,
            row_stride as u32,
            raw.len() as u32,
            state_version as u32,
            (state_version >> 32) as u32,
        ]);
        if let Some((pulse, _, _, board)) = routine {
            w.put_all(&[pulse as u32, (pulse >> 32) as u32, board.len() as u32]);
        }
        if let Some((pulse, ..)) = life {
            w.put_all(&[
                if modes.is_some() { LIFE_FLAG_MODES } else { 0 },
                pulse as u32,
                (pulse >> 32) as u32,
                plan_budget,
            ]);
        }
        w.put_all(bytemuck::cast_slice(raw));
        w.put_all(bytemuck::cast_slice(candidates));
        w.put_all(bytemuck::cast_slice(before));
        w.put_all(bytemuck::cast_slice(after));
        for m in modes.unwrap_or(&[]) {
            w.put_all(&[m.mode_id, m.mode_age_pulses, m.from_mode_id, m.transition]);
        }
        if let Some((_, rows_in, rows_out, board)) = routine {
            for r in rows_in.iter().chain(rows_out) {
                w.put_all(rrow_words(r));
            }
            for sl in board {
                w.put_all(&slot_words(sl));
            }
        }
        if let Some((sb, sa)) = squad {
            for q in sb.iter().chain(sa) {
                w.put_all(&[
                    q.squad_id,
                    q.role_id,
                    q.role_age_pulses,
                    q.token_id,
                    q.target_id,
                    q.target_age_pulses,
                ]);
            }
        }
        if let Some((_, residents, life_before, src)) = life {
            w.put_all(residents);
            w.put_all(life_before);
            match src {
                LifeAfter::Table(table) => {
                    for &r in residents {
                        // Checked by `record_life`: every resident is in range.
                        w.put_all(&table.row_words(r).unwrap_or([0; LIFE_ROW_WORDS]));
                    }
                }
                LifeAfter::Words(words) => w.put_all(words),
            }
        }
        w.put_all(&report_words(report));
        self.len += need;
        self.records += 1;
        self.squad_records += u64::from(squad.is_some());
        self.routines += u64::from(routine.is_some());
        if life.is_some() {
            self.lives += 1;
        }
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
        let pos = (self.head + self.len) % cap;
        let mut w = RingWriter::new(&mut self.ring, pos);
        w.put_all(&[
            RECORD_MARKER_PERCEPTION,
            inputs.len() as u32,
            noises.len() as u32,
            first_row,
        ]);
        w.put_all(words_of(memory.config()));
        w.put_all(words_of(binding));
        for inp in inputs {
            w.put_all(memory.row_words(inp.row)?);
            w.put_all(words_of(inp));
        }
        for ev in noises {
            w.put_all(words_of(ev));
        }
        self.len += need;
        self.perceptions += 1;
        Ok(())
    }

    fn drop_oldest(&mut self) {
        let cap = self.ring.len();
        if self.ring[self.head] == RECORD_MARKER_LIFE_OP {
            let n = op_words(self.ring[(self.head + 1) % cap]);
            self.head = (self.head + n) % cap;
            self.len -= n;
            self.life_ops -= 1;
            return;
        }
        if self.ring[self.head] == RECORD_MARKER_LIFE {
            let at = |k: usize| self.ring[(self.head + k) % cap] as usize;
            let n = life_record_words(at(1), at(3), at(HEAD_WORDS) as u32 & LIFE_FLAG_MODES != 0);
            self.head = (self.head + n) % cap;
            self.len -= n;
            self.records -= 1;
            self.lives -= 1;
            self.dropped += 1;
            return;
        }
        if self.ring[self.head] == RECORD_MARKER_THINK {
            let at = |k: usize| self.ring[(self.head + k) % cap];
            let flags = at(HEAD_WORDS);
            let (n_claims, n_board, extra_count, side_mask) = if flags & THINK_TARGET_SIDE != 0 {
                (
                    at(THINK_HEAD_WORDS) as usize,
                    at(THINK_HEAD_WORDS + 3) as usize,
                    at(THINK_HEAD_WORDS + 4) as usize,
                    at(THINK_HEAD_WORDS + 5),
                )
            } else if flags & (THINK_SQUAD | THINK_ROUTINE) != 0 {
                (
                    at(THINK_HEAD_WORDS) as usize,
                    at(THINK_HEAD_WORDS + 3) as usize,
                    0,
                    0,
                )
            } else {
                (0, 0, 0, 0)
            };
            // The record was written with these counts: it fits the ring.
            let n = think_record_words_ex(
                at(1) as usize,
                at(3) as usize,
                flags,
                at(HEAD_WORDS + 1),
                at(HEAD_WORDS + 2) as usize,
                n_claims,
                n_board,
                extra_count,
                side_mask,
            )
            .unwrap_or(self.len);
            self.head = (self.head + n) % cap;
            self.len -= n;
            self.records -= 1;
            self.thinks -= 1;
            self.lives -= u64::from(flags & THINK_LIFE != 0);
            self.squad_records -= u64::from(flags & THINK_SQUAD != 0);
            self.routines -= u64::from(flags & THINK_ROUTINE != 0);
            self.dropped += 1;
            return;
        }
        if self.ring[self.head] == RECORD_MARKER_ROUTINE {
            let at = |k: usize| self.ring[(self.head + k) % cap] as usize;
            let n = routine_record_words(at(1), at(3), at(HEAD_WORDS + 2));
            self.head = (self.head + n) % cap;
            self.len -= n;
            self.records -= 1;
            self.routines -= 1;
            self.dropped += 1;
            return;
        }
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
        let marker = self.ring[self.head];
        let mode_words = match marker {
            RECORD_MARKER_MODES => MODE_WORDS,
            RECORD_MARKER_SQUAD => 2 * SQUAD_WORDS,
            _ => 0,
        };
        self.squad_records -= u64::from(marker == RECORD_MARKER_SQUAD);
        let rows = self.ring[(self.head + 1) % cap] as usize;
        let raw_len = self.ring[(self.head + 3) % cap] as usize;
        let n =
            HEAD_WORDS + raw_len + rows * (CAND_WORDS + 2 * DEC_WORDS + mode_words) + REPORT_WORDS;
        self.head = (self.head + n) % cap;
        self.len -= n;
        self.records -= 1;
        self.dropped += 1;
    }

    /// The file header: format `version`, `words` body words.
    fn head_bytes(&self, version: u32, words: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(36 + self.brain.len() + self.adapter.len());
        self.head_into(&mut out, version, words, self.records, self.dropped);
        out
    }

    /// The file header, from the allocator's answer: `records` calls and
    /// `dropped` dropped before them.
    fn try_head(&self, version: u32, records: u64, dropped: u64) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.try_reserve_exact(36 + self.brain.len() + self.adapter.len())
            .map_err(|_| out_of_memory())?;
        self.head_into(&mut out, version, 0, records, dropped);
        Ok(out)
    }

    fn head_into(&self, out: &mut Vec<u8>, version: u32, words: usize, records: u64, dropped: u64) {
        out.extend_from_slice(&REPLAY_MAGIC.to_le_bytes());
        for v in [
            version,
            crate::dmath::DECISION_MATH_VERSION,
            self.brain.len() as u32,
            self.adapter.len() as u32,
            records as u32,
            dropped.min(u64::from(u32::MAX)) as u32,
            words as u32,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.brain);
        out.extend_from_slice(self.adapter.as_bytes());
    }

    /// The first [`HEAD_SCAN`] words of the record of `n` words at ring
    /// word `at` (0 past its end), across the ring's end.
    fn head_at(&self, at: usize, n: usize) -> [u32; HEAD_SCAN] {
        let cap = self.ring.len();
        let mut h = [0; HEAD_SCAN];
        for (k, x) in h.iter_mut().enumerate().take(n) {
            *x = self.ring[(at + k) % cap];
        }
        h
    }

    /// The ring's words from `at`, `left` of them: the encoder and the copy
    /// buffer (for a record across the ring's end) that code them, every
    /// byte they need reserved now from the allocator's answer, so a
    /// refusal is an error before anything is written, and coding the
    /// frames then allocates nothing more. What it holds: per class and
    /// section the longest such section of the records (about one record of
    /// each kind), one frame of the longest record (at most about 2.25
    /// times its bytes) and the longest record that wraps.
    fn frame_room(&self, mut at: usize, mut left: usize) -> Result<(FrameEncoder, Vec<u32>)> {
        let cap = self.ring.len();
        let mut lens = [[0usize; frames::MAX_SECTIONS]; 3];
        let (mut most, mut wraps) = (0, 0);
        while left > 0 {
            let n = self.words_at(at);
            let head = self.head_at(at, n);
            let (cuts, k) = split_sections_of(&head[..n.min(HEAD_SCAN)], n);
            let class = &mut lens[frames::class_of(head[0])];
            for (l, &c) in class.iter_mut().zip(&cuts[..k]) {
                *l = (*l).max(c);
            }
            most = most.max(n);
            if at + n > cap {
                wraps = wraps.max(n);
            }
            at = (at + n) % cap;
            left -= n;
        }
        let enc = FrameEncoder::with_room(&lens, most)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(wraps).map_err(|_| out_of_memory())?;
        Ok((enc, buf))
    }

    /// Where the window of the last `keep` decision calls starts in the
    /// ring (with the perception and life events before the first of
    /// them), and its words: what [`trim_replay`] keeps of the file.
    fn window(&self, keep: u64) -> (usize, usize) {
        if keep >= self.records {
            return (self.head, self.len);
        }
        if keep == 0 {
            return (self.head, 0);
        }
        let cap = self.ring.len();
        let (mut at, mut left, mut seen) = (self.head, self.len, 0u64);
        while seen < self.records - keep {
            let n = self.words_at(at);
            seen += u64::from(frames::is_decision(self.ring[at]));
            at = (at + n) % cap;
            left -= n;
        }
        (at, left)
    }

    /// The words of the record at ring word `at`.
    fn words_at(&self, at: usize) -> usize {
        let cap = self.ring.len();
        let w = |k: usize| self.ring[(at + k) % cap];
        let u = |k: usize| w(k) as usize;
        match w(0) {
            RECORD_MARKER_LIFE_OP => op_words(w(1)),
            RECORD_MARKER_LIFE => {
                life_record_words(u(1), u(3), w(HEAD_WORDS) & LIFE_FLAG_MODES != 0)
            }
            // The record was written with these counts: it fits the ring.
            RECORD_MARKER_THINK => {
                let flags = w(HEAD_WORDS);
                let (n_claims, n_board, extra_count, side_mask) = if flags & THINK_TARGET_SIDE != 0
                {
                    (
                        u(THINK_HEAD_WORDS),
                        u(THINK_HEAD_WORDS + 3),
                        u(THINK_HEAD_WORDS + 4),
                        w(THINK_HEAD_WORDS + 5),
                    )
                } else if flags & (THINK_SQUAD | THINK_ROUTINE) != 0 {
                    (u(THINK_HEAD_WORDS), u(THINK_HEAD_WORDS + 3), 0, 0)
                } else {
                    (0, 0, 0, 0)
                };
                think_record_words_ex(
                    u(1),
                    u(3),
                    flags,
                    w(HEAD_WORDS + 1),
                    u(HEAD_WORDS + 2),
                    n_claims,
                    n_board,
                    extra_count,
                    side_mask,
                )
                .unwrap_or(self.len)
            }
            RECORD_MARKER_ROUTINE => routine_record_words(u(1), u(3), u(HEAD_WORDS + 2)),
            RECORD_MARKER_PERCEPTION => perception_words(u(1), u(2)),
            m => {
                let mw = match m {
                    RECORD_MARKER_MODES => MODE_WORDS,
                    RECORD_MARKER_SQUAD => 2 * SQUAD_WORDS,
                    _ => 0,
                };
                HEAD_WORDS + u(3) + u(1) * (CAND_WORDS + 2 * DEC_WORDS + mw) + REPORT_WORDS
            }
        }
    }

    /// Code the ring's records from word `at` (`left` words), oldest
    /// first, as format-13 frames, handing each frame to `emit`; the body's
    /// bytes. One record at a time: a record that wraps the ring's end is
    /// copied once into `buf`. With `enc` and `buf` from
    /// [`Self::frame_room`] for the same words, it allocates nothing.
    fn frames<E>(
        &self,
        enc: &mut FrameEncoder,
        buf: &mut Vec<u32>,
        (mut at, mut left): (usize, usize),
        mut emit: impl FnMut(&[u8]) -> std::result::Result<(), E>,
    ) -> std::result::Result<usize, E> {
        let cap = self.ring.len();
        let mut bytes = 0;
        // Reserved by `frame_room` (to_bytes starts from nothing).
        let room = enc.frame.capacity() > 0;
        let room_was = (enc.frame.capacity(), enc.bases.capacity(), buf.capacity());
        while left > 0 {
            let n = self.words_at(at);
            let frame = if at + n <= cap {
                enc.frame(&self.ring[at..at + n])
            } else {
                buf.clear();
                buf.extend_from_slice(&self.ring[at..]);
                buf.extend_from_slice(&self.ring[..n - (cap - at)]);
                enc.frame(buf)
            };
            emit(frame)?;
            bytes += frame.len();
            at = (at + n) % cap;
            left -= n;
            debug_assert!(
                !room || room_was == (enc.frame.capacity(), enc.bases.capacity(), buf.capacity()),
                "coding a frame grew the scratch frame_room reserved"
            );
        }
        Ok(bytes)
    }

    /// Format 15 when any record in `(at, left)` is a `RECT` with
    /// `THINK_TARGET_SIDE`, format 14 when any has `THINK_SQUAD` or
    /// `THINK_ROUTINE`, else format 13 (`COMPACT_FORMAT`).
    fn window_format(&self, (mut at, mut left): (usize, usize)) -> u32 {
        let cap = self.ring.len();
        let mut ver = COMPACT_FORMAT;
        while left > 0 {
            let n = self.words_at(at);
            if self.ring[at] == RECORD_MARKER_THINK {
                let fl = self.ring[(at + HEAD_WORDS) % cap];
                if fl & THINK_TARGET_SIDE != 0 {
                    return REPLAY_FORMAT_VERSION;
                }
                if fl & (THINK_SQUAD | THINK_ROUTINE) != 0 {
                    ver = ver.max(SQUAD_ROUTINE_FORMAT);
                }
            }
            at = (at + n) % cap;
            left -= n;
        }
        ver
    }

    /// The whole log as one file: brain bytes, adapter text, then the records
    /// oldest first, as replay format 13 (or 14 when a think record holds
    /// squad/routine state); a log with no record is the empty format-6
    /// file (what live attach sends as its hello). Call it off the pulse; it
    /// allocates the file image.
    pub fn to_bytes(&self) -> Vec<u8> {
        if self.len == 0 {
            return self.head_bytes(6, 0);
        }
        let ver = self.window_format((self.head, self.len));
        let mut out = self.head_bytes(ver, 0);
        let mut enc = FrameEncoder::default();
        let mut buf = Vec::new();
        let Ok(bytes) = self.frames(&mut enc, &mut buf, (self.head, self.len), |f| {
            out.extend_from_slice(f);
            Ok::<(), std::convert::Infallible>(())
        });
        out.extend_from_slice(&frames::check_frame(frames::file_hash(&out)));
        let words = (bytes + frames::CHECK_FRAME) / 4;
        out[32..36].copy_from_slice(&(words as u32).to_le_bytes());
        out
    }

    /// [`Self::to_bytes`], every allocation from the allocator's answer: a
    /// refusal is [`CoreError::CapacityExceeded`], never an abort.
    pub fn try_to_bytes(&self) -> Result<Vec<u8>> {
        if self.len == 0 {
            return self.try_head(6, self.records, self.dropped);
        }
        let ver = self.window_format((self.head, self.len));
        let mut out = self.try_head(ver, self.records, self.dropped)?;
        let (mut enc, mut buf) = self.frame_room(self.head, self.len)?;
        let bytes = self.frames(&mut enc, &mut buf, (self.head, self.len), |f| {
            out.try_reserve(f.len()).map_err(|_| out_of_memory())?;
            out.extend_from_slice(f);
            Ok(())
        })?;
        out.try_reserve(frames::CHECK_FRAME)
            .map_err(|_| out_of_memory())?;
        out.extend_from_slice(&frames::check_frame(frames::file_hash(&out)));
        let words = (bytes + frames::CHECK_FRAME) / 4;
        out[32..36].copy_from_slice(&(words as u32).to_le_bytes());
        Ok(out)
    }

    /// Write [`Self::to_bytes`] to `path`, frame by frame: the file is never
    /// held whole in memory. What it allocates, all of it before the file is
    /// opened and from the allocator's answer (a refusal is
    /// [`CoreError::CapacityExceeded`] and the file is not touched): the
    /// header, a 64 KiB write buffer and `frame_room`'s scratch,
    /// which scales with the longest recorded call, not with the ring
    /// (3.3 to 4.3 times its size: 40 to 52 MiB at 10,000 rows).
    pub fn write(&self, path: &Path) -> Result<()> {
        self.write_window(path, self.records)
    }

    /// [`Self::write`] of the last `keep` decision calls (all when `keep`
    /// is at least [`Self::records`]): the bytes of
    /// [`Self::to_bytes_last`], streamed.
    fn write_window(&self, path: &Path, keep: u64) -> Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        const BUF: usize = 64 << 10;
        let fail =
            |e: std::io::Error| CoreError::file("replay file", path, e.kind(), "cannot be written");
        let keep = keep.min(self.records);
        let dropped = self.dropped + (self.records - keep);
        if self.len == 0 {
            let head = self.try_head(6, self.records, self.dropped)?;
            return std::fs::write(path, head).map_err(fail);
        }
        let window = self.window(keep);
        let ver = self.window_format(window);
        // Everything it needs, before the file is opened.
        let head = self.try_head(ver, keep, dropped)?;
        let (mut enc, mut buf) = self.frame_room(window.0, window.1)?;
        let mut out: Vec<u8> = Vec::new();
        out.try_reserve_exact(BUF).map_err(|_| out_of_memory())?;
        let mut f = std::fs::File::create(path).map_err(fail)?;
        f.write_all(&head).map_err(fail)?;
        // The checksum runs as the frames go out (the header's words is 0
        // in `head`, as the checksum reads it).
        let mut hash = frames::file_hash(&head);
        let bytes = self
            .frames(&mut enc, &mut buf, window, |fr| {
                hash.update(fr);
                if out.len() + fr.len() > BUF {
                    f.write_all(&out)?;
                    out.clear();
                }
                if fr.len() > BUF {
                    f.write_all(fr)
                } else {
                    out.extend_from_slice(fr);
                    Ok(())
                }
            })
            .map_err(fail)?;
        f.write_all(&out).map_err(fail)?;
        f.write_all(&frames::check_frame(hash)).map_err(fail)?;
        let words = (bytes + frames::CHECK_FRAME) / 4;
        f.seek(SeekFrom::Start(32)).map_err(fail)?;
        f.write_all(&(words as u32).to_le_bytes()).map_err(fail)?;
        f.flush().map_err(fail)
    }

    /// [`Self::to_bytes`] of the last `keep_calls` decision calls only
    /// ([`trim_replay`]): what a crash dump that keeps the last seconds
    /// writes. Call it off the pulse.
    pub fn to_bytes_last(&self, keep_calls: u64) -> Vec<u8> {
        let all = self.to_bytes();
        // The ring always walks: trimming its own image cannot fail.
        trim_replay(&all, keep_calls).unwrap_or(all)
    }

    /// Write [`Self::to_bytes_last`] to `path`, frame by frame from the
    /// ring (the window starts with a key frame), allocating what
    /// [`Self::write`] does for the window's calls, from the allocator's
    /// answer.
    pub fn write_last(&self, path: &Path, keep_calls: u64) -> Result<()> {
        self.write_window(path, keep_calls)
    }
}

/// Words one record of `rows` rows with `stride` raw floats per row takes.
fn record_words(rows: usize, stride: usize) -> usize {
    HEAD_WORDS + rows * stride + rows * (CAND_WORDS + 2 * DEC_WORDS) + REPORT_WORDS
}

/// Appends words to the replay ring from `pos`, wrapping at its end; the
/// caller has made room for everything it appends. One compare per word
/// and no division (a `% capacity` per word was most of a record's cost),
/// and a slice is copied in at most two pieces: the words land exactly
/// where the word-at-a-time loop put them.
struct RingWriter<'a> {
    ring: &'a mut [u32],
    pos: usize,
}

impl<'a> RingWriter<'a> {
    fn new(ring: &'a mut [u32], pos: usize) -> Self {
        Self { ring, pos }
    }

    #[inline]
    fn put(&mut self, v: u32) {
        self.ring[self.pos] = v;
        self.pos += 1;
        if self.pos == self.ring.len() {
            self.pos = 0;
        }
    }

    fn put_all(&mut self, words: &[u32]) {
        let cap = self.ring.len();
        let (head, tail) = words.split_at(words.len().min(cap - self.pos));
        self.ring[self.pos..self.pos + head.len()].copy_from_slice(head);
        self.ring[..tail.len()].copy_from_slice(tail);
        self.pos = if tail.is_empty() {
            self.pos + head.len()
        } else {
            tail.len()
        };
        if self.pos == cap {
            self.pos = 0;
        }
    }
}

/// The report's first `REPORT_WORDS` words (the reserved tail is not stored),
/// with `measured_cpu_ns` (words 6 and 7) written as 0: it is wall time, not
/// part of the decision, and the same calls must give the same file bytes.
/// The words stay in the format; a replay never compares them.
fn report_words(r: &ThinkReport) -> [u32; REPORT_WORDS] {
    let mut w = [0; REPORT_WORDS];
    w.copy_from_slice(&bytemuck::cast_slice(std::slice::from_ref(r))[..REPORT_WORDS]);
    w[6] = 0;
    w[7] = 0;
    w
}
const _: () = assert!(std::mem::offset_of!(ThinkReport, measured_cpu_ns) == 6 * 4);

/// Candidates from one row of `n` words: `CAND_WORDS` (this format), or
/// `CAND_WORDS_V2` / `CAND_WORDS_V3` for an older file, widened field by
/// field (8 target slots of 32, 16 legal verbs of 64; the rest empty).
fn cand_from_words(w: &[u32], n: usize) -> NpcCandidates {
    let mut c = NpcCandidates::default();
    if n == CAND_WORDS || n == CAND_WORDS_V4 {
        // V4 is every field but the trailing `reserved`, which stays 0.
        bytemuck::cast_slice_mut::<_, u32>(std::slice::from_mut(&mut c))[..n]
            .copy_from_slice(&w[..n]);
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
    for (k, x) in c.target_features[..32].iter_mut().enumerate() {
        *x = f(59 + k);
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
        reserved_tail3: Default::default(),
        // Not stored: a replay check re-counts it.
        rows_nonfinite: 0,
        used_threads: 0,
        think_options: 0,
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
    /// A squad record's [`SquadRow`]s before and after the call (`None`
    /// for any other record, format 9).
    pub squad: Option<(Vec<SquadRow>, Vec<SquadRow>)>,
    /// The routine part, when the record stored it
    /// ([`ReplayLog::record_routine`], format 10).
    pub routine: Option<RoutineRecord>,
    /// The call's life inputs and resident states, for a call on the life
    /// path ([`ReplayLog::record_life`], format 8).
    pub life: Option<LifeCall>,
    /// The life events recorded since the previous call, in order
    /// (format 8).
    pub life_ops: Vec<LifeOp>,
    /// The options of a think record ([`ReplayLog::record_think`],
    /// format 12); `None` for any other record.
    pub think: Option<ThinkRecord>,
}

impl ReplayRecord {
    /// Re-decide this call with `brain` the way it was made: with the
    /// options of a think record ([`Self::think`], format 12), on the life
    /// path from the residents' recorded starting state when it was a life
    /// call ([`LifeCall::table_before`]), else plainly. `raw`, `row_stride`
    /// and `candidates` are the call's inputs as the caller wants them
    /// decided (the recorded ones, or adapted or translated copies);
    /// a fixed-point think record is decided from its integers while `raw`
    /// is bit for bit the recorded `raw`, else from `raw`. `decisions`
    /// starts as the decisions the call started from. Returns the report
    /// and, for a life call, the table it ran in.
    #[allow(clippy::too_many_arguments)]
    pub fn think(
        &self,
        th: &mut CpuThinker,
        brain: &Brain,
        adapter: Option<&ObservationAdapter>,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
    ) -> Result<(ThinkReport, Option<LifeRun>)> {
        self.decide(
            th, brain, adapter, raw, row_stride, candidates, decisions, None,
        )
    }

    /// [`Self::think`], also writing each row's chosen candidate index
    /// (`out_candidate`, one per row) for a think record that scored
    /// candidates.
    #[allow(clippy::too_many_arguments)]
    pub fn decide(
        &self,
        th: &mut CpuThinker,
        brain: &Brain,
        adapter: Option<&ObservationAdapter>,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
        out_candidate: Option<&mut [u32]>,
    ) -> Result<(ThinkReport, Option<LifeRun>)> {
        let mut sq_tmp = self.squad.as_ref().map(|(b, _)| b.clone());
        let mut sb_tmp = self
            .think
            .as_ref()
            .and_then(|t| t.shared_claims.as_ref())
            .map(|c| SharedTokenBoard::from_claims(c.clone()));
        let mut rt_rows = self
            .routine
            .as_ref()
            .map(|rt| rt.rows_in.clone())
            .unwrap_or_default();
        let mut rt_board = match &self.routine {
            Some(rt) if !rt.board.is_empty() => {
                let mut b = OrderBoard::new(rt.board.len() as u32)?;
                for (g, sl) in rt.board.iter().enumerate() {
                    b.set(g as u32, *sl)?;
                }
                Some(b)
            }
            _ => None,
        };
        let rt_arg = self
            .routine
            .as_ref()
            .map(|rt| (rt_rows.as_mut_slice(), rt_board.as_mut(), rt.pulse));
        self.decide_think(
            th,
            brain,
            adapter,
            raw,
            row_stride,
            candidates,
            decisions,
            out_candidate,
            sq_tmp.as_deref_mut(),
            sb_tmp.as_mut(),
            rt_arg,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decide_think(
        &self,
        th: &mut CpuThinker,
        brain: &Brain,
        adapter: Option<&ObservationAdapter>,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
        out_candidate: Option<&mut [u32]>,
        squad: Option<&mut [SquadRow]>,
        shared_board: Option<&mut SharedTokenBoard>,
        routine: Option<(&mut [RoutineRow], Option<&mut OrderBoard>, u64)>,
    ) -> Result<(ThinkReport, Option<LifeRun>)> {
        let rows = candidates.len() as u32;
        if let Some(t) = &self.think {
            let same_raw = raw.len() == self.raw.len()
                && raw
                    .iter()
                    .zip(&self.raw)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
            let inputs = match &t.fixed {
                Some(FixedRows::Q16_16(v)) if same_raw => Inputs::Q16_16(v),
                Some(FixedRows::Q48_16(v)) if same_raw => Inputs::Q48_16(v),
                _ => Inputs::F32(raw),
            };
            let mut args = ThinkArgs::new(candidates, inputs)
                .maybe_adapter(adapter, row_stride)
                .state_version(self.state_version);
            if let Some(runs) = &t.candidate_runs {
                args = args.candidates(runs, &t.candidate_list);
            }
            if let Some(o) = &t.outcomes {
                args = args.outcomes(o);
            }
            if let Some(sq) = squad {
                args = args.squad(sq, shared_board);
            }
            if let Some((rt_rows, rt_board, pulse)) = routine {
                args = args.routine(rt_rows, rt_board, pulse);
            }
            if t.extra_target_count > 0
                || t.row_extra_features.is_some()
                || t.cand_extra_features.is_some()
            {
                args = args.with_extra_target_features(ExtraTargetFeatures {
                    count: t.extra_target_count,
                    row_features: t.row_extra_features.as_deref().unwrap_or(&[]),
                    cand_features: t.cand_extra_features.as_deref().unwrap_or(&[]),
                });
            }
            let mut out = ThinkOut::new(decisions);
            if let Some(c) = out_candidate {
                out = out.candidate(c);
            }
            return match &self.life {
                Some(l) => {
                    let (mut table, local) = l.table_before()?;
                    th.set_plan_budget(l.plan_budget);
                    let rep = th.think(brain, args.life(&mut table, &local, l.pulse), out)?;
                    Ok((rep, Some(LifeRun { table, local })))
                }
                None => th.think(brain, args, out).map(|r| (r, None)),
            };
        }
        match &self.life {
            Some(l) => {
                let (mut table, local) = l.table_before()?;
                // The planner defers the rows the recorded budget deferred.
                th.set_plan_budget(l.plan_budget);
                let rep = th.think_batch_life(
                    brain,
                    &mut table,
                    &local,
                    l.pulse,
                    self.state_version,
                    adapter,
                    raw,
                    row_stride,
                    candidates,
                    decisions,
                    rows,
                )?;
                Ok((rep, Some(LifeRun { table, local })))
            }
            None => th
                .think_batch(
                    brain,
                    self.state_version,
                    adapter,
                    raw,
                    row_stride,
                    candidates,
                    decisions,
                    rows,
                )
                .map(|r| (r, None)),
        }
    }
}

/// The resident table a life call was re-decided in ([`ReplayRecord::think`]).
#[derive(Clone, Debug)]
pub struct LifeRun {
    table: LifeTable,
    local: Vec<u32>,
}

impl LifeRun {
    /// Row `row`'s resident state after the re-decided call (opaque words).
    pub fn row_words(&self, row: usize) -> Result<[u32; LIFE_ROW_WORDS]> {
        let l = *self
            .local
            .get(row)
            .ok_or(CoreError::InvalidId("row out of range"))?;
        self.table.row_words(l)
    }

    /// Row `row`'s resident after the re-decided call, readable.
    pub fn info(&self, row: usize) -> Result<ResidentInfo> {
        let l = *self
            .local
            .get(row)
            .ok_or(CoreError::InvalidId("row out of range"))?;
        self.table.info(l)
    }

    /// The table, and each row's index in it (for `explain`).
    pub fn table(&self) -> (&LifeTable, &[u32]) {
        (&self.table, &self.local)
    }
}

/// The life side of one recorded call ([`ReplayLog::record_life`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LifeCall {
    /// The game's sim pulse the call was made with.
    pub pulse: u64,
    /// Each row's resident index in the game's table.
    pub residents: Vec<u32>,
    /// Each row's resident state before the call ([`LIFE_ROW_WORDS`] words
    /// per row, [`LifeTable::row_words`]).
    pub before: Vec<u32>,
    /// Each row's resident state after the call, as the game's table held it.
    pub after: Vec<u32>,
    /// The planner node budget the call ran with
    /// ([`ReplayLog::set_plan_budget`]; 0 = none, and before format 11).
    pub plan_budget: u32,
}

impl LifeCall {
    /// A resident table holding this call's residents as they were before
    /// it, and each row's index in it (a resident twice in the batch gets
    /// one index): what [`CpuThinker::think_batch_life`] re-decides the call
    /// with. Allocates.
    pub fn table_before(&self) -> Result<(LifeTable, Vec<u32>)> {
        let mut index = std::collections::HashMap::with_capacity(self.residents.len());
        let mut local = Vec::with_capacity(self.residents.len());
        let mut firsts = Vec::new();
        for (i, &r) in self.residents.iter().enumerate() {
            let next = index.len() as u32;
            let l = *index.entry(r).or_insert_with(|| {
                firsts.push(i);
                next
            });
            local.push(l);
        }
        let mut table = LifeTable::new(firsts.len().max(1) as u32)?;
        for (l, &i) in firsts.iter().enumerate() {
            table.set_row_words(l as u32, self.row_before(i))?;
        }
        Ok((table, local))
    }

    /// The first row whose resident came out of `run` (the call re-decided,
    /// [`ReplayRecord::think`]) other than the game recorded, bit for bit.
    pub fn first_resident_mismatch(&self, run: &LifeRun) -> Option<usize> {
        (0..self.residents.len()).find(|&k| {
            run.row_words(k)
                .map_or(true, |w| w[..] != *self.row_after(k))
        })
    }

    /// Row `i`'s resident state before the call (opaque words).
    pub fn row_before(&self, i: usize) -> &[u32] {
        &self.before[i * LIFE_ROW_WORDS..(i + 1) * LIFE_ROW_WORDS]
    }

    /// Row `i`'s resident state after the call (opaque words).
    pub fn row_after(&self, i: usize) -> &[u32] {
        &self.after[i * LIFE_ROW_WORDS..(i + 1) * LIFE_ROW_WORDS]
    }

    /// Row `i`'s resident before the call, readable (goal, plan, plan step,
    /// progress, memory ...).
    pub fn info_before(&self, i: usize) -> Result<ResidentInfo> {
        resident_info(self.row_before(i))
    }

    /// Row `i`'s resident after the call, readable.
    pub fn info_after(&self, i: usize) -> Result<ResidentInfo> {
        resident_info(self.row_after(i))
    }
}

/// Read resident state words ([`LifeTable::row_words`]) as a
/// [`ResidentInfo`].
pub fn resident_info(words: &[u32]) -> Result<ResidentInfo> {
    let mut t = LifeTable::new(1)?;
    t.set_row_words(0, words)?;
    t.info(0)
}

/// One life event recorded between calls (format 8; `SetFacts` format 11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LifeOp {
    /// [`LifeTable::push_event_recorded`]: the game reported `event` for
    /// `resident`.
    Remember {
        /// Resident index in the game's table.
        resident: u32,
        /// The event id.
        event: u32,
    },
    /// [`LifeTable::clear_recorded`]: the resident left the game.
    Forget {
        /// Resident index in the game's table.
        resident: u32,
    },
    /// [`LifeTable::set_facts_recorded`]: the game reported `resident`'s
    /// facts for the planner.
    SetFacts {
        /// Resident index in the game's table.
        resident: u32,
        /// The facts word.
        facts: u64,
    },
}

impl LifeOp {
    /// The resident it changed.
    pub fn resident(&self) -> u32 {
        match *self {
            LifeOp::Remember { resident, .. }
            | LifeOp::Forget { resident }
            | LifeOp::SetFacts { resident, .. } => resident,
        }
    }

    /// Apply the event to one resident's state words.
    fn apply(&self, words: &mut [u32; LIFE_ROW_WORDS]) -> Result<()> {
        let mut t = LifeTable::new(1)?;
        t.set_row_words(0, words)?;
        match *self {
            LifeOp::Remember { event, .. } => t.push_event(0, event)?,
            LifeOp::Forget { .. } => t.clear(0)?,
            LifeOp::SetFacts { facts, .. } => t.set_facts(0, facts)?,
        }
        *words = t.row_words(0)?;
        Ok(())
    }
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
    /// stored inputs. The table has one row per input, `inputs[i]` in row
    /// `i` (a row's result does not depend on its id), so its size is
    /// bounded by the record rather than by the row ids it names.
    pub fn rerun(&self) -> Result<MemoryTable> {
        let n = self.inputs.len();
        if self.memory_words.len() != n * ROW_WORDS {
            return Err(CoreError::Replay(
                "perception record: memory rows do not match its inputs".into(),
            ));
        }
        let rows = u32::try_from(n.max(1))
            .map_err(|_| CoreError::Replay("perception record too large".into()))?;
        let mut mem = MemoryTable::new(&self.config, rows)?;
        let mut inputs = self.inputs.clone();
        for (i, inp) in inputs.iter_mut().enumerate() {
            // `i < n <= u32::MAX`, checked above.
            inp.row = i as u32;
            mem.set_row_words(inp.row, &self.memory_words[i * ROW_WORDS..])?;
        }
        mem.perceive(&inputs, &self.noises)?;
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
        let b = a.checked_add(self.inputs.len());
        let Some(b) = b.filter(|&b| {
            b <= cands.len() && b.checked_mul(row_stride).is_some_and(|e| e <= raw.len())
        }) else {
            return Err(CoreError::Replay(
                "perception record feeds rows past the decision call".into(),
            ));
        };
        // `rerun` put `inputs[i]` in row `i`.
        let rows: Vec<u32> = (0..b - a).map(|i| i as u32).collect();
        mem.write_features(
            &self.binding,
            &rows,
            &mut raw[a * row_stride..b * row_stride],
            row_stride,
        )?;
        mem.write_target_features(&self.binding, &rows, &mut cands[a..b])
    }
}

/// Whether every resident state in `rows` ([`LIFE_ROW_WORDS`] words each)
/// is one a life call can leave (no plan step past the plan, no memory ring
/// out of range ...). The replay slices and indexes with these words, so the
/// log refuses to record others and the reader refuses a file that holds
/// them: a decoded file is safe to re-run.
fn life_rows_ok(rows: &[u32]) -> bool {
    rows.as_chunks::<LIFE_ROW_WORDS>()
        .0
        .iter()
        .all(|w| LifeTable::check_row_words(w).is_ok())
}

const BAD_LIFE_ROWS: &str = "resident state out of range";

/// Decode the think record at the start of `w` (`cw` candidate words per
/// row, file format `version`): the record, and its words.
fn decode_think(
    w: &[u32],
    cw: usize,
    version: u32,
) -> std::result::Result<(ReplayRecord, usize), &'static str> {
    const SHORT: &str = "think record cut short";
    let h = w.get(..THINK_HEAD_WORDS).ok_or(SHORT)?;
    let (rows, row_stride, n_in) = (h[1] as usize, h[2] as usize, h[3] as usize);
    let state_version = u64::from(h[4]) | (u64::from(h[5]) << 32);
    let (flags, fmt, list) = (h[6], h[7], h[8] as usize);
    let pulse = u64::from(h[9]) | (u64::from(h[10]) << 32);
    let plan_budget = h[11];
    if rows == 0 {
        return Err("record of 0 rows");
    }
    if rows.checked_mul(row_stride) != Some(n_in) {
        return Err("think record in_len is not rows * row_stride");
    }
    let allowed_flags = if version >= REPLAY_FORMAT_VERSION {
        THINK_FLAGS
    } else if version >= SQUAD_ROUTINE_FORMAT {
        THINK_FLAGS_V14
    } else {
        THINK_FLAGS_V12
    };
    if flags & !allowed_flags != 0 {
        return Err("unknown think record flags");
    }
    if fmt > INPUT_Q48_16 {
        return Err("unknown think record input format");
    }
    let has = |f: u32| flags & f != 0;
    if !has(THINK_CANDIDATES) && list != 0 {
        return Err("think record has a candidate list but no runs");
    }
    let (n_claims, rt_pulse, n_board, extra_count, side_mask, mut q) = if has(THINK_TARGET_SIDE) {
        let eh = w.get(..THINK_HEAD_WORDS + 6).ok_or(SHORT)?;
        (
            if has(THINK_SQUAD) { eh[12] as usize } else { 0 },
            u64::from(eh[13]) | (u64::from(eh[14]) << 32),
            if has(THINK_ROUTINE) {
                eh[15] as usize
            } else {
                0
            },
            eh[16] as usize,
            eh[17],
            THINK_HEAD_WORDS + 6,
        )
    } else if has(THINK_SQUAD | THINK_ROUTINE) {
        let eh = w.get(..THINK_HEAD_WORDS + 4).ok_or(SHORT)?;
        (
            if has(THINK_SQUAD) { eh[12] as usize } else { 0 },
            u64::from(eh[13]) | (u64::from(eh[14]) << 32),
            if has(THINK_ROUTINE) {
                eh[15] as usize
            } else {
                0
            },
            0,
            0,
            THINK_HEAD_WORDS + 4,
        )
    } else {
        (0, 0, 0, 0, 0, THINK_HEAD_WORDS)
    };
    if extra_count > MAX_SIDE_TARGET_FEATURES {
        return Err("think record extra target feature count out of range");
    }
    if side_mask & !(SIDE_HAS_ROW | SIDE_HAS_CAND) != 0 {
        return Err("unknown think record side feature flags");
    }
    if extra_count == 0 && side_mask != 0 {
        return Err("think record side feature flags set with zero count");
    }
    if side_mask & SIDE_HAS_CAND != 0 && !has(THINK_CANDIDATES) {
        return Err("think record has cand_extra_features without candidate runs");
    }
    let total = think_record_words_ex(
        rows,
        n_in,
        flags,
        fmt,
        list,
        n_claims,
        n_board,
        extra_count,
        side_mask,
    )
    .ok_or(SHORT)?;
    let rec = w.get(..total).ok_or(SHORT)?;
    let mut take = |n: usize| {
        let s = &rec[q..q + n];
        q += n;
        s
    };
    let (raw, fixed) = match fmt {
        INPUT_F32 => (
            take(n_in).iter().map(|&b| f32::from_bits(b)).collect(),
            None,
        ),
        INPUT_Q16_16 => {
            let v: Vec<i32> = take(n_in).iter().map(|&b| b as i32).collect();
            (
                v.iter().map(|&x| q16_16_to_f32(x)).collect(),
                Some(FixedRows::Q16_16(v)),
            )
        }
        _ => {
            let v: Vec<i64> = take(2 * n_in)
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| (u64::from(p[0]) | (u64::from(p[1]) << 32)) as i64)
                .collect();
            (
                v.iter().map(|&x| q48_16_to_f32(x)).collect(),
                Some(FixedRows::Q48_16(v)),
            )
        }
    };
    let cw_all = take(rows * cw);
    let candidates = (0..rows)
        .map(|i| cand_from_words(&cw_all[i * cw..], cw))
        .collect();
    let decs = |s: &[u32]| -> Vec<Decision> {
        s.as_chunks::<DEC_WORDS>()
            .0
            .iter()
            .map(|d| dec_from_words(d))
            .collect()
    };
    let before = decs(take(rows * DEC_WORDS));
    let after = decs(take(rows * DEC_WORDS));
    let modes = has(THINK_MODES).then(|| {
        take(rows * MODE_WORDS)
            .as_chunks::<MODE_WORDS>()
            .0
            .iter()
            .map(|m| ModeState {
                mode_id: m[0],
                mode_age_pulses: m[1],
                from_mode_id: m[2],
                transition: m[3],
                reserved_tail: [0; 4],
            })
            .collect()
    });
    let (candidate_runs, candidate_list) = if has(THINK_CANDIDATES) {
        // Both are `u32` words only (align 4), so the cast cannot fail.
        let runs = bytemuck::cast_slice::<u32, CandidateRun>(take(rows * RUN_WORDS)).to_vec();
        let cl = bytemuck::cast_slice::<u32, Candidate>(take(list * CANDIDATE_WORDS)).to_vec();
        (Some(runs), cl)
    } else {
        (None, Vec::new())
    };
    let out_candidate = has(THINK_OUT_CANDIDATE).then(|| take(rows).to_vec());
    let outcomes = has(THINK_OUTCOMES).then(|| take(rows).to_vec());
    let life = has(THINK_LIFE).then(|| LifeCall {
        pulse,
        residents: take(rows).to_vec(),
        before: take(rows * LIFE_ROW_WORDS).to_vec(),
        after: take(rows * LIFE_ROW_WORDS).to_vec(),
        plan_budget,
    });
    if life
        .as_ref()
        .is_some_and(|l| !(life_rows_ok(&l.before) && life_rows_ok(&l.after)))
    {
        return Err(BAD_LIFE_ROWS);
    }
    let (squad, shared_claims) = if has(THINK_SQUAD) {
        let sq_words = take(rows * 2 * SQUAD_WORDS);
        let row = |i: usize| {
            let m = &sq_words[i * SQUAD_WORDS..];
            SquadRow {
                squad_id: m[0],
                role_id: m[1],
                role_age_pulses: m[2],
                token_id: m[3],
                target_id: m[4],
                target_age_pulses: m[5],
                reserved: [0; 2],
            }
        };
        let sq = (
            (0..rows).map(row).collect(),
            (rows..2 * rows).map(row).collect(),
        );
        let claims = take(n_claims * 4)
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| (u64::from(c[0]) | (u64::from(c[1]) << 32), c[2], c[3]))
            .collect();
        (Some(sq), Some(claims))
    } else {
        (None, None)
    };
    let routine = if has(THINK_ROUTINE) {
        let r_in = take(rows * RROW_WORDS);
        let r_out = take(rows * RROW_WORDS);
        let b_words = take(n_board * SLOT_WORDS);
        let rows_in = (0..rows)
            .map(|i| rrow_from_words(&r_in[i * RROW_WORDS..]))
            .collect();
        let rows_out = (0..rows)
            .map(|i| rrow_from_words(&r_out[i * RROW_WORDS..]))
            .collect();
        let board = (0..n_board)
            .map(|g| slot_from_words(&b_words[g * SLOT_WORDS..]))
            .collect();
        Some(RoutineRecord {
            pulse: rt_pulse,
            board,
            rows_in,
            rows_out,
        })
    } else {
        None
    };
    let row_extra_features = (has(THINK_TARGET_SIDE) && side_mask & SIDE_HAS_ROW != 0).then(|| {
        take(rows * MAX_TARGETS * extra_count)
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect()
    });
    let cand_extra_features =
        (has(THINK_TARGET_SIDE) && side_mask & SIDE_HAS_CAND != 0).then(|| {
            take(list * extra_count)
                .iter()
                .map(|&b| f32::from_bits(b))
                .collect()
        });
    let report = report_from_words(take(REPORT_WORDS));
    let record = ReplayRecord {
        state_version,
        raw,
        row_stride,
        candidates,
        before,
        after,
        report,
        modes,
        perception: Vec::new(),
        squad,
        routine,
        life,
        life_ops: Vec::new(),
        think: Some(ThinkRecord {
            fixed,
            candidate_runs,
            candidate_list,
            outcomes,
            out_candidate,
            shared_claims,
            extra_target_count: extra_count,
            row_extra_features,
            cand_extra_features,
            checked: has(THINK_CHECKED),
        }),
    };
    Ok((record, total))
}

/// Parses records one at a time (formats 1 to 12; a format-13/14 frame's
/// words are a format-12/14 record).
struct Parser {
    version: u32,
    /// Candidate words per row.
    cw: usize,
    records: Vec<ReplayRecord>,
    pending: Vec<PerceptionRecord>,
    pending_ops: Vec<LifeOp>,
}

impl Parser {
    /// Parse the record at the start of `w`: its words, and whether it is
    /// a decision record (perception records and life events wait for the
    /// next one).
    fn one(&mut self, w: &[u32]) -> Result<(usize, bool)> {
        let bad = |m: &'static str| CoreError::Replay(format!("replay file: {m}"));
        if w[0] == RECORD_MARKER_LIFE_OP && self.version >= LIFE_FORMAT {
            let op = *w.get(1).ok_or_else(|| bad("life event cut short"))?;
            let n = op_words(op);
            let rec = w.get(..n).ok_or_else(|| bad("life event cut short"))?;
            self.pending_ops.push(match op {
                OP_REMEMBER => LifeOp::Remember {
                    resident: rec[2],
                    event: rec[3],
                },
                OP_FORGET => LifeOp::Forget { resident: rec[2] },
                OP_SET_FACTS if self.version >= LIFE_PLAN_FORMAT => LifeOp::SetFacts {
                    resident: rec[2],
                    facts: u64::from(rec[3]) | (u64::from(rec[4]) << 32),
                },
                _ => return Err(bad("unknown life event")),
            });
            return Ok((n, false));
        }
        if w[0] == RECORD_MARKER_PERCEPTION && self.version >= 7 {
            let head = w
                .get(..PHEAD_WORDS)
                .ok_or_else(|| bad("perception record cut short"))?;
            let (n, m) = (head[1] as usize, head[2] as usize);
            let total = n
                .checked_mul(ROW_WORDS + INPUT_WORDS)
                .and_then(|x| m.checked_mul(NOISE_WORDS).and_then(|y| x.checked_add(y)))
                .and_then(|x| x.checked_add(PHEAD_WORDS + CONFIG_WORDS + BINDING_WORDS))
                .ok_or_else(|| bad("perception record cut short"))?;
            let rec = w
                .get(..total)
                .ok_or_else(|| bad("perception record cut short"))?;
            let mut q = PHEAD_WORDS;
            let config: MemoryConfig = from_words(&rec[q..]);
            q += CONFIG_WORDS;
            let binding: PerceptionBinding = from_words(&rec[q..]);
            q += BINDING_WORDS;
            let mut memory_words = Vec::with_capacity(n * ROW_WORDS);
            let mut inputs = Vec::with_capacity(n);
            for _ in 0..n {
                // Refuse rows no perceive call can produce here, so a
                // decoded file is safe to re-run.
                check_row_words(&rec[q..q + ROW_WORDS])
                    .map_err(|_| bad("perception memory row out of range"))?;
                memory_words.extend_from_slice(&rec[q..q + ROW_WORDS]);
                q += ROW_WORDS;
                inputs.push(from_words::<PerceiveInput>(&rec[q..]));
                q += INPUT_WORDS;
            }
            let noises = (0..m)
                .map(|i| from_words::<NoiseEvent>(&rec[q + i * NOISE_WORDS..]))
                .collect();
            self.pending.push(PerceptionRecord {
                config,
                binding,
                first_row: head[3],
                memory_words,
                inputs,
                noises,
            });
            return Ok((total, false));
        }
        if w[0] == RECORD_MARKER_THINK && self.version >= THINK_FORMAT {
            let (mut rec, total) = decode_think(w, self.cw, self.version).map_err(bad)?;
            rec.perception = std::mem::take(&mut self.pending);
            rec.life_ops = std::mem::take(&mut self.pending_ops);
            self.records.push(rec);
            return Ok((total, true));
        }
        let head = w
            .get(..HEAD_WORDS)
            .ok_or_else(|| bad("record header cut short"))?;
        let is_life = head[0] == RECORD_MARKER_LIFE && self.version >= LIFE_FORMAT;
        let with_squad = head[0] == RECORD_MARKER_SQUAD && self.version >= SQUAD_FORMAT;
        let with_routine =
            head[0] == RECORD_MARKER_ROUTINE && self.version >= REPLAY_FORMAT_ROUTINE;
        let mut with_modes = (head[0] == RECORD_MARKER_MODES && self.version >= 6) || with_routine;
        if head[0] != RECORD_MARKER && !with_modes && !is_life && !with_squad {
            return Err(bad("record marker missing"));
        }
        let mut q = HEAD_WORDS;
        let mut pulse = 0u64;
        let mut groups = 0usize;
        if with_routine {
            let x = w
                .get(HEAD_WORDS..HEAD_WORDS + ROUTINE_HEAD_WORDS)
                .ok_or_else(|| bad("record header cut short"))?;
            pulse = u64::from(x[0]) | (u64::from(x[1]) << 32);
            groups = x[2] as usize;
            q = HEAD_WORDS + ROUTINE_HEAD_WORDS;
        }
        // Life rows: 34 words before format 11, then with the planner
        // words (and the node budget in the header).
        let (lhead, lrw) = if self.version >= LIFE_PLAN_FORMAT {
            (LHEAD_WORDS, LIFE_ROW_WORDS)
        } else {
            (LHEAD_WORDS_V8, LIFE_ROW_WORDS_V8)
        };
        let mut plan_budget = 0u32;
        if is_life {
            let lh = w
                .get(..lhead)
                .ok_or_else(|| bad("life record header cut short"))?;
            if lh[HEAD_WORDS] & !LIFE_FLAG_MODES != 0 {
                return Err(bad("unknown life record flags"));
            }
            with_modes = lh[HEAD_WORDS] & LIFE_FLAG_MODES != 0;
            pulse = u64::from(lh[HEAD_WORDS + 1]) | (u64::from(lh[HEAD_WORDS + 2]) << 32);
            if lhead > LHEAD_WORDS_V8 {
                plan_budget = lh[HEAD_WORDS + 3];
            }
            q = lhead;
        }
        let mw = if with_modes {
            MODE_WORDS
        } else if with_squad {
            2 * SQUAD_WORDS
        } else {
            0
        };
        let lw = if is_life {
            1 + 2 * lrw
        } else if with_routine {
            2 * RROW_WORDS
        } else {
            0
        };
        let rows = head[1] as usize;
        let row_stride = head[2] as usize;
        let raw_len = head[3] as usize;
        let state_version = u64::from(head[4]) | (u64::from(head[5]) << 32);
        if rows == 0 {
            return Err(bad("record of 0 rows"));
        }
        let total = rows
            .checked_mul(self.cw + 2 * DEC_WORDS + mw + lw)
            .and_then(|n| n.checked_add(q + REPORT_WORDS))
            .and_then(|n| n.checked_add(raw_len))
            .and_then(|n| n.checked_add(groups.checked_mul(SLOT_WORDS)?))
            .ok_or_else(|| bad("record cut short"))?;
        let rec = w.get(..total).ok_or_else(|| bad("record cut short"))?;
        let raw: Vec<f32> = rec[q..q + raw_len]
            .iter()
            .map(|&b| f32::from_bits(b))
            .collect();
        q += raw_len;
        let candidates: Vec<NpcCandidates> = (0..rows)
            .map(|i| cand_from_words(&rec[q + i * self.cw..], self.cw))
            .collect();
        q += rows * self.cw;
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
        let squad = with_squad.then(|| {
            let row = |i: usize| {
                let m = &rec[q + i * SQUAD_WORDS..];
                SquadRow {
                    squad_id: m[0],
                    role_id: m[1],
                    role_age_pulses: m[2],
                    token_id: m[3],
                    target_id: m[4],
                    target_age_pulses: m[5],
                    reserved: [0; 2],
                }
            };
            (
                (0..rows).map(row).collect(),
                (rows..2 * rows).map(row).collect(),
            )
        });
        q += rows * mw;
        let life = is_life.then(|| {
            let residents = rec[q..q + rows].to_vec();
            let b = q + rows;
            let a = b + rows * lrw;
            // Older rows widen with the planner words 0 (no planner state).
            let widen = |words: &[u32]| -> Vec<u32> {
                if lrw == LIFE_ROW_WORDS {
                    return words.to_vec();
                }
                let mut v = vec![0u32; rows * LIFE_ROW_WORDS];
                for (dst, src) in v
                    .as_chunks_mut::<LIFE_ROW_WORDS>()
                    .0
                    .iter_mut()
                    .zip(words.chunks_exact(lrw))
                {
                    dst[..lrw].copy_from_slice(src);
                }
                v
            };
            LifeCall {
                pulse,
                residents,
                before: widen(&rec[b..a]),
                after: widen(&rec[a..a + rows * lrw]),
                plan_budget,
            }
        });
        if life
            .as_ref()
            .is_some_and(|l| !(life_rows_ok(&l.before) && life_rows_ok(&l.after)))
        {
            return Err(bad(BAD_LIFE_ROWS));
        }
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
        q += rows * lw + groups * SLOT_WORDS;
        let report = report_from_words(&rec[q..q + REPORT_WORDS]);
        self.records.push(ReplayRecord {
            state_version,
            raw,
            row_stride,
            candidates,
            before,
            after,
            report,
            modes,
            squad,
            routine,
            perception: std::mem::take(&mut self.pending),
            life,
            life_ops: std::mem::take(&mut self.pending_ops),
            think: None,
        });
        Ok((total, true))
    }
}

/// Where [`ReplayFile::decode`] found the records.
struct Layout {
    /// Byte offset of the header's record count (then dropped, then words).
    counts: usize,
    /// Byte offset of the first record word.
    body: usize,
    /// Body word where each decision record's group starts.
    starts: Vec<usize>,
    /// Each record's (format 13: each frame's) first body word and words.
    spans: Vec<(usize, usize)>,
    /// The file's format version.
    version: u32,
    /// Candidate words per row of its records.
    cw: usize,
    /// Record words in the body (format 13: decoded from its frames).
    decoded: usize,
}

/// A replay file without its oldest decision calls: the last `keep_calls`
/// calls with the perception and life-event records that came before each
/// of them since the previous call; the calls left out count as dropped
/// before the file was written. Every record of every format re-decides
/// without the records before it (a life record carries the state its
/// residents started from), so the window re-decides exactly as it did in
/// the whole file. A file with no more calls than `keep_calls` comes back
/// unchanged. A format-13 file is trimmed to format 13 again. Malformed
/// files are refused as [`ReplayFile::from_bytes`] refuses them.
pub fn trim_replay(buf: &[u8], keep_calls: u64) -> Result<Vec<u8>> {
    let (file, lay) = ReplayFile::decode(buf)?;
    let n = file.records.len();
    if keep_calls >= n as u64 {
        return Ok(buf.to_vec());
    }
    if matches!(
        lay.version,
        COMPACT_FORMAT | SQUAD_ROUTINE_FORMAT | REPLAY_FORMAT_VERSION
    ) {
        // A frame needs the frames before it since its key: decode frames
        // and re-encode only from the `drop`-th decision record onward.
        let math = file.math_version;
        let drop_n = n - keep_calls as usize;
        let dropped = u64::from(file.dropped_before) + drop_n as u64;
        drop(file);
        let max_sections = if lay.version <= SQUAD_ROUTINE_FORMAT {
            frames::MAX_SECTIONS_V14
        } else {
            frames::MAX_SECTIONS
        };
        let mut frames = FrameReader::with_max_sections(head_record_words, max_sections);
        let mut enc = FrameEncoder::default();
        let mut body = Vec::new();
        let mut at = lay.body;
        let mut seen = 0usize;
        let mut ver = COMPACT_FORMAT;
        while at < buf.len() && !frames::is_check_frame(&buf[at..]) {
            let f = frames
                .next(&buf[at..])
                .map_err(|m| CoreError::Replay(format!("replay file: {m}")))?;
            if keep_calls > 0 && seen >= drop_n {
                if f.marker == RECORD_MARKER_THINK {
                    if let Some(&fl) = f.words.get(HEAD_WORDS) {
                        if fl & THINK_TARGET_SIDE != 0 {
                            ver = REPLAY_FORMAT_VERSION;
                        } else if fl & (THINK_SQUAD | THINK_ROUTINE) != 0 {
                            ver = ver.max(SQUAD_ROUTINE_FORMAT);
                        }
                    }
                }
                body.extend_from_slice(enc.frame(&f.words));
            }
            seen += usize::from(frames::is_decision(f.marker));
            at += f.size;
        }
        let mut out = file_head(buf, &lay, ver, math, 0)?;
        let put = |out: &mut Vec<u8>, at: usize, v: u32| {
            out[at..at + 4].copy_from_slice(&v.to_le_bytes());
        };
        put(&mut out, lay.counts, keep_calls as u32);
        put(
            &mut out,
            lay.counts + 4,
            dropped.min(u64::from(u32::MAX)) as u32,
        );
        out.extend_from_slice(&body);
        out.extend_from_slice(&frames::check_frame(frames::file_hash(&out)));
        let words = u32::try_from((body.len() + frames::CHECK_FRAME) / 4).map_err(|_| {
            CoreError::Replay("replay file: more than 2^32 record words in one file".into())
        })?;
        put(&mut out, lay.counts + 8, words);
        return Ok(out);
    }
    let drop = n - keep_calls as usize;
    // Records dropped: the first `drop` groups; the body restarts at the
    // first kept call's group (or ends, when none is kept).
    let total_words = (buf.len() - lay.body) / 4;
    let cut = lay.starts.get(drop).copied().unwrap_or(total_words);
    let mut out = Vec::with_capacity(buf.len() - cut * 4);
    out.extend_from_slice(&buf[..lay.body]);
    out.extend_from_slice(&buf[lay.body + cut * 4..]);
    let put = |out: &mut Vec<u8>, at: usize, v: u32| {
        out[at..at + 4].copy_from_slice(&v.to_le_bytes());
    };
    put(&mut out, lay.counts, keep_calls as u32);
    let dropped = u64::from(file.dropped_before) + drop as u64;
    put(
        &mut out,
        lay.counts + 4,
        dropped.min(u64::from(u32::MAX)) as u32,
    );
    put(&mut out, lay.counts + 8, (total_words - cut) as u32);
    Ok(out)
}

/// The sections the writer cuts a format-12 record's words into
/// (`spec/replay-v13.md` section 3): the same cuts the record calls make,
/// so an upgraded file codes as the log would have. Lengths that do not add
/// up to `w.len()` (they always do for a decoded record) give one section.
fn split_sections(w: &[u32]) -> ([usize; frames::MAX_SECTIONS], usize) {
    split_sections_of(&w[..w.len().min(HEAD_SCAN)], w.len())
}

/// Words of a record's head that [`split_sections_of`] reads (at most).
const HEAD_SCAN: usize = 18;

/// [`split_sections`] of a record of `len` words whose first words are
/// `head` (at least [`HEAD_SCAN`] of them, or all `len`).
fn split_sections_of(head: &[u32], len: usize) -> ([usize; frames::MAX_SECTIONS], usize) {
    let w_len = len;
    let w = head;
    // In u64: the counts are any `u32` a record holds (a word that is not
    // a count for this marker too: the parts of other markers are computed
    // and dropped), and `u32 * 91` does not fit a 32-bit `usize`.
    let mut lens = [0u64; frames::MAX_SECTIONS];
    let mut n = 0;
    let mut put = |len: u64| {
        if n < lens.len() {
            lens[n] = len;
        }
        n += 1;
    };
    let at = |k: usize| u64::from(w.get(k).copied().unwrap_or(0));
    let (rows, raw) = (at(1), at(3));
    let has = |on: bool, len: u64| if on { len } else { 0 };
    let c = |k: usize| k as u64;
    match w.first().copied().unwrap_or(0) {
        RECORD_MARKER_THINK => {
            let (flags, fmt, list) = (at(6) as u32, at(7) as u32, at(8));
            let f = |b: u32| flags & b != 0;
            let ext_v14 = f(THINK_SQUAD | THINK_ROUTINE);
            let ext_v15 = f(THINK_TARGET_SIDE);
            let ext_head = if ext_v15 {
                6
            } else if ext_v14 {
                4
            } else {
                0
            };
            put(c(THINK_HEAD_WORDS) + c(ext_head));
            put(raw * if fmt == INPUT_Q48_16 { 2 } else { 1 });
            put(rows * c(CAND_WORDS));
            put(rows * c(DEC_WORDS));
            put(rows * c(DEC_WORDS));
            put(has(f(THINK_MODES), rows * c(MODE_WORDS)));
            put(has(f(THINK_CANDIDATES), rows * c(RUN_WORDS)));
            put(has(f(THINK_CANDIDATES), list * c(CANDIDATE_WORDS)));
            put(has(f(THINK_OUT_CANDIDATE), rows));
            put(has(f(THINK_OUTCOMES), rows));
            put(has(f(THINK_LIFE), rows));
            put(has(f(THINK_LIFE), rows * c(LIFE_ROW_WORDS)));
            put(has(f(THINK_LIFE), rows * c(LIFE_ROW_WORDS)));
            if ext_v14 || ext_v15 {
                put(has(
                    f(THINK_SQUAD),
                    rows * 2 * c(SQUAD_WORDS) + at(THINK_HEAD_WORDS) * 4,
                ));
                put(has(
                    f(THINK_ROUTINE),
                    rows * 2 * c(RROW_WORDS) + at(THINK_HEAD_WORDS + 3) * c(SLOT_WORDS),
                ));
            }
            if ext_v15 {
                let extra_count = at(THINK_HEAD_WORDS + 4);
                let side_mask = w.get(THINK_HEAD_WORDS + 5).copied().unwrap_or(0);
                put(has(
                    side_mask & SIDE_HAS_ROW != 0,
                    rows * c(MAX_TARGETS) * extra_count,
                ));
                put(has(side_mask & SIDE_HAS_CAND != 0, list * extra_count));
            }
            put(c(REPORT_WORDS));
        }
        m @ (RECORD_MARKER
        | RECORD_MARKER_MODES
        | RECORD_MARKER_SQUAD
        | RECORD_MARKER_LIFE
        | RECORD_MARKER_ROUTINE) => {
            let life = m == RECORD_MARKER_LIFE;
            let routine = m == RECORD_MARKER_ROUTINE;
            let modes = m == RECORD_MARKER_MODES
                || routine
                || (life && at(HEAD_WORDS) as u32 & LIFE_FLAG_MODES != 0);
            put(c(HEAD_WORDS)
                + has(routine, c(ROUTINE_HEAD_WORDS))
                + has(life, c(LHEAD_WORDS - HEAD_WORDS)));
            put(raw);
            put(rows * c(CAND_WORDS));
            put(rows * c(DEC_WORDS));
            put(rows * c(DEC_WORDS));
            put(has(modes, rows * c(MODE_WORDS)));
            put(has(routine, rows * 2 * c(RROW_WORDS)));
            put(has(routine, at(HEAD_WORDS + 2) * c(SLOT_WORDS)));
            put(has(m == RECORD_MARKER_SQUAD, rows * 2 * c(SQUAD_WORDS)));
            put(has(life, rows));
            put(has(life, rows * c(LIFE_ROW_WORDS)));
            put(has(life, rows * c(LIFE_ROW_WORDS)));
            put(c(REPORT_WORDS));
        }
        RECORD_MARKER_PERCEPTION => {
            put(c(PHEAD_WORDS + CONFIG_WORDS + BINDING_WORDS));
            put(at(1) * c(ROW_WORDS + INPUT_WORDS));
            put(at(2) * c(NOISE_WORDS));
        }
        _ => put(c(w_len)),
    }
    let mut out = [0usize; frames::MAX_SECTIONS];
    if n > lens.len() || lens[..n].iter().sum::<u64>() != c(w_len) {
        out[0] = w_len;
        return (out, 1);
    }
    // Each length is at most their sum, `w_len`: it fits a `usize`.
    for (o, &l) in out.iter_mut().zip(&lens[..n]) {
        *o = l as usize;
    }
    (out, n)
}

/// Codes records, oldest first, as format-13 frames with the reference
/// writer's policy: a key frame first and after every [`KEY_EVERY`]
/// decision records.
#[derive(Default)]
struct FrameEncoder {
    bases: Bases,
    frame: Vec<u8>,
    /// Decision records since the last key frame (`None`: none yet).
    since_key: Option<u32>,
}

impl FrameEncoder {
    /// An encoder with room for frames whose sections are at most `lens`
    /// (by class and section) and whose records are at most `most` words,
    /// all from the allocator's answer: coding them then allocates nothing.
    fn with_room(lens: &[[usize; frames::MAX_SECTIONS]; 3], most: usize) -> Result<Self> {
        let mut enc = Self::default();
        enc.bases.try_reserve(lens).map_err(|_| out_of_memory())?;
        enc.frame
            .try_reserve_exact(frames::max_frame_bytes(most))
            .map_err(|_| out_of_memory())?;
        Ok(enc)
    }

    /// The frame of the record `rec` (format-12 words).
    fn frame(&mut self, rec: &[u32]) -> &[u8] {
        let marker = rec[0];
        let key = self.since_key.is_none_or(|k| k >= KEY_EVERY);
        if key {
            self.bases.reset();
            self.since_key = Some(0);
        }
        self.frame.clear();
        let mut w = FrameWriter::new(&mut self.frame, marker, key, self.bases.of(marker));
        let (cuts, k) = split_sections(rec);
        let mut o = 0;
        for &len in &cuts[..k] {
            w.sec(&rec[o..o + len]);
            o += len;
        }
        w.finish();
        if let Some(k) = self.since_key.as_mut() {
            *k += u32::from(frames::is_decision(marker));
        }
        &self.frame
    }
}

/// The checksum frame at byte `at` of the format-13 file `buf`: it must be
/// the file's last 48 bytes, with no flags and a 32-byte payload, and the
/// SHA-256 of every byte before it (the header's `words` read as 0) must
/// be its payload (`spec/replay-v13.md` section 2).
fn check_sum(buf: &[u8], at: usize) -> Result<()> {
    let bad = |m: &'static str| CoreError::Replay(format!("replay file: {m}"));
    let head = &buf[at..];
    let word = |k: usize| {
        head.get(4 * k..4 * k + 4)
            .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    };
    if head.len() != frames::CHECK_FRAME || word(2) != Some(0) || word(3) != Some(32) {
        return Err(bad(
            "the checksum frame is not the file's last 48 bytes, or is malformed",
        ));
    }
    if frames::check_frame(frames::file_hash(&buf[..at])) != head {
        return Err(bad(
            "checksum does not match: the file was changed or damaged after it was written",
        ));
    }
    Ok(())
}

/// The refusal when the allocator has no room for what writing a file needs.
fn out_of_memory() -> CoreError {
    CoreError::CapacityExceeded("not enough memory to write the replay file")
}

/// A record of an older format as format 12 stores it: candidates of
/// formats 1 to 4 widened to today's row, life records of formats 8 to 10
/// given the node budget word (0) and the planner words (0), as the reader
/// widens them. Any other record is already format 12's.
fn widen_record(version: u32, cw: usize, w: &[u32]) -> Vec<u32> {
    let rows = w[1] as usize;
    let raw = w[3] as usize;
    if w[0] == RECORD_MARKER && cw != CAND_WORDS {
        let q = HEAD_WORDS + raw;
        let mut out = w[..q].to_vec();
        for i in 0..rows {
            let c = cand_from_words(&w[q + i * cw..], cw);
            out.extend_from_slice(bytemuck::cast_slice(std::slice::from_ref(&c)));
        }
        out.extend_from_slice(&w[q + rows * cw..]);
        return out;
    }
    if w[0] == RECORD_MARKER_LIFE && version < LIFE_PLAN_FORMAT {
        let modes = w[HEAD_WORDS] & LIFE_FLAG_MODES != 0;
        let mut out = w[..LHEAD_WORDS_V8].to_vec();
        out.push(0);
        let q = LHEAD_WORDS_V8
            + raw
            + rows * (CAND_WORDS + 2 * DEC_WORDS)
            + if modes { rows * MODE_WORDS } else { 0 }
            + rows;
        out.extend_from_slice(&w[LHEAD_WORDS_V8..q]);
        for row in w[q..q + 2 * rows * LIFE_ROW_WORDS_V8]
            .as_chunks::<LIFE_ROW_WORDS_V8>()
            .0
        {
            out.extend_from_slice(row);
            out.extend(std::iter::repeat_n(0, LIFE_ROW_WORDS - LIFE_ROW_WORDS_V8));
        }
        out.extend_from_slice(&w[q + 2 * rows * LIFE_ROW_WORDS_V8..]);
        return out;
    }
    w.to_vec()
}

/// The header of a file of `version` with `body_words` body words, the
/// counts, math version, brain and adapter of the decoded `lay` / `buf`;
/// refused when the body is more words than the header's `u32` can say.
fn file_head(
    buf: &[u8],
    lay: &Layout,
    version: u32,
    math: u32,
    body_words: usize,
) -> Result<Vec<u8>> {
    let body_words = u32::try_from(body_words).map_err(|_| {
        CoreError::Replay("replay file: more than 2^32 record words in one file".into())
    })?;
    let h = lay.counts - 8;
    let u32_at = |o: usize| u32::from_le_bytes([buf[o], buf[o + 1], buf[o + 2], buf[o + 3]]);
    let mut out = Vec::with_capacity(36 + lay.body - h - 20);
    out.extend_from_slice(&REPLAY_MAGIC.to_le_bytes());
    for v in [
        version,
        math,
        u32_at(h),
        u32_at(h + 4),
        u32_at(h + 8),
        u32_at(h + 12),
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&body_words.to_le_bytes());
    out.extend_from_slice(&buf[h + 20..lay.body]);
    Ok(out)
}

/// Any replay file the reader reads (formats 1 to 13) as format 13
/// (`spec/replay-v13.md` section 4): each record in its own frame, coded
/// against the previous one of its kind, a key frame every 32 decision
/// records. Records of formats 1 to 4 and life records of formats 8 to 10
/// are widened the way the reader widens them. A format-13 file comes back
/// unchanged. Malformed files are refused as [`ReplayFile::from_bytes`]
/// refuses them.
pub fn upgrade_replay(buf: &[u8]) -> Result<Vec<u8>> {
    let (file, lay) = ReplayFile::decode(buf)?;
    if matches!(
        lay.version,
        COMPACT_FORMAT | SQUAD_ROUTINE_FORMAT | REPLAY_FORMAT_VERSION
    ) {
        return Ok(buf.to_vec());
    }
    let words: Vec<u32> = buf[lay.body..]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let math = file.math_version;
    drop(file);
    let mut body = Vec::with_capacity(words.len());
    let mut enc = FrameEncoder::default();
    // A reader decodes at most this many record words from a format-13
    // file (`spec/replay-v13.md` section 3, "Bounds"): the writer keeps it.
    let mut left = frames::MAX_FILE_WORDS;
    for &(p, n) in &lay.spans {
        let rec = widen_record(lay.version, lay.cw, &words[p..p + n]);
        left = left.checked_sub(rec.len()).ok_or_else(|| {
            CoreError::Replay(
                "replay file: more than 1 GiB of records, which format 13 does not hold".into(),
            )
        })?;
        body.extend_from_slice(enc.frame(&rec));
    }
    let words = (body.len() + frames::CHECK_FRAME) / 4;
    let mut out = file_head(buf, &lay, COMPACT_FORMAT, math, 0)?;
    out.extend_from_slice(&body);
    out.extend_from_slice(&frames::check_frame(frames::file_hash(&out)));
    let words = u32::try_from(words).map_err(|_| {
        CoreError::Replay("replay file: more than 2^32 record words in one file".into())
    })?;
    out[frames::WORDS_AT..frames::WORDS_AT + 4].copy_from_slice(&words.to_le_bytes());
    Ok(out)
}

/// A format-13 file as the format the format-12 writer would have written
/// for the same records (`spec/replay-v13.md` section 4): 12 with a think
/// record, else 11 with life records or events, 10 with routine records, 9
/// with squad records, 7 with perception records, else 6; the same header,
/// brain, adapter, counts and record words. For tools that read only
/// formats 1 to 12. A file of formats 1 to 12 comes back unchanged.
/// Malformed files are refused as [`ReplayFile::from_bytes`] refuses them.
pub fn expand_replay(buf: &[u8]) -> Result<Vec<u8>> {
    let (file, lay) = ReplayFile::decode(buf)?;
    if !matches!(
        lay.version,
        COMPACT_FORMAT | SQUAD_ROUTINE_FORMAT | REPLAY_FORMAT_VERSION
    ) {
        return Ok(buf.to_vec());
    }
    let math = file.math_version;
    // The decoded records are not needed again: only one copy of the
    // records is held at a time, and the output is reserved once at its
    // size (the decode counted it). The format number is set at the end.
    drop(file);
    let mut out = file_head(buf, &lay, 0, math, lay.decoded)?;
    out.reserve_exact(lay.decoded * 4);
    let max_sections = if lay.version <= SQUAD_ROUTINE_FORMAT {
        frames::MAX_SECTIONS_V14
    } else {
        frames::MAX_SECTIONS
    };
    let mut frames = FrameReader::with_max_sections(head_record_words, max_sections);
    let mut seen = [false; 6];
    let mut at = lay.body;
    while at < buf.len() && !frames::is_check_frame(&buf[at..]) {
        // Decoded once already: it cannot fail now.
        let f = frames
            .next(&buf[at..])
            .map_err(|m| CoreError::Replay(format!("replay file: {m}")))?;
        if f.marker == RECORD_MARKER_THINK {
            if let Some(&fl) = f.words.get(HEAD_WORDS) {
                if fl & THINK_TARGET_SIDE != 0 {
                    return Err(CoreError::Replay(
                        "replay file: side-array think records require format 15 and cannot expand to format 12".into(),
                    ));
                }
                if fl & (THINK_SQUAD | THINK_ROUTINE) != 0 {
                    return Err(CoreError::Replay(
                        "replay file: squad/routine think records require format 14 and cannot expand to format 12".into(),
                    ));
                }
            }
        }
        for (k, m) in [
            RECORD_MARKER_THINK,
            RECORD_MARKER_LIFE,
            RECORD_MARKER_LIFE_OP,
            RECORD_MARKER_ROUTINE,
            RECORD_MARKER_SQUAD,
            RECORD_MARKER_PERCEPTION,
        ]
        .into_iter()
        .enumerate()
        {
            seen[k] |= f.marker == m;
        }
        f.words
            .iter()
            .for_each(|w| out.extend_from_slice(&w.to_le_bytes()));
        at += f.size;
    }
    let version = if seen[0] {
        THINK_FORMAT
    } else if seen[1] || seen[2] {
        LIFE_PLAN_FORMAT
    } else if seen[3] {
        REPLAY_FORMAT_ROUTINE
    } else if seen[4] {
        SQUAD_FORMAT
    } else if seen[5] {
        7
    } else {
        6
    };
    out[8..12].copy_from_slice(&version.to_le_bytes());
    Ok(out)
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
        Ok(Self::decode(buf)?.0)
    }

    /// Decode, and say where the records are: the byte offset of the
    /// header's counts (records, dropped, words) and of the body, and the
    /// body word where each decision record's group (its perception and
    /// life-event records, then itself) starts.
    fn decode(buf: &[u8]) -> Result<(Self, Layout)> {
        let bad = |m: &'static str| CoreError::Replay(format!("replay file: {m}"));
        if buf.len() < 32 {
            return Err(bad("too short"));
        }
        let u32_at = |o: usize| {
            let w = &buf[o..o + 4];
            u32::from_le_bytes([w[0], w[1], w[2], w[3]])
        };
        if buf[..8] != REPLAY_MAGIC.to_le_bytes() {
            return Err(bad("bad magic"));
        }
        // Format 1 has no math version (it was the platform's exp); format 2
        // has it right after the format version.
        let (math_version, h, cw) = match u32_at(8) {
            1 => (1, 12, CAND_WORDS_V2),
            2 if buf.len() >= 36 => (u32_at(12), 16, CAND_WORDS_V2),
            3 if buf.len() >= 36 => (u32_at(12), 16, CAND_WORDS_V3),
            4 if buf.len() >= 36 => (u32_at(12), 16, CAND_WORDS_V4),
            5..=REPLAY_FORMAT_VERSION if buf.len() >= 36 => (u32_at(12), 16, CAND_WORDS),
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
        // Checked: a hostile word count times 4 overflows a 32-bit usize.
        if words.checked_mul(4) != Some(body.len()) {
            return Err(bad("record bytes do not match the header"));
        }
        let version = u32_at(8);
        // Every record (or frame) is at least a header and a report: reserve
        // no more records than the body can hold (the count is checked below).
        let cap = n_records.min(body.len() / 64);
        let mut st = Parser {
            version,
            cw,
            records: Vec::with_capacity(cap),
            pending: Vec::new(),
            pending_ops: Vec::new(),
        };
        let mut starts = Vec::with_capacity(cap);
        let mut spans = Vec::new();
        let mut group = 0usize;
        let mut decoded = words;
        // Checked record by record, not once all are decoded: a format-13/14
        // file of small delta frames that repeat a large base must not be
        // decoded past its count.
        let count_bad = || bad("record count does not match the header");
        if matches!(
            version,
            COMPACT_FORMAT | SQUAD_ROUTINE_FORMAT | REPLAY_FORMAT_VERSION
        ) {
            let max_sections = if version <= SQUAD_ROUTINE_FORMAT {
                frames::MAX_SECTIONS_V14
            } else {
                frames::MAX_SECTIONS
            };
            let mut frames = FrameReader::with_max_sections(head_record_words, max_sections);
            let mut at = 0;
            decoded = 0;
            while at < body.len() {
                if frames::is_check_frame(&body[at..]) {
                    check_sum(buf, off + at)?;
                    break;
                }
                let f = frames.next(&body[at..]).map_err(bad)?;
                let (n, decision) = st.one(&f.words)?;
                if n != f.words.len() {
                    return Err(bad("a frame holds more than one record"));
                }
                if st.records.len() > n_records {
                    return Err(count_bad());
                }
                decoded += n;
                spans.push((at / 4, f.size / 4));
                at += f.size;
                if decision {
                    starts.push(group);
                    group = at / 4;
                }
            }
        } else {
            let w: Vec<u32> = body
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            let mut p = 0usize;
            while p < w.len() {
                let (n, decision) = st.one(&w[p..])?;
                spans.push((p, n));
                p += n;
                if decision {
                    starts.push(group);
                    group = p;
                }
            }
        }
        let records = st.records;
        if records.len() != n_records {
            return Err(count_bad());
        }
        Ok((
            Self {
                brain,
                adapter,
                records,
                dropped_before,
                math_version,
            },
            Layout {
                counts: h + 8,
                body: buf.len() - words * 4,
                starts,
                spans,
                version,
                cw,
                decoded,
            },
        ))
    }

    /// Re-decide every record with the embedded pair and compare bit for bit
    /// (decisions, and the report's counts and `state_version`; the measured
    /// time is not compared), and for recorded modes, perception and life the
    /// modes, the perceived features and every resident's state after the
    /// call. A life record re-decides from the resident states it carries;
    /// the replay also runs life forward from record to record (with the
    /// life events between them) and counts the records whose starting state
    /// is not what the previous calls left
    /// ([`ReplayReport::unrecorded_life_records`]). The first mismatch is
    /// named in the report, with its kind.
    pub fn replay(&self) -> Result<ReplayReport> {
        self.replay_with_digest().map(|(rep, _)| rep)
    }

    /// [`Self::replay`], and the [`decisions_digest`] of every decision it
    /// re-decided, oldest record first. When the report has no mismatch this
    /// is also the digest of the file's recorded decisions; the desync-check
    /// kit compares it with the committed golden digest. After a life
    /// record's decisions (replay format 8 and later) the digest also takes, as 8
    /// little-endian bytes, the EKIT-AIHASH v1 life hash
    /// ([`LifeTable::state_hash`], seed 0) of the record's residents after
    /// the call, each resident once in the order the call first named it: a
    /// goal, plan step or memory that differs changes the digest even when
    /// every decision agrees. Files without life records digest as before.
    pub fn replay_with_digest(&self) -> Result<(ReplayReport, u64)> {
        let t0 = crate::clock::Instant::now();
        let mut digest = Digest::new();
        let mut rep = ReplayReport {
            records: self.records.len() as u32,
            first_mismatch_record: u32::MAX,
            first_mismatch_row: u32::MAX,
            first_unrecorded_life_record: u32::MAX,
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
        let mut forward = LifeForward::default();
        for (i, r) in self.records.iter().enumerate() {
            let rows = r.candidates.len() as u32;
            rep.rows += rows;
            let mut dec = r.before.clone();
            // Each row's first difference, by kind; the earliest row wins.
            let mut first: Option<(usize, u32)> = None;
            let mut note = |row: Option<usize>, kind: u32| {
                if let Some(row) = row {
                    if first.is_none_or(|(r0, _)| row < r0) {
                        first = Some((row, kind));
                    }
                }
            };
            // Life between calls: the events since the last call, then the
            // states this call starts from against what life left.
            forward.apply_ops(&r.life_ops);
            if let Some(l) = &r.life {
                rep.life_records += 1;
                if forward.check_before(l).is_some() {
                    rep.unrecorded_life_records += 1;
                    if rep.first_unrecorded_life_record == u32::MAX {
                        rep.first_unrecorded_life_record = i as u32;
                    }
                }
            }
            // Perception first: re-run each recorded perceive call and
            // write its outputs the way the game did; they must come out
            // the same bits as the recorded rows.
            let mut raw = std::borrow::Cow::Borrowed(&r.raw[..]);
            let mut cands = std::borrow::Cow::Borrowed(&r.candidates[..]);
            if !r.perception.is_empty() {
                let (rw, cw) = (raw.to_mut(), cands.to_mut());
                for p in &r.perception {
                    if p.apply(rw, r.row_stride, cw).is_err() {
                        note(Some(0), mismatch::PERCEPTION);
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
                note(raw_row, mismatch::PERCEPTION);
                note(cand_row, mismatch::PERCEPTION);
            }
            // A think record that scored candidates: the chosen indices.
            let mut chosen = r
                .think
                .as_ref()
                .and_then(|t| t.candidate_runs.as_ref())
                .map(|_| vec![NO_ID; rows as usize]);
            let mut squad = r.squad.as_ref().map(|(b, _)| b.clone());
            let mut shared_board = r
                .think
                .as_ref()
                .and_then(|t| t.shared_claims.as_ref())
                .map(|c| SharedTokenBoard::from_claims(c.clone()));
            let mut rt_rows = Vec::new();
            let mut rt_board: Option<OrderBoard> = None;
            let got = if r.think.is_some() {
                if let Some(rt) = &r.routine {
                    rt_rows = rt.rows_in.clone();
                    if !rt.board.is_empty() {
                        let mut b = OrderBoard::new(rt.board.len() as u32)?;
                        for (g, sl) in rt.board.iter().enumerate() {
                            b.set(g as u32, *sl)?;
                        }
                        rt_board = Some(b);
                    }
                }
                r.decide_think(
                    &mut th,
                    &self.brain,
                    Some(&self.adapter),
                    &raw,
                    r.row_stride,
                    &cands,
                    &mut dec,
                    chosen.as_deref_mut(),
                    squad.as_deref_mut(),
                    shared_board.as_mut(),
                    r.routine
                        .as_ref()
                        .map(|rt| (rt_rows.as_mut_slice(), rt_board.as_mut(), rt.pulse)),
                )
            } else {
                match (squad.as_mut(), &r.routine) {
                    (None, Some(rt)) => {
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
                        .map(|g| (g, None))
                    }
                    (Some(sq), _) => th
                        .think_squad(
                            &self.brain,
                            r.state_version,
                            Some(&self.adapter),
                            &raw,
                            r.row_stride,
                            &cands,
                            sq,
                            &mut dec,
                            rows,
                        )
                        .map(|g| (g, None)),
                    (None, None) => r.decide(
                        &mut th,
                        &self.brain,
                        Some(&self.adapter),
                        &raw,
                        r.row_stride,
                        &cands,
                        &mut dec,
                        chosen.as_deref_mut(),
                    ),
                }
            };
            let (got, life_run) = match got {
                Ok((g, run)) => (Ok(g), run),
                Err(e) => (Err(e), None),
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
            note(
                dec.iter().zip(&r.after).position(|(a, b)| !same_bits(a, b)),
                mismatch::DECISION,
            );
            // Recorded modes must come out the same too.
            if let Some(m) = &r.modes {
                let got = th.row_modes();
                note(
                    (0..m.len()).find(|&i| got.get(i) != Some(&m[i])),
                    mismatch::MODE,
                );
            }
            // And the chosen candidates, when the record stored them.
            if let (Some(got), Some(want)) = (
                &chosen,
                r.think.as_ref().and_then(|t| t.out_candidate.as_ref()),
            ) {
                note(
                    got.iter().zip(want).position(|(a, b)| a != b),
                    mismatch::CANDIDATE,
                );
            }
            // A squad record's squad state must come out the same too.
            if let (Some(got), Some((_, want))) = (&squad, &r.squad) {
                note(
                    got.iter().zip(want).position(|(a, b)| a != b),
                    mismatch::SQUAD,
                );
            }
            // And recorded routine rows, word for word.
            if let Some(rt) = &r.routine {
                note(
                    (0..rt.rows_out.len()).find(|&i| {
                        rt_rows.get(i).map(rrow_words) != Some(rrow_words(&rt.rows_out[i]))
                    }),
                    mismatch::ROUTINE,
                );
            }
            // And every resident's state after the call.
            if let Some(l) = &r.life {
                let bad_row = match &life_run {
                    Some(run) => l.first_resident_mismatch(run),
                    None => Some(0),
                };
                note(bad_row, mismatch::RESIDENT);
                // The digest covers life too: the call's residents after it,
                // as the lockstep life hash sees them.
                if let Some(run) = &life_run {
                    digest.eat_u64(run.table.state_hash(0));
                }
                // Go on from the recorded states: one bad call is one mismatch.
                forward.take_after(l);
            }
            if !same_report || first.is_some() {
                rep.mismatched_records += 1;
                if rep.first_mismatch_record == u32::MAX {
                    rep.first_mismatch_record = i as u32;
                    (rep.first_mismatch_row, rep.first_mismatch_kind) = match first {
                        Some((row, kind)) if same_report => (row as u32, kind),
                        _ => (u32::MAX, mismatch::REPORT),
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

    fn eat_u64(&mut self, v: u64) {
        for b in v.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0000_0100_0000_01b3);
        }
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

/// Life run forward through a replay: each resident's state after the last
/// call that held it, with the life events since applied. A resident is
/// known from the first call that holds it, so a window that starts
/// anywhere checks from there on.
#[derive(Default)]
struct LifeForward {
    rows: std::collections::HashMap<u32, [u32; LIFE_ROW_WORDS]>,
}

impl LifeForward {
    fn apply_ops(&mut self, ops: &[LifeOp]) {
        for op in ops {
            if let Some(w) = self.rows.get_mut(&op.resident()) {
                if op.apply(w).is_err() {
                    self.rows.remove(&op.resident());
                }
            }
        }
    }

    /// The first row whose starting state differs from life run forward.
    fn check_before(&self, l: &LifeCall) -> Option<usize> {
        (0..l.residents.len()).find(|&k| {
            self.rows
                .get(&l.residents[k])
                .is_some_and(|w| w[..] != *l.row_before(k))
        })
    }

    fn take_after(&mut self, l: &LifeCall) {
        for (k, &r) in l.residents.iter().enumerate() {
            let mut w = [0u32; LIFE_ROW_WORDS];
            w.copy_from_slice(l.row_after(k));
            self.rows.insert(r, w);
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
        .map_err(|e| CoreError::file("replay file", path, e.kind(), "cannot be read"))?;
    ReplayFile::from_bytes(&bytes)?.replay_with_digest()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A plain record whose input words hold large values (here word 8, a
    /// routine record's board size, read for every marker): the cuts must
    /// not overflow a 32-bit `usize` (they did on wasm32 and i686, in
    /// `rows * ... * SLOT_WORDS`-style products of words that are not
    /// counts for this marker).
    #[test]
    fn sections_of_any_record_words_do_not_overflow() {
        let (rows, stride) = (2usize, 5usize);
        let mut w = vec![RECORD_MARKER, rows as u32, stride as u32, 10, 7, 0];
        w.extend([u32::MAX; 10]);
        w.extend(vec![0; rows * (CAND_WORDS + 2 * DEC_WORDS) + REPORT_WORDS]);
        let (cuts, n) = split_sections(&w);
        assert_eq!(n, 13);
        assert_eq!(cuts[..5], [HEAD_WORDS, 10, rows * CAND_WORDS, 10, 10]);
        assert_eq!(cuts[..n].iter().sum::<usize>(), w.len());
        // Counts no record of this length can hold: one section, no panic.
        for m in [
            RECORD_MARKER,
            RECORD_MARKER_LIFE,
            RECORD_MARKER_ROUTINE,
            RECORD_MARKER_SQUAD,
            RECORD_MARKER_THINK,
            RECORD_MARKER_PERCEPTION,
        ] {
            let w = [
                m,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                THINK_FLAGS,
                2,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
                u32::MAX,
            ];
            assert_eq!(
                split_sections(&w),
                (
                    [w.len(), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                    1
                )
            );
        }
    }
}
