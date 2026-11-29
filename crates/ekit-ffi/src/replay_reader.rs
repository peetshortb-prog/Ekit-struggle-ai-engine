//! Reading a recording back (experimental, `ekt_experimental.h`): open a
//! replay file or image and step through its recorded calls one by one,
//! each with its inputs, NPC candidates, scored candidates, decisions and
//! report. `docs/integration.md` ("Reading a recording back") is the spec;
//! the file format is `spec/replay-v7.md` (records) and
//! `spec/replay-v13.md` (frames).
//!
//! A game no longer needs its own reader of the replay format: this one
//! reads every format the engine reads (1 to 13), and moves with it.

use std::ffi::c_char;
use std::ptr;

use ekit_core::{FixedRows, ReplayFile, ReplayRecord};

use crate::{
    fail, fail_fmt, guard, map_err, path_arg, EktCandidate, EktCandidateRun, EktDecision,
    EktNpcCandidates, EktStatus, EktThinkReport, EKT_INPUT_F32, EKT_INPUT_Q16_16, EKT_INPUT_Q48_16,
};

/// `EktReplayCall::flags`: a call recorded with `ekt_replay_record_think`
/// with an option (candidates, outcomes, fixed-point rows, chosen indices;
/// replay format 12 and later). A call without one is stored as a plain
/// record and reads without this bit.
pub const EKT_REPLAY_RECORD_THINK: u32 = 1;
/// `EktReplayCall::flags`: the call scored candidates (`candidate_runs` and
/// `candidate_list` are set).
pub const EKT_REPLAY_RECORD_CANDIDATES: u32 = 2;
/// `EktReplayCall::flags`: each row's chosen candidate index was recorded
/// (`chosen` is set).
pub const EKT_REPLAY_RECORD_CHOSEN: u32 = 4;
/// `EktReplayCall::flags`: the call was given action outcomes (not handed
/// back in this version: also in `left_out`).
pub const EKT_REPLAY_RECORD_OUTCOMES: u32 = 8;
/// `EktReplayCall::flags`: each row's mode after the call was recorded (not
/// handed back in this version: also in `left_out`).
pub const EKT_REPLAY_RECORD_MODES: u32 = 16;
/// `EktReplayCall::flags`: a call on the life path, or life events before
/// it (not handed back in this version: also in `left_out`).
pub const EKT_REPLAY_RECORD_LIFE: u32 = 32;
/// `EktReplayCall::flags`: a squad call (not handed back in this version:
/// also in `left_out`).
pub const EKT_REPLAY_RECORD_SQUAD: u32 = 64;
/// `EktReplayCall::flags`: a routine call (not handed back in this version:
/// also in `left_out`).
pub const EKT_REPLAY_RECORD_ROUTINE: u32 = 128;
/// `EktReplayCall::flags`: perceive calls were recorded before this call
/// (not handed back in this version: also in `left_out`).
pub const EKT_REPLAY_RECORD_PERCEPTION: u32 = 256;
/// `EktReplayCall::flags`: the call ran with the determinism checks.
pub const EKT_REPLAY_RECORD_CHECKED: u32 = 512;
/// `EktReplayCall::flags`: the call was given fixed-point rows
/// (`input_format` Q16.16 or Q48.16). `inputs` holds them as the engine
/// converted them to `float`; the recorded integers are not handed back in
/// this version: also in `left_out`.
pub const EKT_REPLAY_RECORD_FIXED_POINT: u32 = 1024;
/// `EktReplayCall::flags`: the call carried extra side-array target features
/// (`THINK_TARGET_SIDE`, format 15; not handed back in this version: also in
/// `left_out`).
pub const EKT_REPLAY_RECORD_TARGET_SIDE: u32 = 2048;

/// The `EKT_REPLAY_RECORD_*` parts this version does not hand back.
const LEFT_OUT: u32 = EKT_REPLAY_RECORD_OUTCOMES
    | EKT_REPLAY_RECORD_MODES
    | EKT_REPLAY_RECORD_LIFE
    | EKT_REPLAY_RECORD_SQUAD
    | EKT_REPLAY_RECORD_ROUTINE
    | EKT_REPLAY_RECORD_PERCEPTION
    | EKT_REPLAY_RECORD_FIXED_POINT
    | EKT_REPLAY_RECORD_TARGET_SIDE;

/// Opaque reader of one replay file: its calls, decoded, and the next one
/// `ekt_replay_reader_next` hands back.
pub struct EktReplayReader {
    file: ReplayFile,
    /// The record `next` hands back.
    next: usize,
}

/// One recorded call, as `ekt_replay_reader_next` hands it back. The caller
/// owns the struct and sets `struct_size` to `sizeof(EktReplayCall)`; the
/// arrays it points at are owned by the reader and valid until the next
/// call on that reader (`ekt_replay_reader_next` or `_destroy`): that is the
/// only promise (today they last until `_destroy`; do not rely on it, a
/// later reader may stream). An array of length 0 is NULL.
///
/// Layout: the platform's C layout, as for every struct of this header. On
/// 64-bit targets the header checks every offset (`EKT_LAYOUT64`); with
/// 32-bit pointers the fields from `inputs` on sit at other offsets (no pads
/// are added, unlike `EktThinkArgs`) and the compiler and the library agree
/// on them; do not copy the struct between programs of different pointer
/// widths.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktReplayCall {
    /// In: `sizeof(EktReplayCall)` as the caller was compiled. Out: the
    /// size the library wrote (a later version may write more, never less).
    pub struct_size: u32,
    /// The call's place among the file's calls, oldest first, from 0.
    pub index: u32,
    /// What the record holds: `EKT_REPLAY_RECORD_*` bits.
    pub flags: u32,
    /// The bits of `flags` this version does not hand back (outcomes,
    /// modes, life, squad, routine, perception, fixed-point integers): 0
    /// when nothing of the record was left out.
    pub left_out: u32,
    /// Rows of the call: the length of `npcs`, `before`, `after`,
    /// `candidate_runs` and `chosen`.
    pub rows: u32,
    /// Raw fields per row (the adapter's field count).
    pub row_stride: u32,
    /// Length of `inputs`; usually `rows * row_stride`.
    pub input_len: u32,
    /// How the call was given its rows: `EKT_INPUT_*`. `inputs` holds
    /// fixed-point rows as the engine converted them to `float`.
    pub input_format: u32,
    /// Length of `candidate_list` (0 without `EKT_REPLAY_RECORD_CANDIDATES`).
    pub candidate_count: u32,
    /// Written as 0.
    pub reserved: u32,
    /// The call's `state_version`.
    pub state_version: u64,
    /// The input values, row after row (`input_len`).
    pub inputs: *const f32,
    /// One per row, as the call's `npcs`.
    pub npcs: *const EktNpcCandidates,
    /// Each row's run of `candidate_list`, or NULL when the call scored no
    /// candidates.
    pub candidate_runs: *const EktCandidateRun,
    /// The candidate list (`candidate_count`), or NULL.
    pub candidate_list: *const EktCandidate,
    /// Each row's chosen index in its run (`EKT_NO_ID`: none), or NULL when
    /// they were not recorded.
    pub chosen: *const u32,
    /// The decisions the call started from, one per row.
    pub before: *const EktDecision,
    /// The decisions it produced, one per row.
    pub after: *const EktDecision,
    /// The call's report as recorded (`measured_cpu_ns` is 0 in recordings
    /// made after 1.0.0-rc.1; `used_threads`, `think_options` and
    /// `rows_nonfinite` are not recorded and read 0).
    pub report: EktThinkReport,
    /// Written as 0.
    pub reserved_tail: [u32; 4],
}

/// Open the replay at `path` for reading (any format 1 to 13). Reads and
/// decodes the whole file here, as `ekt_replay_check_file` does: call it off
/// the pulse. It allocates the file's bytes and its decoded calls (about
/// the size of the file expanded to format 12). A file that cannot be read
/// or does not decode (truncated, corrupt, not a replay) returns
/// `EKT_STATUS_INVALID_ARGUMENT` with a plain message and `*out` NULL.
///
/// # Safety
/// `path` a valid NUL-terminated string; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_reader_open_file(
    path: *const c_char,
    out: *mut *mut EktReplayReader,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NUL-terminated by contract.
        let p = unsafe { path_arg(path) }?;
        let bytes = std::fs::read(p).map_err(|e| {
            fail_fmt(
                EktStatus::InvalidArgument,
                format_args!("replay read {p}: {e}"),
            )
        })?;
        let file = ReplayFile::from_bytes(&bytes).map_err(map_err)?;
        // SAFETY: as above.
        unsafe { out.write(open(file)) };
        Ok(())
    })
}

/// `ekt_replay_reader_open_file` on a replay image in memory (`len` bytes
/// at `bytes`, as `ekt_replay_write_memory` or `ekt_replay_write` made it).
/// The reader keeps no pointer to `bytes`.
///
/// # Safety
/// `bytes` valid for `len` reads; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_reader_open_memory(
    bytes: *const u8,
    len: usize,
    out: *mut *mut EktReplayReader,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if bytes.is_null() {
            return Err(fail(EktStatus::NullPointer, "bytes is NULL"));
        }
        if len > isize::MAX as usize {
            return Err(fail(EktStatus::InvalidArgument, "bytes is too large"));
        }
        // SAFETY: non-null and valid for `len` reads by contract.
        let image = unsafe { std::slice::from_raw_parts(bytes, len) };
        let file = ReplayFile::from_bytes(image).map_err(map_err)?;
        // SAFETY: as above.
        unsafe { out.write(open(file)) };
        Ok(())
    })
}

fn open(file: ReplayFile) -> *mut EktReplayReader {
    Box::into_raw(Box::new(EktReplayReader { file, next: 0 }))
}

/// Destroy a reader (the arrays its calls pointed at go with it). NULL is a
/// no-op.
///
/// # Safety
/// `reader` must be NULL or a live handle from `ekt_replay_reader_open_*`.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_reader_destroy(reader: *mut EktReplayReader) {
    if reader.is_null() {
        return;
    }
    let _ = crate::console::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(reader) });
    }));
}

/// Hand back the next recorded call, oldest first: `*out_has_call` is 1
/// and `*out_call` describes it. After the last call `*out_has_call` is 0
/// and `*out_call` is all 0 and NULL (its `struct_size` set), and every
/// later `next` says the same. Perception records and life events between
/// calls are not calls: the call after them says they were there
/// (`EKT_REPLAY_RECORD_PERCEPTION`, `EKT_REPLAY_RECORD_LIFE`).
///
/// `out_call->struct_size` must be at least `sizeof(EktReplayCall)` of this
/// header (`EKT_STATUS_INVALID_ARGUMENT` otherwise, nothing written); the
/// library writes `sizeof(EktReplayCall)` bytes of its own version and that
/// size to `struct_size`.
///
/// # Safety
/// `reader` a live handle; `out_has_call` valid for a write; `out_call`
/// valid for `out_call->struct_size` bytes of reads and writes.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_reader_next(
    reader: *mut EktReplayReader,
    out_has_call: *mut u32,
    out_call: *mut EktReplayCall,
) -> EktStatus {
    guard(|| {
        if out_has_call.is_null() || out_call.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "out_has_call or out_call is NULL",
            ));
        }
        if !out_has_call.is_aligned() || !out_call.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "an output is misaligned"));
        }
        // SAFETY: the first field is readable by contract (non-null, aligned).
        let size = unsafe { ptr::addr_of!((*out_call).struct_size).read() };
        if (size as usize) < std::mem::size_of::<EktReplayCall>() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "out_call->struct_size is smaller than sizeof(EktReplayCall): set it",
            ));
        }
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let r = unsafe { reader.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "reader is NULL"))?;
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out_has_call.write(0) };
        let call = match r.file.records.get(r.next) {
            Some(rec) => {
                let c = call_of(r.next, rec);
                r.next += 1;
                // SAFETY: as above.
                unsafe { out_has_call.write(1) };
                c
            }
            None => empty_call(),
        };
        // SAFETY: valid for `size >= size_of` bytes by contract.
        unsafe { out_call.write(call) };
        Ok(())
    })
}

fn empty_call() -> EktReplayCall {
    EktReplayCall {
        struct_size: std::mem::size_of::<EktReplayCall>() as u32,
        index: 0,
        flags: 0,
        left_out: 0,
        rows: 0,
        row_stride: 0,
        input_len: 0,
        input_format: 0,
        candidate_count: 0,
        reserved: 0,
        state_version: 0,
        inputs: ptr::null(),
        npcs: ptr::null(),
        candidate_runs: ptr::null(),
        candidate_list: ptr::null(),
        chosen: ptr::null(),
        before: ptr::null(),
        after: ptr::null(),
        report: EktThinkReport::default(),
        reserved_tail: [0; 4],
    }
}

/// `s` as a C array pointer of the same-layout type `U`: NULL when empty.
fn arr<T, U>(s: &[T]) -> *const U {
    if s.is_empty() {
        ptr::null()
    } else {
        s.as_ptr().cast()
    }
}

fn call_of(index: usize, rec: &ReplayRecord) -> EktReplayCall {
    let bit = |on: bool, f: u32| if on { f } else { 0 };
    let t = rec.think.as_ref();
    let input_format = match t.and_then(|t| t.fixed.as_ref()) {
        None => EKT_INPUT_F32,
        Some(FixedRows::Q16_16(_)) => EKT_INPUT_Q16_16,
        Some(FixedRows::Q48_16(_)) => EKT_INPUT_Q48_16,
    };
    let runs = t.and_then(|t| t.candidate_runs.as_deref());
    let chosen = t.and_then(|t| t.out_candidate.as_deref());
    let list = match (t, runs) {
        (Some(t), Some(_)) => &t.candidate_list[..],
        _ => &[],
    };
    let flags = bit(t.is_some(), EKT_REPLAY_RECORD_THINK)
        | bit(runs.is_some(), EKT_REPLAY_RECORD_CANDIDATES)
        | bit(chosen.is_some(), EKT_REPLAY_RECORD_CHOSEN)
        | bit(
            t.is_some_and(|t| t.outcomes.is_some()),
            EKT_REPLAY_RECORD_OUTCOMES,
        )
        | bit(t.is_some_and(|t| t.checked), EKT_REPLAY_RECORD_CHECKED)
        | bit(rec.modes.is_some(), EKT_REPLAY_RECORD_MODES)
        | bit(
            rec.life.is_some() || !rec.life_ops.is_empty(),
            EKT_REPLAY_RECORD_LIFE,
        )
        | bit(rec.squad.is_some(), EKT_REPLAY_RECORD_SQUAD)
        | bit(rec.routine.is_some(), EKT_REPLAY_RECORD_ROUTINE)
        | bit(!rec.perception.is_empty(), EKT_REPLAY_RECORD_PERCEPTION)
        | bit(input_format != EKT_INPUT_F32, EKT_REPLAY_RECORD_FIXED_POINT)
        | bit(
            t.is_some_and(|t| t.extra_target_count > 0),
            EKT_REPLAY_RECORD_TARGET_SIDE,
        );
    // The file's counts are `u32`s, so every count fits. The Ekt* row types
    // share their `#[repr(C)]` layout with the core types.
    EktReplayCall {
        struct_size: std::mem::size_of::<EktReplayCall>() as u32,
        index: index as u32,
        flags,
        left_out: flags & LEFT_OUT,
        rows: rec.candidates.len() as u32,
        row_stride: rec.row_stride as u32,
        input_len: rec.raw.len() as u32,
        input_format,
        candidate_count: list.len() as u32,
        reserved: 0,
        state_version: rec.state_version,
        inputs: arr(&rec.raw),
        npcs: arr(&rec.candidates),
        candidate_runs: runs.map_or(ptr::null(), arr),
        candidate_list: arr(list),
        chosen: chosen.map_or(ptr::null(), arr),
        before: arr(&rec.before),
        after: arr(&rec.after),
        report: ffi_report(&rec.report),
        reserved_tail: [0; 4],
    }
}

fn ffi_report(r: &ekit_core::ThinkReport) -> EktThinkReport {
    // SAFETY: `EktThinkReport` and the core `ThinkReport` share their
    // `#[repr(C)]` layout (the C ABI casts between them everywhere; the
    // sizes are checked by `transmute`), and every bit pattern is a valid
    // value of either.
    unsafe { std::mem::transmute::<ekit_core::ThinkReport, EktThinkReport>(*r) }
}
