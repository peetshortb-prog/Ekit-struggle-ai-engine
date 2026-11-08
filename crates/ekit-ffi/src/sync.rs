//! Sync tracer C ABI (`ekt_sync_*`): per-tick, per-channel hashes of any
//! game state, the `.ekitsync` file and the first divergence between two.
//! Built on the `ekit-sync` crate, which knows nothing about brains; only
//! `ekt_sync_record_decisions` touches Ekit's decision rows.

use std::ffi::{c_char, c_void, CStr};
use std::ptr;

use ekit_core::Decision;
use ekit_sync::{
    first_divergence, Culprit, Divergence, Found, SyncError, SyncFile, SyncLog, SyncOptions, What,
    KIND_AIHASH, KIND_DECISION,
};

use super::{fail, guard, EktDecision, EktStatus, EKT_NO_ID};

/// `ekt_sync_open` flag: keep only the per-tick and per-channel hashes, not
/// the record bytes (cheap enough to leave on in shipped builds; a file then
/// names the tick and channel that differ, not the entity).
pub const EKT_SYNC_HASH_ONLY: u32 = 1;
/// `ekt_sync_open` flag: hash and store every NaN of a typed float record as
/// the canonical NaN (`0x7fc00000`, `0x7ff8000000000000`), so NaN payloads
/// (which differ between x86 and ARM) do not count.
pub const EKT_SYNC_CANONICAL_NAN: u32 = 2;
/// `entity_id` of a record that belongs to no entity (an RNG state, a frame
/// counter).
pub const EKT_SYNC_NO_ENTITY: u64 = 0xFFFF_FFFF_FFFF_FFFF;
/// The most channels one log holds.
pub const EKT_SYNC_MAX_CHANNELS: u32 = 256;
/// The longest channel name, in UTF-8 bytes.
pub const EKT_SYNC_MAX_NAME_LEN: u32 = 63;
/// The `.ekitsync` container version this library writes and reads.
pub const EKT_SYNC_FORMAT_VERSION: u32 = 1;
/// `ekt_sync_record_decisions` flag: record one EKIT-AIHASH v1 of the rows
/// (the `ekt_decisions_hash` of the open tick, seeded with the tick number)
/// instead of one record per row.
pub const EKT_SYNC_DECISIONS_AIHASH: u32 = 1;
/// `EktSyncDivergence::found`: every tick both files hold agrees.
pub const EKT_SYNC_SAME: u32 = 0;
/// `EktSyncDivergence::found`: a tick both files hold differs.
pub const EKT_SYNC_DIVERGED: u32 = 1;
/// `EktSyncDivergence::found`: the files hold no tick in common.
pub const EKT_SYNC_NO_OVERLAP: u32 = 2;
/// `EktSyncDivergence::what`: nothing differs.
pub const EKT_SYNC_WHAT_NONE: u32 = 0;
/// `EktSyncDivergence::what`: the channel recorded on one side only.
pub const EKT_SYNC_WHAT_CHANNEL_MISSING: u32 = 1;
/// `EktSyncDivergence::what`: the same records up to `record_index`, then
/// one side has more.
pub const EKT_SYNC_WHAT_RECORD_COUNT: u32 = 2;
/// `EktSyncDivergence::what`: record `record_index` is about another entity.
pub const EKT_SYNC_WHAT_ENTITY: u32 = 3;
/// `EktSyncDivergence::what`: record `record_index` has another kind.
pub const EKT_SYNC_WHAT_KIND: u32 = 4;
/// `EktSyncDivergence::what`: record `record_index` has another length.
pub const EKT_SYNC_WHAT_LENGTH: u32 = 5;
/// `EktSyncDivergence::what`: record `record_index` has other data, first at
/// `byte_offset`.
pub const EKT_SYNC_WHAT_VALUE: u32 = 6;
/// `EktSyncDivergence::what`: the channel hashes differ and the records are
/// not in both files (hash-only mode, or they did not fit).
pub const EKT_SYNC_WHAT_HASH_ONLY: u32 = 7;
/// The `.ekitsync` version a log writes once a channel is described
/// (`ekt_sync_describe_channel`): version 1 plus roles and field names.
pub const EKT_SYNC_FORMAT_VERSION_DESCRIBED: u32 = 2;
/// `ekt_sync_describe_channel` role: not described; reports infer it (a
/// channel of Ekit decisions is the AI's, any other is game state).
pub const EKT_SYNC_ROLE_AUTO: u32 = 0;
/// `ekt_sync_describe_channel` role: the game's own simulation state
/// (physics, positions, RNG). A first divergence here is not the AI.
pub const EKT_SYNC_ROLE_HOST: u32 = 1;
/// `ekt_sync_describe_channel` role: inputs (player commands, network
/// input, what the AI is fed).
pub const EKT_SYNC_ROLE_INPUT: u32 = 2;
/// `ekt_sync_describe_channel` role: the AI's decisions.
pub const EKT_SYNC_ROLE_AI: u32 = 3;
/// The longest field list of `ekt_sync_describe_channel`, in bytes.
pub const EKT_SYNC_MAX_FIELDS_LEN: u32 = 255;
/// `EktSyncDivergence::culprit`: nothing differs, or a library older than
/// the field.
pub const EKT_SYNC_CULPRIT_NONE: u32 = 0;
/// `EktSyncDivergence::culprit`: a game state channel differs first: not
/// the AI.
pub const EKT_SYNC_CULPRIT_HOST: u32 = 1;
/// `EktSyncDivergence::culprit`: an input channel differs first: not the
/// AI's decisions.
pub const EKT_SYNC_CULPRIT_INPUT: u32 = 2;
/// `EktSyncDivergence::culprit`: an AI decision channel differs first,
/// with everything recorded before it agreeing.
pub const EKT_SYNC_CULPRIT_AI: u32 = 3;
/// `EktSyncDivergence::culprit`: the channel is not described and the
/// files hold no records to tell.
pub const EKT_SYNC_CULPRIT_UNKNOWN: u32 = 4;

/// Opaque sync log: per-tick hashes and records of the game's own state.
#[cfg(not(ekt_core_h))]
pub struct EktSyncLog {
    inner: SyncLog,
}

/// What a sync log holds and has dropped (`ekt_sync_stats`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktSyncStats {
    /// Ticks begun since the log was opened or cleared.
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
    /// Bytes of storage (`capacity_bytes` of `ekt_sync_open`).
    pub capacity_bytes: u64,
    /// Channels known (recorded or named).
    pub channels: u32,
    /// 1 while a tick is open.
    pub tick_open: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u64; 4],
}

/// Where two `.ekitsync` files first part ways (`ekt_sync_first_divergence`).
/// Sides are A (the first file) and B.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktSyncDivergence {
    /// `EKT_SYNC_SAME`, `EKT_SYNC_DIVERGED` or `EKT_SYNC_NO_OVERLAP`.
    pub found: u32,
    /// What differs first on the channel: `EKT_SYNC_WHAT_*`.
    pub what: u32,
    /// The first common tick whose hash differs.
    pub tick: u64,
    /// The channel it differs on (of several, the one whose first differing
    /// record came earliest in A's record order; else the lowest id).
    pub channel_id: u32,
    /// The first differing record's index among the channel's records that
    /// tick, or `EKT_NO_ID`.
    pub record_index: u32,
    /// That record's entity in A, or `EKT_SYNC_NO_ENTITY` when A has no such
    /// record.
    pub entity_a: u64,
    /// That record's entity in B, or `EKT_SYNC_NO_ENTITY`.
    pub entity_b: u64,
    /// That record's kind in A (0 bytes, 1 u32, 2 u64, 3 i32, 4 i64, 5 f32,
    /// 6 f64, 7 decision, 8 AI hash), or `EKT_NO_ID`.
    pub kind_a: u32,
    /// That record's kind in B, or `EKT_NO_ID`.
    pub kind_b: u32,
    /// The first differing byte within the record's data, or `EKT_NO_ID`.
    pub byte_offset: u32,
    /// The element that byte is in (typed records), or `EKT_NO_ID`.
    pub element_index: u32,
    /// That element's bits in A, zero-extended (a u32 or u64 element, a
    /// float's bits, a decision's 4-byte field, a byte); 0 when unknown.
    pub bits_a: u64,
    /// That element's bits in B.
    pub bits_b: u64,
    /// Records on the channel that tick, in A.
    pub count_a: u32,
    /// Records on the channel that tick, in B.
    pub count_b: u32,
    /// Ticks in both files.
    pub common_ticks: u64,
    /// Common ticks before the divergent one (all of them when they agree).
    pub ticks_agreeing: u64,
    /// Ticks only in A.
    pub only_a: u64,
    /// Ticks only in B.
    pub only_b: u64,
    /// Channels that differ in the divergent tick.
    pub channels_differing: u32,
    /// Where the first difference is: `EKT_SYNC_CULPRIT_*` (game state,
    /// inputs, the AI). For a channel not described with
    /// `ekt_sync_describe_channel` it is inferred; `ekt_sync_report` says so.
    pub culprit: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u64; 4],
}

fn sync_err(e: SyncError) -> EktStatus {
    let status = match e {
        SyncError::TooManyChannels | SyncError::BufferTooSmall { .. } => {
            EktStatus::CapacityExceeded
        }
        _ => EktStatus::InvalidArgument,
    };
    fail(status, &e.to_string())
}

/// The live log behind `log`.
///
/// # Safety
/// `log` NULL or a live handle not used from another thread.
unsafe fn live<'a>(log: *mut EktSyncLog) -> Result<&'a mut SyncLog, EktStatus> {
    if log.is_null() {
        return Err(fail(EktStatus::NullPointer, "log is NULL"));
    }
    // SAFETY: non-null and live by contract.
    Ok(unsafe { &mut (*log).inner })
}

/// # Safety
/// `log` NULL or a live handle.
unsafe fn live_ref<'a>(log: *const EktSyncLog) -> Result<&'a SyncLog, EktStatus> {
    if log.is_null() {
        return Err(fail(EktStatus::NullPointer, "log is NULL"));
    }
    // SAFETY: non-null and live by contract.
    Ok(unsafe { &(*log).inner })
}

/// `count` elements at `p`, which may be NULL when `count == 0`.
///
/// # Safety
/// `p` NULL or valid for `count` reads of `T`.
unsafe fn elems<'a, T>(p: *const T, count: usize, what: &str) -> Result<&'a [T], EktStatus> {
    if count == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err(fail(EktStatus::NullPointer, &format!("{what} is NULL")));
    }
    if !p.is_aligned() {
        return Err(fail(
            EktStatus::InvalidArgument,
            &format!("{what} is misaligned"),
        ));
    }
    // SAFETY: non-null, aligned and valid for `count` reads by contract.
    Ok(unsafe { std::slice::from_raw_parts(p, count) })
}

/// Write `v` through `out` (NULL and misaligned refused).
///
/// # Safety
/// `out` NULL or valid for a write of `T`.
unsafe fn put<T>(out: *mut T, v: T, what: &str) -> Result<(), EktStatus> {
    if out.is_null() {
        return Err(fail(EktStatus::NullPointer, &format!("{what} is NULL")));
    }
    if !out.is_aligned() {
        return Err(fail(
            EktStatus::InvalidArgument,
            &format!("{what} is misaligned"),
        ));
    }
    // SAFETY: non-null, aligned and writable by contract.
    unsafe { out.write(v) };
    Ok(())
}

/// # Safety
/// `s` NULL or NUL-terminated.
unsafe fn utf8<'a>(s: *const c_char, what: &str) -> Result<&'a str, EktStatus> {
    if s.is_null() {
        return Err(fail(EktStatus::NullPointer, &format!("{what} is NULL")));
    }
    // SAFETY: NUL-terminated by contract.
    unsafe { CStr::from_ptr(s) }
        .to_str()
        .map_err(|_| fail(EktStatus::InvalidArgument, &format!("{what} is not UTF-8")))
}

/// Open a sync log: a recorder of the game's own per-tick state (positions,
/// RNG, entity counts, physics), independent of brains and thinkers.
/// `capacity_bytes` (at least 256) of storage is allocated here and nothing
/// is allocated per tick afterwards. A tick takes 32 bytes, 16 per channel
/// it touched and, unless `EKT_SYNC_HASH_ONLY`, 20 per record plus its data.
/// `ring_ticks` 0 keeps the first ticks until the storage is full (then
/// keeps hashing without storing); N > 0 keeps the last N ticks (fewer if
/// the storage fills first), for always-on desync and crash capture.
/// `flags`: `EKT_SYNC_HASH_ONLY`, `EKT_SYNC_CANONICAL_NAN`; other bits must
/// be 0. Close with `ekt_sync_close`.
///
/// # Safety
/// `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_open(
    capacity_bytes: u64,
    ring_ticks: u32,
    flags: u32,
    out: *mut *mut EktSyncLog,
) -> EktStatus {
    guard(|| {
        // SAFETY: valid for a write by contract.
        unsafe { put(out, std::ptr::null_mut(), "out")? };
        let capacity_bytes = usize::try_from(capacity_bytes)
            .map_err(|_| fail(EktStatus::InvalidArgument, "capacity_bytes is too large"))?;
        let inner = SyncLog::new(SyncOptions {
            capacity_bytes,
            ring_ticks,
            flags,
        })
        .map_err(sync_err)?;
        // SAFETY: checked above.
        unsafe { out.write(Box::into_raw(Box::new(EktSyncLog { inner }))) };
        Ok(())
    })
}

/// Close a sync log. NULL is a no-op.
///
/// # Safety
/// `log` NULL or a handle from `ekt_sync_open` not closed before.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_close(log: *mut EktSyncLog) {
    if !log.is_null() {
        // SAFETY: from `Box::into_raw` in `ekt_sync_open`, closed once.
        drop(unsafe { Box::from_raw(log) });
    }
}

/// Name channel `channel_id` ("positions"): reports show the name instead
/// of the number. 1 to `EKT_SYNC_MAX_NAME_LEN` UTF-8 bytes; naming again
/// renames. Allowed at any time; changes no hash.
///
/// # Safety
/// `log` live; `channel_name` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_name_channel(
    log: *mut EktSyncLog,
    channel_id: u32,
    channel_name: *const c_char,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (l, n) = unsafe { (live(log)?, utf8(channel_name, "channel_name")?) };
        l.name_channel(channel_id, n).map_err(sync_err)
    })
}

/// Describe channel `channel_id`: its role (`EKT_SYNC_ROLE_HOST` game
/// state, `EKT_SYNC_ROLE_INPUT` inputs, `EKT_SYNC_ROLE_AI` decisions,
/// `EKT_SYNC_ROLE_AUTO` to infer it) and, optionally, the names of its
/// records' elements joined by commas (`"x,y,vx,vy"`: element 3 of a record
/// is `vy`; NULL or "" for none; up to `EKT_SYNC_MAX_FIELDS_LEN` bytes, no
/// empty name, no whitespace). Reports then say whether the first difference
/// is the AI and name the field. Allowed at any time; changes no hash. A log
/// with a described channel writes `.ekitsync` version 2.
///
/// # Safety
/// `log` live; `fields` NULL or NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_describe_channel(
    log: *mut EktSyncLog,
    channel_id: u32,
    role: u32,
    fields: *const c_char,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let l = unsafe { live(log)? };
        let f = if fields.is_null() {
            ""
        } else {
            // SAFETY: non-null and NUL-terminated by contract.
            unsafe { utf8(fields, "fields")? }
        };
        l.describe_channel(channel_id, role, f).map_err(sync_err)
    })
}

/// Begin tick `tick`; every record until `ekt_sync_end_tick` belongs to it.
/// Tick numbers must increase (a rollback game records confirmed ticks).
///
/// # Safety
/// `log` live.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_begin_tick(log: *mut EktSyncLog, tick: u64) -> EktStatus {
    // SAFETY: by contract.
    guard(|| unsafe { live(log)? }.begin_tick(tick).map_err(sync_err))
}

/// Record `len` raw bytes for `entity_id` (`EKT_SYNC_NO_ENTITY` for none) on
/// channel `channel_id`, hashed and kept as given. A struct with padding
/// hashes its padding: zero it, or record the fields with the typed
/// functions. Record in a canonical order (by entity id), never in the
/// order of a hash map. `bytes` may be NULL when `len == 0`.
///
/// # Safety
/// `log` live; `bytes` valid for `len` reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    bytes: *const c_void,
    len: usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (l, b) = unsafe { (live(log)?, elems(bytes.cast::<u8>(), len, "bytes")?) };
        l.record(channel_id, entity_id, b).map_err(sync_err)
    })
}

/// Record one `uint32_t` (little-endian whatever the CPU).
///
/// # Safety
/// `log` live.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_u32(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    value: u32,
) -> EktStatus {
    // SAFETY: by contract.
    guard(|| {
        unsafe { live(log)? }
            .record_u32(channel_id, entity_id, value)
            .map_err(sync_err)
    })
}

/// Record one `uint64_t`.
///
/// # Safety
/// `log` live.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_u64(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    value: u64,
) -> EktStatus {
    // SAFETY: by contract.
    guard(|| {
        unsafe { live(log)? }
            .record_u64(channel_id, entity_id, value)
            .map_err(sync_err)
    })
}

/// Record one `float`, by its bits (`-0.0` and `0.0` differ; NaN payloads
/// count unless `EKT_SYNC_CANONICAL_NAN`).
///
/// # Safety
/// `log` live.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_f32(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    value: f32,
) -> EktStatus {
    // SAFETY: by contract.
    guard(|| {
        unsafe { live(log)? }
            .record_f32(channel_id, entity_id, value)
            .map_err(sync_err)
    })
}

/// Record one `double`, by its bits.
///
/// # Safety
/// `log` live.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_f64(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    value: f64,
) -> EktStatus {
    // SAFETY: by contract.
    guard(|| {
        unsafe { live(log)? }
            .record_f64(channel_id, entity_id, value)
            .map_err(sync_err)
    })
}

/// Record `count` `uint32_t`s as one record. `values` may be NULL when
/// `count == 0`.
///
/// # Safety
/// `log` live; `values` valid for `count` reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_u32s(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    values: *const u32,
    count: usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (l, v) = unsafe { (live(log)?, elems(values, count, "values")?) };
        l.record_u32s(channel_id, entity_id, v).map_err(sync_err)
    })
}

/// Record `count` `uint64_t`s as one record.
///
/// # Safety
/// `log` live; `values` valid for `count` reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_u64s(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    values: *const u64,
    count: usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (l, v) = unsafe { (live(log)?, elems(values, count, "values")?) };
        l.record_u64s(channel_id, entity_id, v).map_err(sync_err)
    })
}

/// Record `count` `int32_t`s as one record.
///
/// # Safety
/// `log` live; `values` valid for `count` reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_i32s(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    values: *const i32,
    count: usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (l, v) = unsafe { (live(log)?, elems(values, count, "values")?) };
        l.record_i32s(channel_id, entity_id, v).map_err(sync_err)
    })
}

/// Record `count` `int64_t`s as one record.
///
/// # Safety
/// `log` live; `values` valid for `count` reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_i64s(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    values: *const i64,
    count: usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (l, v) = unsafe { (live(log)?, elems(values, count, "values")?) };
        l.record_i64s(channel_id, entity_id, v).map_err(sync_err)
    })
}

/// Record `count` `float`s (a position, a velocity) as one record, by their
/// bits.
///
/// # Safety
/// `log` live; `values` valid for `count` reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_f32s(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    values: *const f32,
    count: usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (l, v) = unsafe { (live(log)?, elems(values, count, "values")?) };
        l.record_f32s(channel_id, entity_id, v).map_err(sync_err)
    })
}

/// Record `count` `double`s as one record, by their bits.
///
/// # Safety
/// `log` live; `values` valid for `count` reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_f64s(
    log: *mut EktSyncLog,
    channel_id: u32,
    entity_id: u64,
    values: *const f64,
    count: usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (l, v) = unsafe { (live(log)?, elems(values, count, "values")?) };
        l.record_f64s(channel_id, entity_id, v).map_err(sync_err)
    })
}

/// Put this tick's Ekit decisions on channel `channel_id`, so the AI and
/// the game state share one timeline. `flags` 0: one record per row (kind
/// decision: verb, action, target, waypoint, score), for `entity_ids[r]`,
/// or row index `r` when `entity_ids` is NULL. `EKT_SYNC_DECISIONS_AIHASH`:
/// one record, the rows' `ekt_decisions_hash` seeded with the open tick's
/// number, for `EKT_SYNC_NO_ENTITY`. `decisions` may be NULL when
/// `rows == 0`.
///
/// # Safety
/// `log` live; `decisions` valid for `rows` reads; `entity_ids` NULL or
/// valid for `rows` reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_record_decisions(
    log: *mut EktSyncLog,
    channel_id: u32,
    decisions: *const EktDecision,
    rows: u32,
    entity_ids: *const u64,
    flags: u32,
) -> EktStatus {
    guard(|| {
        if flags & !EKT_SYNC_DECISIONS_AIHASH != 0 {
            return Err(fail(EktStatus::InvalidArgument, "unknown flag bits"));
        }
        // SAFETY: by contract.
        let l = unsafe { live(log)? };
        let d = unsafe { elems(decisions, rows as usize, "decisions")? };
        let tick = l
            .current_tick()
            .ok_or_else(|| sync_err(SyncError::NoTick))?;
        if flags & EKT_SYNC_DECISIONS_AIHASH != 0 {
            // SAFETY: `EktDecision` and `Decision` have identical `#[repr(C)]` layout.
            let core: &[Decision] =
                unsafe { std::slice::from_raw_parts(d.as_ptr().cast::<Decision>(), d.len()) };
            let h = ekit_core::decisions_hash(core, tick);
            return l
                .record_kind(
                    channel_id,
                    ekit_sync::NO_ENTITY,
                    KIND_AIHASH,
                    &h.to_le_bytes(),
                )
                .map_err(sync_err);
        }
        let ids = if entity_ids.is_null() {
            None
        } else {
            // SAFETY: by contract.
            Some(unsafe { elems(entity_ids, rows as usize, "entity_ids")? })
        };
        for (r, x) in d.iter().enumerate() {
            let mut b = [0u8; 20];
            b[0..4].copy_from_slice(&x.verb_id.to_le_bytes());
            b[4..8].copy_from_slice(&x.action_id.to_le_bytes());
            b[8..12].copy_from_slice(&x.target_id.to_le_bytes());
            b[12..16].copy_from_slice(&x.waypoint_id.to_le_bytes());
            b[16..20].copy_from_slice(&x.score.to_bits().to_le_bytes());
            let e = ids.map_or(r as u64, |i| i[r]);
            l.record_kind(channel_id, e, KIND_DECISION, &b)
                .map_err(sync_err)?;
        }
        Ok(())
    })
}

/// End the open tick and write its hash (EKIT-SYNCHASH v1, the same on
/// every machine for the same records) to `*out_hash` (may be NULL): send
/// it to the peers; on a mismatch, save the log with `ekt_sync_write_file`.
///
/// # Safety
/// `log` live; `out_hash` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_end_tick(log: *mut EktSyncLog, out_hash: *mut u64) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let l = unsafe { live(log)? };
        if !out_hash.is_null() && !out_hash.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out_hash is misaligned"));
        }
        let h = l.end_tick().map_err(sync_err)?;
        if !out_hash.is_null() {
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_hash.write(h) };
        }
        Ok(())
    })
}

/// Channel `channel_id`'s hash and record count in the last ended tick (to
/// exchange per channel, or to narrow a mismatch without a file). Both are
/// 0 when the channel recorded nothing in that tick. `out_count` may be
/// NULL.
///
/// # Safety
/// `log` live; `out_hash` valid for a write; `out_count` NULL or valid for
/// a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_channel_hash(
    log: *const EktSyncLog,
    channel_id: u32,
    out_hash: *mut u64,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let l = unsafe { live_ref(log)? };
        let (h, n) = l.channel_hash(channel_id).unwrap_or((0, 0));
        // SAFETY: by contract.
        unsafe { put(out_hash, h, "out_hash")? };
        if !out_count.is_null() {
            // SAFETY: by contract.
            unsafe { put(out_count, n, "out_count")? };
        }
        Ok(())
    })
}

/// Counters: ticks begun, stored, dropped and truncated; storage used.
///
/// # Safety
/// `log` live; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_stats(
    log: *const EktSyncLog,
    out: *mut EktSyncStats,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let s = unsafe { live_ref(log)? }.stats();
        let v = EktSyncStats {
            ticks_begun: s.ticks_begun,
            ticks_stored: s.ticks_stored,
            ticks_dropped: s.ticks_dropped,
            ticks_truncated: s.ticks_truncated,
            bytes_used: s.bytes_used,
            capacity_bytes: s.capacity_bytes,
            channels: s.channels,
            tick_open: s.tick_open,
            reserved_tail: [0; 4],
        };
        // SAFETY: by contract.
        unsafe { put(out, v, "out") }
    })
}

/// Forget every stored tick and counter (channel names stay); the next tick
/// may have any number.
///
/// # Safety
/// `log` live.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_clear(log: *mut EktSyncLog) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        unsafe { live(log)? }.clear();
        Ok(())
    })
}

/// Write the `.ekitsync` file (every ended tick in storage) into `buf`.
/// `*out_len` is the file's length; when `buf_len` is smaller, nothing is
/// written and the call returns `EKT_STATUS_CAPACITY_EXCEEDED` (call with
/// `buf` NULL and `buf_len` 0 to ask the size). Allocates nothing, so it is
/// safe in a crash handler that cannot allocate.
///
/// # Safety
/// `log` live; `buf` NULL or valid for `buf_len` writes; `out_len` valid
/// for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_write(
    log: *const EktSyncLog,
    buf: *mut u8,
    buf_len: usize,
    out_len: *mut usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let l = unsafe { live_ref(log)? };
        let need = l.encoded_len();
        // SAFETY: by contract.
        unsafe { put(out_len, need, "out_len")? };
        if buf_len < need {
            return Err(sync_err(SyncError::BufferTooSmall { needed: need }));
        }
        if buf.is_null() {
            return Err(fail(EktStatus::NullPointer, "buf is NULL"));
        }
        // SAFETY: non-null and valid for `buf_len` writes by contract.
        let out = unsafe { std::slice::from_raw_parts_mut(buf, buf_len) };
        l.write(out).map_err(sync_err)?;
        Ok(())
    })
}

/// Write the `.ekitsync` file to `path` (created or replaced).
///
/// # Safety
/// `log` live; `path` NUL-terminated.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_write_file(
    log: *const EktSyncLog,
    path: *const c_char,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (l, p) = unsafe { (live_ref(log)?, utf8(path, "path")?) };
        std::fs::write(p, l.to_vec())
            .map_err(|e| fail(EktStatus::InvalidArgument, &format!("write {p}: {e}")))
    })
}

/// Compare two `.ekitsync` files of one session (two machines, two builds):
/// ticks are matched by number, and the first common tick whose hash
/// differs is taken apart down to the channel, record, entity and byte.
/// `ekit-check --first-divergence a.ekitsync b.ekitsync` prints the same
/// with names and decoded values. Allocates (a tool, not a per-tick call).
///
/// # Safety
/// `a` valid for `a_len` reads, `b` for `b_len`; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_first_divergence(
    a: *const u8,
    a_len: usize,
    b: *const u8,
    b_len: usize,
    out: *mut EktSyncDivergence,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        unsafe { put(out, EktSyncDivergence::default(), "out")? };
        // SAFETY: by contract.
        let (ba, bb) = unsafe { (elems(a, a_len, "a")?, elems(b, b_len, "b")?) };
        let (_, _, d) = compare(ba, bb)?;
        let no = |v: Option<u32>| v.unwrap_or(EKT_NO_ID);
        let v = EktSyncDivergence {
            found: match d.found {
                Found::Same => EKT_SYNC_SAME,
                Found::Diverged => EKT_SYNC_DIVERGED,
                Found::NoOverlap => EKT_SYNC_NO_OVERLAP,
            },
            what: match d.what {
                What::None => EKT_SYNC_WHAT_NONE,
                What::ChannelMissing => EKT_SYNC_WHAT_CHANNEL_MISSING,
                What::RecordCount => EKT_SYNC_WHAT_RECORD_COUNT,
                What::Entity => EKT_SYNC_WHAT_ENTITY,
                What::Kind => EKT_SYNC_WHAT_KIND,
                What::Length => EKT_SYNC_WHAT_LENGTH,
                What::Bytes => EKT_SYNC_WHAT_VALUE,
                What::HashOnly => EKT_SYNC_WHAT_HASH_ONLY,
            },
            tick: d.tick,
            channel_id: d.channel,
            record_index: no(d.record_index),
            entity_a: d.entity.0.unwrap_or(EKT_SYNC_NO_ENTITY),
            entity_b: d.entity.1.unwrap_or(EKT_SYNC_NO_ENTITY),
            kind_a: no(d.kind.0.map(u32::from)),
            kind_b: no(d.kind.1.map(u32::from)),
            byte_offset: no(d.byte_offset),
            element_index: no(d.element_index),
            bits_a: d.bits.map_or(0, |b| b.0),
            bits_b: d.bits.map_or(0, |b| b.1),
            count_a: d.count.0,
            count_b: d.count.1,
            common_ticks: d.common_ticks,
            ticks_agreeing: d.ticks_agreeing,
            only_a: d.only_a,
            only_b: d.only_b,
            channels_differing: d.channels_at_tick.len() as u32,
            culprit: match d.culprit {
                Culprit::None => EKT_SYNC_CULPRIT_NONE,
                Culprit::Host => EKT_SYNC_CULPRIT_HOST,
                Culprit::Input => EKT_SYNC_CULPRIT_INPUT,
                Culprit::Ai => EKT_SYNC_CULPRIT_AI,
                Culprit::Unknown => EKT_SYNC_CULPRIT_UNKNOWN,
            },
            reserved_tail: [0; 4],
        };
        // SAFETY: checked by the first `put`.
        unsafe { out.write(v) };
        Ok(())
    })
}

/// Parse two files and compare them.
fn compare(ba: &[u8], bb: &[u8]) -> Result<(SyncFile, SyncFile, Divergence), EktStatus> {
    let fa = SyncFile::parse(ba)
        .map_err(|e| fail(EktStatus::InvalidArgument, &format!("file A: {e}")))?;
    let fb = SyncFile::parse(bb)
        .map_err(|e| fail(EktStatus::InvalidArgument, &format!("file B: {e}")))?;
    let d = first_divergence(&fa, &fb);
    Ok((fa, fb, d))
}

/// The plain-text report of `ekt_sync_first_divergence`, as `ekit-sync diff`
/// prints it: the verdict first (`VERDICT: not the AI: game state channel
/// 'physics' differs first, field 'vy' (A 1.5 (0x3fc00000), B 1.25
/// (0x3fa00000))`), then the tick, channel, record, entity, byte, both
/// values and every channel by its first divergent tick. Copied into `buf`
/// (up to `buf_len` bytes, always NUL-terminated when `buf_len > 0`, never
/// cut inside a character); `*out_len`, if non-NULL, is the full length
/// excluding NUL (call with `buf` NULL and `buf_len` 0 to ask it).
/// Allocates (a tool, not a per-tick call).
///
/// # Safety
/// `a` valid for `a_len` reads, `b` for `b_len`; `buf` valid for `buf_len`
/// writes (NULL allowed when `buf_len == 0`); `out_len` NULL or valid for a
/// write.
#[no_mangle]
pub unsafe extern "C" fn ekt_sync_report(
    a: *const u8,
    a_len: usize,
    b: *const u8,
    b_len: usize,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: by contract.
        let (ba, bb) = unsafe { (elems(a, a_len, "a")?, elems(b, b_len, "b")?) };
        let (fa, fb, d) = compare(ba, bb)?;
        let text = d.to_text(&fa, &fb, "first file", "second file");
        // A short buffer gets whole characters only.
        let mut n = text.len().min(buf_len.saturating_sub(1));
        while !text.is_char_boundary(n) {
            n -= 1;
        }
        // SAFETY: by contract.
        unsafe { super::census::write_text(&text[..n], buf, buf_len, ptr::null_mut())? };
        if !out_len.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_len.write(text.len()) };
        }
        Ok(())
    })
}
