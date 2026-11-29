#ifndef EKT_CORE_H
#define EKT_CORE_H

/* Generated from include/ekt.h by crates/ekit-ffi/tests/core_header.rs. Do not edit by hand. */

// Fatelock 1.0 core: the 39 functions covered by the ABI freeze (docs/api-1.0.md,
// list in docs/api-1.0-core.txt). Load a brain and an adapter (from files
// or from memory), decide a batch (with or without a life table) and get
// each row's why, hash decisions and life, snapshot and restore for
// rollback, record, read and check a replay, record a sync trace, and
// read errors and the ABI version. Every declaration here is a
// byte-for-byte copy of the one in ekt.h (a test enforces it), so the
// headers describe the same library: link libekt as usual.
//
// ekt.h is the full API: this header plus ekt_experimental.h (NOT covered
// by the ABI freeze). They mix in any order: after ekt.h this header adds
// nothing, and ekt.h after this header skips the types defined here.

#ifndef EKT_H

#include <stddef.h>
#include <stdint.h>

// Fatelock engine C ABI. Conventions that hold for every function:
//
// * Return value: every function that can fail returns a EktStatus;
//   EKT_STATUS_OK (0) is success. Treat any code you do not know as an error.
// * Errors: on failure a UTF-8 message is kept per thread; read it with
//   ekt_last_error_message right after the failing call (the next call
//   replaces it).
// * Handles: created by *_create / *_load, released by *_destroy (or the
//   documented unload). Destroying NULL is a no-op; using a handle after
//   destroying it, or destroying it twice, is undefined behaviour.
// * Threads: handles are not internally synchronised. A handle may be
//   created on one thread and used on another, but never from two threads
//   at once; give each thread its own thinker. A EktBrain or EktAdapter is
//   read-only once loaded and may be shared by thinkers on several threads.
// * Ownership: the library never keeps a pointer the caller passed after
//   the call returns, and never frees caller memory. Pointers it returns
//   are static (ekt_status_str) or borrowed (the handles of
//   ekt_slots_live (experimental), owned by the slots: never destroy
//   them).
// * Alignment: every pointer must be aligned for its type (a float array
//   to 4 bytes, an EktDecision array to 4, and so on). A misaligned
//   pointer is refused with EKT_STATUS_INVALID_ARGUMENT.
// * Growth: structs end in reserved words that must be 0 (inputs) or are
//   written as 0 (outputs). Later versions give them meaning with 0 as the
//   old behaviour, so a struct never changes size. Check
//   ekt_abi_version() == EKT_ABI_VERSION at startup.
// * Stability: the functions and types of ekt_core.h are the 1.0 core,
//   covered by the ABI freeze (docs/api-1.0.md). Everything else in ekt.h
//   is also in ekt_experimental.h and is experimental: NOT covered by the
//   ABI freeze. It may change or be removed in a later release (always
//   announced in CHANGELOG.md). ekt.h declares both, so code that includes
//   it keeps compiling.
// * Determinism: the CPU thinker decides bit-identically on every platform
//   for the same inputs. Not covered: which rows a time-budgeted crowd call
//   reaches (use fixed rows for lockstep) and the GPU paths.
// * Memory and output: every heap allocation goes through the callbacks
//   given to ekt_set_allocator (experimental header; set first, once)
//   when there are any. ekt_set_allocator (experimental header) and
//   ekt_memory_stats (experimental header), with EktAllocator and
//   EktMemoryStats, keep their signatures and struct layouts in every
//   1.x release (a change would be 2.0): build on them as on the core.
//   The library never prints; messages go to ekt_set_log_callback
//   (experimental, without that promise).
// * No Rust panic crosses the boundary: it becomes EKT_STATUS_PANIC.
// * Deprecation: calls kept only because v0.1.0 declared them are marked
//   EKT_DEPRECATED("what to use instead"), so the compiler warns where
//   they are called. Define EKT_NO_DEPRECATION_WARNINGS before including
//   the header to silence it, or define EKT_DEPRECATED(msg) yourself.
#ifndef EKT_DEPRECATED
#if defined(EKT_NO_DEPRECATION_WARNINGS)
#define EKT_DEPRECATED(msg)
#elif defined(__cplusplus) && __cplusplus >= 201402L
#define EKT_DEPRECATED(msg) [[deprecated(msg)]]
#elif defined(__GNUC__) || defined(__clang__)
#define EKT_DEPRECATED(msg) __attribute__((deprecated(msg)))
#elif defined(_MSC_VER)
#define EKT_DEPRECATED(msg) __declspec(deprecated(msg))
#else
#define EKT_DEPRECATED(msg)
#endif
#endif
//
// EKT_THINK_ARGS_INIT: an EktThinkArgs with every option off and
// struct_size set, for `EktThinkArgs a = EKT_THINK_ARGS_INIT;` in C99 or
// C++11 and later.
#ifdef __cplusplus
#define EKT_THINK_ARGS_INIT \
  ([] { EktThinkArgs ekt_a_ = {}; ekt_a_.struct_size = (uint32_t)sizeof(EktThinkArgs); return ekt_a_; }())
#else
#define EKT_THINK_ARGS_INIT { .struct_size = (uint32_t)sizeof(EktThinkArgs) }
#endif
//
// EKT_POINTER_32: defined where pointers are 32 bits. There each pointer
// EktThinkArgs gained from its reserved words is followed by a uint32_t
// pad that must be 0, so the pointer takes the eight bytes of the word it
// replaced and the fields after it stay where they were.
#if !defined(EKT_POINTER_32) && UINTPTR_MAX == 0xFFFFFFFFu
#define EKT_POINTER_32
#endif

// Maximum candidate targets nominated per NPC row.
#define EKT_MAX_TARGETS 32

// Maximum candidate waypoints nominated per NPC row.
#define EKT_MAX_WAYPOINTS 8

// Maximum verbs in one NPC's legal list (`EktNpcCandidates::legal_verbs`).
#define EKT_MAX_LEGAL_VERBS 64

// Maximum per-target features a brain may declare in inline `EktNpcCandidates`
// / `EktCandidate` storage.
#define EKT_MAX_TARGET_FEATURES 4

// Floats in `EktNpcCandidates::target_features`: `EKT_MAX_TARGETS *
// EKT_MAX_TARGET_FEATURES`; feature `k` of target slot `t` is at
// `t * EKT_MAX_TARGET_FEATURES + k`.
#define EKT_TARGET_FEATURE_SLOTS 128

// ABI version. 1 is the frozen 1.0 interface: no struct changes size and no
// function changes signature while it is 1. New functions, and new meanings
// for reserved words (with 0 meaning the old behaviour), keep it at 1; only a
// breaking change makes it 2. Check `ekt_abi_version() == EKT_ABI_VERSION` at
// startup. (Pre-release builds counted 1 to 13 before the reset; none was
// released.)
#define EKT_ABI_VERSION 1

// `verb_id`, `target_id` or `waypoint_id` when nothing legal was nominated for
// that slot. Never one of the game's own ids.
#define EKT_NO_ID 4294967295u

// `EktThinkArgs::input_format`: `float` rows in `inputs` (the default).
#define EKT_INPUT_F32 0

// `EktThinkArgs::input_format`: Q16.16 `int32_t` rows in `fixed_inputs`
// (value = raw / 65536). The raw integer is rounded to the nearest float
// (ties to even), then scaled by 2^-16 (exact): exact for |value| <= 256.
#define EKT_INPUT_Q16_16 1

// `EktThinkArgs::input_format`: raw Q48.16 `int64_t` rows in
// `fixed_inputs` (Photon Quantum's `FP.RawValue`; value = raw / 65536),
// converted as `EKT_INPUT_Q16_16`.
#define EKT_INPUT_Q48_16 2

// `EktThinkArgs::outcomes`: nothing reported; the row decides as before.
#define EKT_OUTCOME_NONE 0

// `EktThinkArgs::outcomes`: the current action (`last_verb_id`) is still
// running; decides as `EKT_OUTCOME_NONE`.
#define EKT_OUTCOME_RUNNING 1

// `EktThinkArgs::outcomes`: the current action finished well. It ends
// this pulse: no `min_commit` holds it, no switch cost or keep bonus
// applies, and its `cooldown` starts now.
#define EKT_OUTCOME_SUCCEEDED 2

// `EktThinkArgs::outcomes`: the current action failed. As
// `EKT_OUTCOME_SUCCEEDED`, and its verb is not legal for this one pulse
// unless it is the only legal verb (not under interrupt). The next pulse
// it is legal again: give the verb a `cooldown` so a failing action is not
// retried every other pulse. Codes above this fail the row
// (`EKT_ROW_STATUS_RESERVED_SET`).
#define EKT_OUTCOME_FAILED 3

// `EktThinkArgs::flags`: skip the determinism checks (NPC id order, an
// advancing tick). Off (0) by default: `ekt_think` refuses rows whose
// `npc_id`s are not strictly increasing (`EKT_STATUS_NPC_ORDER`) and a
// tick that does not advance on the thinker
// (`EKT_STATUS_TICK_NOT_ADVANCING`). The deprecated think calls never
// check.
#define EKT_THINK_UNCHECKED 1

// `EktThinkArgs::flags`: this call's tick is accepted whatever the
// thinker's last tick was, and becomes its last tick. Set it on the first
// call after the game went back on purpose (a loaded save, a new match),
// on each thinker that decides (each worker's first `ekt_think_range`
// too); never on every call, which would turn the tick check off. The
// `npc_id` order check still runs. No effect with `EKT_THINK_UNCHECKED`.
// Changes no decision and is not recorded in a replay. (A rollback does
// not need it: `ekt_restore` puts the thinker's last tick back.)
#define EKT_THINK_RESET_TICK 2

// `EktThinkArgs::flags`: refuse the call before anything is decided if a
// row would fail or names a legal verb outside the brain (row status 1 to
// 6; a row with no legal verb, 7, is not a failure): `EKT_STATUS_BAD_ROW`,
// and the message names the first such row, its `npc_id` and the reason.
// Decisions, the life table and the thinker's last tick are left as they
// were; `out_row_status`, when set, is still filled (a row that is not
// bad reads 0 there: "no legal verb" is known only once a call decides).
// On `ekt_think_range`
// it refuses that range only. Changes no decision of a call it lets
// through and is not recorded. For development builds.
#define EKT_THINK_STRICT 4

// `threads` of `ekt_thinker_create`: one thread per available core, at
// most 64.
#define EKT_THREADS_PER_CORE 4294967295u

// Most candidates one `EktCandidateRun` may hold.
#define EKT_MAX_RUN_CANDIDATES 1024

// `EktThinkReport::think_options`: the call scored candidate runs.
#define EKT_THINK_OPTION_CANDIDATES 1

// `EktThinkReport::think_options`: the call was given action outcomes.
#define EKT_THINK_OPTION_OUTCOMES 2

// `EktThinkReport::think_options`: the call read fixed-point rows.
#define EKT_THINK_OPTION_FIXED_POINT 4

// `EktWhy::version` this library writes.
#define EKT_WHY_VERSION 1

// Size of `EktWhy::verbs`.
#define EKT_WHY_MAX_VERBS 4

// Most terms listed per verb of an `EktWhy`.
#define EKT_WHY_TERMS_PER_VERB 4

// Size of `EktWhy::terms` (`EKT_WHY_MAX_VERBS * EKT_WHY_TERMS_PER_VERB`).
#define EKT_WHY_MAX_TERMS 16

// Size of `EktWhy::vetoes`.
#define EKT_WHY_MAX_VETOES 8

// `EktWhyTerm::kind`: an input column, `contribution = value * weight`.
#define EKT_WHY_TERM_FEATURE 0

// `EktWhyTerm::kind`: a `consider` line; `contribution` multiplies the
// verb's score.
#define EKT_WHY_TERM_CONSIDER 1

// `EktWhyVeto::kind`: the row's mode does not allow the verb.
#define EKT_WHY_VETO_MODE 1

// `EktWhyVeto::kind`: the schedule block or the active order does not
// allow it.
#define EKT_WHY_VETO_ROUTINE 2

// `EktWhyVeto::kind`: a consideration scored it 0 (`source` = the
// `consider` line's index, `EKT_NO_ID` for a weight of 0).
#define EKT_WHY_VETO_CONSIDER 3

// `EktWhyVeto::kind`: `min_commit` holds the current verb (`source`).
#define EKT_WHY_VETO_MIN_COMMIT 4

// `EktWhyVeto::kind`: the verb is cooling down (`cooldown`).
#define EKT_WHY_VETO_COOLDOWN 5

// `EktWhyVeto::kind`: its action just failed (`EKT_OUTCOME_FAILED`).
#define EKT_WHY_VETO_OUTCOME 6

// `EktWhyVeto::kind`: a reason none of the codes above names (today a
// squad role line). A later library may give such a reason its own code:
// read a code you do not know as this one.
#define EKT_WHY_VETO_OTHER 7

// `u32` words of one resident's whole state as `ekt_life_save_rows` copies
// it (goal, plan, clocks, the goal an interrupt saved, the event ring, the
// planner state). The words are opaque: a replay record carries them
// (replay format 11; 34 words without the planner state in formats 8 to
// 10) and only the engine reads them.
#define EKT_LIFE_ROW_WORDS 45

// `EktReplayReport::first_mismatch_kind`: nothing differed.
#define EKT_REPLAY_MISMATCH_NONE 0

// `EktReplayReport::first_mismatch_kind`: a decision differed.
#define EKT_REPLAY_MISMATCH_DECISION 1

// `EktReplayReport::first_mismatch_kind`: the call's report differed.
#define EKT_REPLAY_MISMATCH_REPORT 2

// `EktReplayReport::first_mismatch_kind`: a row's mode after the call.
#define EKT_REPLAY_MISMATCH_MODE 3

// `EktReplayReport::first_mismatch_kind`: a recorded perceive call wrote
// other features.
#define EKT_REPLAY_MISMATCH_PERCEPTION 4

// `EktReplayReport::first_mismatch_kind`: a resident's state after the call
// (goal, plan step, progress, memory ...): life re-ran differently.
#define EKT_REPLAY_MISMATCH_RESIDENT 5

// `EktReplayReport::first_mismatch_kind`: a row's squad state after the
// call (role, token, target or their ages).
#define EKT_REPLAY_MISMATCH_SQUAD 6

// `EktReplayReport::first_mismatch_kind`: a row's routine state after the
// call (needs, schedule block or order fields).
#define EKT_REPLAY_MISMATCH_ROUTINE 7

// `EktReplayReport::first_mismatch_kind`: a row's chosen candidate index
// (a call recorded with `ekt_replay_record_think` and candidates, replay
// format 12).
#define EKT_REPLAY_MISMATCH_CANDIDATE 8

// `ekt_brain_name` kinds: the brain's features (`0..feature_count`).
#define EKT_NAME_FEATURE 0

// `ekt_brain_name` kinds: verbs (actions), by brain action id.
#define EKT_NAME_VERB 1

// `ekt_brain_name` kinds: playstyles (`0..style_count`).
#define EKT_NAME_STYLE 2

// `ekt_brain_name` kinds: target features (`target_features = ...`).
#define EKT_NAME_TARGET_FEATURE 3

// `ekt_brain_name` kinds: events (`events = ...`).
#define EKT_NAME_EVENT 4

// `ekt_brain_name` kinds: goals (`goal <name>` blocks).
#define EKT_NAME_GOAL 5

// `ekt_brain_name` kinds: input columns as a brain file writes them: the
// features, then each curve or `times` column (`threat_level curve step at=0.5`).
#define EKT_NAME_INPUT 6

// `ekt_brain_name` kinds: modes (`modes = ...`), by mode id; 0 names for a
// brain without modes.
#define EKT_NAME_MODE 7

// `ekt_sync_open` flag: keep only the per-tick and per-channel hashes, not
// the record bytes (cheap enough to leave on in shipped builds; a file then
// names the tick and channel that differ, not the entity).
#define EKT_SYNC_HASH_ONLY 1

// `ekt_sync_open` flag: hash and store every NaN of a typed float record as
// the canonical NaN (`0x7fc00000`, `0x7ff8000000000000`), so NaN payloads
// (which differ between x86 and ARM) do not count.
#define EKT_SYNC_CANONICAL_NAN 2

// `entity_id` of a record that belongs to no entity (an RNG state, a frame
// counter).
#define EKT_SYNC_NO_ENTITY 18446744073709551615ull

// The most channels one log holds.
#define EKT_SYNC_MAX_CHANNELS 256

// The longest channel name, in UTF-8 bytes.
#define EKT_SYNC_MAX_NAME_LEN 63

// The `.ekitsync` container version this library writes and reads.
#define EKT_SYNC_FORMAT_VERSION 1

// `ekt_sync_record_decisions` flag: record one EKIT-AIHASH v1 of the rows
// (the `ekt_decisions_hash` of the open tick, seeded with the tick number)
// instead of one record per row.
#define EKT_SYNC_DECISIONS_AIHASH 1

// Result code of every C entry point.
typedef enum EktStatus {
  // Success.
  EKT_STATUS_OK = 0,
  // A required pointer argument was NULL.
  EKT_STATUS_NULL_POINTER = 1,
  // An argument was out of range or inconsistent (bad op, aliasing buffers, ...).
  EKT_STATUS_INVALID_ARGUMENT = 2,
  // Shapes or buffer lengths do not match.
  EKT_STATUS_SHAPE_MISMATCH = 3,
  // A fixed capacity (ring segment, binding count, ...) would be exceeded.
  EKT_STATUS_CAPACITY_EXCEEDED = 4,
  // No GPU adapter is available.
  EKT_STATUS_NO_ADAPTER = 5,
  // The GPU device or a buffer mapping reported an error.
  EKT_STATUS_DEVICE_ERROR = 6,
  // A Rust panic was caught at the boundary. The handle involved should be
  // considered unusable and destroyed.
  EKT_STATUS_PANIC = 7,
  // The ring slot the frame needs still holds an unread async ticket (or a
  // released one whose GPU work is unfinished). Nothing was submitted; read
  // or release a ticket and retry.
  EKT_STATUS_BUSY = 8,
  // The async frame has not finished on the GPU yet; the ticket stays valid.
  EKT_STATUS_NOT_READY = 9,
  // The ticket is stale, already read, released, from another engine, or
  // was never issued.
  EKT_STATUS_INVALID_TICKET = 10,
  // The `ekt-host` helper process crashed, was killed or stopped
  // answering (heartbeat timeout). Call `ekt_remote_respawn`
  // (experimental).
  EKT_STATUS_HOST_LOST = 11,
  // The `ekt-host` executable could not be found or started.
  EKT_STATUS_HOST_SPAWN_FAILED = 12,
  // The helper process sent a malformed or unexpected message.
  EKT_STATUS_PROTOCOL_ERROR = 13,
  // A result was computed for a `state_version` the game has moved past.
  // It was not applied; every NPC keeps its last decision.
  EKT_STATUS_STALE_STATE = 14,
  // `ekt_set_allocator` (experimental) came too late (the library had
  // already allocated) or a second time. Nothing changed: the allocator
  // in use stays.
  EKT_STATUS_ALLOCATOR_LOCKED = 15,
  // The function's feature was compiled out of this library (a CPU-only
  // build without the GPU engine or the helper process). Unlike
  // `EKT_STATUS_NO_ADAPTER` (built in, but no device on this machine),
  // retrying elsewhere does not help: link a library built with it.
  EKT_STATUS_UNSUPPORTED = 16,
  // `ekt_think` (checks on): the rows' `npc_id`s are not strictly
  // increasing (an NPC listed twice, or out of order). Sort the rows by
  // `npc_id`. Nothing was decided.
  EKT_STATUS_NPC_ORDER = 17,
  // `ekt_think` (checks on): the call's tick (`pulse` with a life table,
  // else `state_version`) is not past the last checked call's on this
  // thinker (`ekt_think_range`: not before it). Nothing was decided. If
  // the game went back on purpose there are two fixes. After a loaded
  // save or a new match: `EKT_THINK_RESET_TICK` on the first call. In a
  // rollback: `ekt_restore` the snapshot of the frame gone back to (a
  // snapshot of the thinker taken right after `ekt_thinker_create`,
  // before any tick, puts back "no tick yet").
  EKT_STATUS_TICK_NOT_ADVANCING = 18,
  // `ekt_restore`: the buffer is not a snapshot this library wrote, is
  // cut short or corrupt, or was taken of tables of another size or
  // tuning. Nothing was restored.
  EKT_STATUS_BAD_SNAPSHOT = 19,
  // `ekt_think` with `EKT_THINK_STRICT`: a row would fail or names a
  // legal verb outside the brain. Nothing was decided; the message names
  // the row, its `npc_id` and the reason, and `out_row_status` (when
  // set) has every row's code.
  EKT_STATUS_BAD_ROW = 20,
  // Never returned. It fixes the enum at 32 bits on every compiler (even
  // with `-fshort-enums`), so codes added after the freeze fit; treat any
  // code you do not know as an error.
  EKT_STATUS_RESERVED_MAX = 2147483647,
} EktStatus;

// Reason why a decision was selected or vetoed by the supervisor.
typedef enum EktTraceReason {
  // The brain's top verb was legal and confident; it won.
  EKT_TRACE_REASON_CHOSEN = 0,
  // The brain's top verb was masked (`mask <= 0.0`); the best legal verb won.
  EKT_TRACE_REASON_MASKED = 1,
  // The best legal verb was under `confidence_threshold` but already was
  // `safe_action`, so the supervisor changed nothing.
  EKT_TRACE_REASON_LOW_CONFIDENCE = 2,
  // The game raised an interrupt: `survive_action` was forced if it was legal
  // toward a legal target, otherwise the best legal verb was kept.
  EKT_TRACE_REASON_INTERRUPT = 3,
  // An interrupt cleared and the resident resumed its previous goal.
  EKT_TRACE_REASON_RESUMED_GOAL = 4,
  // The best legal verb was under `confidence_threshold`; the supervisor
  // replaced it with `safe_action`.
  EKT_TRACE_REASON_SUPERVISOR_VETO = 5,
  // `variety` picked another of the most likely legal verbs than the best.
  EKT_TRACE_REASON_VARIED = 6,
} EktTraceReason;

// What happened to one row of a think call (`EktThinkArgs::out_row_status`,
// `EktWhy::status`). Codes 1 to 5 fail the row: it keeps its last decision
// and counts in `rows_failed`. Codes 0, 6 and 8 to 15 are decided rows (6
// and 8 to 15 carry a note); 7 kept its decision for want of a legal verb.
// A later library may add codes: a new code from 8 to 15 is a decided row
// with a note, a new code of 16 or more is a failed row. Read a code you
// do not know by that band.
typedef enum EktRowStatus {
  // Decided.
  EKT_ROW_STATUS_OK = 0,
  // The observation row was short, long or not finite (or the adapter
  // refused it).
  EKT_ROW_STATUS_BAD_OBSERVATION = 1,
  // A reserved word of the candidates was set.
  EKT_ROW_STATUS_RESERVED_SET = 2,
  // `legal_count` above `EKT_MAX_LEGAL_VERBS`.
  EKT_ROW_STATUS_TOO_MANY_LEGAL = 3,
  // A mode the brain lacks (or a mode on a brain without modes).
  EKT_ROW_STATUS_BAD_MODE = 4,
  // A style the brain lacks.
  EKT_ROW_STATUS_BAD_STYLE = 5,
  // Decided, but some legal verb ids were outside the brain and were
  // ignored. A strict thinker refuses the batch instead.
  EKT_ROW_STATUS_UNKNOWN_VERB = 6,
  // Valid, but no legal verb was left: it kept its last decision.
  EKT_ROW_STATUS_NO_LEGAL_VERB = 7,
  // Decided, with a note: a legal verb's logit or score was not finite
  // (each feature finite, the weighted sum overflowing to +inf or -inf,
  // as with inputs near +-3e38), so the row got the supervisor's
  // fallback with score 0, or the best verb that stayed finite. Not a
  // failure: it is not counted in `rows_failed` (the report counts it in
  // `rows_nonfinite`) and `EKT_THINK_STRICT` does not refuse it.
  EKT_ROW_STATUS_NONFINITE = 8,
  // Never written. It fixes the enum at 32 bits on every compiler (even
  // with `-fshort-enums`), so codes added after the freeze fit.
  EKT_ROW_STATUS_RESERVED_MAX = 2147483647,
} EktRowStatus;

// Opaque observation-adapter handle.
typedef struct EktAdapter EktAdapter;

// Opaque NPC role brain handle.
typedef struct EktBrain EktBrain;

// Opaque resident table for long-term life.
typedef struct EktLife EktLife;

// Opaque perception memory table: per-NPC suspicion, last-known position,
// recent stimuli, searched spots and known characters, for a fixed number
// of rows. The table and every call that makes or fills one
// (`ekt_memory_*` (experimental), `ekt_perceive_*` (experimental)) are
// outside the 1.0 core: a core program passes NULL where a call takes one.
typedef struct EktMemory EktMemory;

// Opaque replay log: a fixed ring of recorded CPU decision calls for one
// brain + adapter pair.
typedef struct EktReplay EktReplay;

// Opaque sync log: per-tick hashes and records of the game's own state.
typedef struct EktSyncLog EktSyncLog;

// Opaque deterministic CPU thinker handle.
typedef struct EktThinker EktThinker;

// Read-only view of caller memory holding `len` floats.
typedef struct EktTensorView {
  // Pointer to `len` contiguous floats (may be NULL only if `len == 0`).
  const float *data;
  // Number of floats.
  size_t len;
} EktTensorView;

// Where a brain line is in its source text. All zero = not known (the
// brain carries no source map); line and column count from 1. The file is
// the rule's: `ekt_brain_rule_span` (experimental) with the `rule_id`
// next to the span.
typedef struct EktSourceSpan {
  // Line, from 1; 0 = unknown.
  uint32_t line;
  // Column, from 1; 0 = unknown.
  uint32_t column;
} EktSourceSpan;

// Per-NPC candidate targets (up to 32), candidate waypoints (up to 8), and supervisor flags.
typedef struct EktNpcCandidates {
  // Game-side NPC identifier.
  uint32_t npc_id;
  // Non-zero if an emergency interrupt forces `survive_action`.
  uint32_t interrupt;
  // Non-zero if this NPC's decision should be recorded into the fixed trace buffer.
  uint32_t trace_sample;
  // Active long-term goal ID (copied into trace).
  uint32_t goal_id;
  // Active plan step `0..EKT_PLAN_LEN` (copied into trace).
  uint32_t plan_step;
  // Pulses spent on the active goal (copied into trace).
  uint32_t goal_age_pulses;
  // Playstyle slice this row is scored with (`0..style_count`: the index
  // of its name, `ekt_brain_name` with `EKT_NAME_STYLE`; `0` is the
  // default). While `interrupt` is up and
  // the brain names an `interrupt_style`, that style is used instead, and
  // this one returns when the flag clears. A style the brain lacks fails
  // the row (it keeps its last decision).
  uint32_t style_id;
  // Verb the NPC is doing now, as a **brain action id** (the last decision's
  // `action_id`, not its `verb_id` index), or `EKT_NO_ID` if none. Every
  // other verb pays the brain's `switch_cost`.
  uint32_t last_verb_id;
  // Nominated target IDs (`0..EKT_MAX_TARGETS`).
  uint32_t target_ids[EKT_MAX_TARGETS];
  // Game-nominated utility/affinity for each target candidate (`0..EKT_MAX_TARGETS`).
  float target_scores[EKT_MAX_TARGETS];
  // Bitmask of legal target slots (bit `t` == 1 means `target_ids[t]` is legal).
  uint32_t target_mask;
  // Nominated waypoint IDs (`0..EKT_MAX_WAYPOINTS`).
  uint32_t waypoint_ids[EKT_MAX_WAYPOINTS];
  // Game-computed movement cost for each waypoint (`0..EKT_MAX_WAYPOINTS`; lower cost wins).
  float waypoint_costs[EKT_MAX_WAYPOINTS];
  // Bitmask of legal waypoint slots (bit `w` == 1 means `waypoint_ids[w]` is legal).
  uint32_t waypoint_mask;
  // Number of entries in `legal_verbs` (`0..=EKT_MAX_LEGAL_VERBS`). `0` means
  // no verb is legal this pulse: the row keeps its last decision.
  uint32_t legal_count;
  // The verbs the game allows this pulse, as brain action ids (from
  // `ekt_brain_verb_id`). The decision's `verb_id` is an index into this list.
  uint32_t legal_verbs[EKT_MAX_LEGAL_VERBS];
  // Per-target features: feature `k` (in the brain's `target_features`
  // order) of target slot `t` is `target_features[t * EKT_MAX_TARGET_FEATURES + k]`.
  // The brain scores every legal verb against every legal target with them.
  float target_features[EKT_TARGET_FEATURE_SLOTS];
  // Pulses the NPC has been doing `last_verb_id` (`0` = it started this
  // pulse). Read by the brain's `min_commit` and `cooldown` lines; a brain
  // without them ignores it.
  uint32_t verb_age_pulses;
  // The verb the NPC did before `last_verb_id`, as a brain action id, or
  // `EKT_NO_ID`. It ended `verb_age_pulses` pulses ago; the brain's
  // `cooldown` lines read it. Set it to `EKT_NO_ID` when unknown: `0` is a
  // verb.
  uint32_t prev_verb_id;
  // Per-row seed for the brain's `variety = N`: 0 always picks the best
  // verb; any other value picks among the N most likely legal verbs,
  // weighted by probability, the same way on every machine. Send a value
  // that changes per NPC and pulse (for example a hash of the match seed,
  // the NPC and the pulse) to vary, or a constant to replay.
  uint32_t variety_seed;
  // The NPC's mode, for a brain with `modes = ...` (`0` = the initial
  // mode): send back the `mode_id` the last call returned for this NPC
  // (`EktThinkArgs::out_modes`). Must be 0 for a brain without modes; a
  // mode
  // the brain lacks fails the row.
  uint32_t mode_id;
  // Pulses the NPC has been decided in `mode_id` (`0` for a fresh NPC):
  // send back the last call's `mode_age_pulses`. Must be 0 for a brain
  // without modes.
  uint32_t mode_age_pulses;
  // Reserved for fields added after the ABI freeze. Must be 0: a row with
  // a non-zero word fails (it keeps its last decision), so a game built
  // for a later version is never silently misread.
  uint32_t reserved2[1];
} EktNpcCandidates;

// Three-ID decision output for one NPC row.
typedef struct EktDecision {
  // Index into this row's legal list (`0..legal_count`): the verb is
  // `legal_verbs[verb_id]` of the candidates sent with this batch. A fresh
  // decision is always in that list. A kept decision (failed row, or no
  // legal verb) keeps `action_id`, target, waypoint and score, and its
  // `verb_id` is re-indexed into this batch's list: `EKT_NO_ID` when the
  // kept verb is no longer listed.
  uint32_t verb_id;
  // The brain's action id of the chosen verb (`legal_verbs[verb_id]`), for
  // names and logs.
  uint32_t action_id;
  // Chosen target ID from the NPC's nominated `target_ids`, or `EKT_NO_ID`.
  uint32_t target_id;
  // Chosen next-step waypoint ID from the NPC's nominated `waypoint_ids`, or `EKT_NO_ID`.
  uint32_t waypoint_id;
  // Confidence of the chosen verb among the legal verbs (`0.0..=1.0`).
  float score;
} EktDecision;

// One NPC row's mode after a think call (`EktThinkArgs::out_modes`). Store
// it
// and send `mode_id` and `mode_age_pulses` back in the NPC's next
// `EktNpcCandidates`. A failed row keeps what it sent; all zero for a
// brain without modes.
typedef struct EktModeState {
  // The mode the row was decided in (after any transition).
  uint32_t mode_id;
  // Pulses decided in `mode_id`, this one included (1 on the pulse a
  // transition entered it).
  uint32_t mode_age_pulses;
  // The mode before this pulse (`mode_id` when no transition fired).
  uint32_t from_mode_id;
  // The transition that fired, counted from 1 in file order; 0 = none.
  uint32_t transition;
  // Written as 0.
  uint32_t reserved_tail[4];
} EktModeState;

// One sampled decision trace record stored in the fixed trace buffer.
typedef struct EktTraceEntry {
  // Game-supplied NPC identifier.
  uint32_t npc_id;
  // Active long-term goal ID: from the resident table on the life path when
  // the brain has goals (`EKT_NO_ID` when none), else copied from the candidates.
  uint32_t goal_id;
  // Current step index (`0..EKT_PLAN_LEN`) in the resident's plan.
  uint32_t plan_step;
  // The brain's action id of the chosen verb (`0..action_count`).
  uint32_t action_id;
  // Chosen target ID.
  uint32_t target_id;
  // Chosen waypoint ID.
  uint32_t waypoint_id;
  // Winning score (`0.0..=1.0`).
  float score;
  // Index (`0..feature_count`) of the feature that most moved the winning
  // score, or `EKT_NO_ID` when no feature pushed it ahead (its bias decided,
  // or the scores were not finite). Target terms (`target_scores`,
  // `target_features`) are not attributed: when a target decided the verb
  // this names the largest NPC feature or is `EKT_NO_ID`.
  uint32_t top_feature_id;
  // `EktTraceReason` code (new codes may be added; treat unknown ones as "chosen").
  uint32_t reason;
  // Number of pulses the current goal has been active.
  uint32_t goal_age_pulses;
  // The playstyle that scored this row: the row's `style_id`, the mode's
  // `style`, or the brain's `interrupt_style` while the row's interrupt
  // flag was up.
  uint32_t style_id;
  // The mode the row was decided in (after any transition); 0 for a
  // brain without modes.
  uint32_t mode_id;
  // The mode the row was in before this pulse (`mode_id` when no
  // transition fired).
  uint32_t mode_from_id;
  // The transition that fired this pulse, counted from 1 in file order;
  // 0 = none.
  uint32_t mode_transition;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail2[1];
} EktTraceEntry;

// Summary of one think call (`ekt_think`, `ekt_think_range`).
typedef struct EktThinkReport {
  // Rows that received a new decision.
  uint32_t rows_processed;
  // Rows skipped due to short/corrupt observation data, or a `legal_count`
  // over `EKT_MAX_LEGAL_VERBS` (kept previous decision).
  uint32_t rows_failed;
  // Rows where no verb was legal (kept previous decision; a masked verb is never returned).
  uint32_t rows_no_legal;
  // Number of sampled `EktTraceEntry` records written in this call.
  uint32_t trace_count;
  // `0` when executed on the deterministic CPU thinker, `1` if routed to GPU.
  uint32_t used_gpu;
  // Reserved, always `0`.
  uint32_t reserved;
  // Measured wall-clock CPU execution time of this batch in nanoseconds.
  uint64_t measured_cpu_ns;
  // The game's `state_version` this batch was computed for (echoed).
  uint64_t state_version;
  // `1` when the call was split across the thinker's worker threads
  // (the `threads` of `ekt_thinker_create`), `0` when it ran on the calling thread
  // alone. `ekt_think` splits only a call with no option set (no
  // candidates, outcomes, fixed-point rows, why or life); to run any
  // other call in parallel, split it with `ekt_think_range`.
  uint32_t used_threads;
  // The `ekt_think` options the call used that change decisions
  // (`EKT_THINK_OPTION_*` bits; 0 for every other call). Record such a
  // call with `ekt_replay_record_think`; the older record calls refuse a
  // report with any bit set (they have no room for the options).
  uint32_t think_options;
  // Decided rows whose logits or score were not finite (row status
  // `EKT_ROW_STATUS_NONFINITE`, or `EKT_ROW_STATUS_UNKNOWN_VERB` when that
  // note came first): each got a decision, often the supervisor's
  // fallback. Counted in `rows_processed`, never in `rows_failed`. To ask
  // "did this frame blow up?", test
  // `rows_failed + rows_nonfinite == batch_rows`: no row was decided
  // normally. Was a reserved word: 0 from a library before it.
  uint32_t rows_nonfinite;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail3[5];
} EktThinkReport;

// One row's candidates: `candidate_list[first..first + count]`. Ties go to
// the first candidate of the run: sort it deterministically (by stable
// id; see `EktCandidate`).
typedef struct EktCandidateRun {
  // Index of the row's first candidate.
  uint32_t first;
  // Number of candidates (`0..=EKT_MAX_RUN_CANDIDATES`).
  uint32_t count;
} EktCandidateRun;

// One game-supplied candidate (a point, a cover spot, an entity) a row's
// verbs are scored against (`ekt_think`): the game's `score` plus the
// brain's `target` lines on its `features`, as a target slot of
// `EktNpcCandidates` is scored, but in a list of any length and without
// the squad target hysteresis of target slots (no keep bonus for last
// pulse's target).
//
// Ties go to the first candidate in run order, so the order of a run is
// part of the input: build each run in a deterministic order (by your
// stable id, never by pointer or hash-map order), or two machines may pick
// different winners. For example, sort the cover spots by id before
// filling the run: `qsort(spots, n, sizeof *spots, by_id)`.
typedef struct EktCandidate {
  // The game's id for it; a decision that picks it returns it as
  // `target_id`.
  uint32_t id;
  // The brain action id it is for, or `EKT_NO_ID`: any verb of the row
  // may pick it.
  uint32_t action_id;
  // The game's own affinity for it (as `target_scores`).
  float score;
  // Its features, in the brain's `target_features` order: the brain's
  // `target` lines (and their curves) score it.
  float features[EKT_MAX_TARGET_FEATURES];
  // Must be 0.
  uint32_t reserved;
} EktCandidate;

// One of the top verbs of an `EktWhy`.
typedef struct EktWhyVerb {
  // Brain action id.
  uint32_t action_id;
  // Its probability: the softmax over the row's legal verbs (after any
  // `consider` factors). Under `scoring = considerations`, the softmax
  // of `score / temperature`, or with `temperature = 0` 1 for the best
  // legal verb and 0 for the rest; the score itself is `logit`.
  float probability;
  // What its terms add up to before the softmax (the score under
  // considerations).
  float logit;
  // Its `bias` (one-layer utility brains; the weight under
  // considerations; 0 otherwise).
  float bias;
  // Its best target's or candidate's term (utility brains).
  float target_term;
  // `- switch_cost` or `+ keep_bonus`.
  float switch_term;
  // The mode's `bias` line for it.
  float mode_term;
  // The rest of `logit`: goal, memory, routine and role terms, a
  // multi-layer brain's network output, and rounding.
  float other_term;
  // Product of its `consider` factors (1 without any).
  float consider;
  // The target or candidate id it aims at, or `EKT_NO_ID`.
  uint32_t target_id;
  // That candidate's index in the row's run, or `EKT_NO_ID`.
  uint32_t candidate_index;
  // Its terms: `EktWhy::terms[term_first..term_first + term_count]`.
  uint32_t term_first;
  // Number of its terms (the largest by magnitude, at most
  // `EKT_WHY_TERMS_PER_VERB`).
  uint32_t term_count;
  // The stable id of its `action` line (for `ekt_brain_rule_span`
  // (experimental)), 0 when the brain has no source map.
  uint32_t rule_id;
} EktWhyVerb;

// One term of a verb of an `EktWhy`.
typedef struct EktWhyTerm {
  // The verb it belongs to.
  uint32_t action_id;
  // `EKT_WHY_TERM_FEATURE` or `EKT_WHY_TERM_CONSIDER`.
  uint32_t kind;
  // The input column (feature terms) or the `consider` line's index.
  uint32_t input;
  // The feature it reads.
  uint32_t feature;
  // The value it read.
  float value;
  // The weight (feature terms) or the curve's response (considerations).
  float weight;
  // What it adds to the logit (feature terms) or multiplies the score by
  // (considerations).
  float contribution;
  // The brain line it comes from: the action's `feature` line, the
  // row's style's `<action> feature` line when that style set the weight
  // (`EKT_RULE_STYLE`), or the `consider` line (all zero without a source
  // map).
  struct EktSourceSpan span;
  // That line's stable id (for `ekt_brain_rule_span` (experimental)), 0
  // when unknown.
  uint32_t rule_id;
} EktWhyTerm;

// One verb of the row's legal list the brain took out this pulse.
typedef struct EktWhyVeto {
  // The verb taken out.
  uint32_t action_id;
  // `EKT_WHY_VETO_*`.
  uint32_t kind;
  // Kind-specific: the `consider` line, the verb `min_commit` holds, or
  // `EKT_NO_ID`.
  uint32_t source;
  // The brain line that vetoed it: the `consider` line, or the
  // `min_commit` / `cooldown` line (all zero for other kinds or without a
  // source map).
  struct EktSourceSpan span;
  // That line's stable id (for `ekt_brain_rule_span` (experimental)), 0
  // when unknown.
  uint32_t rule_id;
  // Always 0.
  uint32_t reserved2[2];
} EktWhyVeto;

// Why one row decided what it did (`EktThinkArgs::out_why`), version
// `EKT_WHY_VERSION`. Fixed size; written without allocating.
typedef struct EktWhy {
  // `sizeof(EktWhy)` of the version written.
  uint32_t struct_size;
  // `EKT_WHY_VERSION`.
  uint32_t version;
  // The row's `npc_id`.
  uint32_t npc_id;
  // The row's `EktRowStatus` code.
  uint32_t status;
  // The supervisor's `EktTraceReason` (0 for a row not decided).
  uint32_t reason;
  // The row's mode after the call.
  uint32_t mode_id;
  // The style it was scored with.
  uint32_t style_id;
  // The outcome the call was given for it (`EKT_OUTCOME_*`).
  uint32_t outcome;
  // The decision's verb (`EKT_NO_ID` for a row not decided, which keeps
  // its decision).
  uint32_t action_id;
  // The decision's target (`EKT_NO_ID` for none).
  uint32_t target_id;
  // The chosen candidate's index in the row's run (`EKT_NO_ID` for none).
  uint32_t candidate_index;
  // Entries of `verbs` used: the legal verbs, best first, lowest id on
  // ties.
  uint32_t verb_count;
  // Entries of `terms` used.
  uint32_t term_count;
  // Entries of `vetoes` used (in action id order).
  uint32_t veto_count;
  // Vetoes that fired, listed or not.
  uint32_t vetoes_total;
  // Always 0.
  uint32_t reserved0;
  // The top verbs.
  struct EktWhyVerb verbs[EKT_WHY_MAX_VERBS];
  // Their terms.
  struct EktWhyTerm terms[EKT_WHY_MAX_TERMS];
  // The vetoes.
  struct EktWhyVeto vetoes[EKT_WHY_MAX_VETOES];
  // Always 0.
  uint32_t reserved_tail[8];
} EktWhy;

// Side arrays of extra target features (`4..16`, for brains declaring 5 to 16
// `target_features`; passed via `EktThinkArgs::target_features_extra`).
//
// `struct_size` must be `sizeof(EktTargetFeaturesExtra)`. `count` is the
// number of extra target features per slot/candidate (`0..=12`, and at
// least `brain_target_features - 4`). `row_features` holds
// `batch_rows * 32 * count` floats in `[row][slot][extra_idx]` order (`NULL`
// when empty or scoring candidate runs), and `cand_features` holds
// `candidate_count * count` floats in `[candidate][extra_idx]` order (`NULL`
// when empty). `reserved` must be 0.
typedef struct EktTargetFeaturesExtra {
  uint32_t struct_size;
  uint32_t count;
  const float *row_features;
  const float *cand_features;
  uint64_t reserved[4];
} EktTargetFeaturesExtra;

#if !defined(EKT_POINTER_32)
// Everything one `ekt_think` call reads and where it writes. Start from
// `EKT_THINK_ARGS_INIT` (or zero it and set `struct_size =
// sizeof(EktThinkArgs)`), then fill what you use: every optional pointer
// left NULL (and count 0) is off and decides as before.
//
// Versioning: `struct_size` is the size the caller was compiled with. A
// smaller size (an older header) is accepted when it ends where a field
// starts, at or past `offsetof(EktThinkArgs, out_traces)`: every field at
// or past `struct_size` reads as 0 (off), so a program built against an
// older header keeps working with a newer library. `flags` reads as 0
// too, and 0 is its default: a caller whose header ends before `flags`
// gets the determinism checks, as every caller that leaves `flags` 0
// does. A larger size (a newer header) is accepted when every byte past
// this library's `sizeof(EktThinkArgs)` is 0.
typedef struct EktThinkArgs {
  // `sizeof(EktThinkArgs)` as the caller was compiled (see Versioning
  // above).
  uint32_t struct_size;
  // Rows in the batch (`0..=max_batch` for `ekt_think`; 0 is an empty
  // call that decides nothing, see `ekt_think`).
  uint32_t batch_rows;
  // The brain the thinker was created for.
  const struct EktBrain *brain;
  // NULL: `inputs` holds features; else the adapter the rows go through.
  const struct EktAdapter *adapter;
  // `float` rows (`input_format` `EKT_INPUT_F32`): `row_stride` raw
  // fields per row with an adapter, `feature_count` features without.
  // `inputs.len` must be exactly `batch_rows` times that
  // (`EKT_STATUS_SHAPE_MISMATCH` otherwise; nothing is decided). Empty
  // for fixed-point rows.
  struct EktTensorView inputs;
  // Raw fields per row with an adapter (its field count); ignored without.
  size_t row_stride;
  // `batch_rows` rows: each NPC's legal verbs, targets, waypoints, clocks.
  const struct EktNpcCandidates *npcs;
  // `batch_rows` decisions, in/out: each NPC's last decision on entry; a
  // row that fails or has no legal verb keeps it.
  struct EktDecision *out_decisions;
  // Up to `max_traces_out` sampled traces (NULL when 0).
  struct EktTraceEntry *out_traces;
  // Room in `out_traces`.
  size_t max_traces_out;
  // NULL or where the report goes.
  struct EktThinkReport *out_report;
  // The game's world version, echoed in the report.
  uint64_t state_version;
  // NULL, or the life table: the residents' goals, plans and remembered
  // events, which the call reads and advances.
  struct EktLife *life;
  // With `life`: `batch_rows` resident indices.
  const uint32_t *residents;
  // With `life`: the game's pulse counter.
  uint64_t pulse;
  // `EKT_INPUT_F32` (0), `EKT_INPUT_Q16_16` or `EKT_INPUT_Q48_16`.
  uint32_t input_format;
  // With `out_why`: `sizeof(EktWhy)` as the caller was compiled, which
  // must be the size of a published `EktWhy` version (today only version
  // 1's). The library writes that version, `why_size` bytes per row. 0
  // otherwise.
  uint32_t why_size;
  // Fixed-point rows (`int32_t` or `int64_t` by `input_format`), laid out
  // as `inputs`. NULL for float rows.
  const void *fixed_inputs;
  // Values in `fixed_inputs`: exactly `batch_rows` rows, as `inputs.len`.
  size_t fixed_input_len;
  // NULL, or `batch_rows` runs: candidate scoring. Each row's verbs are
  // scored against its run of `candidate_list` instead of its target
  // slots (`target_*` of its `EktNpcCandidates` are not read). Ties go to
  // the first candidate in run order: sort each run deterministically.
  const struct EktCandidateRun *candidate_runs;
  // The candidates the runs point into (NULL when `candidate_count` is 0).
  const struct EktCandidate *candidate_list;
  // Entries in `candidate_list`.
  size_t candidate_count;
  // NULL, or `batch_rows` outputs: the chosen candidate's index in each
  // row's run (`EKT_NO_ID` for none or a kept decision).
  uint32_t *out_candidate;
  // NULL, or `batch_rows` outcomes (`EKT_OUTCOME_*`) of each row's
  // current action.
  const uint32_t *outcomes;
  // NULL, or `batch_rows` why snapshots of `why_size` bytes each.
  struct EktWhy *out_why;
  // `EKT_THINK_*` flags; 0 = the determinism checks on.
  uint64_t flags;
  // NULL (off), or `batch_rows` entries: what happened to each row, an
  // `EktRowStatus` code as a `uint32_t`. Written when the call returns
  // `EKT_STATUS_OK`; a call refused before it looked at the rows writes
  // nothing. `ekt_think_range` writes only its range's entries. Changes
  // no decision and sets no `think_options` bit.
  uint32_t *out_row_status;
  // NULL (off), or `batch_rows` entries: each row's mode after the call.
  // Store each and send its `mode_id` and `mode_age_pulses` back in the
  // NPC's next `EktNpcCandidates`. Written when the call returns
  // `EKT_STATUS_OK`; `ekt_think_range` writes only its range's entries.
  // Changes no decision and sets no `think_options` bit.
  struct EktModeState *out_modes;
  // NULL (off), or side arrays of extra target features (`4..16`) for
  // Format 20 brains. Sets `EKT_THINK_OPTION_TARGET_SIDE`.
  const struct EktTargetFeaturesExtra *target_features_extra;
  // Must be 0.
  uint64_t reserved3[4];
} EktThinkArgs;
#endif

#if defined(EKT_POINTER_32)
// `EktThinkArgs` where pointers are 32 bits (`EKT_POINTER_32`): the same
// fields with the same meaning as above, in the same order, and after each
// pointer the struct gained from its reserved words (`out_row_status`,
// `out_modes`) a pad word that must be 0. The pointer and its pad take
// the eight bytes of the reserved word they replaced, so `reserved2` and
// the struct's size (176 bytes) stay where they were.
typedef struct EktThinkArgs {
  uint32_t struct_size;
  uint32_t batch_rows;
  const struct EktBrain *brain;
  const struct EktAdapter *adapter;
  struct EktTensorView inputs;
  size_t row_stride;
  const struct EktNpcCandidates *npcs;
  struct EktDecision *out_decisions;
  struct EktTraceEntry *out_traces;
  size_t max_traces_out;
  struct EktThinkReport *out_report;
  uint64_t state_version;
  struct EktLife *life;
  const uint32_t *residents;
  uint64_t pulse;
  uint32_t input_format;
  uint32_t why_size;
  const void *fixed_inputs;
  size_t fixed_input_len;
  const struct EktCandidateRun *candidate_runs;
  const struct EktCandidate *candidate_list;
  size_t candidate_count;
  uint32_t *out_candidate;
  const uint32_t *outcomes;
  struct EktWhy *out_why;
  uint64_t flags;
  uint32_t *out_row_status;
  // Must be 0.
  uint32_t out_row_status_pad;
  struct EktModeState *out_modes;
  // Must be 0.
  uint32_t out_modes_pad;
  const struct EktTargetFeaturesExtra *target_features_extra;
  // Must be 0.
  uint32_t target_features_extra_pad;
  uint64_t reserved3[4];
} EktThinkArgs;
#endif

// What `ekt_replay_check_file` found.
typedef struct EktReplayReport {
  // Records in the file.
  uint32_t records;
  // Rows re-decided in total.
  uint32_t rows;
  // Records whose decisions or report differ from the file.
  uint32_t mismatched_records;
  // First differing record (`UINT32_MAX` if none).
  uint32_t first_mismatch_record;
  // First differing row of that record (`UINT32_MAX` if none, or if the
  // report differed).
  uint32_t first_mismatch_row;
  // Records the log dropped before the file was written (ring full).
  uint32_t dropped_before;
  // Wall-clock nanoseconds of the replay.
  uint64_t wall_ns;
  // What differed first: `EKT_REPLAY_MISMATCH_*` (`_NONE` when nothing
  // did).
  uint32_t first_mismatch_kind;
  // Records of calls on the life path (replay format 8 and later).
  uint32_t life_records;
  // Life records whose residents started from a state the previous
  // records and the recorded life events do not explain: the table
  // changed between calls without being recorded (`ekt_life_push_event`
  // instead of `ekt_life_push_event_recorded` (experimental)), or calls
  // are missing in
  // between (a live buffer with gaps). Not a mismatch: each call
  // re-decides from the state it carries.
  uint32_t unrecorded_life_records;
  // The first such record (`UINT32_MAX` if none).
  uint32_t first_unrecorded_life_record;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail2[4];
} EktReplayReport;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// Return `EKT_ABI_VERSION`.
uint32_t ekt_abi_version(void);

// Static, NUL-terminated description of a status code. Never NULL.
// Takes the code as an integer so unknown values from C are well-defined.
const char *ekt_status_str(int32_t status);

// Copy the calling thread's last error message into `buf` (NUL-terminated,
// truncated to at most `buf_len - 1` bytes, never inside a character).
// Returns the full message length in bytes excluding the NUL, so a caller
// can retry with a larger buffer. `buf` may be NULL when `buf_len == 0`.
// The message is UTF-8. Every ekt call that returns
// a `EktStatus` replaces it (a successful call clears it to ""), so read it
// right after the failing call, on the same thread. 0 means no message.
//
// # Safety
// `buf` must be NULL or valid for writes of `buf_len` bytes.
size_t ekt_last_error_message(char *buf, size_t buf_len);

// Load and validate a brain from memory (`len` bytes at `bytes`) and write the
// opaque handle to `*out`. On failure `*out` is set to NULL. The bytes are a
// readable utility text brain, or a binary `UAEBRN01` brain (for example from
// an offline job). Files on disk go through `ekt_brain_load_file`, which only
// accepts the text form.
//
// # Safety
// `bytes` must be valid for `len` byte reads (NULL rejected); `out` must be
// valid for a pointer write.
enum EktStatus ekt_brain_load(const uint8_t *bytes, size_t len, struct EktBrain **out);

// Destroy a brain handle. NULL is a no-op. Never pass a handle from
// `ekt_slots_live` (experimental): it is borrowed (a debug build refuses
// it and sets the last error).
//
// # Safety
// `brain` must be NULL or a live handle from `ekt_brain_load` that is not
// used again afterwards.
void ekt_brain_destroy(struct EktBrain *brain);

// Load and check a readable utility text brain file from disk at `path`
// (NUL-terminated UTF-8 path) and write the handle to `*out`. A binary
// brain blob is refused here.
//
// # Safety
// `path` must be a valid NUL-terminated string; `out` valid for a pointer write.
enum EktStatus ekt_brain_load_file(const char *path, struct EktBrain **out);

// Look up the action/verb ID (`0..action_count`) by its NUL-terminated `name`
// from the loaded brain file. Returns `EKT_STATUS_INVALID_ARGUMENT` if `name`
// is not an action in `brain`.
//
// # Safety
// `brain` must be a live handle; `name` a valid NUL-terminated string;
// `out_verb_id` valid for a write.
enum EktStatus ekt_brain_verb_id(const struct EktBrain *brain,
                                 const char *name,
                                 uint32_t *out_verb_id);

// The names of one kind (`EKT_NAME_*`) in `brain`, as a list:
// `ekt_brain_name_count` writes how many there are, and `ekt_brain_name`
// copies the NUL-terminated name at `index` into `buf` (up to `buf_len`
// bytes, always NUL-terminated when `buf_len > 0`; `*out_len`, if non-NULL,
// is the full length excluding NUL). A verb's index is its brain action id,
// so `ekt_brain_name(brain, EKT_NAME_VERB, decision.action_id, ...)` names a
// decision. An unknown kind or an index past the count is
// `EKT_STATUS_INVALID_ARGUMENT`.
//
// # Safety
// `brain` must be a live handle; `out_count` valid for a write.
enum EktStatus ekt_brain_name_count(const struct EktBrain *brain,
                                    uint32_t kind,
                                    uint32_t *out_count);

// See `ekt_brain_name_count`.
//
// # Safety
// `brain` must be a live handle; `buf` valid for `buf_len` writes (NULL allowed
// when `buf_len == 0`); `out_len` NULL or valid for a write.
enum EktStatus ekt_brain_name(const struct EktBrain *brain,
                              uint32_t kind,
                              uint32_t index,
                              char *buf,
                              size_t buf_len,
                              size_t *out_len);

// Load and validate a plain-text observation adapter file at `path` against
// `brain` and write the handle to `*out`.
//
// # Safety
// `path` must be a valid NUL-terminated string; `brain` a live handle; `out`
// valid for a pointer write.
enum EktStatus ekt_adapter_load_file(const char *path,
                                     const struct EktBrain *brain,
                                     struct EktAdapter **out);

// Load and validate a plain-text observation adapter buffer (`len` UTF-8 bytes
// at `text`) against `brain` and write the handle to `*out`.
//
// # Safety
// `text` must be valid for `len` byte reads; `brain` a live handle; `out`
// valid for a pointer write.
enum EktStatus ekt_adapter_load_text(const char *text,
                                     size_t len,
                                     const struct EktBrain *brain,
                                     struct EktAdapter **out);

// Destroy an observation adapter handle. NULL is a no-op. Never pass a
// handle from `ekt_slots_live` (experimental): it is borrowed (a debug
// build refuses it and sets the last error).
//
// # Safety
// `adapter` must be NULL or a live handle from `ekt_adapter_load_*`.
void ekt_adapter_destroy(struct EktAdapter *adapter);

// Create a pre-allocated deterministic CPU thinker workspace for `brain`
// supporting up to `max_batch` rows and `max_trace` sampled trace records per
// call. Both must be at most 16777216 (`1 << 24`); a larger value returns
// `EKT_STATUS_CAPACITY_EXCEEDED` without allocating. `threads` threads decide
// each `ekt_think` call: `0` and `1` both mean the calling thread only (no
// thread is started, one workspace), so a zeroed setting never starts a
// thread; `2` to `64` mean that many; a larger value means 64, except
// `EKT_THREADS_PER_CORE`: one per available core, at most 64.
//
// The `threads - 1` worker threads are started here, once, and park between
// calls; a think call wakes them and waits for them, but never starts a
// thread and never allocates. A batch below 512 rows stays on the calling
// thread. Decisions, report and traces are bit-identical to one thread.
// A call with a life table or any option (candidate scoring, outcomes,
// fixed-point rows, why snapshots, chosen candidates) always runs on the
// calling thread; split such a batch yourself with `ekt_think_range`. If
// the game forbids a library's own threads, pass `1`.
// `ekt_thinker_destroy` stops and joins the workers.
//
// # Safety
// `brain` must be a live handle; `out` valid for a pointer write.
enum EktStatus ekt_thinker_create(const struct EktBrain *brain,
                                  uint32_t max_batch,
                                  uint32_t max_trace,
                                  uint32_t threads,
                                  struct EktThinker **out);

// Destroy a CPU thinker handle. NULL is a no-op.
//
// # Safety
// `thinker` must be NULL or a live handle from `ekt_thinker_create*`.
void ekt_thinker_destroy(struct EktThinker *thinker);

// Decide a batch: the one think call of the 1.0 API. `args` holds every
// input and output (see `EktThinkArgs`): the rows, the decisions, and the
// optional life table, candidate scoring, action outcomes, fixed-point
// rows and why snapshots. An option left NULL / 0 is off, and the call
// decides exactly as it does without that option, bit for bit.
//
// Refused before anything is decided: a `struct_size` that is not a size
// of `EktThinkArgs` (see its Versioning note), or bytes past this
// library's struct that are not 0, a non-zero `reserved` word, an unknown
// `flags` bit, an unknown `input_format`, rows that are not exactly
// `batch_rows` rows long (`EKT_STATUS_SHAPE_MISMATCH`), a `why_size` that is not a
// published `EktWhy` size, a candidate run past the end of
// `candidate_list` or longer than `EKT_MAX_RUN_CANDIDATES`, a candidate's
// reserved word set. A row with an outcome above `EKT_OUTCOME_FAILED`
// fails (it keeps its decision).
//
// Determinism checks (on unless `flags` has `EKT_THINK_UNCHECKED`, so on
// for a caller whose `struct_size` ends before `flags`), also before
// anything is decided: rows whose `npc_id`s are not strictly increasing
// (`EKT_STATUS_NPC_ORDER`), and a tick (`pulse` with a life table, else
// `state_version`) not greater than the last checked call's on this
// thinker (`EKT_STATUS_TICK_NOT_ADVANCING`). `ekt_restore` puts the
// thinker's last tick back with the rest of a snapshot. A game that goes
// back without a snapshot (a loaded save, a new match) sets
// `EKT_THINK_RESET_TICK` on the first call after it: that call's tick is
// accepted and becomes the last tick. Not on every call: that is the tick
// check turned off.
//
// An empty batch (`batch_rows == 0`) succeeds and is not a tick: the
// report is written zeroed with `state_version` echoed, no other output is
// written, every array may be NULL, `inputs.len` and `fixed_input_len`
// must be 0 (`EKT_STATUS_SHAPE_MISMATCH` otherwise), and there is no tick
// check, no change to the thinker's last tick and no life pulse. With
// `EKT_THINK_STRICT` it is refused (`EKT_STATUS_SHAPE_MISMATCH`), so a
// development build still catches a count that was never filled.
//
// Threads: a thinker with worker threads splits only a call with no
// option set (the report says `used_threads = 1`); a call with any option
// runs on the calling thread. Split such a call yourself with
// `ekt_think_range`, one thinker per worker. Allocates nothing and reads
// no clock (the report's `measured_cpu_ns` is 0).
//
// Replays: `ekt_replay_record_think` records a call with every option
// (replay format 12). The report says which options a call used
// (`think_options`). A why snapshot changes no decision and is not
// recorded.
//
// # Safety
// `thinker` a live handle used by one thread; `args` valid for
// `args->struct_size` bytes; every pointer in it NULL (where allowed) or
// valid for its count, outputs not overlapping inputs or each other.
enum EktStatus ekt_think(struct EktThinker *thinker, const struct EktThinkArgs *args);

// `ekt_think` on rows `first_row..first_row + row_count` of `args` only,
// so a job system can split a batch: every array of `args` covers all
// `batch_rows` rows (which may exceed the thinker's `max_batch`;
// `row_count` may not), and only the range's entries are read or written.
// Rows are independent, so any split, decided in any order on thinkers
// created for the same brain (one per worker, used by one thread at a
// time), writes the same bits as one `ekt_think` call. Workers may run
// at the same time on disjoint ranges of the same output arrays: a call
// touches only its range's entries of `out_decisions`, `out_candidate`
// and `out_why`. The report and traces are the range's own: give each
// worker its own copy of `args` with its own `out_report` and
// `out_traces`.
//
// `EKT_STATUS_INVALID_ARGUMENT` for a range outside the batch or with
// `life` set (a life batch is decided by one `ekt_think` call). An empty
// range (`row_count == 0`, `first_row` at most `batch_rows`, so the tail
// worker of a split may get `first_row == batch_rows`) succeeds as an
// empty `ekt_think` does: report zeroed with `state_version` echoed,
// nothing else read or written, not a tick; `EKT_THINK_STRICT` refuses it.
// A range that starts past the batch is still outside it.
//
// Determinism checks (as `ekt_think`, unless `EKT_THINK_UNCHECKED`): the
// `npc_id` order check covers the range's rows and the boundary with the
// row before `first_row`, so the ranges of a split batch check each
// adjacent pair once (O(batch_rows) in all). The tick check accepts the
// thinker's current tick as well as a newer one (the ranges of one batch
// may share a thinker); only a later `ekt_think`, or a range call with a
// newer tick, advances it. A batch repeated through range calls with the
// same tick is therefore not detected: a game that decides each tick in
// one call should use `ekt_think`.
//
// # Safety
// As `ekt_think`. Ranges decided at the same time must not overlap.
enum EktStatus ekt_think_range(struct EktThinker *thinker,
                               const struct EktThinkArgs *args,
                               uint32_t first_row,
                               uint32_t row_count);

// Per-tick AI state hash for lockstep and rollback games (EKIT-AIHASH v1):
// one `uint64_t` over `rows` decisions, from `seed`. Every field of every
// row counts, in row order, the score by its exact bits; a single differing
// row always changes the hash. Pure integer arithmetic on the field values
// (the same on every OS, CPU, endianness and float mode), no allocation,
// well under a nanosecond a row. Pass the tick number as `seed` to key the
// hash by tick, or the previous hash to chain ticks; `ekt_life_hash` adds
// the long-term life state. The algorithm is written out in
// `docs/lockstep.md` and never changes. `rows == 0` is valid (`decisions`
// may then be NULL). `*out_hash` is written 0 on failure.
//
// # Safety
// `decisions` valid for `rows` reads (or NULL when `rows == 0`);
// `out_hash` valid for a write.
enum EktStatus ekt_decisions_hash(const struct EktDecision *decisions,
                                  uint32_t rows,
                                  uint64_t seed,
                                  uint64_t *out_hash);

// Create the fixed resident table for `max_residents` residents (sized from
// the game's own RAM budget; nothing grows later). At most 1048576
// (`1 << 20`); a larger value returns `EKT_STATUS_CAPACITY_EXCEEDED` without
// allocating.
//
// # Safety
// `out` valid for a pointer write.
enum EktStatus ekt_life_create(uint32_t max_residents, struct EktLife **out);

// Destroy a resident table. NULL is a no-op.
//
// # Safety
// `life` must be NULL or a live handle from `ekt_life_create`.
void ekt_life_destroy(struct EktLife *life);

// Record an event the game reported for `resident` (betrayed, helped, won,
// lost ...). Keeps the last `EKT_MEMORY_LEN`. The engine never invents
// events.
//
// # Safety
// `life` must be a live handle.
enum EktStatus ekt_life_push_event(struct EktLife *life, uint32_t resident, uint32_t event_id);

// Forget `resident` (it left the game); its slot can be reused.
//
// # Safety
// `life` must be a live handle.
enum EktStatus ekt_life_clear(struct EktLife *life, uint32_t resident);

// Copy the whole state of the `count` residents in `residents` into
// `out_words`, `EKT_LIFE_ROW_WORDS` opaque words each, in order
// (`out_len` words in all, at least `count * EKT_LIFE_ROW_WORDS`). Call it
// right before a think call with a life table, with the call's residents:
// that is the `life_before` of `ekt_replay_record_think` (and of a
// live-stream life record). Allocates nothing.
//
// # Safety
// `life` must be a live handle; `residents` valid for `count` reads;
// `out_words` valid for `out_len` writes.
enum EktStatus ekt_life_save_rows(const struct EktLife *life,
                                  const uint32_t *residents,
                                  uint32_t count,
                                  uint32_t *out_words,
                                  size_t out_len);

// EKIT-AIHASH v1 of every resident's long-term life (goal, target, plan,
// step, progress, pulses, deadline, interrupt, the goal saved by an
// interrupt, and the memory oldest first), from `seed`: the part of the AI's
// state that the next decisions depend on, for a lockstep checksum next to
// `ekt_decisions_hash` (pass that hash as `seed` to get one number per
// tick). Allocates nothing. The word order is in `docs/lockstep.md`.
// `*out_hash` is written 0 on failure.
//
// # Safety
// `life` must be a live handle; `out_hash` valid for a write.
enum EktStatus ekt_life_hash(const struct EktLife *life, uint64_t seed, uint64_t *out_hash);

// Create a replay log for `brain` + `adapter`: a ring
// of `capacity_bytes` (at most 1 GiB) that must fit one record of
// `max_rows` rows. Recording copies plain data and allocates nothing; when
// the ring is full the oldest records go, so the log holds the latest calls.
// The file is compacted when it is written (replay format 13).
//
// The whole ring is allocated and zero-filled here, so its memory is
// committed at create (a 1 GiB ring: about 1 GiB and 0.2 s), not as it
// fills. It holds each call as plain rows: about 1,216 bytes a row with
// 5 raw fields (1,196 bytes of candidates and decisions, 4 bytes a raw
// field), plus 64 bytes a call (88 for a think record); a think record
// adds 16 bytes a row for modes, 364 for a life call, 8 a row and 32 a
// candidate for candidate lists, 4 each for outcomes and chosen
// candidates, and 4 a field more for Q48.16 rows; a perception record 968
// bytes an input. Size it as
// `ticks * (rows * bytes_a_row + 64)`: a 1 GiB ring holds 88 ticks of
// 10,000 rows (about 1.5 s at 60 Hz), 440 of 2,000. For a longer history
// record fewer rows or fewer ticks, or write the ring out and start a new
// one; `docs/integration.md` ("How big is a recording") has the table.
// The log is bound to this pair: after a hot-swap, write it and create a
// new one.
//
// # Safety
// `brain` and `adapter` must be live handles; `out` valid for a pointer write.
enum EktStatus ekt_replay_create(const struct EktBrain *brain,
                                 const struct EktAdapter *adapter,
                                 size_t capacity_bytes,
                                 uint32_t max_rows,
                                 struct EktReplay **out);

// Destroy a replay log. NULL is a no-op.
//
// # Safety
// `replay` must be NULL or a live handle from `ekt_replay_create`.
void ekt_replay_destroy(struct EktReplay *replay);

// Record one `ekt_think` call after it returned `EKT_STATUS_OK`, from the
// same `args` (a format-12 think record when it used an option): the rows as given
// (floats, or the Q16.16 / Q48.16 integers), `npcs`, the candidate runs
// and list, the outcomes, the chosen candidates (`out_candidate`, when
// set), the determinism-checks flag, the decisions it wrote
// (`out_decisions`) and its report (`out_report`, required), plus what the
// args do not hold: `before`, the decisions the call started from
// (`batch_rows`, copied before the call: `out_decisions` is in/out);
// `modes`, each row's mode after the call (the array the call filled
// through `args->out_modes`), or NULL;
// and for a life call (`args->life` set) `life_before`, each row's resident
// state before the call (`batch_rows * EKT_LIFE_ROW_WORDS` words from
// `ekt_life_save_rows`), the states after are read from `args->life` now.
// `ekt_replay_check_file` re-decides the call with every option and
// checks the decisions, the report, the modes, the chosen candidates
// (`EKT_REPLAY_MISMATCH_CANDIDATE`) and the resident states bit for bit.
// The why snapshot (`out_why`) and traces are not recorded. An empty
// call (`batch_rows == 0`) decided nothing: it returns OK and records
// nothing. A call with
// none of candidates, outcomes, chosen candidates or fixed-point rows is
// stored as the record the older record calls wrote (replay formats 7 to
// 11; `expand_replay` gives a file of that format back). `args->adapter` must be the replay's
// adapter (the one given to `ekt_replay_create`, or one equal to it):
// `EKT_STATUS_INVALID_ARGUMENT` otherwise (also for NULL), since the
// replay re-decides every call with its own adapter. `row_stride` must be
// the adapter's field count and the inputs (`inputs.len`, or
// `fixed_input_len` for fixed-point rows) exactly `batch_rows *
// row_stride` values: `EKT_STATUS_SHAPE_MISMATCH` otherwise, nothing
// recorded. A batch decided with
// `ekt_think_range` is recorded once, whole, after every range returned:
// the whole batch's `args` (as given to the ranges), `before` copied
// before the first range ran, `modes` as the ranges filled it through
// `out_modes` (or NULL), and `out_report`
// pointing at one report that sums the ranges' `rows_processed`,
// `rows_failed` and `rows_no_legal`, with their (shared) `state_version`
// and `think_options`. Drops the oldest records to make room; a call
// larger than the whole ring is refused with
// `EKT_STATUS_CAPACITY_EXCEEDED`. Allocates nothing.
//
// # Safety
// `replay` a live handle; `args` as for `ekt_think` (after the call);
// `before` valid for `batch_rows` reads; `modes` NULL or valid for
// `batch_rows` reads; `life_before` valid for `batch_rows *
// EKT_LIFE_ROW_WORDS` reads when `args->life` is set (ignored otherwise).
enum EktStatus ekt_replay_record_think(struct EktReplay *replay,
                                       const struct EktThinkArgs *args,
                                       const struct EktDecision *before,
                                       const struct EktModeState *modes,
                                       const uint32_t *life_before);

// Write the log to `path` as one self-contained file: the brain, the
// adapter and the recorded calls, oldest first. This file is the bug
// report: `ekt_replay_check_file` re-decides it anywhere. It is replay
// format 13 (compact frames, `spec/replay-v13.md`, coded from the ring's
// records as it is written, frame by frame: the file never exists whole
// in memory) when the log holds a call, and the empty format-6 file when
// it holds none.
//
// Call it off the pulse: it codes the whole ring (about 0.3 s for a full
// 1 GiB ring of realistic calls) and allocates, before it opens the file,
// scratch that scales with the largest recorded call, not with the ring:
// the previous record of each kind (about one record), room for one coded
// frame of the largest record (2.25 times its size, the most a frame can
// take), a copy of a record that wraps the ring's end (when one does) and
// a 64 KiB write buffer: 3.3 to 4.3 times the largest record (a record is
// about 1,216 bytes a row: 8 to 11 MiB at 2,000 rows, 40 to 52 MiB at
// 10,000). Every allocation asks
// the allocator (the game's, once `ekt_set_allocator` (experimental)
// installed it) and takes
// no for an answer: a refusal returns `EKT_STATUS_CAPACITY_EXCEEDED`
// ("not enough memory to write the replay file") with the file untouched,
// never an abort. A crash handler with no memory to spare writes the sync
// log (`ekt_sync_write`) instead, which allocates nothing.
//
// # Safety
// `replay` must be a live handle; `path` a valid NUL-terminated string.
enum EktStatus ekt_replay_write(const struct EktReplay *replay, const char *path);

// Open a replay file, re-decide every record with the brain and adapter it
// carries on the deterministic CPU thinker, and compare bit for bit
// (decisions; the report's counts and `state_version`; recorded modes and
// perceived features; for a life record, every resident's state after the
// call, and its state before the call against what the previous records
// and the recorded life events left, counted in `unrecorded_life_records`).
// The first mismatch is named in `*out_report`, with its kind
// (`EKT_REPLAY_MISMATCH_*`). Every replay format from 1 to 13 reads. A file that cannot be read or decoded returns
// `EKT_STATUS_INVALID_ARGUMENT` with a plain message.
//
// # Safety
// `path` a valid NUL-terminated string; `out_report` valid for a write.
enum EktStatus ekt_replay_check_file(const char *path,
                                     struct EktReplayReport *out_report);

// `ekt_replay_check_file`, and the digest of every decision it re-decided:
// FNV-1a 64 over each decision's `verb_id`, `action_id`, `target_id`,
// `waypoint_id` and the score's bits (4 little-endian bytes each), oldest
// record first; after a life record's decisions (replay format 8) also the
// `ekt_life_hash` (seed 0) of its residents after the call, as 8
// little-endian bytes, so a goal, plan step or memory that diverged changes
// it (files without life digest as before). Two machines that re-decide a
// replay to the same digest decided every row to the same bits; the
// desync-check kit
// (`examples/c/desync_check.c`) compares it with the committed golden
// digests. `*out_digest` is written 0 on failure.
//
// # Safety
// `path` a valid NUL-terminated string; `out_report` and `out_digest`
// valid for a write.
enum EktStatus ekt_replay_digest_file(const char *path,
                                      struct EktReplayReport *out_report,
                                      uint64_t *out_digest);

// Write everything a re-think depends on into `buf`: the thinker's last
// checked tick, every resident of the life table and every row of the
// perception memory table (each handle may be NULL, not all three). The
// NPCs' own clocks and modes are in the game's `EktNpcCandidates` and roll
// back with the game. With `buf` NULL (and `len` 0) only `*out_size` is
// written: the bytes a snapshot of these handles takes. Otherwise `len`
// must be at least that (`EKT_STATUS_CAPACITY_EXCEEDED`, with `*out_size`
// still written) and `*out_size` gets the bytes written. The format is
// versioned (`spec/snapshot-v1.md`); allocates nothing. Restore with
// `ekt_restore` and the same handles.
//
// # Safety
// Each non-NULL handle must be live; `buf` NULL or valid for `len`
// writes; `out_size` NULL or valid for a write.
enum EktStatus ekt_snapshot(const struct EktThinker *thinker,
                            const struct EktLife *life,
                            const struct EktMemory *memory,
                            uint8_t *buf,
                            size_t len,
                            size_t *out_size);

// Put back what `ekt_snapshot` wrote, into the same kinds of handles (the
// same ones NULL) of the same sizes: the thinker's last checked tick, the
// life table, the memory table. The whole buffer is checked first (magic,
// version, size, checksum, every row); on `EKT_STATUS_BAD_SNAPSHOT`
// nothing changed. Allocates nothing. Snapshot at tick T, run, restore,
// run the same ticks again: the same decisions and hashes, bit for bit.
//
// # Safety
// Each non-NULL handle must be live and not in use; `buf` valid for `len`
// reads.
enum EktStatus ekt_restore(struct EktThinker *thinker,
                           struct EktLife *life,
                           struct EktMemory *memory,
                           const uint8_t *buf,
                           size_t len);

// Open a sync log: a recorder of the game's own per-tick state (positions,
// RNG, entity counts, physics), independent of brains and thinkers.
// `capacity_bytes` (at least 256, at most 1 GiB) of storage is allocated
// here and nothing is allocated per tick afterwards; over 1 GiB, or more
// than the allocator can give, is `EKT_STATUS_CAPACITY_EXCEEDED`. A tick
// takes 32 bytes, 16 per channel it touched and, unless
// `EKT_SYNC_HASH_ONLY`, 20 per record plus its data.
// `ring_ticks` 0 keeps the first ticks until the storage is full (then
// keeps hashing without storing); N > 0 keeps the last N ticks (fewer if
// the storage fills first), for always-on desync and crash capture.
// `flags`: `EKT_SYNC_HASH_ONLY`, `EKT_SYNC_CANONICAL_NAN`; other bits must
// be 0. Close with `ekt_sync_close`.
//
// # Safety
// `out` valid for a write.
enum EktStatus ekt_sync_open(uint64_t capacity_bytes,
                             uint32_t ring_ticks,
                             uint32_t flags,
                             struct EktSyncLog **out);

// Close a sync log. NULL is a no-op.
//
// # Safety
// `log` NULL or a handle from `ekt_sync_open` not closed before.
void ekt_sync_close(struct EktSyncLog *log);

// Begin tick `tick`; every record until `ekt_sync_end_tick` belongs to it.
// Tick numbers must increase (a rollback game records confirmed ticks).
//
// # Safety
// `log` live.
enum EktStatus ekt_sync_begin_tick(struct EktSyncLog *log, uint64_t tick);

// Record `len` raw bytes for `entity_id` (`EKT_SYNC_NO_ENTITY` for none) on
// channel `channel_id`, hashed and kept as given. A struct with padding
// hashes its padding: zero it, or record the fields with the typed
// functions. Record in a canonical order (by entity id), never in the
// order of a hash map. `bytes` may be NULL when `len == 0`.
//
// # Safety
// `log` live; `bytes` valid for `len` reads.
enum EktStatus ekt_sync_record(struct EktSyncLog *log,
                               uint32_t channel_id,
                               uint64_t entity_id,
                               const void *bytes,
                               size_t len);

// Put this tick's Fatelock decisions on channel `channel_id`, so the AI and
// the game state share one timeline. `flags` 0: one record per row (kind
// decision: verb, action, target, waypoint, score), for `entity_ids[r]`,
// or row index `r` when `entity_ids` is NULL. `EKT_SYNC_DECISIONS_AIHASH`:
// one record, the rows' `ekt_decisions_hash` seeded with the open tick's
// number, for `EKT_SYNC_NO_ENTITY`. `decisions` may be NULL when
// `rows == 0`.
//
// # Safety
// `log` live; `decisions` valid for `rows` reads; `entity_ids` NULL or
// valid for `rows` reads.
enum EktStatus ekt_sync_record_decisions(struct EktSyncLog *log,
                                         uint32_t channel_id,
                                         const struct EktDecision *decisions,
                                         uint32_t rows,
                                         const uint64_t *entity_ids,
                                         uint32_t flags);

// End the open tick and write its hash (EKIT-SYNCHASH v1, the same on
// every machine for the same records) to `*out_hash` (may be NULL): send
// it to the peers; on a mismatch, save the log with `ekt_sync_write_file`.
//
// # Safety
// `log` live; `out_hash` NULL or valid for a write.
enum EktStatus ekt_sync_end_tick(struct EktSyncLog *log, uint64_t *out_hash);

// Write the `.ekitsync` file (every ended tick in storage) into `buf`.
// `*out_len` is the file's length; when `buf_len` is smaller, nothing is
// written and the call returns `EKT_STATUS_CAPACITY_EXCEEDED` (call with
// `buf` NULL and `buf_len` 0 to ask the size). Allocates nothing, so it is
// safe in a crash handler that cannot allocate.
//
// # Safety
// `log` live; `buf` NULL or valid for `buf_len` writes; `out_len` valid
// for a write.
enum EktStatus ekt_sync_write(const struct EktSyncLog *log,
                              uint8_t *buf,
                              size_t buf_len,
                              size_t *out_len);

// Write the `.ekitsync` file to `path` (created or replaced).
//
// # Safety
// `log` live; `path` NUL-terminated.
enum EktStatus ekt_sync_write_file(const struct EktSyncLog *log, const char *path);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

// Layout checks (C11 or C++11 and later): each struct's size and field
// offsets, and on 64-bit targets its alignment, as the library was built.
// Generated by tests/abi_layout.rs from the table of tests/abi_layout.txt.
// A check for another pointer width becomes one that always holds: an
// empty macro would leave a stray ';' that strict C refuses.
#if (defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L) || defined(__cplusplus)
#ifdef __cplusplus
#define EKT_LAYOUT(c) static_assert(c, #c)
#define EKT_ALIGNOF(t) alignof(t)
#else
#define EKT_LAYOUT(c) _Static_assert(c, #c)
#define EKT_ALIGNOF(t) _Alignof(t)
#endif
#if UINTPTR_MAX == 0xFFFFFFFFFFFFFFFFu
#define EKT_LAYOUT64(c) EKT_LAYOUT(c)
#else
#define EKT_LAYOUT64(c) EKT_LAYOUT(1)
#endif
#if UINTPTR_MAX == 0xFFFFFFFFu
#define EKT_LAYOUT32(c) EKT_LAYOUT(c)
#else
#define EKT_LAYOUT32(c) EKT_LAYOUT(1)
#endif

EKT_LAYOUT64(sizeof(EktTensorView) == 16);
EKT_LAYOUT64(EKT_ALIGNOF(EktTensorView) == 8);
EKT_LAYOUT64(offsetof(EktTensorView, data) == 0);
EKT_LAYOUT64(offsetof(EktTensorView, len) == 8);

EKT_LAYOUT(sizeof(EktReplayReport) == 64);
EKT_LAYOUT64(EKT_ALIGNOF(EktReplayReport) == 8);
EKT_LAYOUT(offsetof(EktReplayReport, records) == 0);
EKT_LAYOUT(offsetof(EktReplayReport, rows) == 4);
EKT_LAYOUT(offsetof(EktReplayReport, mismatched_records) == 8);
EKT_LAYOUT(offsetof(EktReplayReport, first_mismatch_record) == 12);
EKT_LAYOUT(offsetof(EktReplayReport, first_mismatch_row) == 16);
EKT_LAYOUT(offsetof(EktReplayReport, dropped_before) == 20);
EKT_LAYOUT(offsetof(EktReplayReport, wall_ns) == 24);
EKT_LAYOUT(offsetof(EktReplayReport, first_mismatch_kind) == 32);
EKT_LAYOUT(offsetof(EktReplayReport, life_records) == 36);
EKT_LAYOUT(offsetof(EktReplayReport, unrecorded_life_records) == 40);
EKT_LAYOUT(offsetof(EktReplayReport, first_unrecorded_life_record) == 44);
EKT_LAYOUT(offsetof(EktReplayReport, reserved_tail2) == 48);

EKT_LAYOUT(sizeof(EktDecision) == 20);
EKT_LAYOUT64(EKT_ALIGNOF(EktDecision) == 4);
EKT_LAYOUT(offsetof(EktDecision, verb_id) == 0);
EKT_LAYOUT(offsetof(EktDecision, action_id) == 4);
EKT_LAYOUT(offsetof(EktDecision, target_id) == 8);
EKT_LAYOUT(offsetof(EktDecision, waypoint_id) == 12);
EKT_LAYOUT(offsetof(EktDecision, score) == 16);

EKT_LAYOUT(sizeof(EktTraceEntry) == 60);
EKT_LAYOUT64(EKT_ALIGNOF(EktTraceEntry) == 4);
EKT_LAYOUT(offsetof(EktTraceEntry, npc_id) == 0);
EKT_LAYOUT(offsetof(EktTraceEntry, goal_id) == 4);
EKT_LAYOUT(offsetof(EktTraceEntry, plan_step) == 8);
EKT_LAYOUT(offsetof(EktTraceEntry, action_id) == 12);
EKT_LAYOUT(offsetof(EktTraceEntry, target_id) == 16);
EKT_LAYOUT(offsetof(EktTraceEntry, waypoint_id) == 20);
EKT_LAYOUT(offsetof(EktTraceEntry, score) == 24);
EKT_LAYOUT(offsetof(EktTraceEntry, top_feature_id) == 28);
EKT_LAYOUT(offsetof(EktTraceEntry, reason) == 32);
EKT_LAYOUT(offsetof(EktTraceEntry, goal_age_pulses) == 36);
EKT_LAYOUT(offsetof(EktTraceEntry, style_id) == 40);
EKT_LAYOUT(offsetof(EktTraceEntry, mode_id) == 44);
EKT_LAYOUT(offsetof(EktTraceEntry, mode_from_id) == 48);
EKT_LAYOUT(offsetof(EktTraceEntry, mode_transition) == 52);
EKT_LAYOUT(offsetof(EktTraceEntry, reserved_tail2) == 56);

EKT_LAYOUT(sizeof(EktNpcCandidates) == 1156);
EKT_LAYOUT64(EKT_ALIGNOF(EktNpcCandidates) == 4);
EKT_LAYOUT(offsetof(EktNpcCandidates, npc_id) == 0);
EKT_LAYOUT(offsetof(EktNpcCandidates, interrupt) == 4);
EKT_LAYOUT(offsetof(EktNpcCandidates, trace_sample) == 8);
EKT_LAYOUT(offsetof(EktNpcCandidates, goal_id) == 12);
EKT_LAYOUT(offsetof(EktNpcCandidates, plan_step) == 16);
EKT_LAYOUT(offsetof(EktNpcCandidates, goal_age_pulses) == 20);
EKT_LAYOUT(offsetof(EktNpcCandidates, style_id) == 24);
EKT_LAYOUT(offsetof(EktNpcCandidates, last_verb_id) == 28);
EKT_LAYOUT(offsetof(EktNpcCandidates, target_ids) == 32);
EKT_LAYOUT(offsetof(EktNpcCandidates, target_scores) == 160);
EKT_LAYOUT(offsetof(EktNpcCandidates, target_mask) == 288);
EKT_LAYOUT(offsetof(EktNpcCandidates, waypoint_ids) == 292);
EKT_LAYOUT(offsetof(EktNpcCandidates, waypoint_costs) == 324);
EKT_LAYOUT(offsetof(EktNpcCandidates, waypoint_mask) == 356);
EKT_LAYOUT(offsetof(EktNpcCandidates, legal_count) == 360);
EKT_LAYOUT(offsetof(EktNpcCandidates, legal_verbs) == 364);
EKT_LAYOUT(offsetof(EktNpcCandidates, target_features) == 620);
EKT_LAYOUT(offsetof(EktNpcCandidates, verb_age_pulses) == 1132);
EKT_LAYOUT(offsetof(EktNpcCandidates, prev_verb_id) == 1136);
EKT_LAYOUT(offsetof(EktNpcCandidates, variety_seed) == 1140);
EKT_LAYOUT(offsetof(EktNpcCandidates, mode_id) == 1144);
EKT_LAYOUT(offsetof(EktNpcCandidates, mode_age_pulses) == 1148);
EKT_LAYOUT(offsetof(EktNpcCandidates, reserved2) == 1152);

EKT_LAYOUT(sizeof(EktThinkReport) == 72);
EKT_LAYOUT64(EKT_ALIGNOF(EktThinkReport) == 8);
EKT_LAYOUT(offsetof(EktThinkReport, rows_processed) == 0);
EKT_LAYOUT(offsetof(EktThinkReport, rows_failed) == 4);
EKT_LAYOUT(offsetof(EktThinkReport, rows_no_legal) == 8);
EKT_LAYOUT(offsetof(EktThinkReport, trace_count) == 12);
EKT_LAYOUT(offsetof(EktThinkReport, used_gpu) == 16);
EKT_LAYOUT(offsetof(EktThinkReport, reserved) == 20);
EKT_LAYOUT(offsetof(EktThinkReport, measured_cpu_ns) == 24);
EKT_LAYOUT(offsetof(EktThinkReport, state_version) == 32);
EKT_LAYOUT(offsetof(EktThinkReport, used_threads) == 40);
EKT_LAYOUT(offsetof(EktThinkReport, think_options) == 44);
EKT_LAYOUT(offsetof(EktThinkReport, rows_nonfinite) == 48);
EKT_LAYOUT(offsetof(EktThinkReport, reserved_tail3) == 52);

EKT_LAYOUT(sizeof(EktCandidate) == 32);
EKT_LAYOUT64(EKT_ALIGNOF(EktCandidate) == 4);
EKT_LAYOUT(offsetof(EktCandidate, id) == 0);
EKT_LAYOUT(offsetof(EktCandidate, action_id) == 4);
EKT_LAYOUT(offsetof(EktCandidate, score) == 8);
EKT_LAYOUT(offsetof(EktCandidate, features) == 12);
EKT_LAYOUT(offsetof(EktCandidate, reserved) == 28);

EKT_LAYOUT(sizeof(EktCandidateRun) == 8);
EKT_LAYOUT64(EKT_ALIGNOF(EktCandidateRun) == 4);
EKT_LAYOUT(offsetof(EktCandidateRun, first) == 0);
EKT_LAYOUT(offsetof(EktCandidateRun, count) == 4);

EKT_LAYOUT(sizeof(EktSourceSpan) == 8);
EKT_LAYOUT64(EKT_ALIGNOF(EktSourceSpan) == 4);
EKT_LAYOUT(offsetof(EktSourceSpan, line) == 0);
EKT_LAYOUT(offsetof(EktSourceSpan, column) == 4);

EKT_LAYOUT(sizeof(EktWhyVerb) == 56);
EKT_LAYOUT64(EKT_ALIGNOF(EktWhyVerb) == 4);
EKT_LAYOUT(offsetof(EktWhyVerb, action_id) == 0);
EKT_LAYOUT(offsetof(EktWhyVerb, probability) == 4);
EKT_LAYOUT(offsetof(EktWhyVerb, logit) == 8);
EKT_LAYOUT(offsetof(EktWhyVerb, bias) == 12);
EKT_LAYOUT(offsetof(EktWhyVerb, target_term) == 16);
EKT_LAYOUT(offsetof(EktWhyVerb, switch_term) == 20);
EKT_LAYOUT(offsetof(EktWhyVerb, mode_term) == 24);
EKT_LAYOUT(offsetof(EktWhyVerb, other_term) == 28);
EKT_LAYOUT(offsetof(EktWhyVerb, consider) == 32);
EKT_LAYOUT(offsetof(EktWhyVerb, target_id) == 36);
EKT_LAYOUT(offsetof(EktWhyVerb, candidate_index) == 40);
EKT_LAYOUT(offsetof(EktWhyVerb, term_first) == 44);
EKT_LAYOUT(offsetof(EktWhyVerb, term_count) == 48);
EKT_LAYOUT(offsetof(EktWhyVerb, rule_id) == 52);

EKT_LAYOUT(sizeof(EktWhyTerm) == 40);
EKT_LAYOUT64(EKT_ALIGNOF(EktWhyTerm) == 4);
EKT_LAYOUT(offsetof(EktWhyTerm, action_id) == 0);
EKT_LAYOUT(offsetof(EktWhyTerm, kind) == 4);
EKT_LAYOUT(offsetof(EktWhyTerm, input) == 8);
EKT_LAYOUT(offsetof(EktWhyTerm, feature) == 12);
EKT_LAYOUT(offsetof(EktWhyTerm, value) == 16);
EKT_LAYOUT(offsetof(EktWhyTerm, weight) == 20);
EKT_LAYOUT(offsetof(EktWhyTerm, contribution) == 24);
EKT_LAYOUT(offsetof(EktWhyTerm, span) == 28);
EKT_LAYOUT(offsetof(EktWhyTerm, rule_id) == 36);

EKT_LAYOUT(sizeof(EktWhyVeto) == 32);
EKT_LAYOUT64(EKT_ALIGNOF(EktWhyVeto) == 4);
EKT_LAYOUT(offsetof(EktWhyVeto, action_id) == 0);
EKT_LAYOUT(offsetof(EktWhyVeto, kind) == 4);
EKT_LAYOUT(offsetof(EktWhyVeto, source) == 8);
EKT_LAYOUT(offsetof(EktWhyVeto, span) == 12);
EKT_LAYOUT(offsetof(EktWhyVeto, rule_id) == 20);
EKT_LAYOUT(offsetof(EktWhyVeto, reserved2) == 24);

EKT_LAYOUT(sizeof(EktWhy) == 1216);
EKT_LAYOUT64(EKT_ALIGNOF(EktWhy) == 4);
EKT_LAYOUT(offsetof(EktWhy, struct_size) == 0);
EKT_LAYOUT(offsetof(EktWhy, version) == 4);
EKT_LAYOUT(offsetof(EktWhy, npc_id) == 8);
EKT_LAYOUT(offsetof(EktWhy, status) == 12);
EKT_LAYOUT(offsetof(EktWhy, reason) == 16);
EKT_LAYOUT(offsetof(EktWhy, mode_id) == 20);
EKT_LAYOUT(offsetof(EktWhy, style_id) == 24);
EKT_LAYOUT(offsetof(EktWhy, outcome) == 28);
EKT_LAYOUT(offsetof(EktWhy, action_id) == 32);
EKT_LAYOUT(offsetof(EktWhy, target_id) == 36);
EKT_LAYOUT(offsetof(EktWhy, candidate_index) == 40);
EKT_LAYOUT(offsetof(EktWhy, verb_count) == 44);
EKT_LAYOUT(offsetof(EktWhy, term_count) == 48);
EKT_LAYOUT(offsetof(EktWhy, veto_count) == 52);
EKT_LAYOUT(offsetof(EktWhy, vetoes_total) == 56);
EKT_LAYOUT(offsetof(EktWhy, reserved0) == 60);
EKT_LAYOUT(offsetof(EktWhy, verbs) == 64);
EKT_LAYOUT(offsetof(EktWhy, terms) == 288);
EKT_LAYOUT(offsetof(EktWhy, vetoes) == 928);
EKT_LAYOUT(offsetof(EktWhy, reserved_tail) == 1184);

EKT_LAYOUT64(sizeof(EktTargetFeaturesExtra) == 56);
EKT_LAYOUT64(EKT_ALIGNOF(EktTargetFeaturesExtra) == 8);
EKT_LAYOUT64(offsetof(EktTargetFeaturesExtra, struct_size) == 0);
EKT_LAYOUT64(offsetof(EktTargetFeaturesExtra, count) == 4);
EKT_LAYOUT64(offsetof(EktTargetFeaturesExtra, row_features) == 8);
EKT_LAYOUT64(offsetof(EktTargetFeaturesExtra, cand_features) == 16);
EKT_LAYOUT64(offsetof(EktTargetFeaturesExtra, reserved) == 24);

EKT_LAYOUT64(sizeof(EktThinkArgs) == 256);
EKT_LAYOUT64(EKT_ALIGNOF(EktThinkArgs) == 8);
EKT_LAYOUT64(offsetof(EktThinkArgs, struct_size) == 0);
EKT_LAYOUT64(offsetof(EktThinkArgs, batch_rows) == 4);
EKT_LAYOUT64(offsetof(EktThinkArgs, brain) == 8);
EKT_LAYOUT64(offsetof(EktThinkArgs, adapter) == 16);
EKT_LAYOUT64(offsetof(EktThinkArgs, inputs) == 24);
EKT_LAYOUT64(offsetof(EktThinkArgs, row_stride) == 40);
EKT_LAYOUT64(offsetof(EktThinkArgs, npcs) == 48);
EKT_LAYOUT64(offsetof(EktThinkArgs, out_decisions) == 56);
EKT_LAYOUT64(offsetof(EktThinkArgs, out_traces) == 64);
EKT_LAYOUT64(offsetof(EktThinkArgs, max_traces_out) == 72);
EKT_LAYOUT64(offsetof(EktThinkArgs, out_report) == 80);
EKT_LAYOUT64(offsetof(EktThinkArgs, state_version) == 88);
EKT_LAYOUT64(offsetof(EktThinkArgs, life) == 96);
EKT_LAYOUT64(offsetof(EktThinkArgs, residents) == 104);
EKT_LAYOUT64(offsetof(EktThinkArgs, pulse) == 112);
EKT_LAYOUT64(offsetof(EktThinkArgs, input_format) == 120);
EKT_LAYOUT64(offsetof(EktThinkArgs, why_size) == 124);
EKT_LAYOUT64(offsetof(EktThinkArgs, fixed_inputs) == 128);
EKT_LAYOUT64(offsetof(EktThinkArgs, fixed_input_len) == 136);
EKT_LAYOUT64(offsetof(EktThinkArgs, candidate_runs) == 144);
EKT_LAYOUT64(offsetof(EktThinkArgs, candidate_list) == 152);
EKT_LAYOUT64(offsetof(EktThinkArgs, candidate_count) == 160);
EKT_LAYOUT64(offsetof(EktThinkArgs, out_candidate) == 168);
EKT_LAYOUT64(offsetof(EktThinkArgs, outcomes) == 176);
EKT_LAYOUT64(offsetof(EktThinkArgs, out_why) == 184);
EKT_LAYOUT64(offsetof(EktThinkArgs, flags) == 192);
EKT_LAYOUT64(offsetof(EktThinkArgs, out_row_status) == 200);
EKT_LAYOUT64(offsetof(EktThinkArgs, out_modes) == 208);
EKT_LAYOUT64(offsetof(EktThinkArgs, target_features_extra) == 216);
EKT_LAYOUT64(offsetof(EktThinkArgs, reserved3) == 224);
EKT_LAYOUT32(sizeof(EktThinkArgs) == 176);
EKT_LAYOUT32(offsetof(EktThinkArgs, flags) == 112);
EKT_LAYOUT32(offsetof(EktThinkArgs, out_row_status) == 120);
EKT_LAYOUT32(offsetof(EktThinkArgs, out_row_status_pad) == 124);
EKT_LAYOUT32(offsetof(EktThinkArgs, out_modes) == 128);
EKT_LAYOUT32(offsetof(EktThinkArgs, out_modes_pad) == 132);
EKT_LAYOUT32(offsetof(EktThinkArgs, target_features_extra) == 136);
EKT_LAYOUT32(offsetof(EktThinkArgs, target_features_extra_pad) == 140);
EKT_LAYOUT32(offsetof(EktThinkArgs, reserved3) == 144);

EKT_LAYOUT(sizeof(EktModeState) == 32);
EKT_LAYOUT64(EKT_ALIGNOF(EktModeState) == 4);
EKT_LAYOUT(offsetof(EktModeState, mode_id) == 0);
EKT_LAYOUT(offsetof(EktModeState, mode_age_pulses) == 4);
EKT_LAYOUT(offsetof(EktModeState, from_mode_id) == 8);
EKT_LAYOUT(offsetof(EktModeState, transition) == 12);
EKT_LAYOUT(offsetof(EktModeState, reserved_tail) == 16);

#undef EKT_LAYOUT32
#undef EKT_LAYOUT64
#undef EKT_ALIGNOF
#undef EKT_LAYOUT
#endif  // layout checks

#endif  // EKT_H

#endif  /* EKT_CORE_H */
