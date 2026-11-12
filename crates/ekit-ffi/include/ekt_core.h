#ifndef EKT_CORE_H
#define EKT_CORE_H

/* Generated from include/ekt.h by crates/ekit-ffi/tests/core_header.rs. Do not edit by hand. */

// Ekit core tier: the 24 functions an integration needs to load a brain and
// an adapter, decide a batch or a budgeted crowd frame, read names, errors
// and the ABI version, and record and check a replay. Every declaration
// here is a byte-for-byte copy of the one in ekt.h (a test enforces it), so
// both headers describe the same library: link libekt as usual.
//
// ekt.h is the full API (life tables, squads, shares, hot-swap slots,
// training logs, explain, the GPU engine and the helper process). The two
// mix in either order: after ekt.h this header adds nothing, and ekt.h
// after this header skips the types defined here.

#ifndef EKT_H

#include <stddef.h>
#include <stdint.h>

// Ekit engine C ABI. Conventions that hold for every function:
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
//   are static (ekt_status_str) or borrowed (the handles of ekt_slots_live,
//   owned by the slots: never destroy them).
// * Alignment: every pointer must be aligned for its type (a float array
//   to 4 bytes, an EktDecision array to 4, and so on). A misaligned
//   pointer is refused with EKT_STATUS_INVALID_ARGUMENT.
// * Growth: structs end in reserved words that must be 0 (inputs) or are
//   written as 0 (outputs). Later versions give them meaning with 0 as the
//   old behaviour, so a struct never changes size. Check
//   ekt_abi_version() == EKT_ABI_VERSION at startup.
// * Stability: the CPU decision core (brains, adapters, thinker, crowds,
//   life, squads, shares, hot-swap slots, replay and training logs) is
//   stable. The GPU engine (ekt_engine_*, ekt_graph_*, ekt_plan_*, tickets),
//   the GPU thinker and the helper process (ekt_remote_*) are experimental:
//   signatures are frozen, behaviour may still change.
// * Determinism: the CPU thinker decides bit-identically on every platform
//   for the same inputs. Not covered: which rows a time-budgeted crowd call
//   reaches (use fixed rows for lockstep) and the GPU paths.
// * Memory and output: every heap allocation goes through the callbacks
//   given to ekt_set_allocator (set first, once) when there are any. The
//   library never prints; messages go to ekt_set_log_callback.
// * No Rust panic crosses the boundary: it becomes EKT_STATUS_PANIC.

// Maximum candidate targets nominated per NPC row.
#define EKT_MAX_TARGETS 32

// Maximum candidate waypoints nominated per NPC row.
#define EKT_MAX_WAYPOINTS 8

// Maximum verbs in one NPC's legal list (`EktNpcCandidates::legal_verbs`).
#define EKT_MAX_LEGAL_VERBS 64

// Maximum per-target features a brain may declare.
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
  // answering (heartbeat timeout). Call `ekt_remote_respawn`.
  EKT_STATUS_HOST_LOST = 11,
  // The `ekt-host` executable could not be found or started.
  EKT_STATUS_HOST_SPAWN_FAILED = 12,
  // The helper process sent a malformed or unexpected message.
  EKT_STATUS_PROTOCOL_ERROR = 13,
  // A result was computed for a `state_version` the game has moved past.
  // It was not applied; every NPC keeps its last decision.
  EKT_STATUS_STALE_STATE = 14,
  // `ekt_set_allocator` came too late (the library had already allocated)
  // or a second time. Nothing changed: the allocator in use stays.
  EKT_STATUS_ALLOCATOR_LOCKED = 15,
  // The function's feature was compiled out of this library (a CPU-only
  // build without the GPU engine or the helper process). Unlike
  // `EKT_STATUS_NO_ADAPTER` (built in, but no device on this machine),
  // retrying elsewhere does not help: link a library built with it.
  EKT_STATUS_UNSUPPORTED = 16,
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

// Opaque observation-adapter handle.
typedef struct EktAdapter EktAdapter;

// Opaque NPC role brain handle.
typedef struct EktBrain EktBrain;

// Opaque crowd cursor: round-robin position and adaptive row cap over one
// population for `ekt_thinker_think_budget`.
typedef struct EktCrowd EktCrowd;

// Opaque replay log: a fixed ring of recorded CPU decision calls for one
// brain + adapter pair.
typedef struct EktReplay EktReplay;

// Opaque deterministic CPU thinker handle.
typedef struct EktThinker EktThinker;

// Read-only view of caller memory holding `len` floats.
typedef struct EktTensorView {
  // Pointer to `len` contiguous floats (may be NULL only if `len == 0`).
  const float *data;
  // Number of floats.
  size_t len;
} EktTensorView;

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
  // Playstyle slice this row is scored with (`0..style_count`, from
  // `ekt_brain_style_id`; `0` is the default). While `interrupt` is up and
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
  // (`ekt_thinker_modes`). Must be 0 for a brain without modes; a mode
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

// Summary of one `ekt_thinker_think_cpu` call, including self-timed CPU nanoseconds.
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
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail[8];
} EktThinkReport;

// What one `ekt_thinker_think_budget` frame did.
typedef struct EktBudgetReport {
  // NPCs considered this frame (`rows_processed + rows_failed + rows_no_legal`).
  uint32_t rows_decided;
  // Rows that received a new decision.
  uint32_t rows_processed;
  // Rows with bad observation data (kept their decision).
  uint32_t rows_failed;
  // Rows with no legal verb (kept their decision).
  uint32_t rows_no_legal;
  // Sampled trace entries recorded this frame (row order from `first_row`).
  uint32_t trace_count;
  // Index of the first NPC decided this frame (the walk wraps at the population).
  uint32_t first_row;
  // Index the next frame starts at.
  uint32_t next_row;
  // Row cap the next budgeted frame plans with.
  uint32_t next_row_cap;
  // Thinker calls this frame (more than one when the walk wraps or the
  // frame is split to fit the budget or `max_batch`).
  uint32_t chunks;
  // `1` if this frame took longer than its budget, else `0`.
  uint32_t overrun;
  // The budget this frame was given (`0` in fixed-rows mode).
  uint64_t budget_ns;
  // Measured time this frame took. Subtract it from a shared frame budget
  // before the next brain's call.
  uint64_t spent_ns;
  // The game's `state_version`, echoed for `ekt_budget_apply`.
  uint64_t state_version;
  // `1` if measured time chose how many NPCs this frame decided (a crowd
  // set to the wall-clock budget with `ekt_crowd_set_fixed_rows(crowd,
  // 0)`): the frame is not repeatable. `0` for a fixed-rows frame. (Was
  // the first reserved word, always 0.)
  uint32_t wall_clock;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail2[7];
} EktBudgetReport;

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
  // instead of `ekt_life_push_event_recorded`), or calls are missing in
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
// `ekt_slots_live`: it is borrowed (a debug build refuses it and sets the
// last error).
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

// Destroy an observation adapter handle. NULL is a no-op. Never pass a
// handle from `ekt_slots_live`: it is borrowed (a debug build refuses it
// and sets the last error).
//
// # Safety
// `adapter` must be NULL or a live handle from `ekt_adapter_load_*`.
void ekt_adapter_destroy(struct EktAdapter *adapter);

// Create a pre-allocated deterministic CPU thinker workspace for `brain`
// supporting up to `max_batch` rows and `max_trace` sampled trace records per
// call. Both must be at most 16777216 (`1 << 24`); a larger value returns
// `EKT_STATUS_CAPACITY_EXCEEDED` without allocating. `threads` threads decide
// each `ekt_thinker_think_cpu` call: `1` = the calling thread only, `0` = one
// per available core (at most 64).
//
// The `threads - 1` worker threads are started here, once, and park between
// calls; a think call wakes them and waits for them, but never starts a
// thread and never allocates. A batch below 512 rows stays on the calling
// thread. Decisions, report and traces are bit-identical to one thread.
// `ekt_thinker_think_life` always runs on the calling thread. If the game
// forbids a library's own threads, pass `1`.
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

// Run a deterministic, zero-allocation CPU batch decision pass over `batch_rows`
// NPCs, writing `(verb_id, action_id, target_id, waypoint_id, score)` into `out_decisions`,
// sampled traces into `out_traces` (up to `max_traces_out`), and the self-timed
// report (`measured_cpu_ns`) into `*out_report`. `adapter` may be NULL when
// `raw_or_features` already holds `[batch_rows * feature_count]` features.
//
// Each row's candidates carry its legal list (`legal_verbs`, `legal_count`):
// only those verbs can win, and `verb_id` is the index into that list. Every
// legal verb is scored against every legal target (game `target_scores` plus
// the brain's `target` weights on `target_features`); the chosen verb returns
// its own best target.
//
// `out_decisions` is in/out: on entry it holds each NPC's last decision, and a
// row that fails (bad observation row, or no legal verb) keeps it, with
// `verb_id` re-indexed into this batch's list (`EKT_NO_ID` if the kept verb is
// no longer listed). `state_version`
// is the game's world version for this batch; it is echoed in
// `out_report->state_version` for `ekt_decisions_apply`.
//
// # Safety
// `thinker` and `brain` must be live handles; `adapter` NULL or a live handle;
// `raw_or_features` valid for its `len` float reads;
// `candidates` valid for `batch_rows` reads; `out_decisions` valid for
// `batch_rows` writes; `out_traces` NULL (when `max_traces_out == 0`) or valid
// for `max_traces_out` writes; `out_report` NULL or valid for a write.
enum EktStatus ekt_thinker_think_cpu(struct EktThinker *thinker,
                                     const struct EktBrain *brain,
                                     uint64_t state_version,
                                     const struct EktAdapter *adapter,
                                     struct EktTensorView raw_or_features,
                                     size_t row_stride,
                                     const struct EktNpcCandidates *candidates,
                                     uint32_t batch_rows,
                                     struct EktDecision *out_decisions,
                                     struct EktTraceEntry *out_traces,
                                     size_t max_traces_out,
                                     struct EktThinkReport *out_report);

// Create a crowd cursor over `population` NPCs (at least 1) for
// `ekt_thinker_think_budget`: the round-robin position (starting at NPC 0).
// There is no population cap: the population is whatever the game sized its
// arrays for. Every frame decides a fixed `min(256, population)` NPCs whatever
// the time, so frames are repeatable; change the count with
// `ekt_crowd_set_fixed_rows`. A wall-clock budget (frames sized by measured
// time, not repeatable) is an explicit opt-in: `ekt_crowd_set_fixed_rows(crowd,
// 0)`.
//
// # Safety
// `out` valid for a pointer write.
enum EktStatus ekt_crowd_create(uint32_t population, struct EktCrowd **out);

// Destroy a crowd cursor. NULL is a no-op.
//
// # Safety
// `crowd` must be NULL or a live handle from `ekt_crowd_create`.
void ekt_crowd_destroy(struct EktCrowd *crowd);

// `rows > 0`: every frame decides exactly `min(rows, population)` NPCs
// round-robin and ignores time, so a strategy game's daily pulse is repeatable
// (a new crowd has 256). `rows = 0`: opt in to the wall-clock budget: each
// frame decides as many NPCs as fit its `budget_ns` by measured time, which is
// not repeatable (`EktBudgetReport.wall_clock` is 1).
//
// # Safety
// `crowd` must be a live handle.
enum EktStatus ekt_crowd_set_fixed_rows(struct EktCrowd *crowd, uint32_t rows);

// Decide the crowd's next frame of NPCs (its fixed row count, or with a
// wall-clock crowd as many as fit in `budget_ns`), starting where the last
// frame stopped, and return. `raw_or_features`,
// `candidates` and `decisions` hold the whole population (`population` rows,
// laid out as for `ekt_thinker_think_cpu`); `decisions` is in/out, and NPCs
// not reached this frame keep their entry. The walk wraps at the end of the
// population. A frame always decides at least one NPC, splits its rows into
// calls of at most the thinker's `max_batch` (so worker threads apply), and
// stops before a call the measured rate says would not fit. A frame that
// overruns shrinks the next frame's row cap; one that finishes its rows early
// raises it. The traces of the frame's rows (first `max_trace`, row order from
// `out_report->first_row`) go to `out_traces`; `out_report->trace_count` is
// how many were written there (at most `max_traces_out`).
//
// A fixed-rows crowd (the default) ignores time (`budget_ns` may be `0`) and
// decides exactly its row count. A wall-clock crowd
// (`ekt_crowd_set_fixed_rows(crowd, 0)`) needs `budget_ns > 0`
// (`EKT_STATUS_SHAPE_MISMATCH` otherwise) and sets the report's `wall_clock`
// to 1; the time checks above apply to it only. Several brains
// share one frame budget by subtracting each report's `spent_ns` before the
// next brain's call. Allocates nothing.
//
// # Safety
// `thinker`, `brain` and `crowd` must be live handles; `adapter` NULL or a
// live handle; `raw_or_features` valid for its `len` float reads;
// `candidates` valid for `population` reads; `decisions` valid for
// `population` reads and writes; `out_traces` NULL (when `max_traces_out ==
// 0`) or valid for `max_traces_out` writes; `out_report` NULL or valid for a
// write.
enum EktStatus ekt_thinker_think_budget(struct EktThinker *thinker,
                                        const struct EktBrain *brain,
                                        struct EktCrowd *crowd,
                                        uint64_t budget_ns,
                                        uint64_t state_version,
                                        const struct EktAdapter *adapter,
                                        struct EktTensorView raw_or_features,
                                        size_t row_stride,
                                        const struct EktNpcCandidates *candidates,
                                        struct EktDecision *decisions,
                                        struct EktTraceEntry *out_traces,
                                        size_t max_traces_out,
                                        struct EktBudgetReport *out_report);

// Copy the NPCs a budgeted frame decided (`report->first_row`, wrapping, for
// `report->rows_decided` rows) from `fresh` into `live` (both `rows` long,
// the population), only while the game is still at `report->state_version`;
// the other NPCs' entries in `live` are untouched. Returns
// `EKT_STATUS_STALE_STATE` and copies nothing when the versions differ, and
// `EKT_STATUS_SHAPE_MISMATCH` for a report that does not fit `rows`.
//
// # Safety
// `report` valid for a read; `fresh` and `live` valid for `rows` reads /
// writes and not overlapping.
enum EktStatus ekt_budget_apply(const struct EktBudgetReport *report,
                                uint64_t current_state_version,
                                const struct EktDecision *fresh,
                                struct EktDecision *live,
                                uint32_t rows);

// Create a replay log for `brain` + `adapter`: a ring
// of `capacity_bytes` (at most 1 GiB) that must fit one record of
// `max_rows` rows. Recording copies plain data and allocates nothing; when
// the ring is full the oldest records go, so the log holds the latest calls.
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

// Record one `ekt_thinker_think_cpu` call: the arguments it was given
// (`state_version`, `raw_or_features` with `row_stride` floats per row,
// `candidates`, and `before`, the decisions it started from) and what it
// returned (`after`, `report`); all row arrays are `batch_rows` long. Drops
// the oldest records to make room; a call larger than the whole ring is
// refused with `EKT_STATUS_CAPACITY_EXCEEDED`. Allocates nothing.
//
// # Safety
// `replay` must be a live handle; `raw_or_features` valid for its `len`
// reads; `candidates`, `before` and `after` valid for `batch_rows` reads;
// `report` valid for a read.
enum EktStatus ekt_replay_record(struct EktReplay *replay,
                                 uint64_t state_version,
                                 struct EktTensorView raw_or_features,
                                 size_t row_stride,
                                 const struct EktNpcCandidates *candidates,
                                 uint32_t batch_rows,
                                 const struct EktDecision *before,
                                 const struct EktDecision *after,
                                 const struct EktThinkReport *report);

// Write the log to `path` as one self-contained file: the brain, the
// adapter and the recorded calls, oldest first. Call it off the pulse (it
// allocates the file image). This file is the bug report: `ekt_replay_check_file`
// re-decides it anywhere.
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
// (`EKT_REPLAY_MISMATCH_*`). Every replay format from 1 to 11 reads. A file that cannot be read or decoded returns
// `EKT_STATUS_INVALID_ARGUMENT` with a plain message.
//
// # Safety
// `path` a valid NUL-terminated string; `out_report` valid for a write.
enum EktStatus ekt_replay_check_file(const char *path,
                                     struct EktReplayReport *out_report);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

// Layout checks (C11 or C++11 and later): each struct's size and field
// offsets, and on 64-bit targets its alignment, as the library was built.
// Generated by tests/abi_layout.rs from the table of tests/abi_layout.txt.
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
#define EKT_LAYOUT64(c)
#endif

EKT_LAYOUT64(sizeof(EktTensorView) == 16);
EKT_LAYOUT64(EKT_ALIGNOF(EktTensorView) == 8);
EKT_LAYOUT64(offsetof(EktTensorView, data) == 0);
EKT_LAYOUT64(offsetof(EktTensorView, len) == 8);

EKT_LAYOUT(sizeof(EktBudgetReport) == 96);
EKT_LAYOUT64(EKT_ALIGNOF(EktBudgetReport) == 8);
EKT_LAYOUT(offsetof(EktBudgetReport, rows_decided) == 0);
EKT_LAYOUT(offsetof(EktBudgetReport, rows_processed) == 4);
EKT_LAYOUT(offsetof(EktBudgetReport, rows_failed) == 8);
EKT_LAYOUT(offsetof(EktBudgetReport, rows_no_legal) == 12);
EKT_LAYOUT(offsetof(EktBudgetReport, trace_count) == 16);
EKT_LAYOUT(offsetof(EktBudgetReport, first_row) == 20);
EKT_LAYOUT(offsetof(EktBudgetReport, next_row) == 24);
EKT_LAYOUT(offsetof(EktBudgetReport, next_row_cap) == 28);
EKT_LAYOUT(offsetof(EktBudgetReport, chunks) == 32);
EKT_LAYOUT(offsetof(EktBudgetReport, overrun) == 36);
EKT_LAYOUT(offsetof(EktBudgetReport, budget_ns) == 40);
EKT_LAYOUT(offsetof(EktBudgetReport, spent_ns) == 48);
EKT_LAYOUT(offsetof(EktBudgetReport, state_version) == 56);
EKT_LAYOUT(offsetof(EktBudgetReport, wall_clock) == 64);
EKT_LAYOUT(offsetof(EktBudgetReport, reserved_tail2) == 68);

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
EKT_LAYOUT(offsetof(EktThinkReport, reserved_tail) == 40);

#undef EKT_LAYOUT64
#undef EKT_ALIGNOF
#undef EKT_LAYOUT
#endif  // layout checks

#endif  // EKT_H

#endif  /* EKT_CORE_H */
