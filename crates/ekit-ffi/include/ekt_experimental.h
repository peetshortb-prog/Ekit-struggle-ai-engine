#ifndef EKT_EXPERIMENTAL_H
#define EKT_EXPERIMENTAL_H

/* Generated from include/ekt.h by crates/ekit-ffi/tests/core_header.rs. Do not edit by hand. */

// EXPERIMENTAL: NOT COVERED BY THE ABI FREEZE.
//
// The 217 functions of ekt.h outside the 1.0 core (docs/api-1.0.md): the
// GPU engine and GPU thinker, the helper process, training logs, census,
// director shares, squads, schedules, needs and orders, perception memory,
// crowd budgets, hot-swap slots, graphs and the rest. They work and are
// tested, but any of them may change or be removed in a later release
// (always announced in CHANGELOG.md). Do not build a long-lived
// integration on them without pinning the library version.
//
// This header includes ekt_core.h; the two together declare exactly what
// ekt.h declares, byte for byte (a test enforces it). Mix them in any
// order: after ekt.h this header adds nothing, and it defines EKT_H itself,
// so ekt.h after it adds nothing either.

#include "ekt_core.h"

#ifndef EKT_H
#define EKT_H

// Maximum number of inputs or outputs `ekt_plan_run` accepts per call
// (bindings are kept in fixed stack arrays so the call never allocates).
#define EKT_MAX_BINDINGS 16

// Maximum total target features a Format 20 brain may declare (`4` inline
// plus up to `12` via `EktTargetFeaturesExtra`).
#define EKT_MAX_TOTAL_TARGET_FEATURES 16

// Maximum extra side-array target features supplied via `EktTargetFeaturesExtra`.
#define EKT_MAX_SIDE_TARGET_FEATURES 12

// `EktThinkReport::think_options`: the call passed extra side-array target features.
#define EKT_THINK_OPTION_TARGET_SIDE 32

// Plan storage of every goal and resident: the most steps a plan can have.
// A brain sets its own `plan_len` (`1..=8`, default 4); `EktResidentInfo.plan`
// is padded with `EKT_NO_ID` past it.
#define EKT_PLAN_LEN 8

// Fixed number of remembered events per resident.
#define EKT_MEMORY_LEN 8

// `ekt_brain_name` kinds: token pools (`token <name> max <n>` lines), by
// the id `EktSquadRow::token_id` carries.
#define EKT_NAME_TOKEN 8

// `ekt_brain_name` kinds: squad roles (`role <name>` lines), by the id
// `EktSquadRow::role_id` carries.
#define EKT_NAME_ROLE 9

// `ekt_brain_name` kinds: needs (`need <name> decay ...`), by need id (the
// index into `EktRoutineRow::needs`).
#define EKT_NAME_NEED 10

// `ekt_brain_name` kinds: schedule blocks, by block id
// (`EktRoutineRow::block_id`).
#define EKT_NAME_BLOCK 11

// Floats in `EktRoutineRow::needs`: the most needs a brain may declare.
#define EKT_MAX_NEEDS 8

// `EktRoutineRow::order_code` / `EktOrderSlot::order_code` value meaning
// "no order".
#define EKT_NO_ORDER 0

// `ekt_brain_name` kinds: planner facts (`facts = ...`), by fact id (bit
// `k` of the word `ekt_life_set_facts` takes); 0 names for a brain without
// a planner.
#define EKT_NAME_FACT 12

// `ekt_brain_name` kinds: the source files of the brain's source map, by
// the file index `ekt_brain_rule_span` gives: 0 the brain file itself
// (empty for a brain loaded from a buffer), then each `include`d file as
// written. 0 names for a brain without a source map.
#define EKT_NAME_SOURCE_FILE 13

// `ekt_brain_rule_span` kinds (bits 28..31 of a rule id): an `action` line.
#define EKT_RULE_ACTION 1

// Rule kind: an action's `feature` line (a = action, b = input column).
#define EKT_RULE_TERM 2

// Rule kind: a `consider` line (a = its index).
#define EKT_RULE_CONSIDER 3

// Rule kind: an action's `target` line (a = action, b = target feature).
#define EKT_RULE_TARGET 4

// Rule kind: the line that made a curve column (a = the curve's index).
#define EKT_RULE_CURVE 5

// Rule kind: an action's `min_commit` line (a = action).
#define EKT_RULE_MIN_COMMIT 6

// Rule kind: an action's `cooldown` line (a = action).
#define EKT_RULE_COOLDOWN 7

// Rule kind: a line of a `style` block, packed as `8 << 28 | style << 25 |
// action << 13 | slot` (style 1 to 7; slot = the input column of a
// `feature` line, 0x1fff for `bias` / `weight`, 0x1ff0 + k for `target`
// k). `EktWhyTerm` carries it when the row's style set the weight.
#define EKT_RULE_STYLE 8

// Most planner facts one brain may declare: one 64-bit word per resident.
#define EKT_MAX_FACTS 64

// Largest `plan_nodes` (planner expansions per search) a brain may set.
#define EKT_MAX_PLAN_NODES 1024

// `EktLifePlanInfo::status`: the goal is not `plan auto` (or none).
#define EKT_PLANNER_NONE 0

// `EktLifePlanInfo::status`: the plan in the resident's plan slots is current.
#define EKT_PLANNER_READY 1

// `EktLifePlanInfo::status`: a plan is needed and not made yet (the goal
// just changed, or the call's planner node budget ran out); the plan slots
// keep the previous plan.
#define EKT_PLANNER_PENDING 2

// `EktLifePlanInfo::status`: the last search found no plan; it is retried
// when the facts change.
#define EKT_PLANNER_FAILED 3

// `EktLifePlanInfo::why`: no plan was made yet.
#define EKT_PLANNER_WHY_NONE 0

// `EktLifePlanInfo::why`: the goal was picked, interrupted into or resumed.
#define EKT_PLANNER_WHY_GOAL_SET 1

// `EktLifePlanInfo::why`: the next step's `pre` no longer held.
#define EKT_PLANNER_WHY_STEP_FAILED 2

// `EktLifePlanInfo::why`: a fact the plan read (a later step's `pre` or a
// `want`) was not what the plan expected, or a failed search's facts
// changed.
#define EKT_PLANNER_WHY_FACT_CHANGED 3

// `EktResidentInfo::deadline_pulse` value meaning "no deadline".
#define EKT_NO_DEADLINE 18446744073709551615ull

// `timeout_ns` value for `ekt_ticket_wait` meaning "no time limit".
#define EKT_WAIT_INFINITE 18446744073709551615ull

// Suggested `budget_ns` for `ekt_engine_tick`: 1 ms of GPU time per frame.
#define EKT_DEFAULT_TICK_BUDGET_NS 1000000

// `EktTickReport::previous_slice_gpu_ns` value meaning "not measured".
#define EKT_NO_GPU_TIME 18446744073709551615ull

// Per-dispatch GPU time cap of a sliced plan created with `cap_ns` 0: 2 ms.
#define EKT_DEFAULT_DISPATCH_CAP_NS 2000000

// Largest `cap_ns` `ekt_plan_create` accepts: 100 ms, far below the
// 2 s default GPU timeout (TDR) of Windows.
#define EKT_MAX_DISPATCH_CAP_NS 100000000

// `EktRemoteOptions::gpu_mode`: the host needs a GPU.
#define EKT_REMOTE_GPU_REQUIRED 0

// `EktRemoteOptions::gpu_mode`: the host uses a GPU if it finds one.
#define EKT_REMOTE_GPU_OPTIONAL 1

// `EktRemoteOptions::gpu_mode`: the host never touches the GPU.
#define EKT_REMOTE_GPU_OFF 2

// Most targets one `EktPerceiveInput` carries.
#define EKT_PERCEIVE_MAX_TARGETS 4

// Recent stimuli each memory row keeps (the oldest is replaced).
#define EKT_MEMORY_MAX_STIMULI 8

// Searched spots each memory row keeps (the weakest is replaced).
#define EKT_MEMORY_MAX_SEARCHED 16

// Characters each memory row knows (the weakest is replaced).
#define EKT_MEMORY_MAX_KNOWN 8

// Number of perception outputs (`EktMemoryView::outputs`,
// `EktPerceptionBinding::columns`).
#define EKT_PERCEPTION_OUTPUTS 10

// Perception output: suspicion meter, 0 to 1 (adapter field
// `perceive.suspicion`).
#define EKT_PERCEPTION_SUSPICION 0

// Perception output: how clearly the best-seen hostile target is seen
// this pulse, 0 to 1 (`perceive.seen`).
#define EKT_PERCEPTION_SEEN 1

// Perception output: 1 if `seen >= seen_threshold` (`perceive.seen_player`).
#define EKT_PERCEPTION_SEEN_PLAYER 2

// Perception output: pulses since the last-known position was updated,
// capped at `max_age` (`perceive.last_seen_age`).
#define EKT_PERCEPTION_LAST_SEEN_AGE 3

// Perception output: distance to the last-known position, `vision_range`
// without one (`perceive.last_seen_dist`).
#define EKT_PERCEPTION_LAST_SEEN_DIST 4

// Perception output: loudest noise heard this pulse, 0 to 1
// (`perceive.heard_noise`).
#define EKT_PERCEPTION_HEARD_NOISE 5

// Perception output: damage taken this pulse, 0 to 1 (`perceive.hurt`).
#define EKT_PERCEPTION_HURT 6

// Perception output: how searched the area around the last-known
// position is, 0 to 1 (`perceive.searched_nearby`).
#define EKT_PERCEPTION_SEARCHED_NEARBY 7

// Perception output: 1 if there is a last-known position
// (`perceive.has_last_known`).
#define EKT_PERCEPTION_HAS_LAST_KNOWN 8

// Perception output: highest threat among the characters known
// (`perceive.max_threat`).
#define EKT_PERCEPTION_MAX_THREAT 9

// `EktPerceiveInput::flags`: the NPC is searching; its grid cell is marked
// searched.
#define EKT_PERCEIVE_SEARCHING 1

// `EktStimulus::kind`: a sighting.
#define EKT_STIMULUS_SIGHT 1

// `EktStimulus::kind`: a noise.
#define EKT_STIMULUS_SOUND 2

// `EktStimulus::kind`: damage taken.
#define EKT_STIMULUS_DAMAGE 3

// Log level: logging off (`ekt_set_log_level`).
#define EKT_LOG_OFF 0

// Log level: errors, and Rust panics caught at the boundary.
#define EKT_LOG_ERROR 1

// Log level: warnings (a refused `ekt_set_allocator`, wgpu warnings).
#define EKT_LOG_WARN 2

// Log level: information (wgpu adapter and device notes).
#define EKT_LOG_INFO 3

// Log level: the message of every failing call (what
// `ekt_last_error_message` returns), as it happens.
#define EKT_LOG_DEBUG 4

// Log level: everything, wgpu's trace output included.
#define EKT_LOG_TRACE 5

// `EktSyncDivergence::found`: every tick both files hold agrees.
#define EKT_SYNC_SAME 0

// `EktSyncDivergence::found`: a tick both files hold differs.
#define EKT_SYNC_DIVERGED 1

// `EktSyncDivergence::found`: the files hold no tick in common.
#define EKT_SYNC_NO_OVERLAP 2

// `EktSyncDivergence::what`: nothing differs.
#define EKT_SYNC_WHAT_NONE 0

// `EktSyncDivergence::what`: the channel recorded on one side only.
#define EKT_SYNC_WHAT_CHANNEL_MISSING 1

// `EktSyncDivergence::what`: the same records up to `record_index`, then
// one side has more.
#define EKT_SYNC_WHAT_RECORD_COUNT 2

// `EktSyncDivergence::what`: record `record_index` is about another entity.
#define EKT_SYNC_WHAT_ENTITY 3

// `EktSyncDivergence::what`: record `record_index` has another kind.
#define EKT_SYNC_WHAT_KIND 4

// `EktSyncDivergence::what`: record `record_index` has another length.
#define EKT_SYNC_WHAT_LENGTH 5

// `EktSyncDivergence::what`: record `record_index` has other data, first at
// `byte_offset`.
#define EKT_SYNC_WHAT_VALUE 6

// `EktSyncDivergence::what`: the channel hashes differ and the records are
// not in both files (hash-only mode, or they did not fit).
#define EKT_SYNC_WHAT_HASH_ONLY 7

// `ekt_census_generate` flag: use the `seed` argument instead of the
// spec's own seed (one spec, a different village per seed).
#define EKT_CENSUS_SEED_OVERRIDE 1

// `ekt_census_name` kinds: parameters, by column (`0..param_count`).
#define EKT_CENSUS_NAME_PARAM 0

// `ekt_census_name` kinds: census styles (`0..style_count`; 0 is the
// default style).
#define EKT_CENSUS_NAME_STYLE 1

// `ekt_census_name` kinds: archetypes (`0..archetype_count`; 0 is `base`).
#define EKT_CENSUS_NAME_ARCHETYPE 2

// `EktReplayCall::flags`: a call recorded with `ekt_replay_record_think`
// with an option (candidates, outcomes, fixed-point rows, chosen indices;
// replay format 12 and later). A call without one is stored as a plain
// record and reads without this bit.
#define EKT_REPLAY_RECORD_THINK 1

// `EktReplayCall::flags`: the call scored candidates (`candidate_runs` and
// `candidate_list` are set).
#define EKT_REPLAY_RECORD_CANDIDATES 2

// `EktReplayCall::flags`: each row's chosen candidate index was recorded
// (`chosen` is set).
#define EKT_REPLAY_RECORD_CHOSEN 4

// `EktReplayCall::flags`: the call was given action outcomes (not handed
// back in this version: also in `left_out`).
#define EKT_REPLAY_RECORD_OUTCOMES 8

// `EktReplayCall::flags`: each row's mode after the call was recorded (not
// handed back in this version: also in `left_out`).
#define EKT_REPLAY_RECORD_MODES 16

// `EktReplayCall::flags`: a call on the life path, or life events before
// it (not handed back in this version: also in `left_out`).
#define EKT_REPLAY_RECORD_LIFE 32

// `EktReplayCall::flags`: a squad call (not handed back in this version:
// also in `left_out`).
#define EKT_REPLAY_RECORD_SQUAD 64

// `EktReplayCall::flags`: a routine call (not handed back in this version:
// also in `left_out`).
#define EKT_REPLAY_RECORD_ROUTINE 128

// `EktReplayCall::flags`: perceive calls were recorded before this call
// (not handed back in this version: also in `left_out`).
#define EKT_REPLAY_RECORD_PERCEPTION 256

// `EktReplayCall::flags`: the call ran with the determinism checks.
#define EKT_REPLAY_RECORD_CHECKED 512

// `EktReplayCall::flags`: the call was given fixed-point rows
// (`input_format` Q16.16 or Q48.16). `inputs` holds them as the engine
// converted them to `float`; the recorded integers are not handed back in
// this version: also in `left_out`.
#define EKT_REPLAY_RECORD_FIXED_POINT 1024

// `EktReplayCall::flags`: the call carried extra side-array target features
// (`THINK_TARGET_SIDE`, format 15; not handed back in this version: also in
// `left_out`).
#define EKT_REPLAY_RECORD_TARGET_SIDE 2048

// Graph operation codes.
typedef enum EktOp {
  // Element-wise add.
  EKT_OP_ADD = 0,
  // Element-wise multiply.
  EKT_OP_MUL = 1,
  // Row-major matmul `[m,k] x [k,n]`.
  EKT_OP_MATMUL = 2,
  // `x < 0 ? 0 : x` element-wise (unary).
  EKT_OP_RELU = 3,
  // Softmax along the last axis, max-subtracted (unary). `-inf`
  // entries give 0; an all `-inf` row gives NaN.
  EKT_OP_SOFTMAX = 4,
  // Sum along the last axis, `[.., n] -> [.., 1]` (unary).
  EKT_OP_SUM_LAST = 5,
  // Maximum along the last axis, `[.., n] -> [.., 1]` (unary).
  // NaN handling is backend-defined.
  EKT_OP_MAX_LAST = 6,
  // Sum of all elements, `-> [1]` (unary).
  EKT_OP_SUM_ALL = 7,
  // Maximum of all elements, `-> [1]` (unary).
  EKT_OP_MAX_ALL = 8,
} EktOp;

// Opaque crowd cursor: round-robin position and adaptive row cap over one
// population for `ekt_thinker_think_budget`.
typedef struct EktCrowd EktCrowd;

// Opaque engine handle (device + fixed GPU ring + pipelines).
typedef struct EktEngine EktEngine;

// Opaque GPU side of a CPU thinker: the brain's layers as a prepared
// plan for a batch size, for `ekt_thinker_think_gpu`.
typedef struct EktGpuThinker EktGpuThinker;

// Opaque graph-builder handle.
typedef struct EktGraph EktGraph;

// Opaque order board: one order slot per group of a chain of command,
// sized at creation.
typedef struct EktOrderBoard EktOrderBoard;

// Opaque compiled-plan handle.
typedef struct EktPlan EktPlan;

// Opaque handle to a helper-process engine.
typedef struct EktRemote EktRemote;

// Opaque hot-swap slots of a brain in the host.
typedef struct EktRemoteSlots EktRemoteSlots;

// Opaque reader of one replay file: its calls, decoded, and the next one
// `ekt_replay_reader_next` hands back.
typedef struct EktReplayReader EktReplayReader;

// Opaque share table: one tick budget split across brains by weight, the
// split set as data at init.
typedef struct EktShares EktShares;

// Opaque hot-swap slots: two brain + adapter pairs with a checked flip at a
// pulse boundary.
typedef struct EktSlots EktSlots;

// Opaque squad table: who follows whom in one population.
typedef struct EktSquads EktSquads;

// Opaque training log: a fixed ring of decided rows with their rewards, for
// the out-of-band training job.
typedef struct EktTrain EktTrain;

// Fixed ring sizes (bytes are per ring slot).
typedef struct EktRingConfig {
  // Ring slots / frames in flight (>= 1).
  uint32_t frames_in_flight;
  // Max kernel dispatches per frame (>= 1).
  uint32_t max_dispatches;
  // Storage arena bytes per slot.
  uint64_t arena_bytes;
  // Upload staging bytes per slot.
  uint64_t upload_bytes;
  // Readback staging bytes per slot.
  uint64_t readback_bytes;
  // Reserved for fields added after the ABI freeze. Must be 0 (the
  // `*_default` function and `{0}` both give 0).
  uint64_t reserved_tail[4];
} EktRingConfig;

// Engine options for `ekt_engine_create`.
typedef struct EktEngineOptions {
  // Non-zero: time every frame and tick slice with GPU timestamp queries
  // when the adapter supports them (needed for the tick cost model to
  // calibrate itself; without it the conservative prior is used).
  uint32_t gpu_timing;
  // Must be 0.
  uint32_t reserved;
  // Max bytes one kernel binding window may cover; 0 = the device limit.
  uint64_t max_binding_bytes;
  // Reserved for fields added after the ABI freeze. Must be 0 (the
  // `*_default` function and `{0}` both give 0).
  uint64_t reserved_tail[4];
} EktEngineOptions;

// How finely `ekt_plan_create` cuts work into dispatches.
typedef struct EktSliceOptions {
  // Max elements per element-wise dispatch (>= 1). Row ops (ReLU, softmax,
  // reductions) use it as their cap in units of rows x (columns rounded up
  // to 64); a row-op dispatch is never smaller than 64 units.
  uint32_t max_elementwise_elems;
  // Must be 0.
  uint32_t reserved;
  // Max padded multiply-adds per matmul dispatch: rows x cols x k with rows
  // and cols rounded up to whole kernel tiles and k to whole K-steps.
  // Matmuls are split by rows, then columns, then K (partial sums are
  // accumulated in the output). A dispatch is never smaller than one tile
  // and one K-step.
  uint64_t max_matmul_macs;
  // Reserved for fields added after the ABI freeze. Must be 0 (the
  // `*_default` function and `{0}` both give 0).
  uint64_t reserved_tail[4];
} EktSliceOptions;

// Writable view of caller memory holding `len` floats.
typedef struct EktTensorViewMut {
  // Pointer to `len` contiguous floats (may be NULL only if `len == 0`).
  float *data;
  // Number of floats.
  size_t len;
} EktTensorViewMut;

// Handle to an async frame from `ekt_plan_submit`. Plain data: copy it
// freely, but it is valid only for the engine that issued it and only until
// it is read or released. An all-zero ticket is never valid.
typedef struct EktTicket {
  // Issuing engine (never 0 for a real ticket).
  uint64_t engine_id;
  // Ring slot generation at submit time.
  uint64_t generation;
  // Ring slot index.
  uint32_t slot;
  // Always 0 (a ticket with another value is `EKT_STATUS_INVALID_TICKET`).
  uint32_t reserved;
} EktTicket;

// What one `ekt_engine_tick` call did.
typedef struct EktTickReport {
  // Dispatches submitted by this tick (0 if it only polled).
  uint32_t dispatches;
  // 1 if nothing was submitted because the previous slice is still
  // running on the GPU.
  uint32_t waiting_for_gpu;
  // 1 if this tick submitted the last dispatches of a job.
  uint32_t finished_submitting;
  // Budgeted jobs that still have dispatches to submit.
  uint32_t jobs_pending;
  // Dispatches in the previous slice (collected by this tick), else 0.
  uint32_t previous_slice_dispatches;
  // Always 0.
  uint32_t reserved;
  // Estimated GPU time of what this tick submitted, in ns.
  uint64_t estimated_gpu_ns;
  // Measured GPU time of the previous slice, or `EKT_NO_GPU_TIME`.
  uint64_t previous_slice_gpu_ns;
  // Longest single dispatch of the previous slice, attributed from its
  // measured time in proportion to the estimates (exact for a one-dispatch
  // slice, e.g. `budget_ns == 0`), or `EKT_NO_GPU_TIME`.
  uint64_t previous_slice_max_dispatch_ns;
  // Engine total of dispatches of capped plans whose GPU time exceeded
  // their plan's cap (needs GPU timing).
  uint64_t cap_overruns;
  // Engine-wide longest attributed dispatch of a capped plan so far, or
  // `EKT_NO_GPU_TIME`.
  uint64_t worst_dispatch_ns;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail[8];
} EktTickReport;

// Everything behind one verb's score (`ekt_explain_row`).
typedef struct EktExplainVerb {
  // Brain action id.
  uint32_t action_id;
  // 1 if the verb was in the row's legal list.
  uint32_t legal;
  // The target this verb aims at, or `EKT_NO_ID`.
  uint32_t target_id;
  // 1 if `min_commit` or `cooldown` removed the verb this pulse.
  uint32_t timing_veto;
  // The verb's bias, in the row's style (under `scoring =
  // considerations`, its `weight`).
  float bias;
  // The best target's term (game score plus target-feature weights).
  float target_term;
  // Goal term (`goal_weight * advance` + plan bonus); 0 without a life table.
  float goal_term;
  // `remember` lines that fired; 0 without a life table.
  float memory_term;
  // `- switch_cost` or `+ keep_bonus`.
  float switch_term;
  // Product of the verb's `consider` factors (1 without any; 0 vetoes).
  // Under `scoring = considerations`, the product of all its factors,
  // and `logit` is `bias * consider` plus the goal, memory and switch
  // terms: the verb's score.
  float consider;
  // The score the terms add up to (before the mask and the softmax).
  float logit;
  // The engine's probability for this verb (0 if it could not win).
  float probability;
  // Index of the verb's first term in the terms array.
  uint32_t first_term;
  // Number of the verb's terms there.
  uint32_t term_count;
  // The row's mode's `bias` line for this verb, included in `logit` (0
  // without one).
  float mode_term;
  // Written as 0.
  uint32_t reserved_tail[3];
} EktExplainVerb;

// One input column times its weight, for one verb (`ekt_explain_row`).
//
// Under `scoring = considerations` a verb has no weighted columns: each
// term is one of its considerations, in the order the engine multiplies
// them. `input` is the feature id of a `consider` line, or `EKT_NO_ID` for
// a target line (then `feature` is the target feature id and `value` the
// chosen target's); `weight` is the curve's response clamped to 0..1 and
// `contribution` the compensated factor that multiplies the score.
typedef struct EktExplainTerm {
  // Input column: a feature id, or `feature_count + i` for the brain's
  // `i`-th curve column.
  uint32_t input;
  // The feature the column reads (a curve column's feature).
  uint32_t feature;
  // The column's value for this row (after the adapter and the curve).
  float value;
  // The verb's weight on it, in the row's style.
  float weight;
  // `value * weight`.
  float contribution;
  // Written as 0.
  uint32_t reserved;
} EktExplainTerm;

// Summary of `ekt_explain_row`.
typedef struct EktExplainReport {
  // The engine's decision for the row.
  struct EktDecision decision;
  // The supervisor's reason (`EktTraceReason`).
  uint32_t reason;
  // The style the row was scored with.
  uint32_t style_id;
  // Verbs written (the brain's action count).
  uint32_t verb_count;
  // Terms written in all.
  uint32_t term_count;
  // The mode the row was decided in (0 without modes). Its legal list
  // narrows each verb's `legal`.
  uint32_t mode_id;
  // The mode before this pulse (`mode_id` when no transition fired).
  uint32_t mode_from_id;
  // The transition that fired, from 1 in file order; 0 = none.
  // `ekt_explain_mode` says why.
  uint32_t mode_transition;
  // Pulses in `mode_id`, this one included.
  uint32_t mode_age_pulses;
  // Written as 0.
  uint32_t reserved_tail[4];
} EktExplainReport;

// Query struct passed to `ekt_explain_target` (experimental).
typedef struct EktExplainTarget {
  // Must be `sizeof(EktExplainTarget)`.
  uint32_t struct_size;
  // Verb/action id (`0..action_count`).
  uint32_t action_id;
  // Style id (`0..style_count`, e.g. `EktWhy::row_style`).
  uint32_t style_id;
  // Target id (`target_ids[slot]` or `candidate.id`, echoed in report).
  uint32_t target_id;
  // Base game-supplied score for this target.
  float target_score;
  // First 4 inline target feature values (`EKT_MAX_TARGET_FEATURES`).
  float target_features[EKT_MAX_TARGET_FEATURES];
  // Number of extra target features at `extra_features` (`0..=12`).
  uint32_t extra_count;
  // NULL when `extra_count == 0`, else pointer to `extra_count` floats (`4..tf`).
  const float *extra_features;
  // Must be 0.
  uint64_t reserved[2];
} EktExplainTarget;

// One target feature's contribution for `ekt_explain_target` (experimental).
typedef struct EktExplainTargetFeature {
  // Target feature id (`0..tf`).
  uint32_t feature_id;
  // Raw target input value.
  float value;
  // Value after the verb's `target_curve` (or `value` when uncurved).
  float response;
  // Weight on this target feature for `(style_id, action_id)`.
  float weight;
  // `weight * response` (0 when `weight == 0`).
  float contribution;
} EktExplainTargetFeature;

// Per-target breakdown written by `ekt_explain_target` (experimental).
typedef struct EktExplainTargetReport {
  // Caller sets to `sizeof(EktExplainTargetReport)` (or larger); library writes its size.
  uint32_t struct_size;
  uint32_t action_id;
  uint32_t style_id;
  uint32_t target_id;
  float target_score;
  // Sum of `target_score` and every `features[0..count].contribution` (0 when non-finite).
  float target_term;
  // Entries filled in `features` (`brain` target feature count, `0..=16`).
  uint32_t count;
  // Written as 0.
  uint32_t reserved0;
  struct EktExplainTargetFeature features[EKT_MAX_TOTAL_TARGET_FEATURES];
  // Written as 0.
  uint64_t reserved[2];
} EktExplainTargetReport;

// One NPC's squad state for `ekt_thinker_think_squad`: the game keeps one
// per NPC beside its `EktDecision` and passes it back every pulse. Start
// each with `ekt_squad_row_default` (every id `EKT_NO_ID`, every age 0)
// and set `squad_id`; after that the engine writes every field but
// `squad_id`. A zeroed row is not the default: it says role 0, token 0 and
// target 0.
typedef struct EktSquadRow {
  // Input: the squad this NPC belongs to this pulse (any game number).
  // Rows of one batch with the same `squad_id` share out the brain's
  // roles. `EKT_NO_ID`: no squad, so no role.
  uint32_t squad_id;
  // In/out: the role held (`EKT_NAME_ROLE` id), or `EKT_NO_ID`.
  uint32_t role_id;
  // In/out: pulses `role_id` has been held (`0` = since this pulse).
  uint32_t role_age_pulses;
  // In/out: the token pool this NPC holds a token of (`EKT_NAME_TOKEN`
  // id), or `EKT_NO_ID`. A holder keeps it next pulse first, while it
  // still wants the pool (per target: at the same target).
  uint32_t token_id;
  // In/out: the target aimed at (the decision's `target_id`), or
  // `EKT_NO_ID`; what the brain's target hysteresis keeps the NPC on.
  uint32_t target_id;
  // In/out: pulses `target_id` has been aimed at (`0` = since this pulse).
  uint32_t target_age_pulses;
  // Reserved, must be 0: a row with a non-zero word fails (it keeps its
  // decision and squad state).
  uint32_t reserved[2];
} EktSquadRow;

// One NPC of a compact batch (`ekt_thinker_think_compact`): the scalar
// fields of `EktNpcCandidates`, and where the row's targets, waypoints and
// legal verbs start in the batch's flat arrays. 96 bytes.
typedef struct EktCompactRow {
  // Game-side NPC identifier.
  uint32_t npc_id;
  // Non-zero while an interrupt forces `survive_action`.
  uint32_t interrupt;
  // Non-zero to trace this row.
  uint32_t trace_sample;
  // Game-tracked goal id (copied into the trace).
  uint32_t goal_id;
  // Game-tracked plan step (copied into the trace).
  uint32_t plan_step;
  // Pulses on the goal (copied into the trace).
  uint32_t goal_age_pulses;
  // Playstyle id (`ekt_brain_style_id`).
  uint32_t style_id;
  // Brain action id of what the NPC is doing now, or `EKT_NO_ID`.
  uint32_t last_verb_id;
  // Pulses on `last_verb_id`.
  uint32_t verb_age_pulses;
  // The verb before `last_verb_id`, or `EKT_NO_ID`.
  uint32_t prev_verb_id;
  // Seed for the brain's `variety`.
  uint32_t variety_seed;
  // Index of the row's first target in the targets array.
  uint32_t first_target;
  // Number of targets (`0..=EKT_MAX_TARGETS`); every one listed is legal.
  uint32_t target_count;
  // Index of the row's first waypoint in the waypoints array.
  uint32_t first_waypoint;
  // Number of waypoints (`0..=EKT_MAX_WAYPOINTS`); every one listed is legal.
  uint32_t waypoint_count;
  // Index of the row's first legal verb in the legal-verbs array.
  uint32_t first_legal;
  // Number of legal verbs (`0..=EKT_MAX_LEGAL_VERBS`; 0 keeps the last decision).
  uint32_t legal_count;
  // The NPC's mode (`EktNpcCandidates::mode_id`).
  uint32_t mode_id;
  // Pulses in that mode (`EktNpcCandidates::mode_age_pulses`).
  uint32_t mode_age_pulses;
  // Reserved for fields added after the ABI freeze. Must be 0.
  uint32_t reserved[5];
} EktCompactRow;

// One nominated target of a compact row. 24 bytes.
typedef struct EktCompactTarget {
  // Game target id.
  uint32_t id;
  // Game score for it (as `EktNpcCandidates::target_scores`).
  float score;
  // Its target features, in the brain's `target_features` order.
  float features[EKT_MAX_TARGET_FEATURES];
} EktCompactTarget;

// One candidate waypoint of a compact row. 8 bytes.
typedef struct EktCompactWaypoint {
  // Game waypoint id.
  uint32_t id;
  // Movement cost (lower wins).
  float cost;
} EktCompactWaypoint;

// Snapshot of one resident's long-term life.
typedef struct EktResidentInfo {
  // Active goal id (`ekt_brain_goal_id`), or `EKT_NO_ID`.
  uint32_t goal_id;
  // Target the goal is aimed at (best nominated target when picked), or `EKT_NO_ID`.
  uint32_t goal_target_id;
  // Plan verb ids, `EKT_NO_ID` past the plan's end.
  uint32_t plan[EKT_PLAN_LEN];
  // Index of the next plan step.
  uint32_t plan_step;
  // Non-zero while an interrupt holds the resident on `interrupt_goal`.
  uint32_t interrupted;
  // Progress toward the goal's `complete_at`.
  float progress;
  // Pulses spent on the active goal.
  uint32_t pulses_on_goal;
  // Pulse at which the goal is dropped (`EKT_NO_DEADLINE` = never).
  uint64_t deadline_pulse;
  // The last events the game pushed, oldest first; `memory_len` are valid.
  uint32_t memory[EKT_MEMORY_LEN];
  // Number of valid `memory` entries (`0..=EKT_MEMORY_LEN`).
  uint32_t memory_len;
  // Reserved, `0`.
  uint32_t reserved;
} EktResidentInfo;

// One resident's planner state (`ekt_life_plan_info`), as the last life
// call left it. The plan itself is `EktResidentInfo.plan` / `plan_step`.
typedef struct EktLifePlanInfo {
  // The facts the game last reported (`ekt_life_set_facts`).
  uint64_t facts;
  // The facts the current plan (or failed search) started from.
  uint64_t plan_facts;
  // The pulse the plan was made.
  uint64_t planned_pulse;
  // `EKT_PLANNER_*` status.
  uint32_t status;
  // `EKT_PLANNER_WHY_*`: why the plan was (last) made.
  uint32_t why;
  // The plan's cost: its steps' costs summed in step order.
  float cost;
  // Nodes the search that made it expanded.
  uint32_t nodes_expanded;
  // Non-zero when that search stopped at `plan_nodes` without a plan.
  uint32_t hit_node_cap;
  // Written as 0.
  uint32_t reserved;
} EktLifePlanInfo;

// What the planner did in a thinker's last life call
// (`ekt_thinker_planner_report`).
typedef struct EktPlannerReport {
  // Searches that found a plan.
  uint32_t plans_made;
  // Searches that found none (none within `plan_len` steps, or
  // `plan_nodes` was hit).
  uint32_t plans_failed;
  // Rows that needed a plan but were left for a later call because the
  // node budget left could not pay a full search; they keep their
  // previous plan.
  uint32_t plans_deferred;
  // Nodes expanded by every search of the call.
  uint32_t nodes_expanded;
  // The call's node budget (`0` = none).
  uint32_t node_budget;
  // Written as 0.
  uint32_t reserved;
} EktPlannerReport;

// What a successful `ekt_slots_stage_*` checked.
typedef struct EktStageReport {
  // Held-out rows replayed through the live and the staged pair.
  uint32_t replay_rows;
  // Rows whose verb or target differ between the two pairs.
  uint32_t changed_rows;
  // `brain_version` of the staged brain.
  uint32_t brain_version;
  // Reserved, `0`.
  uint32_t reserved;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail[8];
} EktStageReport;

// What `ekt_engine_warmup` ran. Index `g` of the time arrays is
// warmup graph `g`: 0 add, 1 mul, 2 matmul (naive), 3 matmul (tiled), 4 relu,
// 5 row sum, 6 softmax; 7 is unused (`0`).
typedef struct EktWarmupReport {
  // Graphs run (7).
  uint32_t graphs;
  // Dispatches submitted in total (both runs of every graph).
  uint32_t dispatches;
  // Wall-clock nanoseconds of the whole warmup.
  uint64_t wall_ns;
  // Wall-clock nanoseconds of each graph's first run; a driver that
  // compiles a pipeline at its first dispatch shows the hitch here.
  uint64_t first_run_ns[8];
  // The same graphs run a second time (the steady-state cost).
  uint64_t second_run_ns[8];
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail[8];
} EktWarmupReport;

// What `ekt_engine_measure_cutoff` measured on this machine. Index
// `i < sizes_measured` of the arrays is one batch size.
typedef struct EktCutoffReport {
  // Batch sizes timed (`0..=8`).
  uint32_t sizes_measured;
  // The smallest measured batch size from which the GPU path was faster at
  // every larger measured size too; `UINT32_MAX` if the GPU never won.
  // Also set on the thinker (`ekt_thinker_gpu_cutoff_rows`).
  uint32_t cutoff_rows;
  // Largest batch size the engine's ring fits for this brain.
  uint32_t gpu_max_batch;
  // Timed runs per size per path (the median is kept).
  uint32_t runs;
  // Wall-clock nanoseconds of the whole measurement.
  uint64_t wall_ns;
  // The batch sizes timed, ascending (64, 128, ...).
  uint32_t rows[8];
  // Median nanoseconds of one CPU `ekt_thinker_think_cpu` of `rows[i]` rows.
  uint64_t cpu_ns[8];
  // Median nanoseconds of one `ekt_thinker_think_gpu` call of `rows[i]` rows
  // (the layers on the GPU: upload, dispatches, readback; the CPU decision
  // on the logits), one style present.
  uint64_t gpu_ns[8];
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail[8];
} EktCutoffReport;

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

// Where a share table's current frame stands (`ekt_shares_report`).
typedef struct EktSharesReport {
  // Nanoseconds the frame began with.
  uint64_t budget_ns;
  // Nanoseconds reported spent so far this frame.
  uint64_t spent_ns;
  // Nanoseconds still unassigned.
  uint64_t remaining_ns;
  // Brains that have reported this frame.
  uint32_t brains_done;
  // `1` if the spent time exceeded the frame's budget.
  uint32_t overrun;
  // Frames begun.
  uint64_t frames;
  // Frames that overran.
  uint64_t overruns;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail[8];
} EktSharesReport;

// What one `ekt_squads_apply` did.
typedef struct EktFollowReport {
  // Followers in the table.
  uint32_t followers;
  // Followers that copied their leader's decision.
  uint32_t copied;
  // Followers that kept their last decision because the leader's action is
  // not in their legal list (or the leader has no decision yet).
  uint32_t kept;
  // Reserved, `0`.
  uint32_t reserved;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail[8];
} EktFollowReport;

// What `ekt_train_file` did.
typedef struct EktTrainReport {
  // Rows in the file.
  uint32_t rows;
  // Rows used: finite reward, a legal chosen verb, a style the brain has.
  uint32_t rows_used;
  // Rows skipped.
  uint32_t rows_skipped;
  // Passes over the rows.
  uint32_t passes;
  // Weights (features and biases, all styles) that changed.
  uint32_t weights_changed;
  // Rows the log dropped before the file was written (ring full).
  uint32_t dropped_before;
  // Mean reward of the rows used.
  float mean_reward;
  // Largest absolute change of one weight.
  float max_abs_change;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint32_t reserved_tail[8];
} EktTrainReport;

// Tuning of a memory table (`ekt_memory_create`), fixed at creation. Fill
// it with `ekt_memory_config_default` and change what you need. Distances
// are in the game's units; cosines are of half-angles from the facing
// direction. Every value must be finite.
typedef struct EktMemoryConfig {
  // Farthest a target can be seen (`> 0`).
  float vision_range;
  // Within this distance a target is seen whatever the facing (`>= 0`).
  float vision_near;
  // Cosine of the full-sight cone's half-angle (`-1..=1`).
  float vision_cos_fov;
  // Cosine of the peripheral cone's half-angle (`<= vision_cos_fov`);
  // between the cones sight falls from `peripheral_weight` to 0.
  float vision_cos_peripheral;
  // Sight at the inner edge of the peripheral band, `0..=1`.
  float peripheral_weight;
  // Sight multiplier in total darkness, `0..=1`.
  float light_floor;
  // `seen` at or above this is a sighting (`seen_player = 1`, the
  // last-known position moves), `0..=1`.
  float seen_threshold;
  // How much a noise counts towards suspicion (`>= 0`).
  float hearing_weight;
  // A noise at or above this is a stimulus and, without a sighting,
  // moves the last-known position, `0..=1`.
  float hearing_threshold;
  // Suspicion added per pulse at stimulus 1 (`>= 0`).
  float suspicion_rise;
  // Suspicion is multiplied by this every pulse (`0..=1`; see
  // `ekt_memory_half_life_decay`).
  float suspicion_decay;
  // Familiarity added per pulse a character is seen, times how clearly.
  float familiarity_rise;
  // Familiarity is multiplied by this every pulse (`0..=1`).
  float familiarity_decay;
  // Threat added per pulse a hostile character is seen, times how
  // clearly.
  float threat_sight;
  // Threat added to the character that dealt damage, times the damage.
  float threat_damage;
  // Threat is multiplied by this every pulse (`0..=1`).
  float threat_decay;
  // Side of a searched-spot grid cell (`> 0`).
  float search_cell;
  // A searched spot's weight is multiplied by this every pulse (`0..=1`).
  float search_decay;
  // Radius around the last-known position that `searched_nearby` counts
  // and `ekt_memory_propose_search` proposes in (`>= 0`).
  float search_radius;
  // Summed spot weight within `search_radius` that reads as
  // `searched_nearby = 1` (`> 0`).
  float search_full;
  // Waypoints in a cell searched at least this much are skipped (`0..=1`).
  float search_skip;
  // Cap of `last_seen_age`, and its value without a last-known position
  // (`>= 1`).
  uint32_t max_age;
  // Reserved; must be 0.
  uint32_t reserved[10];
} EktMemoryConfig;

// One character an NPC may perceive this pulse.
typedef struct EktPerceiveTarget {
  // The character's id (`EKT_NO_ID` = empty), as in `target_ids`.
  uint32_t target_id;
  // 1 if it counts for suspicion and the last-known position (the
  // player); 0 for a friend or bystander, who only gains familiarity.
  uint32_t hostile;
  // 1 if the game's line-of-sight test to it was blocked.
  uint32_t occluded;
  // Its position.
  float pos[3];
  // Light on it, 0 (dark) to 1 (lit).
  float light;
  // How hidden it is by cover or crouching, 0 to 1.
  float cover;
  // Reserved; must be 0.
  uint32_t reserved[2];
} EktPerceiveTarget;

// A noise made this pulse; every NPC of the call may hear it.
typedef struct EktNoiseEvent {
  // Where it was made.
  float pos[3];
  // How loud at the source, 0 to 1.
  float loudness;
  // Distance at which it fades to nothing (`> 0`).
  float radius;
  // Who made it (`EKT_NO_ID` if no one in particular).
  uint32_t source_id;
  // Reserved; must be 0.
  uint32_t reserved[2];
} EktNoiseEvent;

// What one NPC perceives this pulse: the raw world facts.
typedef struct EktPerceiveInput {
  // The NPC's memory row (`0..rows`), at most once per call.
  uint32_t row;
  // `EKT_PERCEIVE_SEARCHING` or 0.
  uint32_t flags;
  // The NPC's eye position.
  float pos[3];
  // The way it looks (any length; zero sees only within `vision_near`).
  float facing[3];
  // How well it hears, 0 (deaf) to 1.
  float hearing;
  // Damage taken this pulse, 0 to 1.
  float damage;
  // The character that dealt it (`EKT_NO_ID` if unknown).
  uint32_t damage_from;
  // Used entries of `targets` (`0..=EKT_PERCEIVE_MAX_TARGETS`).
  uint32_t target_count;
  // The characters it may perceive.
  struct EktPerceiveTarget targets[EKT_PERCEIVE_MAX_TARGETS];
  // Reserved; must be 0.
  uint32_t reserved[4];
} EktPerceiveInput;

// Which raw column each perception output is written to, and which target
// features get familiarity and threat (`ekt_memory_bind`; plain data, may
// be filled by hand).
typedef struct EktPerceptionBinding {
  // Per output (`EKT_PERCEPTION_*`): its raw column, or `EKT_NO_ID`.
  uint32_t columns[EKT_PERCEPTION_OUTPUTS];
  // Target feature slot for familiarity, or `EKT_NO_ID`.
  uint32_t familiarity_slot;
  // Target feature slot for threat, or `EKT_NO_ID`.
  uint32_t threat_slot;
  // Reserved; must be 0.
  uint32_t reserved[4];
} EktPerceptionBinding;

// A candidate search waypoint (a navmesh point or cover spot).
typedef struct EktSearchWaypoint {
  // The game's waypoint id (`EKT_NO_ID` = skip).
  uint32_t id;
  // Its position.
  float pos[3];
  // Reserved; must be 0.
  uint32_t reserved[4];
} EktSearchWaypoint;

// A summary of one memory row (`ekt_memory_view`).
typedef struct EktMemoryView {
  // The outputs of the row's last perceive, by `EKT_PERCEPTION_*` index.
  float outputs[EKT_PERCEPTION_OUTPUTS];
  // The last-known position (zeros without one).
  float last_known[3];
  // 1 if there is a last-known position.
  uint32_t has_last_known;
  // The character it belongs to, or `EKT_NO_ID`.
  uint32_t last_target_id;
  // The stimulus that set it (`EKT_STIMULUS_*`; 0 = none).
  uint32_t last_kind;
  // Perceive calls the row has had since creation or reset.
  uint32_t pulses;
  // Stimuli held.
  uint32_t stimulus_count;
  // Searched spots held.
  uint32_t searched_count;
  // Characters known.
  uint32_t known_count;
  // Written as 0.
  uint32_t reserved[4];
} EktMemoryView;

// One remembered stimulus (`ekt_memory_stimulus`).
typedef struct EktStimulus {
  // `EKT_STIMULUS_SIGHT`, `_SOUND` or `_DAMAGE`.
  uint32_t kind;
  // The character or noise source behind it, or `EKT_NO_ID`.
  uint32_t source_id;
  // Where it came from.
  float pos[3];
  // How strong, 0 to 1.
  float strength;
  // Pulses since (0 = this pulse).
  uint32_t age_pulses;
  // Written as 0.
  uint32_t reserved[1];
} EktStimulus;

// One NPC's routine state (brain format 17: needs and orders), kept by the
// game beside the NPC's decision and passed to
// `ekt_thinker_think_routine` every pulse; the call updates it in place.
// Start a fresh NPC from `ekt_routine_row_default` (needs 0, no groups)
// and set its groups. 80 bytes.
typedef struct EktRoutineRow {
  // In/out: need values in `[0, 1]` (0 = satisfied, 1 = desperate), by
  // need id (`EKT_NAME_NEED`). Each decided pulse a need rises by its
  // `decay` and falls by the chosen verb's `satisfied_by` amount. Slots
  // past the brain's needs pass through unchanged.
  float needs[EKT_MAX_NEEDS];
  // In: the group whose orders this NPC follows, or `EKT_NO_ID`.
  uint32_t group_id;
  // In: the group this NPC's `issue` lines post to, or `EKT_NO_ID`.
  uint32_t lead_group_id;
  // Out: the schedule block the row was decided in (`EKT_NAME_BLOCK`),
  // or `EKT_NO_ID`.
  uint32_t block_id;
  // Out: the order active for this NPC this pulse (`ekt_order_code`),
  // or `EKT_NO_ORDER`.
  uint32_t order_code;
  // Out: the `npc_id` that issued it, or `EKT_NO_ID`.
  uint32_t order_issuer;
  // Out: 1 when the brain's `ignore_orders` held, so the order's `legal`
  // list did not bind (its other verbs paid the cost instead).
  uint32_t order_ignored;
  // Out: the order this NPC posted this pulse, or `EKT_NO_ORDER`.
  uint32_t issued_code;
  // Reserved for fields added later. Must be 0: a row with a non-zero
  // word fails (it keeps its decision and its state).
  uint32_t reserved[5];
} EktRoutineRow;

// One group's order on an `EktOrderBoard`. 32 bytes.
typedef struct EktOrderSlot {
  // `ekt_order_code` of the order, or `EKT_NO_ORDER` for an empty slot.
  uint32_t order_code;
  // Its priority (`issue ... priority <n>`).
  uint32_t priority;
  // The `npc_id` that issued it.
  uint32_t issuer;
  // Reserved, 0.
  uint32_t reserved;
  // The pulse it was issued in.
  uint64_t issued_pulse;
  // The last pulse it is active in (`issued_pulse + expires`).
  uint64_t expires_pulse;
} EktOrderSlot;

// `EktAllocator::malloc_fn`: return `size` bytes (never 0) aligned to
// `align` (a power of two, possibly above 16), or NULL when out of memory
// (the library then aborts the process: Rust's allocation-failure path).
typedef void *(*EktMallocFn)(size_t size, size_t align, void *user);

// `EktAllocator::realloc_fn`: grow or shrink the block at `ptr` (from this
// allocator, `old_size` bytes, `align`) to `size` bytes with the same
// alignment, keeping the first `min(old_size, size)` bytes; NULL when out
// of memory (the old block is then untouched).
typedef void *(*EktReallocFn)(void *ptr, size_t old_size, size_t size, size_t align, void *user);

// `EktAllocator::free_fn`: release the block at `ptr` (never NULL), which
// this allocator returned with this `size` and `align`.
typedef void (*EktFreeFn)(void *ptr, size_t size, size_t align, void *user);

// The game's allocator (`ekt_set_allocator`). Every heap allocation of the
// library goes through it, from any thread the library runs on (the
// caller's, and the thinker's own workers when `threads > 1`), so the
// callbacks must be thread-safe. Sizes and alignments are passed back on
// `realloc_fn` and `free_fn`, so a sized allocator needs no header.
//
// Stability: declared in `ekt_experimental.h`, but this struct's layout
// will not change in any 1.x release (a change would be a 2.0), like the
// core.
typedef struct EktAllocator {
  // Required. (The fields are `*_fn`: a game's `#define malloc ...` cannot
  // reach them.)
  EktMallocFn malloc_fn;
  // Optional: NULL means `malloc_fn` a new block, copy, `free_fn` the old
  // one.
  EktReallocFn realloc_fn;
  // Required.
  EktFreeFn free_fn;
  // Passed to every callback as `user`.
  void *user;
  // Reserved for fields added after the ABI freeze. Must be 0.
  uint64_t reserved_tail[4];
} EktAllocator;

// The library's heap use (`ekt_memory_stats`), counted at the allocator
// whether or not the game's allocator is installed. Covers every Rust
// allocation of the library; not the game's own memory, and not GPU memory
// a driver allocates.
//
// Stability: declared in `ekt_experimental.h`, but this struct's layout
// will not change in any 1.x release (a change would be a 2.0), like the
// core.
typedef struct EktMemoryStats {
  // Bytes currently allocated.
  uint64_t bytes_live;
  // Most bytes allocated at once since the process started.
  uint64_t bytes_peak;
  // Allocations so far (every new block, plus every resize).
  uint64_t allocations;
  // Frees so far.
  uint64_t frees;
  // 1 when the game's allocator (`ekt_set_allocator`) is in use, else 0.
  uint32_t custom_allocator;
  // Written as 0.
  uint32_t reserved;
  // Reserved for fields added after the ABI freeze; written as 0.
  uint64_t reserved_tail[4];
} EktMemoryStats;

// The game's log sink: `level` is one of `EKT_LOG_ERROR` ...
// `EKT_LOG_TRACE`, `msg` a NUL-terminated UTF-8 line (no trailing newline)
// valid only during the call, `user` the pointer given to
// `ekt_set_log_callback`. Called on whatever thread logs, possibly several
// at once. It must not call back into ekt.
typedef void (*EktLogFn)(uint32_t level, const char *msg, void *user);

// The game's clock: monotonic nanoseconds (any epoch), `user` the pointer
// given to `ekt_set_clock`. Called on the thread that runs a think call, at
// its start and end (and per chunk of a budgeted call).
typedef uint64_t (*EktClockFn)(void *user);

// Settings for `ekt_remote_create`. Fill with `ekt_remote_options_default`.
typedef struct EktRemoteOptions {
  // Ring of the host's engine.
  struct EktRingConfig ring;
  // Engine options of the host's engine.
  struct EktEngineOptions engine;
  // Shared tensor region in bytes: inputs plus outputs of the largest
  // plan (rounded up to 4 KiB). Fixed for the handle's lifetime.
  uint64_t data_bytes;
  // GPU budget of each host tick, ns.
  uint64_t tick_budget_ns;
  // Max wait for the host to start and create its engine, ns.
  uint64_t startup_timeout_ns;
  // Max wait for plan creation/destruction, ns.
  uint64_t request_timeout_ns;
  // A host whose heartbeat stops for this long is declared lost and
  // killed, ns.
  uint64_t heartbeat_timeout_ns;
  // NUL-terminated path of the `ekt-host` executable, or NULL for
  // `ekt-host` next to the executable or in its parent directory. A debug
  // build of the library looks at `$EKT_HOST_PATH` first; a release build
  // ignores it (unless built with the `host-path-env` feature), so the
  // environment cannot choose the executable a shipped game starts.
  const char *host_path;
  // `EKT_REMOTE_GPU_REQUIRED` (0, the default: no adapter fails
  // `ekt_remote_create` with `EKT_STATUS_NO_ADAPTER`),
  // `EKT_REMOTE_GPU_OPTIONAL` (1: use the GPU if there is one) or
  // `EKT_REMOTE_GPU_OFF` (2: never touch it). Without a GPU the helper
  // serves the CPU thinker, life, hot-swap and the budget filler; plans,
  // jobs and GPU brains answer `EKT_STATUS_NO_ADAPTER`;
  // `ekt_remote_has_gpu` says which.
  uint32_t gpu_mode;
  // Reserved for fields added after the ABI freeze. Must be 0
  // (`ekt_remote_options_default` gives 0).
  uint64_t reserved_tail[4];
} EktRemoteOptions;

// What a sync log holds and has dropped (`ekt_sync_stats`).
typedef struct EktSyncStats {
  // Ticks begun since the log was opened or cleared.
  uint64_t ticks_begun;
  // Ended ticks in storage now (what a file written now holds).
  uint64_t ticks_stored;
  // Ticks begun but not in storage: evicted by the ring, or not stored
  // once a log without a ring was full.
  uint64_t ticks_dropped;
  // Ticks stored whose records did not fit (their hashes are complete).
  uint64_t ticks_truncated;
  // Bytes of storage in use.
  uint64_t bytes_used;
  // Bytes of storage (`capacity_bytes` of `ekt_sync_open`).
  uint64_t capacity_bytes;
  // Channels known (recorded or named).
  uint32_t channels;
  // 1 while a tick is open.
  uint32_t tick_open;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint64_t reserved_tail[4];
} EktSyncStats;

// Where two `.ekitsync` files first part ways (`ekt_sync_first_divergence`).
// Sides are A (the first file) and B.
typedef struct EktSyncDivergence {
  // `EKT_SYNC_SAME`, `EKT_SYNC_DIVERGED` or `EKT_SYNC_NO_OVERLAP`.
  uint32_t found;
  // What differs first on the channel: `EKT_SYNC_WHAT_*`.
  uint32_t what;
  // The first common tick whose hash differs.
  uint64_t tick;
  // The channel it differs on (of several, the one whose first differing
  // record came earliest in A's record order; else the lowest id).
  uint32_t channel_id;
  // The first differing record's index among the channel's records that
  // tick, or `EKT_NO_ID`.
  uint32_t record_index;
  // That record's entity in A, or `EKT_SYNC_NO_ENTITY` when A has no such
  // record.
  uint64_t entity_a;
  // That record's entity in B, or `EKT_SYNC_NO_ENTITY`.
  uint64_t entity_b;
  // That record's kind in A (0 bytes, 1 u32, 2 u64, 3 i32, 4 i64, 5 f32,
  // 6 f64, 7 decision, 8 AI hash), or `EKT_NO_ID`.
  uint32_t kind_a;
  // That record's kind in B, or `EKT_NO_ID`.
  uint32_t kind_b;
  // The first differing byte within the record's data, or `EKT_NO_ID`.
  uint32_t byte_offset;
  // The element that byte is in (typed records), or `EKT_NO_ID`.
  uint32_t element_index;
  // That element's bits in A, zero-extended (a u32 or u64 element, a
  // float's bits, a decision's 4-byte field, a byte); 0 when unknown.
  uint64_t bits_a;
  // That element's bits in B.
  uint64_t bits_b;
  // Records on the channel that tick, in A.
  uint32_t count_a;
  // Records on the channel that tick, in B.
  uint32_t count_b;
  // Ticks in both files.
  uint64_t common_ticks;
  // Common ticks before the divergent one (all of them when they agree).
  uint64_t ticks_agreeing;
  // Ticks only in A.
  uint64_t only_a;
  // Ticks only in B.
  uint64_t only_b;
  // Channels that differ in the divergent tick.
  uint32_t channels_differing;
  // Reserved, `0`.
  uint32_t reserved;
  // Reserved for fields added after the ABI freeze; always written as 0.
  uint64_t reserved_tail[4];
} EktSyncDivergence;

// Caller buffers `ekt_census_generate` fills. Every pointer may be NULL
// (that output is skipped). The call checks every capacity before it
// writes anything: all or nothing.
typedef struct EktCensusBuffers {
  // `[row_capacity]`: each NPC's id (`ids from` + row).
  uint32_t *npc_ids;
  // `[row_capacity]`: each NPC's style: the brain's style id when a
  // brain is given, else the census style index (`EKT_CENSUS_NAME_STYLE`).
  uint32_t *style_ids;
  // `[row_capacity]`: each NPC's archetype index (0 = `base`).
  uint32_t *archetype_ids;
  // `[row_capacity * param_stride]`: row `i`'s param `j` at
  // `i * param_stride + j`, in census param order; floats past
  // `param_count` in a row are left untouched.
  float *params;
  // `[param_count]`: the brain feature id of each param, or `EKT_NO_ID`
  // (no brain given, or the brain has no such feature).
  uint32_t *param_feature_ids;
  // `[names_capacity]` bytes: every NPC's name, NUL-terminated, one
  // after the other in row order (`EktCensusInfo::names_bytes` in all).
  char *names;
  // Bytes `names` holds.
  size_t names_capacity;
  // Rows `npc_ids`, `style_ids`, `archetype_ids` and `params` hold.
  uint32_t row_capacity;
  // Floats per row of `params` (`>= param_count`).
  uint32_t param_stride;
  // Reserved for fields added after the ABI freeze. Must be 0.
  uint64_t reserved_tail[4];
} EktCensusBuffers;

// What `ekt_census_generate` generated (written even when a buffer is too
// small, so one call with `buffers == NULL` sizes everything).
typedef struct EktCensusInfo {
  // NPCs.
  uint32_t population;
  // Parameters per NPC.
  uint32_t param_count;
  // Census styles (the default style included).
  uint32_t style_count;
  // Archetypes (`base` included).
  uint32_t archetype_count;
  // The seed used.
  uint64_t seed;
  // FNV-1a digest of the population (`docs/census.md`): equal digests,
  // the same population bit for bit.
  uint64_t digest;
  // Bytes every name takes in `EktCensusBuffers::names`, NULs included.
  uint64_t names_bytes;
  // `style` lines that could not take their whole share (too few NPCs
  // met their conditions).
  uint32_t unfilled_rules;
  // NPCs those lines are short by, in all.
  uint32_t unfilled_npcs;
  // Reserved for fields added after the ABI freeze; written as 0.
  uint32_t reserved_tail[8];
} EktCensusInfo;

// One recorded call, as `ekt_replay_reader_next` hands it back. The caller
// owns the struct and sets `struct_size` to `sizeof(EktReplayCall)`; the
// arrays it points at are owned by the reader and valid until the next
// call on that reader (`ekt_replay_reader_next` or `_destroy`): that is the
// only promise (today they last until `_destroy`; do not rely on it, a
// later reader may stream). An array of length 0 is NULL.
//
// Layout: the platform's C layout, as for every struct of this header. On
// 64-bit targets the header checks every offset (`EKT_LAYOUT64`); with
// 32-bit pointers the fields from `inputs` on sit at other offsets (no pads
// are added, unlike `EktThinkArgs`) and the compiler and the library agree
// on them; do not copy the struct between programs of different pointer
// widths.
typedef struct EktReplayCall {
  // In: `sizeof(EktReplayCall)` as the caller was compiled. Out: the
  // size the library wrote (a later version may write more, never less).
  uint32_t struct_size;
  // The call's place among the file's calls, oldest first, from 0.
  uint32_t index;
  // What the record holds: `EKT_REPLAY_RECORD_*` bits.
  uint32_t flags;
  // The bits of `flags` this version does not hand back (outcomes,
  // modes, life, squad, routine, perception, fixed-point integers): 0
  // when nothing of the record was left out.
  uint32_t left_out;
  // Rows of the call: the length of `npcs`, `before`, `after`,
  // `candidate_runs` and `chosen`.
  uint32_t rows;
  // Raw fields per row (the adapter's field count).
  uint32_t row_stride;
  // Length of `inputs`; usually `rows * row_stride`.
  uint32_t input_len;
  // How the call was given its rows: `EKT_INPUT_*`. `inputs` holds
  // fixed-point rows as the engine converted them to `float`.
  uint32_t input_format;
  // Length of `candidate_list` (0 without `EKT_REPLAY_RECORD_CANDIDATES`).
  uint32_t candidate_count;
  // Written as 0.
  uint32_t reserved;
  // The call's `state_version`.
  uint64_t state_version;
  // The input values, row after row (`input_len`).
  const float *inputs;
  // One per row, as the call's `npcs`.
  const struct EktNpcCandidates *npcs;
  // Each row's run of `candidate_list`, or NULL when the call scored no
  // candidates.
  const struct EktCandidateRun *candidate_runs;
  // The candidate list (`candidate_count`), or NULL.
  const struct EktCandidate *candidate_list;
  // Each row's chosen index in its run (`EKT_NO_ID`: none), or NULL when
  // they were not recorded.
  const uint32_t *chosen;
  // The decisions the call started from, one per row.
  const struct EktDecision *before;
  // The decisions it produced, one per row.
  const struct EktDecision *after;
  // The call's report as recorded (`measured_cpu_ns` is 0 in recordings
  // made after 1.0.0-rc.1; `used_threads`, `think_options` and
  // `rows_nonfinite` are not recorded and read 0).
  struct EktThinkReport report;
  // Written as 0.
  uint32_t reserved_tail[4];
} EktReplayCall;

#ifdef __cplusplus
extern "C" {
#endif // __cplusplus

// Fill `out` with the default ring configuration.
//
// # Safety
// `out` must be NULL or valid for a write of `EktRingConfig`.
enum EktStatus ekt_ring_config_default(struct EktRingConfig *out);

// Write the default `EktEngineOptions` (no GPU timing, the device's binding
// limit, reserved words 0) to `*out`.
//
// # Safety
// `out` must be valid for a write (NULL rejected).
enum EktStatus ekt_engine_options_default(struct EktEngineOptions *out);

// Create a headless GPU engine. All GPU memory (the fixed ring) is allocated
// here. `config` may be NULL for the `ekt_ring_config_default` ring and
// `options` NULL for `ekt_engine_options_default`. With `gpu_timing` set, the
// device is created with timestamp queries when the adapter has them;
// otherwise timing is off. On success `*out` receives the handle; on failure
// `*out` is set to NULL.
//
// # Safety
// `config` and `options` must be NULL or point to valid structs; `out` must
// be valid for a pointer write.
enum EktStatus ekt_engine_create(const struct EktRingConfig *config,
                                 const struct EktEngineOptions *options,
                                 struct EktEngine **out);

// Destroy an engine. NULL is a no-op.
//
// # Safety
// `engine` must be NULL or a live handle from `ekt_engine_create` that is not
// used again afterwards.
void ekt_engine_destroy(struct EktEngine *engine);

// Number of GPU buffers the engine has ever created. It is fixed after
// `ekt_engine_create`; it never grows while running plans.
//
// # Safety
// `engine` must be a live handle; `out` must be valid for a write.
enum EktStatus ekt_engine_buffer_creations(const struct EktEngine *engine, uint64_t *out);

// Create an empty graph.
//
// # Safety
// `out` must be valid for a pointer write.
enum EktStatus ekt_graph_create(struct EktGraph **out);

// Destroy a graph. NULL is a no-op.
//
// # Safety
// `graph` must be NULL or a live handle from `ekt_graph_create` that is not
// used again afterwards.
void ekt_graph_destroy(struct EktGraph *graph);

// Declare an input of the given shape (`rank` in 1..=4). Writes the value id
// to `*out_value`.
//
// # Safety
// `graph` must be a live handle, `dims` valid for `rank` reads, `out_value`
// valid for a write.
enum EktStatus ekt_graph_input(struct EktGraph *graph,
                               const uint32_t *dims,
                               size_t rank,
                               uint32_t *out_value);

// Append `op(a, b)` and write the result value id to `*out_value`.
// `op` is a `EktOp` passed as an integer so that out-of-range values from C
// are rejected instead of being undefined behaviour.
//
// # Safety
// `graph` must be a live handle and `out_value` valid for a write.
enum EktStatus ekt_graph_op(struct EktGraph *graph,
                            uint32_t op,
                            uint32_t a,
                            uint32_t b,
                            uint32_t *out_value);

// Append the one-operand op `op(a)` (`EKT_OP_RELU`, `EKT_OP_SOFTMAX`,
// `EKT_OP_SUM_LAST`, `EKT_OP_MAX_LAST`, `EKT_OP_SUM_ALL`, `EKT_OP_MAX_ALL`)
// and write the result value id to `*out_value`. Two-operand codes and
// unknown codes return `EKT_STATUS_INVALID_ARGUMENT`.
//
// # Safety
// `graph` must be a live handle and `out_value` valid for a write.
enum EktStatus ekt_graph_unary(struct EktGraph *graph,
                               uint32_t op,
                               uint32_t a,
                               uint32_t *out_value);

// Mark a value as an output (outputs are bound in marking order).
//
// # Safety
// `graph` must be a live handle.
enum EktStatus ekt_graph_mark_output(struct EktGraph *graph, uint32_t value);

// Compile `graph` (tiled matmul) into a plan, the same rule as
// `ekt_remote_plan_create`:
// * `slice` NULL and `cap_ns` 0: one dispatch per op (fastest whole-frame
//   runs with `ekt_plan_run` / `ekt_plan_submit`);
// * `slice` set and `cap_ns` 0: every op cut into small dispatches (see
//   `EktSliceOptions`) under the default per-dispatch cap
//   `EKT_DEFAULT_DISPATCH_CAP_NS`, so `ekt_engine_tick` can spread it over
//   frames;
// * `cap_ns` > 0: no single dispatch is *estimated* to run longer than
//   `cap_ns` of GPU time, also applying the work caps of `slice` if set.
//
// Element-wise ops are chunked; matmuls are split by rows, then columns,
// then K (partial sums accumulated in the output); a tiled matmul whose
// smallest block cannot fit uses the naive kernel. Every plan works with
// every execution path (`ekt_plan_run`, `ekt_plan_submit`,
// `ekt_plan_submit_budgeted`). Results are bit-identical to the one-dispatch
// plan unless a matmul is split along K (then equal to rounding).
//
// Estimates use the engine's conservative cost model at creation time.
// This bounds estimates, it does not preempt the GPU (see the crate notes
// on the dispatch cap). Errors: `EKT_STATUS_INVALID_ARGUMENT` if `cap_ns`
// is above `EKT_MAX_DISPATCH_CAP_NS`; `EKT_STATUS_CAPACITY_EXCEEDED` if an
// op cannot be split under the cap (or would need more than
// `max_dispatches` dispatches).
//
// # Safety
// `engine` and `graph` must be live handles; `slice` NULL or valid; `out`
// valid for a pointer write.
enum EktStatus ekt_plan_create(const struct EktEngine *engine,
                               const struct EktGraph *graph,
                               const struct EktSliceOptions *slice,
                               uint64_t cap_ns,
                               struct EktPlan **out);

// Fill `out` with the default slice options (65536 elements per
// element-wise dispatch, 2^20 multiply-adds per matmul dispatch).
//
// # Safety
// `out` must be NULL or valid for a write of `EktSliceOptions`.
enum EktStatus ekt_slice_options_default(struct EktSliceOptions *out);

// Set `*out_within` to 1 if every dispatch of `plan` is still estimated to
// fit the cap it was created under (always 1 for uncapped plans), else 0:
// after the watchdog saw an overrun, re-create the plan outside the frame
// loop to get finer dispatches. Does not allocate.
//
// # Safety
// `engine` and `plan` must be live handles; `out_within` valid for a write.
enum EktStatus ekt_plan_within_cap(const struct EktEngine *engine,
                                   const struct EktPlan *plan,
                                   uint32_t *out_within);

// Dispatch-cap watchdog counters: dispatches of capped plans whose measured
// (attributed) GPU time exceeded their plan's cap, and the longest such
// dispatch time seen (`EKT_NO_GPU_TIME` if none was measured). Covers tick
// slices and timed frames of capped plans; needs GPU timing. Either output
// may be NULL. Does not allocate.
//
// # Safety
// `engine` must be a live handle; outputs NULL or valid for a write.
enum EktStatus ekt_engine_cap_stats(const struct EktEngine *engine,
                                    uint64_t *out_overruns,
                                    uint64_t *out_worst_dispatch_ns);

// Destroy a plan. NULL is a no-op.
//
// # Safety
// `plan` must be NULL or a live handle from `ekt_plan_create` that is not
// used again afterwards.
void ekt_plan_destroy(struct EktPlan *plan);

// Upload `inputs`, run the plan on the GPU and read results into `outputs`.
// Inputs/outputs are bound positionally to the graph's inputs / marked
// outputs and each `len` must equal the value's element count. Output views
// must not overlap each other or any input view. At most `EKT_MAX_BINDINGS`
// of each. Performs no heap allocation and creates no GPU resources.
// Returns `EKT_STATUS_BUSY` (nothing run) if the ring slot it needs is owned
// by an unread async ticket from `ekt_plan_submit`.
//
// # Safety
// `engine`/`plan` must be live handles. `inputs` must be valid for
// `n_inputs` reads and `outputs` for `n_outputs` reads (either may be NULL
// when its count is 0). Every view's `data` must be valid for `len` floats
// (reads for inputs, writes for outputs), suitably aligned, and not mutated
// by other threads during the call.
enum EktStatus ekt_plan_run(struct EktEngine *engine,
                            const struct EktPlan *plan,
                            const struct EktTensorView *inputs,
                            size_t n_inputs,
                            const struct EktTensorViewMut *outputs,
                            size_t n_outputs);

// Submit one frame without waiting for any earlier frame. Inputs are copied
// into the GPU ring before this returns, so the caller may reuse them
// immediately. On success `*out_ticket` identifies the frame; on any failure
// it is zeroed (an all-zero ticket is never valid).
//
// Returns `EKT_STATUS_BUSY` without submitting when the next ring slot is
// still owned by an unread ticket (with the default 2-slot ring: when two
// frames are already outstanding), or by a released ticket whose GPU work has
// not finished. Performs no heap allocation for the ticket and creates no
// GPU resources. Not thread-safe: serialise all calls on one engine.
//
// # Safety
// `engine`/`plan` must be live handles; `inputs` must be valid for `n_inputs`
// reads (NULL allowed when 0) and each view's `data` valid for `len` float
// reads; `out_ticket` must be valid for a write.
enum EktStatus ekt_plan_submit(struct EktEngine *engine,
                               const struct EktPlan *plan,
                               const struct EktTensorView *inputs,
                               size_t n_inputs,
                               struct EktTicket *out_ticket);

// Non-blocking check: `*out_ready` is set to 1 if the frame's results can be
// read now, 0 otherwise. Drives the device with a non-blocking poll.
// Not thread-safe: serialise all calls on one engine.
//
// # Safety
// `engine` must be a live handle; `out_ready` valid for a write.
enum EktStatus ekt_ticket_poll(struct EktEngine *engine,
                               struct EktTicket ticket,
                               uint32_t *out_ready);

// Block until the frame is readable or `timeout_ns` nanoseconds pass
// (`EKT_WAIT_INFINITE` = no limit). `*out_ready` is 1 if ready, 0 on
// timeout (a timeout is not an error). `out_ready` may be NULL.
// Not thread-safe: serialise all calls on one engine.
//
// # Safety
// `engine` must be a live handle; `out_ready` NULL or valid for a write.
enum EktStatus ekt_ticket_wait(struct EktEngine *engine,
                               struct EktTicket ticket,
                               uint64_t timeout_ns,
                               uint32_t *out_ready);

// Copy a finished frame's outputs into `outputs` and free its ring slot.
// Outputs are bound positionally like `ekt_plan_run` and must not overlap
// each other; `plan` must be the plan the frame was submitted with.
//
// Returns `EKT_STATUS_NOT_READY` if the GPU has not finished (ticket stays
// valid), a shape/argument error if the views are wrong (ticket stays
// valid), and `EKT_STATUS_INVALID_TICKET` for a stale, foreign, released or
// already-read ticket. On success the ticket is consumed.
// Performs no heap allocation. Not thread-safe: serialise all calls on one
// engine.
//
// # Safety
// `engine`/`plan` must be live handles; `outputs` valid for `n_outputs`
// reads (NULL allowed when 0) and each view's `data` valid for `len` float
// writes.
enum EktStatus ekt_ticket_read(struct EktEngine *engine,
                               const struct EktPlan *plan,
                               struct EktTicket ticket,
                               const struct EktTensorViewMut *outputs,
                               size_t n_outputs);

// Discard a frame without reading it. Its ring slot is reused once the GPU
// has finished it. The ticket is consumed. Not thread-safe: serialise all
// calls on one engine.
//
// # Safety
// `engine` must be a live handle.
enum EktStatus ekt_ticket_release(struct EktEngine *engine, struct EktTicket ticket);

// Start a budgeted job: inputs are copied into a ring slot now (the caller
// may reuse them immediately), but no compute is submitted until
// `ekt_engine_tick`. `*out_ticket` is a normal async ticket: poll/wait
// report 0 and read returns `EKT_STATUS_NOT_READY` until the GPU has run
// every dispatch; then read it with `ekt_ticket_read` (or release it).
// The job's ring slot stays reserved until then: other frames use the
// remaining slots and get `EKT_STATUS_BUSY` only if none is usable.
// Returns `EKT_STATUS_BUSY` (nothing submitted, ticket zeroed) if no slot
// is free. Not thread-safe: serialise all calls on one engine.
//
// # Safety
// Same as `ekt_plan_submit`.
enum EktStatus ekt_plan_submit_budgeted(struct EktEngine *engine,
                                        const struct EktPlan *plan,
                                        const struct EktTensorView *inputs,
                                        size_t n_inputs,
                                        struct EktTicket *out_ticket);

// Call once per game frame. Never blocks on the GPU. If the previous slice
// is still running, only polls (`waiting_for_gpu = 1`). Otherwise submits
// the oldest budgeted job's next dispatches, as many as the cost model
// estimates fit in `budget_ns` of GPU time (at least one, since a dispatch
// cannot be split), as one compute pass. With no job pending it does
// nothing. `out_report` may be NULL. Creates no GPU resources. Not
// thread-safe: serialise all calls on one engine.
//
// # Safety
// `engine` must be a live handle; `out_report` NULL or valid for a write.
enum EktStatus ekt_engine_tick(struct EktEngine *engine,
                               uint64_t budget_ns,
                               struct EktTickReport *out_report);

// Query a brain's dimensions and supervisor settings. Any output pointer may
// be NULL if the caller does not need that field.
//
// # Safety
// `brain` must be a live handle; any non-NULL output pointer must be valid
// for a write.
enum EktStatus ekt_brain_info(const struct EktBrain *brain,
                              uint32_t *out_feature_count,
                              uint32_t *out_action_count,
                              uint32_t *out_style_count,
                              uint32_t *out_safe_action_id,
                              float *out_confidence_threshold);

// Compute the maximum NPC batch size (`batch_rows`) that fits inside `ring`
// (or the `ekt_ring_config_default` ring when `ring` is NULL) without resizing the ring.
// Writes the result to `*out_max_batch`.
//
// # Safety
// `brain` must be a live handle; `ring` NULL or valid for a read;
// `out_max_batch` valid for a write.
enum EktStatus ekt_brain_max_batch(const struct EktBrain *brain,
                                   const struct EktRingConfig *ring,
                                   uint32_t *out_max_batch);

// Build the batched compute graph for `batch_rows` NPC rows (`>= 1`) and write
// the new `EktGraph` handle to `*out_graph` (destroy with `ekt_graph_destroy`).
// The resulting graph can be compiled with `ekt_plan_create` or
// `ekt_remote_plan_create`.
//
// # Safety
// `brain` must be a live handle; `out_graph` valid for a pointer write.
enum EktStatus ekt_brain_build_graph(const struct EktBrain *brain,
                                     uint32_t batch_rows,
                                     struct EktGraph **out_graph);

// Populate `out_views` with `[features, mask, W_0, b_0, ..., W_{L-1}, b_{L-1}]`
// for a batch of `batch_rows` NPC rows without heap allocation, and write the
// number of populated views to `*out_n_views`. The weight views borrow
// directly from `brain`, so `brain` must outlive the `ekt_plan_run` /
// `ekt_plan_submit*` / `ekt_remote_submit` call that consumes `out_views`.
//
// # Safety
// `brain` must be a live handle; `features.data` and `mask.data` valid for
// their `len` float reads; `out_views` valid for `max_views` writes;
// `out_n_views` valid for a write.
enum EktStatus ekt_brain_bind_inputs(const struct EktBrain *brain,
                                     uint32_t batch_rows,
                                     struct EktTensorView features,
                                     struct EktTensorView mask,
                                     struct EktTensorView *out_views,
                                     size_t max_views,
                                     size_t *out_n_views);

// `ekt_brain_bind_inputs` with playstyle `style`'s weight slice (step 7):
// the same graph scores a batch of rows that share one style with that
// style's weights. Group the rows by style (the brain's `interrupt_style`
// for rows whose interrupt flag is up) and run one pass per group.
// `EKT_STATUS_INVALID_ARGUMENT` for a style the brain lacks.
//
// # Safety
// As `ekt_brain_bind_inputs`.
enum EktStatus ekt_brain_bind_inputs_styled(const struct EktBrain *brain,
                                            uint32_t style,
                                            uint32_t batch_rows,
                                            struct EktTensorView features,
                                            struct EktTensorView mask,
                                            struct EktTensorView *out_views,
                                            size_t max_views,
                                            size_t *out_n_views);

// Apply the action mask and confidence-threshold supervisor to `scores`
// (`[batch_rows, action_count]`), writing one winning action ID per row into
// `out_actions` (`n_actions_out == batch_rows`). Masked-out actions
// (`mask <= 0.0`) have their score zeroed in `scores` and never win.
//
// # Safety
// `brain` must be a live handle; `mask.data` valid for `mask.len` float reads;
// `scores.data` valid for `scores.len` float reads and writes; `out_actions`
// valid for `n_actions_out` `u32` writes and must not overlap `scores`.
enum EktStatus ekt_brain_select_actions(const struct EktBrain *brain,
                                        uint32_t batch_rows,
                                        struct EktTensorView mask,
                                        struct EktTensorViewMut scores,
                                        uint32_t *out_actions,
                                        size_t n_actions_out);

// Check a brain file on disk without replacing any live state. On failure,
// `ekt_last_error_message` holds the plain validation error.
//
// # Safety
// `path` must be a valid NUL-terminated string.
enum EktStatus ekt_brain_check_file(const char *path);

// Look up an event id (`0..event count`) by its NUL-terminated `name`
// (`events = ...` in the brain file). Push that id with
// `ekt_life_push_event`; the brain's `remember` lines read it. Returns
// `EKT_STATUS_INVALID_ARGUMENT` if `brain` declares no such event.
//
// # Safety
// `brain` must be a live handle; `name` a valid NUL-terminated string;
// `out_event_id` valid for a write.
enum EktStatus ekt_brain_event_id(const struct EktBrain *brain,
                                  const char *name,
                                  uint32_t *out_event_id);

// Look up a playstyle id (`0..style_count`) by its NUL-terminated `name`
// (`styles = ...` in the brain file; a brain without that line has one
// style, `default`). Returns `EKT_STATUS_INVALID_ARGUMENT` if `name` is not
// a style in `brain`. Put the id in `EktNpcCandidates::style_id`.
//
// # Safety
// `brain` must be a live handle; `name` a valid NUL-terminated string;
// `out_style_id` valid for a write.
enum EktStatus ekt_brain_style_id(const struct EktBrain *brain,
                                  const char *name,
                                  uint32_t *out_style_id);

// Look up the feature ID (`0..feature_count`) by its NUL-terminated `name`
// from the loaded brain file. Returns `EKT_STATUS_INVALID_ARGUMENT` if `name`
// is not a feature in `brain`.
//
// # Safety
// `brain` must be a live handle; `name` a valid NUL-terminated string;
// `out_feature_id` valid for a write.
enum EktStatus ekt_brain_feature_id(const struct EktBrain *brain,
                                    const char *name,
                                    uint32_t *out_feature_id);

// Look up a per-target feature index (`0..target_feature_count`, the `k` in
// `target_features[t * EKT_MAX_TARGET_FEATURES + k]`) by its NUL-terminated
// `name` from the brain's `target_features = ...` line.
// `EKT_STATUS_INVALID_ARGUMENT` if `name` is not one.
//
// # Safety
// `brain` must be a live handle; `name` a valid NUL-terminated string;
// `out_index` valid for a write.
enum EktStatus ekt_brain_target_feature_id(const struct EktBrain *brain,
                                           const char *name,
                                           uint32_t *out_index);

// Copy the NUL-terminated name of `feature_id` (`0..feature_count`) into
// `buf` (up to `buf_len` bytes, always NUL-terminated when `buf_len > 0`).
// If `out_len` is non-NULL, writes the full name length in bytes (excluding NUL).
//
// # Safety
// `brain` must be a live handle; `buf` valid for `buf_len` writes (NULL allowed
// when `buf_len == 0`); `out_len` NULL or valid for a write.
enum EktStatus ekt_brain_feature_name(const struct EktBrain *brain,
                                      uint32_t feature_id,
                                      char *buf,
                                      size_t buf_len,
                                      size_t *out_len);

// The brain hash (EKIT-BRAINHASH v1, `spec/brain-v1.md`): SHA-256 of the
// brain's canonical binary form, 32 bytes into `out_hash`. Comments, blank
// lines, spacing and where lines are do not change it; anything that can
// change a decision does (a weight, a curve, the order of `consider` lines
// or of curve columns, a name). Compare it between machines or against
// the hash a replay was recorded with. `out_hash` is zeroed on failure.
//
// # Safety
// `brain` must be a live handle; `out_hash` valid for 32 writes.
enum EktStatus ekt_brain_hash(const struct EktBrain *brain, uint8_t *out_hash);

// Where rule `rule_id` is in the brain's source: `*out_file` (an index
// for `ekt_brain_name` with `EKT_NAME_SOURCE_FILE`) and `*out_span` (line
// and column, from 1). Rule ids come from `EktWhy` (`rule_id` of a verb,
// term or veto) or are built as `kind << 28 | a << 14 | b` from
// `EKT_RULE_*` (`EKT_RULE_STYLE` packs differently; `spec/brain-v1.md`,
// "Source map"). Ids are positional (action, column, curve or `consider`
// index): they survive edits to comments, blank lines and unrelated
// blocks, but an id is only valid together with the brain hash
// (`ekt_brain_hash`) of the brain that produced it. Resolving an id
// against a brain with another hash is unsupported: it may name another
// rule. A tool that stores ids (with a replay, a desync report) stores the
// hash too and compares it with `ekt_brain_hash` of `brain` before
// calling this. `EKT_STATUS_INVALID_ARGUMENT` when the brain has no such
// rule (or no source map); outputs are zeroed on failure. Allocates
// nothing.
//
// # Safety
// `brain` must be a live handle; `out_file` and `out_span` NULL or valid
// for a write.
enum EktStatus ekt_brain_rule_span(const struct EktBrain *brain,
                                   uint32_t rule_id,
                                   uint32_t *out_file,
                                   struct EktSourceSpan *out_span);

// Lint `brain`: lines that load fine but may not do what they look like
// (`remember` and `goal` lines a plain think call ignores, features and
// target features nothing weighs, events no `remember` line uses, verbs
// that can never be legal or never win under the declared `range` lines,
// curves outside those ranges, styles that change nothing, weights that
// saturate the softmax, twin verbs, idle `variety`; see
// `ekit_core::lint`). A message about a line starts with it (`line 12:`).
// Writes one `code: message` line per finding, each ending in `\n`, into
// `buf` (up to `buf_len` bytes, always NUL-terminated when `buf_len > 0`).
// `*out_len` (may be NULL) is the full text length in bytes (excluding
// NUL); `*out_count` (may be NULL) the number of findings, 0 for a clean
// brain. Call with `buf_len == 0` to size the buffer.
//
// # Safety
// `brain` must be a live handle; `buf` valid for `buf_len` writes (NULL allowed
// when `buf_len == 0`); `out_len` and `out_count` NULL or valid for a write.
enum EktStatus ekt_brain_lint(const struct EktBrain *brain,
                              char *buf,
                              size_t buf_len,
                              size_t *out_len,
                              uint32_t *out_count);

// Check an observation adapter file on disk against `brain` without replacing
// any live state.
//
// # Safety
// `path` must be a valid NUL-terminated string; `brain` a live handle.
enum EktStatus ekt_adapter_check_file(const char *path, const struct EktBrain *brain);

// Threads that decide each plain `ekt_think` call: 1 plus the worker
// threads.
//
// # Safety
// `thinker` must be a live handle; `out_threads` valid for a write.
enum EktStatus ekt_thinker_threads(const struct EktThinker *thinker, uint32_t *out_threads);

// The batch size from which `ekt_thinker_think_cpu` callers should send a
// batch to the GPU instead: `batch_rows >= cutoff`. `UINT32_MAX` (the
// default) means never. Set by `ekt_engine_measure_cutoff`, or by
// `ekt_thinker_set_gpu_cutoff_rows`. The thinker itself never submits GPU
// work; this is the measured advice.
//
// # Safety
// `thinker` must be a live handle; `out_rows` valid for a write.
enum EktStatus ekt_thinker_gpu_cutoff_rows(const struct EktThinker *thinker, uint32_t *out_rows);

// Set the GPU cutoff by hand (for example from a value a previous run of
// `ekt_engine_measure_cutoff` saved to disk). `UINT32_MAX` = never.
//
// # Safety
// `thinker` must be a live handle.
enum EktStatus ekt_thinker_set_gpu_cutoff_rows(struct EktThinker *thinker, uint32_t cutoff);

// Every verb's score for `row` of the most recent `ekt_thinker_think_cpu` /
// `ekt_thinker_think_budget` call on this thinker: the softmax probability of
// each brain action, `action_count` floats by action id, written to `out`
// (`max_out` must hold them all). The decision's `score` is the chosen
// verb's value divided by the sum over the legal verbs: this is what a trace
// viewer draws as score bars. `EKT_STATUS_INVALID_ARGUMENT` for a row the
// call did not score here: past the batch, a failed row or a row with no
// legal verb (both keep their decision), or any row of a thinker with more
// than one thread (inspect with a one-thread thinker). Writes `*out_count`
// (may be NULL).
//
// # Safety
// `thinker` must be a live handle; `out` valid for `max_out` writes;
// `out_count` NULL or valid for a write.
enum EktStatus ekt_thinker_row_scores(const struct EktThinker *thinker,
                                      uint32_t row,
                                      float *out,
                                      size_t max_out,
                                      size_t *out_count);

// Explain one NPC row: per verb, the bias, every feature or curve term
// (value x weight), the best target's term, the goal and memory terms (with
// `life`), the switch cost or keep bonus, the `consider` factor, any timing
// veto, the logit they add up to, and the engine's probability; plus the
// engine's decision and the supervisor's reason. This is the data a
// decision debugger draws. It runs the CPU thinker on this one row (on a
// copy of the life table: `life` is not changed); the terms add up to the
// logit within float rounding, the probability and the decision are the
// engine's own. One-layer (text) brains only. Debug and tools use: it
// allocates.
//
// `raw` holds the row's raw fields (`raw_len` = the adapter's field count)
// or, with `adapter` NULL, its features. `prev` is the row's live decision.
// `life` NULL skips goals and memory; otherwise `resident` and `pulse` are
// the row's. `verbs` takes the brain's action count, `terms` every non-zero
// term; with too little room the counts are still written to
// `out_report` and `EKT_STATUS_CAPACITY_EXCEEDED` is returned.
//
// # Safety
// `brain` live; `adapter` and `life` NULL or live; `raw` valid for
// `raw_len` floats; `cand` valid; `verbs` valid for `max_verbs` and
// `terms` for `max_terms` writes (either may be NULL with 0); `out_report`
// valid for a write.
enum EktStatus ekt_explain_row(const struct EktBrain *brain,
                               const struct EktAdapter *adapter,
                               const float *raw,
                               size_t raw_len,
                               const struct EktNpcCandidates *cand,
                               struct EktDecision prev,
                               const struct EktLife *life,
                               uint32_t resident,
                               uint64_t pulse,
                               struct EktExplainVerb *verbs,
                               size_t max_verbs,
                               struct EktExplainTerm *terms,
                               size_t max_terms,
                               struct EktExplainReport *out_report);

// Why a row is in its mode: the mode part of `ekt_explain_row` as plain
// lines (`mode searching: entered from suspicious by transition 5 ...`,
// then one line per transition out of the row's mode: fired, held by
// `min_stay`, waiting for its `after`, or which condition failed, with the
// values it read). Same arguments as `ekt_explain_row` (`prev` the row's
// live decision; no life table: modes do not read it). Writes the text
// into `buf` (up to `buf_len` bytes, always NUL-terminated when
// `buf_len > 0`); `*out_len` (may be NULL) is its full length. Empty for a
// brain without modes. Tools use: it allocates.
//
// # Safety
// As `ekt_explain_row`; `buf` valid for `buf_len` writes (NULL allowed
// when `buf_len == 0`); `out_len` NULL or valid for a write.
enum EktStatus ekt_explain_mode(const struct EktBrain *brain,
                                const struct EktAdapter *adapter,
                                const float *raw,
                                size_t raw_len,
                                const struct EktNpcCandidates *cand,
                                struct EktDecision prev,
                                char *buf,
                                size_t buf_len,
                                size_t *out_len);

// Why each target feature contributed what it did for one `(style, action, target)`
// (`ekt_explain_target`, experimental).
//
// Pass `query` with `struct_size = sizeof(EktExplainTarget)`, the target's
// `target_score`, its first 4 `target_features`, and `extra_count` /
// `extra_features` when the brain declares `5..=16` target features.
// `out_report->struct_size` must be `>= sizeof(EktExplainTargetReport)`.
// Under utility scoring, `target_score` plus `features[0..count].contribution`
// equals `out_report->target_term` (matching `EktWhyVerb::target_term`).
//
// # Safety
// `brain`, `query`, and `out_report` must be valid aligned pointers;
// `query->extra_features` NULL when `extra_count == 0` else valid for
// `extra_count` float reads.
enum EktStatus ekt_explain_target(const struct EktBrain *brain,
                                  const struct EktExplainTarget *query,
                                  struct EktExplainTargetReport *out_report);

// Every row's mode after the thinker's last decision call
// (`ekt_thinker_think_cpu`, `_life`, `_compact` or `_gpu`; threads
// included), in batch order: one `EktModeState` per row. Store each and
// send its `mode_id` and `mode_age_pulses` back in the NPC's next
// `EktNpcCandidates`, the way `last_verb_id` comes from the last decision.
// `*out_count` (may be NULL) is the number of rows; it is 0 after an
// `ekt_thinker_think_budget` frame (whose rows span several calls: decide
// a mode brain's rows with plain calls) or a call that failed. With
// `max_rows` smaller than that count nothing is copied and
// `EKT_STATUS_CAPACITY_EXCEEDED` is returned. All zero for a brain
// without modes. Allocates nothing.
//
// # Safety
// `thinker` must be a live handle; `out` valid for `max_rows` writes (NULL
// allowed when `max_rows == 0`); `out_count` NULL or valid for a write.
enum EktStatus ekt_thinker_modes(const struct EktThinker *thinker,
                                 struct EktModeState *out,
                                 uint32_t max_rows,
                                 uint32_t *out_count);

// Every row's `EktRowStatus` code after the thinker's last decision call
// (`ekt_thinker_think_cpu`, `_life`, `_compact` or `_gpu`; threads
// included), in batch order: one `uint32_t` per row. `*out_count` (may be
// NULL) is the number of rows; it is 0 after an `ekt_thinker_think_budget`
// frame or a call that failed before looking at rows. After a strict
// refusal it holds every row's checks. With `max_rows` smaller than that
// count nothing is copied and `EKT_STATUS_CAPACITY_EXCEEDED` is returned.
// Allocates nothing.
//
// # Safety
// `thinker` must be a live handle; `out` valid for `max_rows` writes (NULL
// allowed when `max_rows == 0`); `out_count` NULL or valid for a write.
enum EktStatus ekt_thinker_row_status(const struct EktThinker *thinker,
                                      uint32_t *out,
                                      uint32_t max_rows,
                                      uint32_t *out_count);

// The first bad row of the thinker's last decision call: a row whose
// status fails it (codes 1 to 5) or `EKT_ROW_STATUS_UNKNOWN_VERB`.
// `*out_row` is `EKT_NO_ID` and `*out_status` `EKT_ROW_STATUS_OK` when
// there is none. After a strict refusal this is the row that refused it.
//
// # Safety
// `thinker` must be a live handle; `out_row` and `out_status` NULL or
// valid for a write.
enum EktStatus ekt_thinker_first_bad_row(const struct EktThinker *thinker,
                                         uint32_t *out_row,
                                         uint32_t *out_status);

// Strict mode (`strict` 1; 0 is the default): a decision call with a bad
// row (see `ekt_thinker_first_bad_row`) returns
// `EKT_STATUS_INVALID_ARGUMENT` naming the first one, and decides nothing,
// instead of failing just that row. Read the row and reason with
// `ekt_thinker_first_bad_row`. An `ekt_thinker_think_budget` frame stops at
// the chunk with the bad row; the chunks before it are decided. Any other
// `strict` value is `EKT_STATUS_INVALID_ARGUMENT`.
//
// # Safety
// `thinker` must be a live handle.
enum EktStatus ekt_thinker_set_strict(struct EktThinker *thinker, uint32_t strict);

// Look up a mode id by its NUL-terminated `name` (`modes = ...` order; 0 is
// the initial mode). `EKT_STATUS_INVALID_ARGUMENT` if `brain` has no such
// mode.
//
// # Safety
// `brain` must be a live handle; `name` a valid NUL-terminated string;
// `out_mode_id` valid for a write.
enum EktStatus ekt_brain_mode_id(const struct EktBrain *brain,
                                 const char *name,
                                 uint32_t *out_mode_id);

// Deprecated: use `ekt_think` (the same decisions, bit for bit; this call
// runs the same path). Kept because v0.1.0 declared it.
//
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
EKT_DEPRECATED("use ekt_think")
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

// `ekt_thinker_think_cpu` for a squad (brain format 16): the brain's
// `token`, `role` and target hysteresis lines coordinate the rows of this
// batch. `squad_rows` (`batch_rows` entries, in/out) is each row's
// `EktSquadRow`, kept by the game beside its decision.
//
// Roles are shared out per `squad_id` (role lines in order, the role's
// `prefer` feature, last pulse's holder counting `role_switch_cost`
// extra, then `npc_id`), and `role_bias` / `only_role` apply. Each verb's
// target choice favours last pulse's target (`target_keep_bonus +
// target_switch_cost`) and holds it for `target_min_commit` pulses. After
// every row has picked, each token pool grants at most `max` tokens (per
// target with `per_target`): last pulse's holders that still want it,
// then by score, the verb's `token_priority` feature and `npc_id`; a row
// left without one picks again without that verb. A row that keeps its
// decision keeps its token while that decision needs it.
//
// No result depends on row order (give each NPC of a batch its own
// `npc_id`). A failed row keeps its decision and its squad row. CPU only,
// on the caller's thread; allocates nothing. A brain without squad lines
// decides exactly as with `ekt_thinker_think_cpu`.
//
// # Safety
// As `ekt_thinker_think_cpu`; `squad_rows` valid for `batch_rows` reads
// and writes and not overlapping `candidates` or `out_decisions`.
enum EktStatus ekt_thinker_think_squad(struct EktThinker *thinker,
                                       const struct EktBrain *brain,
                                       uint64_t state_version,
                                       const struct EktAdapter *adapter,
                                       struct EktTensorView raw_or_features,
                                       size_t row_stride,
                                       const struct EktNpcCandidates *candidates,
                                       struct EktSquadRow *squad_rows,
                                       uint32_t batch_rows,
                                       struct EktDecision *out_decisions,
                                       struct EktTraceEntry *out_traces,
                                       size_t max_traces_out,
                                       struct EktThinkReport *out_report);

// Fill `out` with the starting `EktSquadRow`: `squad_id` as given, every
// other id `EKT_NO_ID`, every age 0.
//
// # Safety
// `out` must be valid for a write of `EktSquadRow` (NULL is refused).
enum EktStatus ekt_squad_row_default(uint32_t squad_id, struct EktSquadRow *out);

// Deprecated: use `ekt_think` with `life` set (the same decisions, bit for
// bit; this call runs the same path). Kept because v0.1.0 declared it.
//
// `ekt_thinker_think_cpu` with long-term life.
//
// `residents[r]` (`batch_rows` entries) is row `r`'s index in `life`; each
// resident at most once per batch (not checked). For every valid row with at
// least one legal verb the due life-goal
// clock runs (no goal, goal complete, deadline passed, or the row's
// `interrupt` flag started or cleared), every verb gets the active goal's
// `goal_weight * advance` (+ `plan_bonus` for the plan's next step), and the
// chosen verb advances the goal. When an interrupt clears, the saved goal is
// active again with its progress; that pulse's trace says
// `EKT_TRACE_REASON_RESUMED_GOAL` unless the reason is `INTERRUPT` or
// `SUPERVISOR_VETO`. Rows with no legal verb do not touch their resident. The
// trace's goal fields come from `life` when the brain has goals.
// `pulse` is the game's sim pulse counter (drives deadlines). CPU only;
// allocates nothing.
//
// # Safety
// As `ekt_thinker_think_cpu`; `life` a live handle used by one thread;
// `residents` valid for `batch_rows` reads and not overlapping `out_decisions`.
EKT_DEPRECATED("use ekt_think with life")
enum EktStatus ekt_thinker_think_life(struct EktThinker *thinker,
                                      const struct EktBrain *brain,
                                      struct EktLife *life,
                                      const uint32_t *residents,
                                      uint64_t pulse,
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

// Deprecated: use `ekt_think` (with candidate scoring for long target
// lists). Kept because v0.1.0 declared it; it runs the same path.
//
// `ekt_thinker_think_cpu` (or, with `life`, `ekt_thinker_think_life`) on
// a compact batch: each NPC is one `EktCompactRow` (96 bytes) whose
// targets, waypoints and legal verbs are runs of the flat `targets`,
// `waypoints` and `legal_verbs` arrays, instead of a 1,156-byte
// `EktNpcCandidates` with 32 target slots. Every listed target and
// waypoint is legal. The batch decides bit for bit as the same rows written
// in full. A row whose run is longer than its limit or past the end of its
// array, or with a non-zero reserved word, fails the whole call
// (`EKT_STATUS_CAPACITY_EXCEEDED` or `EKT_STATUS_INVALID_ARGUMENT`) before
// anything is decided.
//
// Allocates nothing for up to 1,024 rows (or `max_batch`, if smaller): the
// expansion buffer is sized at create. For bigger compact batches call
// `ekt_thinker_reserve_compact` once at load; otherwise the first such
// call grows the buffer to its `batch_rows` (one allocation). `life` NULL
// is the plain call (`residents` and `pulse` ignored).
//
// # Safety
// As `ekt_thinker_think_cpu` / `ekt_thinker_think_life`; `rows` valid for
// `batch_rows` reads; `targets`, `waypoints` and `legal_verbs` valid for
// their counts (NULL allowed for a count of 0).
EKT_DEPRECATED("use ekt_think with candidates")
enum EktStatus ekt_thinker_think_compact(struct EktThinker *thinker,
                                         const struct EktBrain *brain,
                                         struct EktLife *life,
                                         const uint32_t *residents,
                                         uint64_t pulse,
                                         uint64_t state_version,
                                         const struct EktAdapter *adapter,
                                         struct EktTensorView raw_or_features,
                                         size_t row_stride,
                                         const struct EktCompactRow *rows,
                                         uint32_t batch_rows,
                                         const struct EktCompactTarget *targets,
                                         size_t target_count,
                                         const struct EktCompactWaypoint *waypoints,
                                         size_t waypoint_count,
                                         const uint32_t *legal_verbs,
                                         size_t legal_count,
                                         struct EktDecision *out_decisions,
                                         struct EktTraceEntry *out_traces,
                                         size_t max_traces_out,
                                         struct EktThinkReport *out_report);

// Size the thinker's compact expansion buffer for `rows` compact rows
// (at most its `max_batch`), so `ekt_thinker_think_compact` with up to that
// many rows allocates nothing. A thinker holds 1,024 (or `max_batch`) from
// create; call this at load for bigger compact batches. Never shrinks.
// `EKT_STATUS_CAPACITY_EXCEEDED` above `max_batch` or without the memory
// (about 1.1 KiB a row).
//
// # Safety
// `thinker` must be a live handle.
enum EktStatus ekt_thinker_reserve_compact(struct EktThinker *thinker, uint32_t rows);

// Copy `fresh` decisions into `live` only if the game is still at the
// `state_version` the batch in `report` was computed for.
//
// Returns `EKT_STATUS_STALE_STATE` and copies nothing when the versions
// differ, so every NPC keeps its last decision. A report that does not
// cover `rows` (for example the zeroed report of a failed call) is refused
// with `EKT_STATUS_SHAPE_MISMATCH`. Use it when a batch is
// computed on another thread or in `ekt-host` and the world may have moved
// on before the result is read.
//
// # Safety
// `report` valid for a read; `fresh` and `live` valid for `rows` reads /
// writes and not overlapping.
enum EktStatus ekt_decisions_apply(const struct EktThinkReport *report,
                                   uint64_t current_state_version,
                                   const struct EktDecision *fresh,
                                   struct EktDecision *live,
                                   uint32_t rows);

// Per-NPC decision hashes, for narrowing a desync to the NPC:
// `out_hashes[r]` is `ekt_decisions_hash` of the one-row batch
// `decisions[r]` from `seed`. When two peers' tick hashes differ, the rows
// whose hashes differ are the NPCs that diverged; then
// `ekt_thinker_row_inputs` names the input column and the row's `EktWhy`
// the brain rule. Allocates nothing.
//
// # Safety
// `decisions` valid for `rows` reads and `out_hashes` for `rows` writes
// (both may be NULL when `rows` is 0), not overlapping.
enum EktStatus ekt_npc_hashes(const struct EktDecision *decisions,
                              uint32_t rows,
                              uint64_t seed,
                              uint64_t *out_hashes);

// The input columns row `row` of the thinker's last call was scored on
// (features after the adapter, then each curve or `times` column, as
// `ekt_brain_name` with `EKT_NAME_INPUT` names them) and their input hash
// from `seed` (`spec/aihash-v1.md`, "Attribution"). Compare a desynced
// NPC's input hash between peers; if it differs, the first column that
// differs is the feature that diverged, else the inputs agree and the
// decision's `EktWhy` rule ids point at the brain lines. `out_inputs` may
// be NULL (`capacity` 0); `*out_count` gets the number of columns.
// `EKT_STATUS_INVALID_ARGUMENT` for a row the last call did not score
// (past the batch, failed, no legal verb, or a call on worker threads);
// `EKT_STATUS_CAPACITY_EXCEEDED` when `capacity` is too small (the hash
// and count are still written). Allocates nothing.
//
// # Safety
// `thinker` a live handle; `out_hash` and `out_count` NULL or valid for a
// write; `out_inputs` valid for `capacity` writes.
enum EktStatus ekt_thinker_row_inputs(const struct EktThinker *thinker,
                                      uint32_t row,
                                      uint64_t seed,
                                      uint64_t *out_hash,
                                      float *out_inputs,
                                      uint32_t capacity,
                                      uint32_t *out_count);

// Steps a goal's plan may have in this brain: the file's `plan_len`
// (`1..=EKT_PLAN_LEN`, 4 when the file does not say). `EktResidentInfo.plan`
// is `EKT_NO_ID` past it.
//
// # Safety
// `brain` must be a live handle; `out_plan_len` valid for a write.
enum EktStatus ekt_brain_plan_len(const struct EktBrain *brain, uint32_t *out_plan_len);

// Look up a goal id (`0..goal_count`) by its NUL-terminated `name` from the
// loaded brain file. Returns `EKT_STATUS_INVALID_ARGUMENT` if `name` is not a
// goal in `brain`.
//
// # Safety
// `brain` must be a live handle; `name` a valid NUL-terminated string;
// `out_goal_id` valid for a write.
enum EktStatus ekt_brain_goal_id(const struct EktBrain *brain,
                                 const char *name,
                                 uint32_t *out_goal_id);

// `ekt_life_push_event`, recorded: the event goes into `replay` first (a
// life event; the file becomes replay format 11), then into the table, so
// the replay runs life forward through it. A game that records life calls
// (`ekt_replay_record_life`) should push every event this way: the next
// life record of the resident carries its state with the event anyway, but
// an event pushed unrecorded shows up in the replay report's
// `unrecorded_life_records`. On error nothing is recorded or changed.
// Allocates nothing.
//
// # Safety
// `life` and `replay` must be live handles.
enum EktStatus ekt_life_push_event_recorded(struct EktLife *life,
                                            struct EktReplay *replay,
                                            uint32_t resident,
                                            uint32_t event_id);

// `ekt_life_clear`, recorded (see `ekt_life_push_event_recorded`).
//
// # Safety
// `life` and `replay` must be live handles.
enum EktStatus ekt_life_clear_recorded(struct EktLife *life,
                                       struct EktReplay *replay,
                                       uint32_t resident);

// Read one resident's goal, plan, progress and memory.
//
// # Safety
// `life` must be a live handle; `out` valid for a write.
enum EktStatus ekt_life_info(const struct EktLife *life,
                             uint32_t resident,
                             struct EktResidentInfo *out);

// Copy every resident of `src` into `dst`, which must have been created
// with the same `max_residents` (else `EKT_STATUS_SHAPE_MISMATCH` and `dst`
// is unchanged): the rollback snapshot and restore of the long-term life.
// Keep one spare table per saved tick, copy into it after the tick, and copy
// back from it to re-simulate. Allocates nothing.
//
// # Safety
// `dst` and `src` must be live, distinct handles; `dst` not used by another
// thread during the call.
enum EktStatus ekt_life_copy(struct EktLife *dst, const struct EktLife *src);

// Report `resident`'s world facts for the planner: bit `k` is fact `k` of
// the brain's `facts = ...` (`ekt_brain_name` with `EKT_NAME_FACT`). Set
// them before `ekt_thinker_think_life`; they stay until set again
// (`ekt_life_clear` zeroes them). A resident whose goal is `plan auto`
// plans from them: its plan is made again when the next step's `pre`
// fails or a fact the plan reads is not what it expected. Copied by
// `ekt_life_copy` and hashed by `ekt_life_hash`. Replay: every life record
// carries each resident's facts before and after the call (replay format
// 11); set them with `ekt_life_set_facts_recorded` so the replay also sees
// them between calls.
//
// # Safety
// `life` must be a live handle.
enum EktStatus ekt_life_set_facts(struct EktLife *life, uint32_t resident, uint64_t facts);

// `ekt_life_set_facts`, recorded (see `ekt_life_push_event_recorded`): the
// facts go into `replay` first (a life event; the file becomes replay
// format 11), then into the table. On error nothing is recorded or
// changed. Allocates nothing.
//
// # Safety
// `life` and `replay` must be live handles.
enum EktStatus ekt_life_set_facts_recorded(struct EktLife *life,
                                           struct EktReplay *replay,
                                           uint32_t resident,
                                           uint64_t facts);

// Read one resident's planner state: its facts, the facts its plan started
// from, status, why the plan was made, cost, nodes and pulse.
//
// # Safety
// `life` must be a live handle; `out` valid for a write.
enum EktStatus ekt_life_plan_info(const struct EktLife *life,
                                  uint32_t resident,
                                  struct EktLifePlanInfo *out);

// Why `resident` follows its plan, as plain lines: its goal and wants,
// the facts, the plan (steps, next step, cost, nodes, the pulse it was
// made and why), or why there is none (nothing within `plan_len`, the node
// cap, the call's node budget). `brain` is the brain the table was last
// decided with. Writes the text into `buf` (up to `buf_len` bytes, always
// NUL-terminated when `buf_len > 0`); `*out_len` (may be NULL) is its full
// length. Tools use: it allocates.
//
// # Safety
// `brain` and `life` live handles; `buf` valid for `buf_len` writes (NULL
// allowed when `buf_len == 0`); `out_len` NULL or valid for a write.
enum EktStatus ekt_life_explain_plan(const struct EktBrain *brain,
                                     const struct EktLife *life,
                                     uint32_t resident,
                                     char *buf,
                                     size_t buf_len,
                                     size_t *out_len);

// Cap the planner's node expansions per `ekt_thinker_think_life` call,
// across all rows (`0`, the default, = no cap): a budget like a time
// budget, but clock-free. Rows plan in batch order; a row that needs a
// plan when less than its brain's `plan_nodes` is left is deferred
// (`EKT_PLANNER_PENDING`): it keeps its previous plan and plans in a later
// call. A row that does plan gets exactly the plan it would without a
// budget. Which rows plan depends on the batch order: keep it fixed for
// lockstep.
//
// # Safety
// `thinker` must be a live handle.
enum EktStatus ekt_thinker_set_planner_budget(struct EktThinker *thinker, uint32_t nodes);

// What the planner did in the thinker's last decision call: plans made,
// failed and deferred, nodes expanded, and the budget (only the budget is
// non-zero after a call that is not `ekt_thinker_think_life`, or for a
// brain without a planner).
//
// # Safety
// `thinker` must be a live handle; `out` valid for a write.
enum EktStatus ekt_thinker_planner_report(const struct EktThinker *thinker,
                                          struct EktPlannerReport *out);

// Create hot-swap slots from the live `brain` + `adapter` (both are copied;
// the caller keeps and frees its handles) and the held-out replay rows:
// `replay_raw` holds `replay_rows * row_stride` raw game fields and
// `replay` the rows' candidates (`1..=16777216` rows). The live pair must
// decide every row. A new pair is checked against these rows before it can
// go live.
//
// # Safety
// `brain` and `adapter` must be live handles; `replay_raw` valid for its
// `len` float reads; `replay` valid for `replay_rows` reads; `out` valid
// for a pointer write.
enum EktStatus ekt_slots_create(const struct EktBrain *brain,
                                const struct EktAdapter *adapter,
                                struct EktTensorView replay_raw,
                                size_t row_stride,
                                const struct EktNpcCandidates *replay,
                                uint32_t replay_rows,
                                struct EktSlots **out);

// Destroy hot-swap slots. NULL is a no-op. Handles from `ekt_slots_live`
// become invalid.
//
// # Safety
// `slots` must be NULL or a live handle from `ekt_slots_create`.
void ekt_slots_destroy(struct EktSlots *slots);

// Stage a new brain file + adapter file (NUL-terminated UTF-8 paths) for the
// next `ekt_slots_flip`. Call it off the tick and off the daily pulse: it
// parses both files, checks them against the live pair (same
// `schema_version`, feature count, action and goal names, target features,
// layer shapes and adapter fields) and replays the held-out rows. On any
// error the live pair is untouched, nothing is staged, and
// `ekt_last_error_message` says why. Handles from `ekt_slots_live` stay
// valid until this call. `out_report` may be NULL.
//
// # Safety
// `slots` must be a live handle used by one thread; the paths valid
// NUL-terminated strings; `out_report` NULL or valid for a write.
enum EktStatus ekt_slots_stage_files(struct EktSlots *slots,
                                     const char *brain_path,
                                     const char *adapter_path,
                                     struct EktStageReport *out_report);

// `ekt_slots_stage_files` from text buffers (`brain_len` and `adapter_len`
// UTF-8 bytes).
//
// # Safety
// `slots` must be a live handle used by one thread; each text valid for
// its length in byte reads; `out_report` NULL or valid for a write.
enum EktStatus ekt_slots_stage_text(struct EktSlots *slots,
                                    const char *brain_text,
                                    size_t brain_len,
                                    const char *adapter_text,
                                    size_t adapter_len,
                                    struct EktStageReport *out_report);

// At a pulse boundary: make the staged pair live. `*out_flipped` (may be
// NULL) is 1 if it flipped, 0 if nothing was staged. Allocates nothing;
// decisions, legal lists and `EktLife` tables stay valid. Fetch the new
// handles with `ekt_slots_live` afterwards.
//
// # Safety
// `slots` must be a live handle used by one thread; `out_flipped` NULL or
// valid for a write.
enum EktStatus ekt_slots_flip(struct EktSlots *slots, uint32_t *out_flipped);

// The live brain and adapter handles (pass them to `ekt_thinker_think_*`)
// and, if `out_generation` is not NULL, the number of flips so far. The
// handles are borrowed: the slots own them, they stay valid until the next
// `ekt_slots_stage_*` call or `ekt_slots_destroy`, and they must never be
// passed to `ekt_brain_destroy` / `ekt_adapter_destroy` (a debug build of
// the library refuses that and sets the last error).
//
// # Safety
// `slots` must be a live handle; `out_brain` and `out_adapter` valid for a
// pointer write; `out_generation` NULL or valid for a write.
enum EktStatus ekt_slots_live(const struct EktSlots *slots,
                              const struct EktBrain **out_brain,
                              const struct EktAdapter **out_adapter,
                              uint64_t *out_generation);

// Run every kernel pipeline once, then once more, on tiny graphs, so the
// first `ekt_engine_tick` or `ekt_plan_run` of play is not the first
// dispatch of any pipeline (a driver may compile a pipeline there: on
// Windows WARP the tiled matmul's first dispatch has taken tens of seconds).
// Call it at load, after `ekt_engine_create*`, before play. Blocks until the
// GPU is done; creates no GPU buffers; not for the hot path. `out_report`
// may be NULL.
//
// # Safety
// `engine` must be a live handle used by one thread; `out_report` NULL or
// valid for a write.
enum EktStatus ekt_engine_warmup(struct EktEngine *engine, struct EktWarmupReport *out_report);

// Measure, on this machine, the batch size from which `ekt_thinker_think_gpu`
// (the same three ids) beats `thinker`'s CPU `ekt_thinker_think_cpu`, and set it
// as the thinker's GPU cutoff (`ekt_thinker_gpu_cutoff_rows`). Call it at
// load, after `ekt_engine_warmup`, before play; it blocks.
//
// Batch sizes 64, 128, ... doubling up to `max_rows`, the thinker's
// `max_batch` and what the ring fits, at most 8 sizes; each timed `runs`
// times per path (at least 3, odd) on generated rows with every verb legal,
// median kept. The GPU time is one `ekt_thinker_think_gpu` call (the layers
// on the GPU: upload, dispatches, readback; the CPU decision on its logits),
// with one style present: what the game pays for a GPU decision of a batch
// of one style; a batch mixing k styles pays k passes. The cutoff is the
// smallest measured size
// from which the GPU stays faster at every larger measured size; if it never
// is, the cutoff is `UINT32_MAX` and every batch stays on the CPU (the right
// answer on a software adapter). Allocates host memory: load time only.
// `out_report` may be NULL.
//
// # Safety
// `engine`, `brain` and `thinker` must be live handles used by one thread;
// `out_report` NULL or valid for a write.
enum EktStatus ekt_engine_measure_cutoff(struct EktEngine *engine,
                                         const struct EktBrain *brain,
                                         struct EktThinker *thinker,
                                         uint32_t max_rows,
                                         uint32_t runs,
                                         struct EktCutoffReport *out_report);

// The GPU profile that returns the same three ids: prepare `brain`'s
// layers as a GPU plan for batches of up to `rows` rows (`1..=` what the ring
// fits, see `ekt_brain_max_batch`), with the staging buffers. Load time.
// Then `ekt_thinker_think_gpu` runs the layers on the GPU and everything that
// decides (adapter, masks, switch cost, target terms, softmax, supervisor,
// the verb/target/waypoint pick, the trace) on the CPU with the CPU thinker's
// own code, so the three ids are `ekt_thinker_think_cpu`'s except where two
// verbs tie within the GPU's floating-point noise. One GPU pass per style
// present in the batch. Use it from `ekt_thinker_gpu_cutoff_rows` up, after
// `ekt_engine_measure_cutoff` measured this very path.
//
// # Safety
// `engine` and `brain` live; `out` valid for a pointer write.
enum EktStatus ekt_gpu_thinker_create(const struct EktEngine *engine,
                                      const struct EktBrain *brain,
                                      uint32_t rows,
                                      struct EktGpuThinker **out);

// Destroy a GPU thinker. NULL is a no-op.
//
// # Safety
// `gpu_thinker` must be NULL or a live handle from `ekt_gpu_thinker_create`.
void ekt_gpu_thinker_destroy(struct EktGpuThinker *gpu_thinker);

// Rows a GPU thinker was prepared for, and the GPU passes its last call
// made (one per style present). Either output may be NULL.
//
// # Safety
// `gpu_thinker` live; non-NULL outputs valid for a write.
enum EktStatus ekt_gpu_thinker_state(const struct EktGpuThinker *gpu_thinker,
                                     uint32_t *out_rows,
                                     uint32_t *out_passes);

// `ekt_thinker_think_cpu` with the brain's layers on the GPU: same
// arguments plus the engine and a `ekt_gpu_thinker_create`d plan of at least
// `batch_rows` rows; same report (`used_gpu = 1`, `measured_cpu_ns` the whole
// call, GPU wait included), same traces, and the same three ids as the CPU
// thinker except where two verbs tie within GPU floating-point noise. Blocks
// for the GPU (one synchronous pass per style present); its own code
// allocates nothing, wgpu's submission bookkeeping is what a plan run costs.
//
// # Safety
// As `ekt_thinker_think_cpu`; `engine` and `gpu_thinker` live handles used
// by one thread.
enum EktStatus ekt_thinker_think_gpu(struct EktThinker *thinker,
                                     const struct EktBrain *brain,
                                     struct EktEngine *engine,
                                     struct EktGpuThinker *gpu_thinker,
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

// Create a crowd cursor in priority mode: each frame decides the
// NPCs with the highest `priority + starvation_boost * frames_since_think`
// instead of walking round-robin. At most `max_rows` NPCs per frame
// (`1..`), gathered into a scratch of `max_rows` rows of `row_stride` raw
// floats (the stride `ekt_thinker_think_budget` will be given; the brain's
// feature count when no adapter is used). Every priority starts at 0, the
// boost at 1.0 per frame. The age term guarantees that the same near NPCs
// cannot eat every frame: an NPC waiting is reached within a bounded number
// of frames (about `(highest priority - its own) / boost`, while priorities
// stay within ~2^24 boost units of each other). Same priorities, same ages,
// same rows: fixed-rows mode stays repeatable. `ekt_thinker_think_budget`
// and `ekt_remote_think_budget` take it unchanged; the report's `first_row`
// is `UINT32_MAX`, and the frame is applied with `ekt_budget_apply_rows` and
// `ekt_crowd_decided_rows`. Allocates here only. `population` is at most
// 1048576 (`1 << 20`) and the scratch at most 1 GiB
// (`min(max_rows, population) * row_stride` floats); more returns
// `EKT_STATUS_CAPACITY_EXCEEDED` without allocating.
//
// # Safety
// `out` must be valid for a pointer write.
enum EktStatus ekt_crowd_create_prioritized(uint32_t population,
                                            uint32_t max_rows,
                                            size_t row_stride,
                                            struct EktCrowd **out);

// Set one NPC's priority (any finite number, the game's units: camera,
// combat, quest ...). Priority mode only. Allocates nothing.
//
// # Safety
// `crowd` must be a live handle.
enum EktStatus ekt_crowd_set_priority(struct EktCrowd *crowd, uint32_t row, float priority);

// Set every NPC's priority from `priorities` (`population` floats). A
// non-finite value refuses the whole call. Allocates nothing.
//
// # Safety
// `crowd` live; `priorities` valid for its `len` reads.
enum EktStatus ekt_crowd_set_priorities(struct EktCrowd *crowd, struct EktTensorView priorities);

// Priority units added per frame an NPC waits (finite, `>= 0`; default 1.0).
// `0` turns starvation protection off: pure priority order.
//
// # Safety
// `crowd` must be a live handle.
enum EktStatus ekt_crowd_set_starvation_boost(struct EktCrowd *crowd, float boost_per_frame);

// One NPC's priority and frames since it was last decided (both 0 outside
// priority mode or out of range). Either output may be NULL.
//
// # Safety
// `crowd` live; non-NULL outputs valid for a write.
enum EktStatus ekt_crowd_priority_state(const struct EktCrowd *crowd,
                                        uint32_t row,
                                        float *out_priority,
                                        uint32_t *out_frames_since_think);

// The rows the last priority frame decided, most important first
// (`report.rows_decided` of them): `*out_rows` points into the cursor and
// stays valid until the next frame or the cursor's destruction;
// `*out_count` is their number (0, with `*out_rows` NULL, outside priority
// mode or before the first frame). Feed them to `ekt_budget_apply_rows`.
//
// # Safety
// `crowd` live; `out_rows` and `out_count` valid for a write.
enum EktStatus ekt_crowd_decided_rows(const struct EktCrowd *crowd,
                                      const uint32_t **out_rows,
                                      uint32_t *out_count);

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

// Start the next frame at NPC `row` (wraps), for example after the game
// reordered its NPC arrays.
//
// # Safety
// `crowd` must be a live handle.
enum EktStatus ekt_crowd_seek(struct EktCrowd *crowd, uint32_t row);

// The cursor's state: NPC the next frame starts at, the row cap the next
// budgeted frame plans with, the smoothed measured nanoseconds per row
// (`0` before the first frame), and budgeted frames that overran. Any output
// may be NULL.
//
// # Safety
// `crowd` must be a live handle; each non-NULL output valid for a write.
enum EktStatus ekt_crowd_state(const struct EktCrowd *crowd,
                               uint32_t *out_next_row,
                               uint32_t *out_row_cap,
                               double *out_ns_per_row,
                               uint64_t *out_overruns);

// Deprecated: use `ekt_think_range` for a fixed slice of a population per
// frame. Kept because v0.1.0 declared it (it reads the wall clock).
//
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
EKT_DEPRECATED("use ekt_think_range")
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

// `ekt_budget_apply` for a priority frame: copy the NPCs in `decided_rows`
// (`row_count` of them, from `ekt_crowd_decided_rows`; must equal
// `report->rows_decided`) from `fresh` into `live` (both `rows` long, the
// population), only while the game is still at `report->state_version`. A
// row out of range refuses the whole call before anything is copied.
//
// # Safety
// `report` valid for a read; `decided_rows` valid for `row_count` reads;
// `fresh` and `live` valid for `rows` reads / writes and not overlapping.
enum EktStatus ekt_budget_apply_rows(const struct EktBudgetReport *report,
                                     uint64_t current_state_version,
                                     const uint32_t *decided_rows,
                                     uint32_t row_count,
                                     const struct EktDecision *fresh,
                                     struct EktDecision *live,
                                     uint32_t rows);

// Several brains share one tick budget; the split is data. One
// weight per brain (`count` of them, `1..=64`, each finite and `> 0`);
// combat brains get a larger weight than ambient ones. Each frame:
// `ekt_shares_begin(frame_ns)`, then for every brain in index order
// `ekt_shares_slice` (its nanoseconds: its share of what is left, so time an
// early brain did not use flows to the later ones and an overrun shrinks
// their slices, not the frame), the brain's `ekt_thinker_think_budget` with
// that slice, and `ekt_shares_spent` with the report's `spent_ns`. A slice of
// `0` means the frame is used up: skip that brain (or run it with fixed
// rows). Allocates here only.
//
// # Safety
// `weights` valid for `count` reads; `out` valid for a pointer write.
enum EktStatus ekt_shares_create(const float *weights, uint32_t count, struct EktShares **out);

// `ekt_shares_create` from a text table: one `name weight` per line (`#`
// comments, blank lines), for example `"combat 3\nambient 1"`. Look a brain
// up with `ekt_shares_id`. A bad line is a plain, line-numbered error.
//
// # Safety
// `text` valid for `text_len` bytes; `out` valid for a pointer write.
enum EktStatus ekt_shares_load_text(const char *text, size_t text_len, struct EktShares **out);

// Destroy a share table. NULL is a no-op.
//
// # Safety
// `shares` must be NULL or a live handle from `ekt_shares_create` /
// `ekt_shares_load_text`.
void ekt_shares_destroy(struct EktShares *shares);

// Index of the brain named `name` (NUL-terminated) in a table from
// `ekt_shares_load_text`; `EKT_STATUS_INVALID_ARGUMENT` if absent.
//
// # Safety
// `shares` live; `name` NUL-terminated; `out_id` valid for a write.
enum EktStatus ekt_shares_id(const struct EktShares *shares, const char *name, uint32_t *out_id);

// Start a frame of `budget_ns` (`> 0`).
//
// # Safety
// `shares` must be a live handle.
enum EktStatus ekt_shares_begin(struct EktShares *shares, uint64_t budget_ns);

// Nanoseconds for brain `brain` this frame (brains ask in index order, one
// per frame); `0` = sit this frame out.
//
// # Safety
// `shares` live; `out_ns` valid for a write.
enum EktStatus ekt_shares_slice(const struct EktShares *shares, uint32_t brain, uint64_t *out_ns);

// Record what brain `brain` spent (the budget report's `spent_ns`); it must
// be the brain whose slice was just taken. `*out_overrun` (may be NULL) is 1
// if the frame is now over budget.
//
// # Safety
// `shares` live; `out_overrun` NULL or valid for a write.
enum EktStatus ekt_shares_spent(struct EktShares *shares,
                                uint32_t brain,
                                uint64_t spent_ns,
                                uint32_t *out_overrun);

// Where the current frame stands.
//
// # Safety
// `shares` live; `out` valid for a write.
enum EktStatus ekt_shares_report(const struct EktShares *shares, struct EktSharesReport *out);

// Create a squad table for `population` NPCs (at least 1), nobody following
// anyone. A follower copies its leader's decision and takes no row of
// thinking, on the CPU or the GPU: the visible crowd can be larger than the
// think list. Sized here; never grows. `population` is at most 1048576
// (`1 << 20`); a larger value returns `EKT_STATUS_CAPACITY_EXCEEDED` without
// allocating.
//
// # Safety
// `out` valid for a pointer write.
enum EktStatus ekt_squads_create(uint32_t population, struct EktSquads **out);

// Destroy a squad table. NULL is a no-op.
//
// # Safety
// `squads` must be NULL or a live handle from `ekt_squads_create`.
void ekt_squads_destroy(struct EktSquads *squads);

// Make NPC `follower` copy NPC `leader` from the next `ekt_squads_apply` on.
// `EKT_STATUS_INVALID_ARGUMENT` when an index is out of range, the two are the
// same NPC, `leader` is itself a follower, or `follower` leads someone (no
// chains: a follower copies a thought decision, never another copy).
//
// # Safety
// `squads` must be a live handle.
enum EktStatus ekt_squads_set_leader(struct EktSquads *squads, uint32_t follower, uint32_t leader);

// NPC `npc` thinks for itself again (a no-op for a non-follower).
//
// # Safety
// `squads` must be a live handle.
enum EktStatus ekt_squads_clear(struct EktSquads *squads, uint32_t npc);

// The leader `npc` follows, or `EKT_NO_ID` if it follows no one. A follower
// is a row the think list can skip. `EKT_STATUS_INVALID_ARGUMENT` for an
// `npc` out of range.
//
// # Safety
// `squads` must be a live handle; `out_leader` valid for a write.
enum EktStatus ekt_squads_leader_of(const struct EktSquads *squads,
                                    uint32_t npc,
                                    uint32_t *out_leader);

// Copy each leader's decision onto its followers. `candidates` and
// `decisions` hold the whole population (`population` rows). Call it after
// the leaders' decisions for this pulse are in `decisions` (after
// `ekt_thinker_think_cpu`, `ekt_thinker_think_budget` or the GPU readback).
// A follower whose legal list lacks the leader's action keeps its last
// decision, with `verb_id` re-indexed into its own list: a verb the game did
// not send a follower never comes back from it. Allocates nothing.
// `out_report` may be NULL.
//
// # Safety
// `squads` must be a live handle; `candidates` valid for `population` reads;
// `decisions` valid for `population` reads and writes, not overlapping
// `candidates`; `out_report` NULL or valid for a write.
enum EktStatus ekt_squads_apply(const struct EktSquads *squads,
                                const struct EktNpcCandidates *candidates,
                                struct EktDecision *decisions,
                                struct EktFollowReport *out_report);

// Record one plain `ekt_think` call (no life table): the inputs it was
// given (`state_version`, `raw_or_features` with `row_stride` floats per
// row, `candidates` = the call's `npcs`, and `before`, the decisions it
// started from) and what it returned (`after`, `report`); all row arrays
// are `batch_rows` long. `row_stride` must be the adapter's field count
// (`EKT_STATUS_SHAPE_MISMATCH` otherwise, nothing recorded);
// `raw_or_features` is stored as given (rows it does not cover failed in
// the call and fail again when re-decided). Drops the oldest records to
// make room; a call larger than the whole ring is refused with
// `EKT_STATUS_CAPACITY_EXCEEDED`. Allocates nothing.
//
// It does not store the candidate, outcome or fixed-point options: a call
// that used one (`report->think_options` not 0) is refused with
// `EKT_STATUS_INVALID_ARGUMENT` and nothing is recorded; record it with
// `ekt_replay_record_think`. The why snapshot changes no decision and
// records fine.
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

// `ekt_replay_record` plus each row's mode after the call (`modes`,
// `batch_rows` long, from `ekt_thinker_modes`), so `ekt_replay_check_file`
// checks the modes bit for bit too (replay format 6). Use it for a brain
// with modes.
//
// # Safety
// As `ekt_replay_record`; `modes` valid for `batch_rows` reads.
enum EktStatus ekt_replay_record_modes(struct EktReplay *replay,
                                       uint64_t state_version,
                                       struct EktTensorView raw_or_features,
                                       size_t row_stride,
                                       const struct EktNpcCandidates *candidates,
                                       uint32_t batch_rows,
                                       const struct EktDecision *before,
                                       const struct EktDecision *after,
                                       const struct EktThinkReport *report,
                                       const struct EktModeState *modes);

// Record one `ekt_thinker_think_squad` call: as `ekt_replay_record`, plus
// each row's `EktSquadRow` before the call (`squad_before`, what was
// passed in) and after it (`squad_after`, what it wrote), so
// `ekt_replay_check_file` re-decides the tokens, roles and target
// hysteresis bit for bit (replay format 9). Allocates nothing.
//
// # Safety
// As `ekt_replay_record`; `squad_before` and `squad_after` valid for
// `batch_rows` reads.
enum EktStatus ekt_replay_record_squad(struct EktReplay *replay,
                                       uint64_t state_version,
                                       struct EktTensorView raw_or_features,
                                       size_t row_stride,
                                       const struct EktNpcCandidates *candidates,
                                       uint32_t batch_rows,
                                       const struct EktDecision *before,
                                       const struct EktDecision *after,
                                       const struct EktSquadRow *squad_before,
                                       const struct EktSquadRow *squad_after,
                                       const struct EktThinkReport *report);

// Record one `ekt_think` call with a life table (replay format 11): what
// `ekt_replay_record` stores, each row's mode after the call (`modes`,
// `batch_rows` long from `ekt_thinker_modes`, or NULL for a brain without
// modes), the call's `pulse` and `residents`, each row's resident state
// before the call (`life_before`, `batch_rows * EKT_LIFE_ROW_WORDS` words
// that `ekt_life_save_rows` copied right before the think call) and after
// it (read from `life` now). `ekt_replay_check_file` re-decides the call
// from `life_before` and checks the decisions, the modes and every
// resident's state after the call bit for bit; it needs nothing recorded
// before the call, so a trimmed window or a stream that dropped calls
// re-decides too. Push events with `ekt_life_push_event_recorded` and
// forget residents with `ekt_life_clear_recorded` so the replay also sees
// them between calls. Allocates nothing. As `ekt_replay_record`, an
// `ekt_think` call that used candidates, outcomes or fixed-point rows is
// refused (`EKT_STATUS_INVALID_ARGUMENT`): record it with
// `ekt_replay_record_think`.
//
// # Safety
// As `ekt_replay_record`; `modes` NULL or valid for `batch_rows` reads;
// `residents` valid for `batch_rows` reads; `life_before` valid for
// `batch_rows * EKT_LIFE_ROW_WORDS` reads; `life` a live handle.
enum EktStatus ekt_replay_record_life(struct EktReplay *replay,
                                      uint64_t state_version,
                                      struct EktTensorView raw_or_features,
                                      size_t row_stride,
                                      const struct EktNpcCandidates *candidates,
                                      uint32_t batch_rows,
                                      const struct EktDecision *before,
                                      const struct EktDecision *after,
                                      const struct EktThinkReport *report,
                                      const struct EktModeState *modes,
                                      uint64_t pulse,
                                      const uint32_t *residents,
                                      const uint32_t *life_before,
                                      const struct EktLife *life);

// The planner node budget the life calls recorded from now on ran with:
// pass the thinker's (`ekt_thinker_set_planner_budget`) so the replay
// defers the same rows (replay format 11 stores it in each life record).
// `0`, the default, = none.
//
// # Safety
// `replay` must be a live handle.
enum EktStatus ekt_replay_set_planner_budget(struct EktReplay *replay, uint32_t nodes);

// Records held, and records dropped because the ring was full. Either
// output may be NULL.
//
// # Safety
// `replay` must be a live handle; each non-NULL output valid for a write.
enum EktStatus ekt_replay_state(const struct EktReplay *replay,
                                uint64_t *out_records,
                                uint64_t *out_dropped);

// `ekt_replay_write` of the last `keep_calls` recorded calls only, with
// the perception and life events recorded before each of them: what a
// crash dump that keeps the last seconds writes (count the calls in the
// window, pass that). The calls left out count as dropped before the file
// was written. Every record re-decides without the ones before it (a life
// record carries its residents' state), so the window re-decides exactly
// as the whole recording would. Off the pulse: it streams the window's
// frames from the ring as `ekt_replay_write` does, with the same scratch
// (sized by the window's largest call) and the same
// `EKT_STATUS_CAPACITY_EXCEEDED` when the allocator refuses it.
//
// # Safety
// `replay` must be a live handle; `path` a valid NUL-terminated string.
enum EktStatus ekt_replay_write_last(const struct EktReplay *replay,
                                     uint64_t keep_calls,
                                     const char *path);

// Trim a replay file: write `path`'s last `keep_calls` calls to
// `out_path` (they may be the same file), as `ekt_replay_write_last`
// does for a live log. Any replay format reads; the window keeps the
// file's format. A file that does not decode is refused
// (`EKT_STATUS_INVALID_ARGUMENT`) and nothing is written.
//
// # Safety
// `path` and `out_path` valid NUL-terminated strings.
enum EktStatus ekt_replay_trim_file(const char *path, uint64_t keep_calls, const char *out_path);

// Create a training log for `brain` (on request): a ring
// of `capacity_bytes` (at most 1 GiB) of decided rows with their rewards.
// Recording allocates nothing; when the ring is full the oldest rows go.
// Learning never happens here: `ekt_train_write` saves the log, the offline
// `ekt_train_file` turns it into a new brain file, and that file goes in
// only through `ekt_slots_stage_*`, which replays a held-out batch first.
//
// # Safety
// `brain` must be a live handle; `out` valid for a pointer write.
enum EktStatus ekt_train_create(const struct EktBrain *brain,
                                size_t capacity_bytes,
                                struct EktTrain **out);

// Destroy a training log. NULL is a no-op.
//
// # Safety
// `train` must be NULL or a live handle from `ekt_train_create`.
void ekt_train_destroy(struct EktTrain *train);

// Record one decided batch with the reward the game later assigned to each
// row (`rewards[r]`; NaN = unknown, the row is kept but skipped by
// training). `raw_or_features` and `row_stride` are as the think call got
// them (`adapter` NULL = features); `candidates`, `decisions` and `rewards`
// are `batch_rows` long. A row with short data or no verb is not recorded.
// Writes the rows recorded to `*out_recorded` (may be NULL). Allocates
// nothing.
//
// # Safety
// `train` must be a live handle; `adapter` NULL or live; `raw_or_features`
// valid for its `len` reads; the row arrays valid for `batch_rows` reads;
// `out_recorded` NULL or valid for a write.
enum EktStatus ekt_train_record(struct EktTrain *train,
                                uint64_t state_version,
                                const struct EktAdapter *adapter,
                                struct EktTensorView raw_or_features,
                                size_t row_stride,
                                const struct EktNpcCandidates *candidates,
                                uint32_t batch_rows,
                                const struct EktDecision *decisions,
                                const float *rewards,
                                uint32_t *out_recorded);

// Rows held, and rows dropped because the ring was full. Either output may
// be NULL.
//
// # Safety
// `train` must be a live handle; each non-NULL output valid for a write.
enum EktStatus ekt_train_state(const struct EktTrain *train,
                               uint64_t *out_rows,
                               uint64_t *out_dropped);

// Write the log to `path` as one file: the brain and the rows, oldest
// first. Call it off the pulse (it allocates the file image).
//
// # Safety
// `train` must be a live handle; `path` a valid NUL-terminated string.
enum EktStatus ekt_train_write(const struct EktTrain *train, const char *path);

// The offline training job: read the training log at `log_path` and the
// readable one-layer brain at `brain_path`, move each verb's score toward
// the reward the rows paid for it (least squares, `learning_rate` in
// `(0, 1]`, `passes` in `1..=1000`, no weight moving more than `max_change`
// in total), and write the new brain as text to `out_path`. Run it outside
// the game; install the result only through `ekt_slots_stage_files`. The
// same log and settings give the same file. `out_report` may be NULL.
//
// # Safety
// The paths are valid NUL-terminated strings; `out_report` NULL or valid for
// a write.
enum EktStatus ekt_train_file(const char *log_path,
                              const char *brain_path,
                              const char *out_path,
                              float learning_rate,
                              uint32_t passes,
                              float max_change,
                              struct EktTrainReport *out_report);

// Fill `*out` with the default memory tuning (a human-sized guard in
// metres: 20 m sight, an 80-degree full cone, suspicion decaying by 0.95
// a pulse).
//
// # Safety
// `out` valid for a write.
enum EktStatus ekt_memory_config_default(struct EktMemoryConfig *out);

// The per-pulse decay factor that halves a value in about `pulses` pulses
// (`e^(-ln 2 / pulses)`, the same bits on every machine; 0 for 0), for the
// `*_decay` fields of `EktMemoryConfig`.
float ekt_memory_half_life_decay(uint32_t pulses);

// Create a memory table of `rows` NPC rows (`1..=1048576`, `1 << 20`), every
// row fresh. A larger `rows` returns `EKT_STATUS_CAPACITY_EXCEEDED` without
// allocating. The only allocation the table makes; nothing allocates per
// pulse.
//
// # Safety
// `config` valid for a read; `out` valid for a write.
enum EktStatus ekt_memory_create(const struct EktMemoryConfig *config,
                                 uint32_t rows,
                                 struct EktMemory **out);

// Destroy a memory table. NULL is a no-op.
//
// # Safety
// `memory` must be NULL or a live handle from `ekt_memory_create`.
void ekt_memory_destroy(struct EktMemory *memory);

// Forget everything about `row` (an NPC that respawned or was replaced).
//
// # Safety
// `memory` must be a live handle.
enum EktStatus ekt_memory_reset_row(struct EktMemory *memory, uint32_t row);

// How clearly an NPC at `npc_pos` (3 floats) looking along `facing` (3
// floats, any length) sees `target`, 0 to 1, into `*out`: 0 if empty,
// occluded or out of `vision_range`; else `(1 - dist / range) * angle *
// light * (1 - cover)` (see "Perception and memory" in the README). The
// same bits on every machine. What `ekt_memory_perceive` computes per
// target; no table needed.
//
// # Safety
// `config` and `target` valid for a read; `npc_pos` and `facing` for 3
// reads; `out` for a write.
enum EktStatus ekt_perceive_vision(const struct EktMemoryConfig *config,
                                   const float *npc_pos,
                                   const float *facing,
                                   const struct EktPerceiveTarget *target,
                                   float *out);

// How loud `noise` is to a listener at `pos` (3 floats) with `hearing` (0
// to 1), 0 to 1, into `*out`: `loudness * hearing * (1 - d^2 / radius^2)`
// inside `radius`, else 0. The same bits on every machine.
//
// # Safety
// `pos` valid for 3 reads; `noise` for a read; `out` for a write.
enum EktStatus ekt_perceive_hearing(const float *pos,
                                    float hearing,
                                    const struct EktNoiseEvent *noise,
                                    float *out);

// One pulse of perception, before the think call: for each of the
// `input_count` inputs, decay that row's meters and rings, then take in
// what the NPC sees (its targets), hears (all `noise_count` noises) and
// suffers (damage), and compute the row's outputs. Rows not named keep
// their state. Call `ekt_memory_write_features` next. A bad input
// (row out of range or named twice, a non-finite value, a reserved word
// set) fails the whole call and changes nothing. Allocates nothing.
//
// # Safety
// `memory` live; `inputs` valid for `input_count` reads and `noises` for
// `noise_count` (either NULL when its count is 0).
enum EktStatus ekt_memory_perceive(struct EktMemory *memory,
                                   const struct EktPerceiveInput *inputs,
                                   uint32_t input_count,
                                   const struct EktNoiseEvent *noises,
                                   uint32_t noise_count);

// Resolve where each perception output goes, into `*out`: with an
// `adapter`, each field named `perceive.<output>` (`map
// perceive.suspicion -> suspicion ...`) gets that output in the raw row;
// with `adapter` NULL (think calls on feature rows), each output goes to
// the brain feature of the same name. Target features named `familiarity`
// and `threat` get those. Unmatched outputs are `EKT_NO_ID`. Call it once,
// at load.
//
// # Safety
// `brain` live; `adapter` NULL or live; `out` valid for a write.
enum EktStatus ekt_memory_bind(const struct EktBrain *brain,
                               const struct EktAdapter *adapter,
                               struct EktPerceptionBinding *out);

// `ekt_memory_perceive`, recorded: the call's inputs, each named row's
// memory before it, `binding` and `first_row` go into `replay` first (a
// perception record; the file becomes replay format 7), so
// `ekt_replay_check_file` re-runs the perception bit for bit and checks
// the features it wrote. `first_row`: the think call's row that
// `inputs[0]` feeds (`inputs[i]` feeds `first_row + i`: write the features
// for those rows, in input order), or `EKT_NO_ID` if the outputs feed no
// recorded row. Record the think call after it as usual
// (`ekt_replay_record` or `_modes`). On error nothing is recorded or
// changed. Allocates nothing.
//
// # Safety
// As `ekt_memory_perceive`; `replay` live; `binding` valid for a read.
enum EktStatus ekt_memory_perceive_recorded(struct EktMemory *memory,
                                            struct EktReplay *replay,
                                            const struct EktPerceptionBinding *binding,
                                            uint32_t first_row,
                                            const struct EktPerceiveInput *inputs,
                                            uint32_t input_count,
                                            const struct EktNoiseEvent *noises,
                                            uint32_t noise_count);

// Copy the outputs of the `row_count` memory rows in `memory_rows` into
// `raw` (`row_count` rows of `row_stride` floats, `raw_len` floats in
// all): raw row `i` gets memory row `memory_rows[i]`'s outputs in the
// binding's columns; other columns are left as the game wrote them.
// Allocates nothing.
//
// # Safety
// `memory` live; `binding` valid for a read; `memory_rows` for
// `row_count` reads; `raw` for `raw_len` writes.
enum EktStatus ekt_memory_write_features(const struct EktMemory *memory,
                                         const struct EktPerceptionBinding *binding,
                                         const uint32_t *memory_rows,
                                         uint32_t row_count,
                                         float *raw,
                                         size_t raw_len,
                                         size_t row_stride);

// Write familiarity and threat into `cands` (`row_count` rows; `cands[i]`
// belongs to memory row `memory_rows[i]`): for every legal target slot
// (`target_mask`), what the row knows of that `target_ids` character (0
// for a stranger) goes to the binding's target feature slots. Allocates
// nothing.
//
// # Safety
// `memory` live; `binding` valid for a read; `memory_rows` and `cands`
// valid for `row_count` reads (and `cands` for writes).
enum EktStatus ekt_memory_write_target_features(const struct EktMemory *memory,
                                                const struct EktPerceptionBinding *binding,
                                                const uint32_t *memory_rows,
                                                uint32_t row_count,
                                                struct EktNpcCandidates *cands);

// Mark the grid cell of `pos` (3 floats) searched for `row`, as an
// `EKT_PERCEIVE_SEARCHING` pulse does for the NPC's own cell (a locker the
// guard opened).
//
// # Safety
// `memory` live; `pos` valid for 3 reads.
enum EktStatus ekt_memory_mark_searched(struct EktMemory *memory, uint32_t row, const float *pos);

// Search waypoints for `row`: of the `waypoint_count` `waypoints`, those
// within `search_radius` of its last-known position (its own position
// without one) whose cell is not searched, nearest first (ties to the
// lower id). Writes up to `max_ids` (at most `EKT_MAX_WAYPOINTS`) ids to
// `out_ids` and their number to `*out_count`. Allocates nothing.
//
// # Safety
// `memory` live; `waypoints` valid for `waypoint_count` reads; `out_ids`
// for `max_ids` writes; `out_count` for a write.
enum EktStatus ekt_memory_propose_search(const struct EktMemory *memory,
                                         uint32_t row,
                                         const struct EktSearchWaypoint *waypoints,
                                         uint32_t waypoint_count,
                                         uint32_t *out_ids,
                                         uint32_t max_ids,
                                         uint32_t *out_count);

// `ekt_memory_propose_search` straight into `cand`'s waypoint slots:
// `waypoint_ids` get the proposals, `waypoint_costs` their distance from
// the search centre, `waypoint_mask` one bit per proposal (the rest
// cleared). `*out_count` (may be NULL) is how many.
//
// # Safety
// `memory` live; `waypoints` valid for `waypoint_count` reads; `cand` for
// a read and a write; `out_count` NULL or valid for a write.
enum EktStatus ekt_memory_fill_search(const struct EktMemory *memory,
                                      uint32_t row,
                                      const struct EktSearchWaypoint *waypoints,
                                      uint32_t waypoint_count,
                                      struct EktNpcCandidates *cand,
                                      uint32_t *out_count);

// A summary of `row` into `*out`: its outputs, last-known position and
// ring sizes.
//
// # Safety
// `memory` live; `out` valid for a write.
enum EktStatus ekt_memory_view(const struct EktMemory *memory,
                               uint32_t row,
                               struct EktMemoryView *out);

// `row`'s `index`-th most recent stimulus (0 = newest) into `*out`;
// `*out_found` is 1, or 0 (and `*out` untouched) when the row holds fewer.
//
// # Safety
// `memory` live; `out` and `out_found` valid for a write.
enum EktStatus ekt_memory_stimulus(const struct EktMemory *memory,
                                   uint32_t row,
                                   uint32_t index,
                                   struct EktStimulus *out,
                                   uint32_t *out_found);

// What `row` knows of character `target_id`: its familiarity and threat,
// each 0 to 1, into `*out_familiarity` and `*out_threat`, and 1 into
// `*out_known`; for a stranger both values are 0 and `*out_known` is 0.
// Any output may be NULL.
//
// # Safety
// `memory` live; the outputs NULL or valid for a write.
enum EktStatus ekt_memory_known_target(const struct EktMemory *memory,
                                       uint32_t row,
                                       uint32_t target_id,
                                       float *out_familiarity,
                                       float *out_threat,
                                       uint32_t *out_known);

// EKIT-AIHASH v1 of every row's perception memory, from `seed`: the part
// of the AI's state that later perceive calls and decisions depend on, for
// a lockstep or rollback checksum next to `ekt_decisions_hash` and
// `ekt_life_hash` (pass the previous hash as `seed` to get one number per
// tick). Allocates nothing. The word order is in `docs/lockstep.md`.
// `*out_hash` is written 0 on failure.
//
// # Safety
// `memory` must be a live handle; `out_hash` valid for a write.
enum EktStatus ekt_memory_hash(const struct EktMemory *memory, uint64_t seed, uint64_t *out_hash);

// Static, NUL-terminated name of perception output `output`
// (`EKT_PERCEPTION_*`: `"suspicion"`, ...), the part after `perceive.` in
// an adapter field; NULL for an unknown index.
const char *ekt_perception_output_name(uint32_t output);

// Write a fresh NPC's routine row to `*out`: needs 0, `group_id` and
// `lead_group_id` `EKT_NO_ID`, the out fields empty.
//
// # Safety
// `out` valid for a write.
enum EktStatus ekt_routine_row_default(struct EktRoutineRow *out);

// The code an order travels under (`EktRoutineRow::order_code`,
// `EktOrderSlot::order_code`): FNV-1a 32 of the NUL-terminated `name`
// (never `EKT_NO_ORDER`). Brains agree on an order by its name.
//
// # Safety
// `name` a valid NUL-terminated string; `out_code` valid for a write.
enum EktStatus ekt_order_code(const char *name, uint32_t *out_code);

// Create an order board for groups `0..max_groups` (at least 1), all
// empty. One board serves one chain of command (or one side); pass it to
// every `ekt_thinker_think_routine` call of that chain. `max_groups` is at
// most 1048576 (`1 << 20`); a larger value returns
// `EKT_STATUS_CAPACITY_EXCEEDED` without allocating.
//
// # Safety
// `out` valid for a pointer write.
enum EktStatus ekt_order_board_create(uint32_t max_groups, struct EktOrderBoard **out);

// Destroy an order board. NULL is a no-op.
//
// # Safety
// `board` must be NULL or a live handle from `ekt_order_board_create`.
void ekt_order_board_destroy(struct EktOrderBoard *board);

// Copy every group's slot (for a save game or `ekt_replay_record_routine`)
// into `out_slots`, up to `max_slots`; `*out_count` (may be NULL) is the
// board's group count.
//
// # Safety
// `board` a live handle; `out_slots` valid for `max_slots` writes (NULL
// allowed when `max_slots == 0`); `out_count` NULL or valid for a write.
enum EktStatus ekt_order_board_slots(const struct EktOrderBoard *board,
                                     struct EktOrderSlot *out_slots,
                                     uint32_t max_slots,
                                     uint32_t *out_count);

// Set group `group`'s slot (loading a save game, a scripted order). An
// all-zero slot empties it. `EKT_STATUS_INVALID_ARGUMENT` for a group past
// the board.
//
// # Safety
// `board` a live handle; `slot` valid for a read.
enum EktStatus ekt_order_board_set(struct EktOrderBoard *board,
                                   uint32_t group,
                                   const struct EktOrderSlot *slot);

// Empty every slot of `board`.
//
// # Safety
// `board` a live handle.
enum EktStatus ekt_order_board_clear(struct EktOrderBoard *board);

// `ekt_thinker_think_cpu` with routines (brain format 17): needs and
// orders, on the caller's thread.
//
// `routine_rows` (`batch_rows` entries, in/out) is each row's
// `EktRoutineRow`; `board` the order board of the rows' groups (NULL: no
// order is read or posted); `pulse` the game's pulse counter. For every
// row whose features and routine row are valid: the schedule block and
// the active order of its `group_id` (as the board was when the call
// started) narrow the legal verbs, unless `ignore_orders` holds (the
// order's left-out verbs pay its cost instead); the block's and the
// order's `bias` lines and each need term (`weight * curve(need)`) are
// added; a decided row's needs take one step with the chosen verb, and the
// chosen verb's `issue` line posts its order to the row's `lead_group_id`.
// The posts are committed after every row: visible from `pulse + 1` on,
// resolved by priority, then issuer `npc_id`, never by row order. A row
// with a non-zero reserved word, a need of the brain's outside `[0, 1]`,
// or a group past the board fails (keeps its decision and its needs).
// Plain calls (`ekt_thinker_think_cpu`) apply the schedule but read every
// need as 0 and no order. Allocates nothing.
//
// # Safety
// As `ekt_thinker_think_cpu`; `routine_rows` valid for `batch_rows` reads
// and writes and not overlapping the other arrays; `board` NULL or a live
// handle used by one thread.
enum EktStatus ekt_thinker_think_routine(struct EktThinker *thinker,
                                         const struct EktBrain *brain,
                                         struct EktRoutineRow *routine_rows,
                                         struct EktOrderBoard *board,
                                         uint64_t pulse,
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

// Record one `ekt_thinker_think_routine` call: what
// `ekt_replay_record_modes` stores (`modes` from `ekt_thinker_modes`, or
// NULL for a brain without modes), plus `pulse`, every row's routine row
// before (`rows_in`) and after (`rows_out`) the call, and the order board
// as it was before the call (`board_before`, `board_groups` slots from
// `ekt_order_board_slots`; NULL and 0 for a call without a board).
// `ekt_replay_check_file` restores the board and re-decides decisions,
// modes and routine rows bit for bit (replay format 10).
//
// # Safety
// As `ekt_replay_record`; `modes` NULL or valid for `batch_rows` reads;
// `rows_in` and `rows_out` valid for `batch_rows` reads; `board_before`
// valid for `board_groups` reads (NULL allowed when 0).
enum EktStatus ekt_replay_record_routine(struct EktReplay *replay,
                                         uint64_t state_version,
                                         uint64_t pulse,
                                         struct EktTensorView raw_or_features,
                                         size_t row_stride,
                                         const struct EktNpcCandidates *candidates,
                                         uint32_t batch_rows,
                                         const struct EktDecision *before,
                                         const struct EktDecision *after,
                                         const struct EktThinkReport *report,
                                         const struct EktModeState *modes,
                                         const struct EktRoutineRow *rows_in,
                                         const struct EktRoutineRow *rows_out,
                                         const struct EktOrderSlot *board_before,
                                         uint32_t board_groups);

// Lint the brains of one chain of command together (`brains`, `count`
// live handles): `order-unread` (an order some brain issues that no brain
// reads with a `when order` line) and `order-never-issued` (a `when order`
// line for an order no brain issues). Writes one `code: message` line per
// finding into `buf` like `ekt_brain_lint` (`*out_len` the full length,
// `*out_count` the findings; either may be NULL).
//
// # Safety
// `brains` valid for `count` reads of live handles; `buf` valid for
// `buf_len` writes (NULL allowed when `buf_len == 0`); `out_len` and
// `out_count` NULL or valid for a write.
enum EktStatus ekt_lint_orders(const struct EktBrain *const *brains,
                               uint32_t count,
                               char *buf,
                               size_t buf_len,
                               size_t *out_len,
                               uint32_t *out_count);

// `ekt_replay_write` into memory: the same self-contained file image (the
// brain, the adapter and the recorded calls, oldest first), byte for byte,
// into `buf`; the game stores it with its own file API.
// The image's size goes to `*out_len` (when non-NULL) whether or not it
// fits; when `buf_len` is too small nothing is written to `buf` and the call
// returns `EKT_STATUS_CAPACITY_EXCEEDED`, so `buf` NULL with `buf_len` 0
// asks for the size. Builds the image to answer: call it off the pulse. It
// allocates the image and `ekt_replay_write`'s scratch, from the
// allocator's answer: when the allocator refuses, it returns
// `EKT_STATUS_CAPACITY_EXCEEDED` ("not enough memory to write the replay
// file") and writes nothing; it never aborts.
//
// # Safety
// `replay` must be a live handle; `buf` NULL or valid for `buf_len` writes;
// `out_len` NULL or valid for a write.
enum EktStatus ekt_replay_write_memory(const struct EktReplay *replay,
                                       uint8_t *buf,
                                       size_t buf_len,
                                       size_t *out_len);

// `ekt_replay_check_file` and `ekt_replay_digest_file` on a replay image in
// memory (`len` bytes at `bytes`, as `ekt_replay_write_memory` or
// `ekt_replay_write` made it): re-decide every record and compare bit for
// bit; the first mismatch is named in `*out_report`. When `out_digest` is
// not NULL it gets the digest `ekt_replay_digest_file` gives (0 on
// failure). Bytes that do not decode return `EKT_STATUS_INVALID_ARGUMENT`.
//
// # Safety
// `bytes` valid for `len` reads; `out_report` valid for a write;
// `out_digest` NULL or valid for a write.
enum EktStatus ekt_replay_check_memory(const uint8_t *bytes,
                                       size_t len,
                                       struct EktReplayReport *out_report,
                                       uint64_t *out_digest);

// `ekt_train_write` into memory: the same file image (the brain and the
// rows, oldest first), byte for byte, into `buf`.
// The image's size goes to `*out_len` (when non-NULL) whether or not it
// fits; when `buf_len` is too small nothing is written to `buf` and the call
// returns `EKT_STATUS_CAPACITY_EXCEEDED`, so `buf` NULL with `buf_len` 0
// asks for the size. Builds the image to answer (an allocation): call it
// off the pulse.
//
// # Safety
// `train` must be a live handle; `buf` NULL or valid for `buf_len` writes;
// `out_len` NULL or valid for a write.
enum EktStatus ekt_train_write_memory(const struct EktTrain *train,
                                      uint8_t *buf,
                                      size_t buf_len,
                                      size_t *out_len);

// `ekt_train_file` in memory: the training log image at `log` (`log_len`
// bytes) and the readable one-layer brain text at `brain_text`
// (`brain_len` bytes; `include` lines need a file and are refused) give the
// new brain as text in `out_buf` (no NUL). The text's size goes to
// `*out_len` (when non-NULL) whether or not it fits; when `out_cap` is too
// small nothing is written and the call returns
// `EKT_STATUS_CAPACITY_EXCEEDED` (`out_buf` NULL with `out_cap` 0 asks for
// the size; the training runs either way). Same settings and result as
// `ekt_train_file`. `out_report` may be NULL.
//
// # Safety
// `log` valid for `log_len` reads, `brain_text` for `brain_len` reads;
// `out_buf` NULL or valid for `out_cap` writes; `out_len` and `out_report`
// NULL or valid for a write.
enum EktStatus ekt_train_memory(const uint8_t *log,
                                size_t log_len,
                                const char *brain_text,
                                size_t brain_len,
                                float learning_rate,
                                uint32_t passes,
                                float max_change,
                                uint8_t *out_buf,
                                size_t out_cap,
                                size_t *out_len,
                                struct EktTrainReport *out_report);

// Route every heap allocation of the library through the game's allocator.
//
// Call it first: before any other ekt call, on one thread, while no other
// ekt call runs. It works only while the library has allocated nothing; once
// it has (any earlier ekt call may allocate), it returns
// `EKT_STATUS_ALLOCATOR_LOCKED` and the system allocator stays, so no block
// is ever freed by an allocator that did not make it. A second call returns
// `EKT_STATUS_ALLOCATOR_LOCKED` too. `malloc_fn` and `free_fn` are required,
// `realloc_fn` is optional, `reserved_tail` must be 0. The struct is copied;
// the callbacks and `user` must stay valid for the life of the process.
//
// A refused call (NULL, a missing callback, a reserved word set) allocates
// nothing, so a correct call after it still succeeds.
//
// A Rust program linking the `ekt` crate allocates in its runtime before
// `main`, so there this always returns `EKT_STATUS_ALLOCATOR_LOCKED`; from a
// C or C++ game that links the library, the first call succeeds. A library
// built without the `alloc-hooks` feature always returns
// `EKT_STATUS_ALLOCATOR_LOCKED`.
//
// Stability: declared in `ekt_experimental.h`, but this function's
// signature will not change in any 1.x release (a change would be a 2.0),
// like the core.
//
// # Safety
// `allocator` must be NULL or valid for a read; its callbacks must behave
// as `EktMallocFn`, `EktReallocFn` and `EktFreeFn` document.
enum EktStatus ekt_set_allocator(const struct EktAllocator *allocator);

// The library's heap use so far into `*out` (see `EktMemoryStats`). Reads
// counters only: allocates nothing, and may be called at any time, from any
// thread, before `ekt_set_allocator` too. All 0 in a library built without
// the `alloc-hooks` feature.
//
// Stability: declared in `ekt_experimental.h`, but this function's
// signature will not change in any 1.x release (a change would be a 2.0),
// like the core.
//
// # Safety
// `out` must be NULL or valid for a write.
enum EktStatus ekt_memory_stats(struct EktMemoryStats *out);

// Send the library's messages to `callback` (NULL: send them nowhere, the
// default). Nothing is ever printed to stdout or stderr, whatever is set
// here. Messages pass the level filter (`ekt_set_log_level`, default
// `EKT_LOG_WARN`). Call it while no other ekt call runs; it allocates
// nothing (so it may come right after `ekt_set_allocator`). In a build with
// the GPU engine it also becomes the logger of wgpu's `log` output, unless
// a Rust host program installed its own logger first.
//
// # Safety
// `callback` must be NULL or behave as `EktLogFn` documents; `user` is
// passed through untouched and must stay valid while the callback is set.
void ekt_set_log_callback(EktLogFn callback, void *user);

// Set the most verbose level sent to the log callback: `EKT_LOG_OFF` (0)
// to `EKT_LOG_TRACE` (5); larger values mean `EKT_LOG_TRACE`. The default
// is `EKT_LOG_WARN`. Allocates nothing.
void ekt_set_log_level(uint32_t level);

// Take time from the game's clock (NULL: back to the platform clock, or to
// none in a `console` build). The clock only feeds `measured_cpu_ns`,
// `wall_ns` and the time budget of `ekt_thinker_think_budget`; decisions
// never read it. Without any clock, those read 0 and a time budget is not
// enforced (use fixed rows). Call it while no other ekt call runs; it
// allocates nothing.
//
// # Safety
// `now_ns` must be NULL or behave as `EktClockFn` documents; `user` must
// stay valid while it is set.
void ekt_set_clock(EktClockFn now_ns, void *user);

// Fill `out` with the defaults (16 MiB data region, 1 ms tick budget, 60 s
// startup/request timeouts, 3 s heartbeat timeout, default ring).
//
// # Safety
// `out` must be valid for a write.
enum EktStatus ekt_remote_options_default(struct EktRemoteOptions *out);

// Start a `ekt-host` helper process and create its engine. Blocks until the
// host is ready or `startup_timeout_ns` passes. `options` may be NULL for
// the defaults. Errors: `EKT_STATUS_HOST_SPAWN_FAILED` (executable not
// found or not startable), `EKT_STATUS_NO_ADAPTER`, `EKT_STATUS_HOST_LOST`
// (the host died or timed out during start-up).
//
// # Safety
// `options` must be NULL or valid (with `host_path` NULL or a valid C
// string); `out` valid for a pointer write.
enum EktStatus ekt_remote_create(const struct EktRemoteOptions *options, struct EktRemote **out);

// Stop the host (asks it to exit, then kills it), reap it and delete the
// shared file. NULL is a no-op.
//
// # Safety
// `remote` must be NULL or a live handle not used afterwards.
void ekt_remote_destroy(struct EktRemote *remote);

// Compile `graph` in the host (tiled matmul). `slice` NULL and `cap_ns` 0:
// one dispatch per op; `slice` set and `cap_ns` 0: sliced under the default
// 2 ms dispatch cap; `cap_ns` > 0: capped (see `ekt_plan_create`).
// Init-time call: blocks up to `request_timeout_ns`. The graph may be
// destroyed afterwards; the plan id stays valid across respawns.
//
// # Safety
// `remote` and `graph` live handles; `slice` NULL or valid; `out_plan`
// valid for a write.
enum EktStatus ekt_remote_plan_create(struct EktRemote *remote,
                                      const struct EktGraph *graph,
                                      const struct EktSliceOptions *slice,
                                      uint64_t cap_ns,
                                      uint32_t *out_plan);

// Free a plan in the host (init-time call). `EKT_STATUS_BUSY` while a job of
// it is in flight.
//
// # Safety
// `remote` must be a live handle.
enum EktStatus ekt_remote_plan_destroy(struct EktRemote *remote, uint32_t plan);

// Copy the inputs to shared memory and start a job. Never waits.
// `EKT_STATUS_BUSY` if a job is still unread. `*out_ticket` is never 0.
//
// # Safety
// `remote` live; `inputs` as for `ekt_plan_run`; `out_ticket` valid.
enum EktStatus ekt_remote_submit(struct EktRemote *remote,
                                 uint32_t plan,
                                 const struct EktTensorView *inputs,
                                 size_t n_inputs,
                                 uint64_t *out_ticket);

// Non-blocking: `*out_ready` = 1 when the job can be read. Returns
// `EKT_STATUS_HOST_LOST` if the host died or hung, or the job's error.
//
// # Safety
// `remote` live; `out_ready` valid for a write.
enum EktStatus ekt_remote_poll(struct EktRemote *remote, uint64_t ticket, uint32_t *out_ready);

// Copy a finished job's outputs and retire the ticket. Never waits:
// `EKT_STATUS_NOT_READY` if unfinished.
//
// # Safety
// `remote` live; `outputs` as for `ekt_plan_run`.
enum EktStatus ekt_remote_read(struct EktRemote *remote,
                               uint32_t plan,
                               uint64_t ticket,
                               const struct EktTensorViewMut *outputs,
                               size_t n_outputs);

// Non-blocking health check: `EKT_STATUS_OK` or `EKT_STATUS_HOST_LOST`.
//
// # Safety
// `remote` must be a live handle.
enum EktStatus ekt_remote_check(struct EktRemote *remote);

// Whether the host has a GPU engine (`gpu_mode` and what the machine has).
// `0`: the helper runs CPU-only.
//
// # Safety
// `remote` live; `out_has_gpu` valid for a write.
enum EktStatus ekt_remote_has_gpu(struct EktRemote *remote, uint32_t *out_has_gpu);

// Stop the old host if needed, start a new one, re-create every plan and
// re-load every brain (plan and brain ids stay valid). If one fails the rest
// are still tried and the first error is returned.
// Init-time call (blocks up to the start-up and request timeouts).
//
// # Safety
// `remote` must be a live handle.
enum EktStatus ekt_remote_respawn(struct EktRemote *remote);

// Hard-kill the host process (as a crash would), for tests and demos. The
// loss is then detected by the next calls like any other crash.
//
// # Safety
// `remote` must be a live handle.
enum EktStatus ekt_remote_kill_host(struct EktRemote *remote);

// Load a readable utility text brain (and, if `adapter_path` is not NULL, its
// observation adapter) into the host, and size the host's CPU thinker for
// `max_batch` rows and `max_trace` sampled traces. Both files are parsed and
// checked here and in the host; a bad file returns
// `EKT_STATUS_INVALID_ARGUMENT` with the plain, line-numbered message in
// `ekt_last_error_message`. `EKT_STATUS_INVALID_ARGUMENT` also when the rows
// do not fit `data_bytes`. Init-time call. `*out_brain` stays valid across
// `ekt_remote_respawn`.
//
// `threads` sizes the host thinker's threads as `ekt_thinker_create` does:
// 0 and 1 = single-threaded, `EKT_THREADS_PER_CORE` = one per core of the
// host machine, n = n (at most 64). The threads live in the helper process, so a game
// whose engine forbids libraries from spawning threads in the tick still
// gets a multi-core thinker; same ids, scores and traces as one thread.
//
// `gpu_rows` (`1..=max_batch`; `0` = none) also prepares a GPU thinker in the
// host, so `ekt_remote_think_gpu` runs the brain's layers on the host's GPU
// with the same three ids. The helper owns the GPU; the game process never
// touches it.
//
// # Safety
// `remote` live; `brain_path` a valid C string; `adapter_path` NULL or a
// valid C string; `out_brain` valid for a write.
enum EktStatus ekt_remote_brain_load_file(struct EktRemote *remote,
                                          const char *brain_path,
                                          const char *adapter_path,
                                          uint32_t max_batch,
                                          uint32_t max_trace,
                                          uint32_t threads,
                                          uint32_t gpu_rows,
                                          uint32_t *out_brain);

// Threads the host's thinker runs `brain` on (`ekt_thinker_threads` of the
// host's thinker).
//
// # Safety
// `remote` live; `out_threads` valid for a write.
enum EktStatus ekt_remote_brain_threads(struct EktRemote *remote,
                                        uint32_t brain,
                                        uint32_t *out_threads);

// Free a brain in the host. Init-time call.
//
// # Safety
// `remote` must be a live handle.
enum EktStatus ekt_remote_brain_destroy(struct EktRemote *remote, uint32_t brain);

// `ekt_thinker_think_cpu` in the host: same arguments (the row stride and
// adapter were fixed by `ekt_remote_brain_load_file`), same ids, scores and
// traces bit for bit. Stricter on buffers: `raw_or_features` must hold exactly
// `batch_rows * stride` floats (in-process, a short buffer fails only the
// missing rows). The client checks every returned decision is unchanged or
// legal (verb unmasked, target and waypoint nominated or `EKT_NO_ID`), else
// `EKT_STATUS_PROTOCOL_ERROR` and nothing is written. Waits for the host's answer, bounded by `request_timeout_ns`;
// `EKT_STATUS_BUSY` while a GPU job is in flight; `EKT_STATUS_HOST_LOST` if
// the host died. Allocates nothing on success. `out_decisions` is in/out.
// Feed `*out_report` to `ekt_decisions_apply`.
//
// # Safety
// `remote` live; views valid for their `len` reads; `candidates` valid for
// `batch_rows` reads; `out_decisions` valid for `batch_rows` reads/writes;
// `out_traces` NULL (when `max_traces_out == 0`) or valid for
// `max_traces_out` writes; `out_report` NULL or valid for a write. Output
// buffers must not overlap any input.
enum EktStatus ekt_remote_think_cpu(struct EktRemote *remote,
                                    uint32_t brain,
                                    uint64_t state_version,
                                    struct EktTensorView raw_or_features,
                                    const struct EktNpcCandidates *candidates,
                                    uint32_t batch_rows,
                                    struct EktDecision *out_decisions,
                                    struct EktTraceEntry *out_traces,
                                    size_t max_traces_out,
                                    struct EktThinkReport *out_report);

// `ekt_thinker_think_gpu` in the host: `ekt_remote_think_cpu` with the brain's
// layers on the host's GPU (the slot's GPU thinker from
// `gpu_rows` of `ekt_remote_brain_load_file`, `batch_rows <= gpu_rows`), the same three
// ids except where two verbs tie within GPU float noise; `used_gpu = 1`.
//
// # Safety
// As `ekt_remote_think_cpu`.
enum EktStatus ekt_remote_think_gpu(struct EktRemote *remote,
                                    uint32_t brain,
                                    uint64_t state_version,
                                    struct EktTensorView raw_or_features,
                                    const struct EktNpcCandidates *candidates,
                                    uint32_t batch_rows,
                                    struct EktDecision *out_decisions,
                                    struct EktTraceEntry *out_traces,
                                    size_t max_traces_out,
                                    struct EktThinkReport *out_report);

// `ekt_thinker_think_life` in the host: `ekt_remote_think_cpu` on the
// life path against life table `life` (`ekt_remote_life_create`).
// `residents[r]` is row `r`'s resident, `pulse` the game's sim pulse. Same
// ids, scores and traces as in-process on the same table history.
//
// # Safety
// As `ekt_remote_think_cpu`; `residents` valid for `batch_rows` reads.
enum EktStatus ekt_remote_think_cpu_life(struct EktRemote *remote,
                                         uint32_t brain,
                                         uint32_t life,
                                         const uint32_t *residents,
                                         uint64_t pulse,
                                         uint64_t state_version,
                                         struct EktTensorView raw_or_features,
                                         const struct EktNpcCandidates *candidates,
                                         uint32_t batch_rows,
                                         struct EktDecision *out_decisions,
                                         struct EktTraceEntry *out_traces,
                                         size_t max_traces_out,
                                         struct EktThinkReport *out_report);

// `ekt_thinker_think_budget` through the host: walk `crowd` over its
// population (`candidates` and `decisions` hold `population` rows,
// `raw_or_features` `population * stride` floats), deciding as many NPCs as
// fit `budget_ns` (or exactly the crowd's fixed rows) in chunks of at most
// the brain's `max_batch`, each one `ekt_remote_think_cpu`. The time
// measured is the game's: the round trips included. Traces of all chunks
// are written to `out_traces` in row order (`trace_count` says how many).
// Feed `*out_report` to `ekt_budget_apply`. Same decisions as the in-process
// filler in fixed-rows mode. Allocates nothing on success.
//
// # Safety
// `remote` and `crowd` live and not aliased during the call; buffers as
// `ekt_remote_think_cpu` with `population` for `batch_rows`.
enum EktStatus ekt_remote_think_budget(struct EktRemote *remote,
                                       uint32_t brain,
                                       struct EktCrowd *crowd,
                                       uint64_t budget_ns,
                                       uint64_t state_version,
                                       struct EktTensorView raw_or_features,
                                       const struct EktNpcCandidates *candidates,
                                       struct EktDecision *decisions,
                                       struct EktTraceEntry *out_traces,
                                       size_t max_traces_out,
                                       struct EktBudgetReport *out_report);

// Create a life table of `max_residents` residents in the host
// (`ekt_life_create` there). Init-time call. Independent of the brain slots,
// like `EktLife` is of a brain: a hot-swapped brain keeps thinking against
// the same residents. Re-created empty by `ekt_remote_respawn`.
//
// # Safety
// `remote` live; `out_life` valid for a write.
enum EktStatus ekt_remote_life_create(struct EktRemote *remote,
                                      uint32_t max_residents,
                                      uint32_t *out_life);

// Free a life table in the host. Init-time call.
//
// # Safety
// `remote` must be a live handle.
enum EktStatus ekt_remote_life_destroy(struct EktRemote *remote, uint32_t life);

// `ekt_life_push_event` in the host: one small request, answered before it
// returns. Allocates nothing on success.
//
// # Safety
// `remote` must be a live handle.
enum EktStatus ekt_remote_life_push_event(struct EktRemote *remote,
                                          uint32_t life,
                                          uint32_t resident,
                                          uint32_t event_id);

// `ekt_life_clear` in the host.
//
// # Safety
// `remote` must be a live handle.
enum EktStatus ekt_remote_life_clear(struct EktRemote *remote, uint32_t life, uint32_t resident);

// `ekt_life_info` in the host: the resident's snapshot into `*out`.
//
// # Safety
// `remote` live; `out` valid for a write.
enum EktStatus ekt_remote_life_info(struct EktRemote *remote,
                                    uint32_t life,
                                    uint32_t resident,
                                    struct EktResidentInfo *out);

// Hot-swap slots through the host (`ekt_slots_create` + the host): load the
// live pair from files into a host brain slot sized by `max_batch`,
// `max_trace` and `threads` (as `ekt_remote_brain_load_file`) and
// keep a copy here with the held-out replay rows for the stage check. The
// game thinks with `ekt_remote_slots_live`. Init-time call.
//
// # Safety
// `remote` live; paths NUL-terminated; `replay_raw` valid for its `len`
// float reads; `replay` valid for `replay_rows` reads; `out` valid for a
// pointer write.
enum EktStatus ekt_remote_slots_create(struct EktRemote *remote,
                                       const char *brain_path,
                                       const char *adapter_path,
                                       struct EktTensorView replay_raw,
                                       size_t row_stride,
                                       const struct EktNpcCandidates *replay,
                                       uint32_t replay_rows,
                                       uint32_t max_batch,
                                       uint32_t max_trace,
                                       uint32_t threads,
                                       struct EktRemoteSlots **out);

// Free the slots. With a live `remote`, both host brain slots are unloaded
// first (init-time call) and an unload failure is returned (the slots are
// freed either way); with `remote` NULL only the local copy is freed (after
// the remote handle is gone). NULL `slots` is a no-op.
//
// # Safety
// `slots` must be NULL or a handle from `ekt_remote_slots_create` not freed
// before; `remote` NULL or the live handle the slots were created on.
enum EktStatus ekt_remote_slots_destroy(struct EktRemote *remote, struct EktRemoteSlots *slots);

// `ekt_slots_stage_files` through the host: check the new pair against the
// live one here (compatibility, held-out replay) and, if it passes, load it
// into the host's inactive slot. Off the tick and off the pulse. On any
// error nothing is staged and the live slot is untouched.
//
// # Safety
// `remote` and `slots` live; paths NUL-terminated; `out_report` NULL or
// valid for a write.
enum EktStatus ekt_remote_slots_stage_files(struct EktRemote *remote,
                                            struct EktRemoteSlots *slots,
                                            const char *brain_path,
                                            const char *adapter_path,
                                            struct EktStageReport *out_report);

// `ekt_slots_flip` through the host: at a pulse boundary, make the staged
// pair live. `*out_flipped` is 1 if it flipped, 0 if nothing was staged.
// Sends nothing; allocates nothing.
//
// # Safety
// `slots` live; `out_flipped` NULL or valid for a write.
enum EktStatus ekt_remote_slots_flip(struct EktRemoteSlots *slots, uint32_t *out_flipped);

// The host brain slot the game thinks with (changes at every flip) and the
// number of flips so far.
//
// # Safety
// `slots` live; `out_brain` valid for a write; `out_generation` NULL or
// valid for a write.
enum EktStatus ekt_remote_slots_live(const struct EktRemoteSlots *slots,
                                     uint32_t *out_brain,
                                     uint64_t *out_generation);

// Name channel `channel_id` ("positions"): reports show the name instead
// of the number. 1 to `EKT_SYNC_MAX_NAME_LEN` UTF-8 bytes; naming again
// renames. Allowed at any time; changes no hash.
//
// # Safety
// `log` live; `channel_name` NUL-terminated.
enum EktStatus ekt_sync_name_channel(struct EktSyncLog *log,
                                     uint32_t channel_id,
                                     const char *channel_name);

// Record one `uint32_t` (little-endian whatever the CPU).
//
// # Safety
// `log` live.
enum EktStatus ekt_sync_record_u32(struct EktSyncLog *log,
                                   uint32_t channel_id,
                                   uint64_t entity_id,
                                   uint32_t value);

// Record one `uint64_t`.
//
// # Safety
// `log` live.
enum EktStatus ekt_sync_record_u64(struct EktSyncLog *log,
                                   uint32_t channel_id,
                                   uint64_t entity_id,
                                   uint64_t value);

// Record one `float`, by its bits (`-0.0` and `0.0` differ; NaN payloads
// count unless `EKT_SYNC_CANONICAL_NAN`).
//
// # Safety
// `log` live.
enum EktStatus ekt_sync_record_f32(struct EktSyncLog *log,
                                   uint32_t channel_id,
                                   uint64_t entity_id,
                                   float value);

// Record one `double`, by its bits.
//
// # Safety
// `log` live.
enum EktStatus ekt_sync_record_f64(struct EktSyncLog *log,
                                   uint32_t channel_id,
                                   uint64_t entity_id,
                                   double value);

// Record `count` `uint32_t`s as one record. `values` may be NULL when
// `count == 0`.
//
// # Safety
// `log` live; `values` valid for `count` reads.
enum EktStatus ekt_sync_record_u32s(struct EktSyncLog *log,
                                    uint32_t channel_id,
                                    uint64_t entity_id,
                                    const uint32_t *values,
                                    size_t count);

// Record `count` `uint64_t`s as one record.
//
// # Safety
// `log` live; `values` valid for `count` reads.
enum EktStatus ekt_sync_record_u64s(struct EktSyncLog *log,
                                    uint32_t channel_id,
                                    uint64_t entity_id,
                                    const uint64_t *values,
                                    size_t count);

// Record `count` `int32_t`s as one record.
//
// # Safety
// `log` live; `values` valid for `count` reads.
enum EktStatus ekt_sync_record_i32s(struct EktSyncLog *log,
                                    uint32_t channel_id,
                                    uint64_t entity_id,
                                    const int32_t *values,
                                    size_t count);

// Record `count` `int64_t`s as one record.
//
// # Safety
// `log` live; `values` valid for `count` reads.
enum EktStatus ekt_sync_record_i64s(struct EktSyncLog *log,
                                    uint32_t channel_id,
                                    uint64_t entity_id,
                                    const int64_t *values,
                                    size_t count);

// Record `count` `float`s (a position, a velocity) as one record, by their
// bits.
//
// # Safety
// `log` live; `values` valid for `count` reads.
enum EktStatus ekt_sync_record_f32s(struct EktSyncLog *log,
                                    uint32_t channel_id,
                                    uint64_t entity_id,
                                    const float *values,
                                    size_t count);

// Record `count` `double`s as one record, by their bits.
//
// # Safety
// `log` live; `values` valid for `count` reads.
enum EktStatus ekt_sync_record_f64s(struct EktSyncLog *log,
                                    uint32_t channel_id,
                                    uint64_t entity_id,
                                    const double *values,
                                    size_t count);

// Channel `channel_id`'s hash and record count in the last ended tick (to
// exchange per channel, or to narrow a mismatch without a file). Both are
// 0 when the channel recorded nothing in that tick. `out_count` may be
// NULL.
//
// # Safety
// `log` live; `out_hash` valid for a write; `out_count` NULL or valid for
// a write.
enum EktStatus ekt_sync_channel_hash(const struct EktSyncLog *log,
                                     uint32_t channel_id,
                                     uint64_t *out_hash,
                                     uint32_t *out_count);

// Counters: ticks begun, stored, dropped and truncated; storage used.
//
// # Safety
// `log` live; `out` valid for a write.
enum EktStatus ekt_sync_stats(const struct EktSyncLog *log, struct EktSyncStats *out);

// Forget every stored tick and counter (channel names stay); the next tick
// may have any number.
//
// # Safety
// `log` live.
enum EktStatus ekt_sync_clear(struct EktSyncLog *log);

// Compare two `.ekitsync` files of one session (two machines, two builds):
// ticks are matched by number, and the first common tick whose hash
// differs is taken apart down to the channel, record, entity and byte.
// `ekit-check --first-divergence a.ekitsync b.ekitsync` prints the same
// with names and decoded values. Allocates (a tool, not a per-tick call).
//
// # Safety
// `a` valid for `a_len` reads, `b` for `b_len`; `out` valid for a write.
enum EktStatus ekt_sync_first_divergence(const uint8_t *a,
                                         size_t a_len,
                                         const uint8_t *b,
                                         size_t b_len,
                                         struct EktSyncDivergence *out);

// Generate the population of a `.census` spec (`spec_len` bytes of UTF-8
// text; see docs/census.md): the same spec and seed give the same
// population, bit for bit, on every platform. `flags` is 0 or
// `EKT_CENSUS_SEED_OVERRIDE` (use `seed` instead of the spec's seed).
//
// `brain` may be NULL. With a brain, `style_ids` are the brain's style ids
// (the spec's unnamed default style is the brain's style 0) and a census
// style the brain lacks is `EKT_STATUS_INVALID_ARGUMENT`; `param_feature_ids`
// name each param's feature column in the brain's rows.
//
// `*out_info` (may be NULL) is written first, so a call with `buffers ==
// NULL` sizes the buffers. A buffer smaller than it needs is
// `EKT_STATUS_CAPACITY_EXCEEDED` (`param_stride < param_count`:
// `EKT_STATUS_SHAPE_MISMATCH`) and nothing is written to any buffer. A spec
// error names its line (`census line 7: ...`). Allocates while it runs.
//
// # Safety
// `spec` valid for `spec_len` bytes; `brain` NULL or a live handle;
// `buffers` NULL or valid for a read, its non-NULL pointers valid for the
// writes its capacities describe; `out_info` NULL or valid for a write.
enum EktStatus ekt_census_generate(const char *spec,
                                   size_t spec_len,
                                   uint64_t seed,
                                   uint32_t flags,
                                   const struct EktBrain *brain,
                                   const struct EktCensusBuffers *buffers,
                                   struct EktCensusInfo *out_info);

// Copy the NUL-terminated name at `index` of one `EKT_CENSUS_NAME_*` kind
// of a `.census` spec into `buf` (up to `buf_len` bytes, always
// NUL-terminated when `buf_len > 0`; `*out_len`, if non-NULL, is the full
// length excluding NUL). The counts are in `EktCensusInfo`. An unknown kind
// or an index past the count is `EKT_STATUS_INVALID_ARGUMENT`.
//
// # Safety
// `spec` valid for `spec_len` bytes; `buf` valid for `buf_len` writes (NULL
// allowed when `buf_len == 0`); `out_len` NULL or valid for a write.
enum EktStatus ekt_census_name(const char *spec,
                               size_t spec_len,
                               uint32_t kind,
                               uint32_t index,
                               char *buf,
                               size_t buf_len,
                               size_t *out_len);

// Check a `.census` spec against the brain that will play it: params the
// brain never reads (`unread-param`), `times` params the census does not
// set (`unset-param`), census styles the brain lacks (`unknown-style`) and
// brain styles the census never assigns (`unused-style`). Writes one
// `code: message` line per finding, each ending in `\n`, into `buf` (up to
// `buf_len` bytes, always NUL-terminated when `buf_len > 0`). `*out_len`
// (may be NULL) is the full text length in bytes (excluding NUL);
// `*out_count` (may be NULL) the number of findings, 0 when they match.
// Call with `buf_len == 0` to size the buffer.
//
// # Safety
// `spec` valid for `spec_len` bytes; `brain` a live handle; `buf` valid for
// `buf_len` writes (NULL allowed when `buf_len == 0`); `out_len` and
// `out_count` NULL or valid for a write.
enum EktStatus ekt_census_check(const char *spec,
                                size_t spec_len,
                                const struct EktBrain *brain,
                                char *buf,
                                size_t buf_len,
                                size_t *out_len,
                                uint32_t *out_count);

// Open the replay at `path` for reading (any format 1 to 13). Reads and
// decodes the whole file here, as `ekt_replay_check_file` does: call it off
// the pulse. It allocates the file's bytes and its decoded calls (about
// the size of the file expanded to format 12). A file that cannot be read
// or does not decode (truncated, corrupt, not a replay) returns
// `EKT_STATUS_INVALID_ARGUMENT` with a plain message and `*out` NULL.
//
// # Safety
// `path` a valid NUL-terminated string; `out` valid for a pointer write.
enum EktStatus ekt_replay_reader_open_file(const char *path, struct EktReplayReader **out);

// `ekt_replay_reader_open_file` on a replay image in memory (`len` bytes
// at `bytes`, as `ekt_replay_write_memory` or `ekt_replay_write` made it).
// The reader keeps no pointer to `bytes`.
//
// # Safety
// `bytes` valid for `len` reads; `out` valid for a pointer write.
enum EktStatus ekt_replay_reader_open_memory(const uint8_t *bytes,
                                             size_t len,
                                             struct EktReplayReader **out);

// Destroy a reader (the arrays its calls pointed at go with it). NULL is a
// no-op.
//
// # Safety
// `reader` must be NULL or a live handle from `ekt_replay_reader_open_*`.
void ekt_replay_reader_destroy(struct EktReplayReader *reader);

// Hand back the next recorded call, oldest first: `*out_has_call` is 1
// and `*out_call` describes it. After the last call `*out_has_call` is 0
// and `*out_call` is all 0 and NULL (its `struct_size` set), and every
// later `next` says the same. Perception records and life events between
// calls are not calls: the call after them says they were there
// (`EKT_REPLAY_RECORD_PERCEPTION`, `EKT_REPLAY_RECORD_LIFE`).
//
// `out_call->struct_size` must be at least `sizeof(EktReplayCall)` of this
// header (`EKT_STATUS_INVALID_ARGUMENT` otherwise, nothing written); the
// library writes `sizeof(EktReplayCall)` bytes of its own version and that
// size to `struct_size`.
//
// # Safety
// `reader` a live handle; `out_has_call` valid for a write; `out_call`
// valid for `out_call->struct_size` bytes of reads and writes.
enum EktStatus ekt_replay_reader_next(struct EktReplayReader *reader,
                                      uint32_t *out_has_call,
                                      struct EktReplayCall *out_call);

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

EKT_LAYOUT(sizeof(EktRingConfig) == 64);
EKT_LAYOUT64(EKT_ALIGNOF(EktRingConfig) == 8);
EKT_LAYOUT(offsetof(EktRingConfig, frames_in_flight) == 0);
EKT_LAYOUT(offsetof(EktRingConfig, max_dispatches) == 4);
EKT_LAYOUT(offsetof(EktRingConfig, arena_bytes) == 8);
EKT_LAYOUT(offsetof(EktRingConfig, upload_bytes) == 16);
EKT_LAYOUT(offsetof(EktRingConfig, readback_bytes) == 24);
EKT_LAYOUT(offsetof(EktRingConfig, reserved_tail) == 32);

EKT_LAYOUT(sizeof(EktEngineOptions) == 48);
EKT_LAYOUT64(EKT_ALIGNOF(EktEngineOptions) == 8);
EKT_LAYOUT(offsetof(EktEngineOptions, gpu_timing) == 0);
EKT_LAYOUT(offsetof(EktEngineOptions, reserved) == 4);
EKT_LAYOUT(offsetof(EktEngineOptions, max_binding_bytes) == 8);
EKT_LAYOUT(offsetof(EktEngineOptions, reserved_tail) == 16);

EKT_LAYOUT(sizeof(EktSliceOptions) == 48);
EKT_LAYOUT64(EKT_ALIGNOF(EktSliceOptions) == 8);
EKT_LAYOUT(offsetof(EktSliceOptions, max_elementwise_elems) == 0);
EKT_LAYOUT(offsetof(EktSliceOptions, reserved) == 4);
EKT_LAYOUT(offsetof(EktSliceOptions, max_matmul_macs) == 8);
EKT_LAYOUT(offsetof(EktSliceOptions, reserved_tail) == 16);

EKT_LAYOUT(sizeof(EktTickReport) == 96);
EKT_LAYOUT64(EKT_ALIGNOF(EktTickReport) == 8);
EKT_LAYOUT(offsetof(EktTickReport, dispatches) == 0);
EKT_LAYOUT(offsetof(EktTickReport, waiting_for_gpu) == 4);
EKT_LAYOUT(offsetof(EktTickReport, finished_submitting) == 8);
EKT_LAYOUT(offsetof(EktTickReport, jobs_pending) == 12);
EKT_LAYOUT(offsetof(EktTickReport, previous_slice_dispatches) == 16);
EKT_LAYOUT(offsetof(EktTickReport, reserved) == 20);
EKT_LAYOUT(offsetof(EktTickReport, estimated_gpu_ns) == 24);
EKT_LAYOUT(offsetof(EktTickReport, previous_slice_gpu_ns) == 32);
EKT_LAYOUT(offsetof(EktTickReport, previous_slice_max_dispatch_ns) == 40);
EKT_LAYOUT(offsetof(EktTickReport, cap_overruns) == 48);
EKT_LAYOUT(offsetof(EktTickReport, worst_dispatch_ns) == 56);
EKT_LAYOUT(offsetof(EktTickReport, reserved_tail) == 64);

EKT_LAYOUT64(sizeof(EktTensorViewMut) == 16);
EKT_LAYOUT64(EKT_ALIGNOF(EktTensorViewMut) == 8);
EKT_LAYOUT64(offsetof(EktTensorViewMut, data) == 0);
EKT_LAYOUT64(offsetof(EktTensorViewMut, len) == 8);

EKT_LAYOUT(sizeof(EktTicket) == 24);
EKT_LAYOUT64(EKT_ALIGNOF(EktTicket) == 8);
EKT_LAYOUT(offsetof(EktTicket, engine_id) == 0);
EKT_LAYOUT(offsetof(EktTicket, generation) == 8);
EKT_LAYOUT(offsetof(EktTicket, slot) == 16);
EKT_LAYOUT(offsetof(EktTicket, reserved) == 20);

EKT_LAYOUT(sizeof(EktResidentInfo) == 104);
EKT_LAYOUT64(EKT_ALIGNOF(EktResidentInfo) == 8);
EKT_LAYOUT(offsetof(EktResidentInfo, goal_id) == 0);
EKT_LAYOUT(offsetof(EktResidentInfo, goal_target_id) == 4);
EKT_LAYOUT(offsetof(EktResidentInfo, plan) == 8);
EKT_LAYOUT(offsetof(EktResidentInfo, plan_step) == 40);
EKT_LAYOUT(offsetof(EktResidentInfo, interrupted) == 44);
EKT_LAYOUT(offsetof(EktResidentInfo, progress) == 48);
EKT_LAYOUT(offsetof(EktResidentInfo, pulses_on_goal) == 52);
EKT_LAYOUT(offsetof(EktResidentInfo, deadline_pulse) == 56);
EKT_LAYOUT(offsetof(EktResidentInfo, memory) == 64);
EKT_LAYOUT(offsetof(EktResidentInfo, memory_len) == 96);
EKT_LAYOUT(offsetof(EktResidentInfo, reserved) == 100);

EKT_LAYOUT(sizeof(EktStageReport) == 48);
EKT_LAYOUT64(EKT_ALIGNOF(EktStageReport) == 4);
EKT_LAYOUT(offsetof(EktStageReport, replay_rows) == 0);
EKT_LAYOUT(offsetof(EktStageReport, changed_rows) == 4);
EKT_LAYOUT(offsetof(EktStageReport, brain_version) == 8);
EKT_LAYOUT(offsetof(EktStageReport, reserved) == 12);
EKT_LAYOUT(offsetof(EktStageReport, reserved_tail) == 16);

EKT_LAYOUT(sizeof(EktWarmupReport) == 176);
EKT_LAYOUT64(EKT_ALIGNOF(EktWarmupReport) == 8);
EKT_LAYOUT(offsetof(EktWarmupReport, graphs) == 0);
EKT_LAYOUT(offsetof(EktWarmupReport, dispatches) == 4);
EKT_LAYOUT(offsetof(EktWarmupReport, wall_ns) == 8);
EKT_LAYOUT(offsetof(EktWarmupReport, first_run_ns) == 16);
EKT_LAYOUT(offsetof(EktWarmupReport, second_run_ns) == 80);
EKT_LAYOUT(offsetof(EktWarmupReport, reserved_tail) == 144);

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

EKT_LAYOUT(sizeof(EktCutoffReport) == 216);
EKT_LAYOUT64(EKT_ALIGNOF(EktCutoffReport) == 8);
EKT_LAYOUT(offsetof(EktCutoffReport, sizes_measured) == 0);
EKT_LAYOUT(offsetof(EktCutoffReport, cutoff_rows) == 4);
EKT_LAYOUT(offsetof(EktCutoffReport, gpu_max_batch) == 8);
EKT_LAYOUT(offsetof(EktCutoffReport, runs) == 12);
EKT_LAYOUT(offsetof(EktCutoffReport, wall_ns) == 16);
EKT_LAYOUT(offsetof(EktCutoffReport, rows) == 24);
EKT_LAYOUT(offsetof(EktCutoffReport, cpu_ns) == 56);
EKT_LAYOUT(offsetof(EktCutoffReport, gpu_ns) == 120);
EKT_LAYOUT(offsetof(EktCutoffReport, reserved_tail) == 184);

EKT_LAYOUT(sizeof(EktSharesReport) == 80);
EKT_LAYOUT64(EKT_ALIGNOF(EktSharesReport) == 8);
EKT_LAYOUT(offsetof(EktSharesReport, budget_ns) == 0);
EKT_LAYOUT(offsetof(EktSharesReport, spent_ns) == 8);
EKT_LAYOUT(offsetof(EktSharesReport, remaining_ns) == 16);
EKT_LAYOUT(offsetof(EktSharesReport, brains_done) == 24);
EKT_LAYOUT(offsetof(EktSharesReport, overrun) == 28);
EKT_LAYOUT(offsetof(EktSharesReport, frames) == 32);
EKT_LAYOUT(offsetof(EktSharesReport, overruns) == 40);
EKT_LAYOUT(offsetof(EktSharesReport, reserved_tail) == 48);

EKT_LAYOUT(sizeof(EktFollowReport) == 48);
EKT_LAYOUT64(EKT_ALIGNOF(EktFollowReport) == 4);
EKT_LAYOUT(offsetof(EktFollowReport, followers) == 0);
EKT_LAYOUT(offsetof(EktFollowReport, copied) == 4);
EKT_LAYOUT(offsetof(EktFollowReport, kept) == 8);
EKT_LAYOUT(offsetof(EktFollowReport, reserved) == 12);
EKT_LAYOUT(offsetof(EktFollowReport, reserved_tail) == 16);

EKT_LAYOUT(sizeof(EktSquadRow) == 32);
EKT_LAYOUT64(EKT_ALIGNOF(EktSquadRow) == 4);
EKT_LAYOUT(offsetof(EktSquadRow, squad_id) == 0);
EKT_LAYOUT(offsetof(EktSquadRow, role_id) == 4);
EKT_LAYOUT(offsetof(EktSquadRow, role_age_pulses) == 8);
EKT_LAYOUT(offsetof(EktSquadRow, token_id) == 12);
EKT_LAYOUT(offsetof(EktSquadRow, target_id) == 16);
EKT_LAYOUT(offsetof(EktSquadRow, target_age_pulses) == 20);
EKT_LAYOUT(offsetof(EktSquadRow, reserved) == 24);

EKT_LAYOUT(sizeof(EktTrainReport) == 64);
EKT_LAYOUT64(EKT_ALIGNOF(EktTrainReport) == 4);
EKT_LAYOUT(offsetof(EktTrainReport, rows) == 0);
EKT_LAYOUT(offsetof(EktTrainReport, rows_used) == 4);
EKT_LAYOUT(offsetof(EktTrainReport, rows_skipped) == 8);
EKT_LAYOUT(offsetof(EktTrainReport, passes) == 12);
EKT_LAYOUT(offsetof(EktTrainReport, weights_changed) == 16);
EKT_LAYOUT(offsetof(EktTrainReport, dropped_before) == 20);
EKT_LAYOUT(offsetof(EktTrainReport, mean_reward) == 24);
EKT_LAYOUT(offsetof(EktTrainReport, max_abs_change) == 28);
EKT_LAYOUT(offsetof(EktTrainReport, reserved_tail) == 32);

EKT_LAYOUT(sizeof(EktCompactRow) == 96);
EKT_LAYOUT64(EKT_ALIGNOF(EktCompactRow) == 4);
EKT_LAYOUT(offsetof(EktCompactRow, npc_id) == 0);
EKT_LAYOUT(offsetof(EktCompactRow, interrupt) == 4);
EKT_LAYOUT(offsetof(EktCompactRow, trace_sample) == 8);
EKT_LAYOUT(offsetof(EktCompactRow, goal_id) == 12);
EKT_LAYOUT(offsetof(EktCompactRow, plan_step) == 16);
EKT_LAYOUT(offsetof(EktCompactRow, goal_age_pulses) == 20);
EKT_LAYOUT(offsetof(EktCompactRow, style_id) == 24);
EKT_LAYOUT(offsetof(EktCompactRow, last_verb_id) == 28);
EKT_LAYOUT(offsetof(EktCompactRow, verb_age_pulses) == 32);
EKT_LAYOUT(offsetof(EktCompactRow, prev_verb_id) == 36);
EKT_LAYOUT(offsetof(EktCompactRow, variety_seed) == 40);
EKT_LAYOUT(offsetof(EktCompactRow, first_target) == 44);
EKT_LAYOUT(offsetof(EktCompactRow, target_count) == 48);
EKT_LAYOUT(offsetof(EktCompactRow, first_waypoint) == 52);
EKT_LAYOUT(offsetof(EktCompactRow, waypoint_count) == 56);
EKT_LAYOUT(offsetof(EktCompactRow, first_legal) == 60);
EKT_LAYOUT(offsetof(EktCompactRow, legal_count) == 64);
EKT_LAYOUT(offsetof(EktCompactRow, mode_id) == 68);
EKT_LAYOUT(offsetof(EktCompactRow, mode_age_pulses) == 72);
EKT_LAYOUT(offsetof(EktCompactRow, reserved) == 76);

EKT_LAYOUT(sizeof(EktCompactTarget) == 24);
EKT_LAYOUT64(EKT_ALIGNOF(EktCompactTarget) == 4);
EKT_LAYOUT(offsetof(EktCompactTarget, id) == 0);
EKT_LAYOUT(offsetof(EktCompactTarget, score) == 4);
EKT_LAYOUT(offsetof(EktCompactTarget, features) == 8);

EKT_LAYOUT(sizeof(EktCompactWaypoint) == 8);
EKT_LAYOUT64(EKT_ALIGNOF(EktCompactWaypoint) == 4);
EKT_LAYOUT(offsetof(EktCompactWaypoint, id) == 0);
EKT_LAYOUT(offsetof(EktCompactWaypoint, cost) == 4);

EKT_LAYOUT(sizeof(EktExplainTerm) == 24);
EKT_LAYOUT64(EKT_ALIGNOF(EktExplainTerm) == 4);
EKT_LAYOUT(offsetof(EktExplainTerm, input) == 0);
EKT_LAYOUT(offsetof(EktExplainTerm, feature) == 4);
EKT_LAYOUT(offsetof(EktExplainTerm, value) == 8);
EKT_LAYOUT(offsetof(EktExplainTerm, weight) == 12);
EKT_LAYOUT(offsetof(EktExplainTerm, contribution) == 16);
EKT_LAYOUT(offsetof(EktExplainTerm, reserved) == 20);

EKT_LAYOUT(sizeof(EktExplainVerb) == 72);
EKT_LAYOUT64(EKT_ALIGNOF(EktExplainVerb) == 4);
EKT_LAYOUT(offsetof(EktExplainVerb, action_id) == 0);
EKT_LAYOUT(offsetof(EktExplainVerb, legal) == 4);
EKT_LAYOUT(offsetof(EktExplainVerb, target_id) == 8);
EKT_LAYOUT(offsetof(EktExplainVerb, timing_veto) == 12);
EKT_LAYOUT(offsetof(EktExplainVerb, bias) == 16);
EKT_LAYOUT(offsetof(EktExplainVerb, target_term) == 20);
EKT_LAYOUT(offsetof(EktExplainVerb, goal_term) == 24);
EKT_LAYOUT(offsetof(EktExplainVerb, memory_term) == 28);
EKT_LAYOUT(offsetof(EktExplainVerb, switch_term) == 32);
EKT_LAYOUT(offsetof(EktExplainVerb, consider) == 36);
EKT_LAYOUT(offsetof(EktExplainVerb, logit) == 40);
EKT_LAYOUT(offsetof(EktExplainVerb, probability) == 44);
EKT_LAYOUT(offsetof(EktExplainVerb, first_term) == 48);
EKT_LAYOUT(offsetof(EktExplainVerb, term_count) == 52);
EKT_LAYOUT(offsetof(EktExplainVerb, mode_term) == 56);
EKT_LAYOUT(offsetof(EktExplainVerb, reserved_tail) == 60);

EKT_LAYOUT(sizeof(EktExplainReport) == 68);
EKT_LAYOUT64(EKT_ALIGNOF(EktExplainReport) == 4);
EKT_LAYOUT(offsetof(EktExplainReport, decision) == 0);
EKT_LAYOUT(offsetof(EktExplainReport, reason) == 20);
EKT_LAYOUT(offsetof(EktExplainReport, style_id) == 24);
EKT_LAYOUT(offsetof(EktExplainReport, verb_count) == 28);
EKT_LAYOUT(offsetof(EktExplainReport, term_count) == 32);
EKT_LAYOUT(offsetof(EktExplainReport, mode_id) == 36);
EKT_LAYOUT(offsetof(EktExplainReport, mode_from_id) == 40);
EKT_LAYOUT(offsetof(EktExplainReport, mode_transition) == 44);
EKT_LAYOUT(offsetof(EktExplainReport, mode_age_pulses) == 48);
EKT_LAYOUT(offsetof(EktExplainReport, reserved_tail) == 52);

EKT_LAYOUT(sizeof(EktExplainTargetFeature) == 20);
EKT_LAYOUT64(EKT_ALIGNOF(EktExplainTargetFeature) == 4);
EKT_LAYOUT(offsetof(EktExplainTargetFeature, feature_id) == 0);
EKT_LAYOUT(offsetof(EktExplainTargetFeature, value) == 4);
EKT_LAYOUT(offsetof(EktExplainTargetFeature, response) == 8);
EKT_LAYOUT(offsetof(EktExplainTargetFeature, weight) == 12);
EKT_LAYOUT(offsetof(EktExplainTargetFeature, contribution) == 16);

EKT_LAYOUT64(sizeof(EktExplainTarget) == 64);
EKT_LAYOUT64(EKT_ALIGNOF(EktExplainTarget) == 8);
EKT_LAYOUT64(offsetof(EktExplainTarget, struct_size) == 0);
EKT_LAYOUT64(offsetof(EktExplainTarget, action_id) == 4);
EKT_LAYOUT64(offsetof(EktExplainTarget, style_id) == 8);
EKT_LAYOUT64(offsetof(EktExplainTarget, target_id) == 12);
EKT_LAYOUT64(offsetof(EktExplainTarget, target_score) == 16);
EKT_LAYOUT64(offsetof(EktExplainTarget, target_features) == 20);
EKT_LAYOUT64(offsetof(EktExplainTarget, extra_count) == 36);
EKT_LAYOUT64(offsetof(EktExplainTarget, extra_features) == 40);
EKT_LAYOUT64(offsetof(EktExplainTarget, reserved) == 48);

EKT_LAYOUT(sizeof(EktExplainTargetReport) == 368);
EKT_LAYOUT64(EKT_ALIGNOF(EktExplainTargetReport) == 8);
EKT_LAYOUT(offsetof(EktExplainTargetReport, struct_size) == 0);
EKT_LAYOUT(offsetof(EktExplainTargetReport, action_id) == 4);
EKT_LAYOUT(offsetof(EktExplainTargetReport, style_id) == 8);
EKT_LAYOUT(offsetof(EktExplainTargetReport, target_id) == 12);
EKT_LAYOUT(offsetof(EktExplainTargetReport, target_score) == 16);
EKT_LAYOUT(offsetof(EktExplainTargetReport, target_term) == 20);
EKT_LAYOUT(offsetof(EktExplainTargetReport, count) == 24);
EKT_LAYOUT(offsetof(EktExplainTargetReport, reserved0) == 28);
EKT_LAYOUT(offsetof(EktExplainTargetReport, features) == 32);
EKT_LAYOUT(offsetof(EktExplainTargetReport, reserved) == 352);

EKT_LAYOUT(sizeof(EktLifePlanInfo) == 48);
EKT_LAYOUT64(EKT_ALIGNOF(EktLifePlanInfo) == 8);
EKT_LAYOUT(offsetof(EktLifePlanInfo, facts) == 0);
EKT_LAYOUT(offsetof(EktLifePlanInfo, plan_facts) == 8);
EKT_LAYOUT(offsetof(EktLifePlanInfo, planned_pulse) == 16);
EKT_LAYOUT(offsetof(EktLifePlanInfo, status) == 24);
EKT_LAYOUT(offsetof(EktLifePlanInfo, why) == 28);
EKT_LAYOUT(offsetof(EktLifePlanInfo, cost) == 32);
EKT_LAYOUT(offsetof(EktLifePlanInfo, nodes_expanded) == 36);
EKT_LAYOUT(offsetof(EktLifePlanInfo, hit_node_cap) == 40);
EKT_LAYOUT(offsetof(EktLifePlanInfo, reserved) == 44);

EKT_LAYOUT(sizeof(EktPlannerReport) == 24);
EKT_LAYOUT64(EKT_ALIGNOF(EktPlannerReport) == 4);
EKT_LAYOUT(offsetof(EktPlannerReport, plans_made) == 0);
EKT_LAYOUT(offsetof(EktPlannerReport, plans_failed) == 4);
EKT_LAYOUT(offsetof(EktPlannerReport, plans_deferred) == 8);
EKT_LAYOUT(offsetof(EktPlannerReport, nodes_expanded) == 12);
EKT_LAYOUT(offsetof(EktPlannerReport, node_budget) == 16);
EKT_LAYOUT(offsetof(EktPlannerReport, reserved) == 20);

EKT_LAYOUT(sizeof(EktMemoryConfig) == 128);
EKT_LAYOUT64(EKT_ALIGNOF(EktMemoryConfig) == 4);
EKT_LAYOUT(offsetof(EktMemoryConfig, vision_range) == 0);
EKT_LAYOUT(offsetof(EktMemoryConfig, vision_near) == 4);
EKT_LAYOUT(offsetof(EktMemoryConfig, vision_cos_fov) == 8);
EKT_LAYOUT(offsetof(EktMemoryConfig, vision_cos_peripheral) == 12);
EKT_LAYOUT(offsetof(EktMemoryConfig, peripheral_weight) == 16);
EKT_LAYOUT(offsetof(EktMemoryConfig, light_floor) == 20);
EKT_LAYOUT(offsetof(EktMemoryConfig, seen_threshold) == 24);
EKT_LAYOUT(offsetof(EktMemoryConfig, hearing_weight) == 28);
EKT_LAYOUT(offsetof(EktMemoryConfig, hearing_threshold) == 32);
EKT_LAYOUT(offsetof(EktMemoryConfig, suspicion_rise) == 36);
EKT_LAYOUT(offsetof(EktMemoryConfig, suspicion_decay) == 40);
EKT_LAYOUT(offsetof(EktMemoryConfig, familiarity_rise) == 44);
EKT_LAYOUT(offsetof(EktMemoryConfig, familiarity_decay) == 48);
EKT_LAYOUT(offsetof(EktMemoryConfig, threat_sight) == 52);
EKT_LAYOUT(offsetof(EktMemoryConfig, threat_damage) == 56);
EKT_LAYOUT(offsetof(EktMemoryConfig, threat_decay) == 60);
EKT_LAYOUT(offsetof(EktMemoryConfig, search_cell) == 64);
EKT_LAYOUT(offsetof(EktMemoryConfig, search_decay) == 68);
EKT_LAYOUT(offsetof(EktMemoryConfig, search_radius) == 72);
EKT_LAYOUT(offsetof(EktMemoryConfig, search_full) == 76);
EKT_LAYOUT(offsetof(EktMemoryConfig, search_skip) == 80);
EKT_LAYOUT(offsetof(EktMemoryConfig, max_age) == 84);
EKT_LAYOUT(offsetof(EktMemoryConfig, reserved) == 88);

EKT_LAYOUT(sizeof(EktPerceiveTarget) == 40);
EKT_LAYOUT64(EKT_ALIGNOF(EktPerceiveTarget) == 4);
EKT_LAYOUT(offsetof(EktPerceiveTarget, target_id) == 0);
EKT_LAYOUT(offsetof(EktPerceiveTarget, hostile) == 4);
EKT_LAYOUT(offsetof(EktPerceiveTarget, occluded) == 8);
EKT_LAYOUT(offsetof(EktPerceiveTarget, pos) == 12);
EKT_LAYOUT(offsetof(EktPerceiveTarget, light) == 24);
EKT_LAYOUT(offsetof(EktPerceiveTarget, cover) == 28);
EKT_LAYOUT(offsetof(EktPerceiveTarget, reserved) == 32);

EKT_LAYOUT(sizeof(EktNoiseEvent) == 32);
EKT_LAYOUT64(EKT_ALIGNOF(EktNoiseEvent) == 4);
EKT_LAYOUT(offsetof(EktNoiseEvent, pos) == 0);
EKT_LAYOUT(offsetof(EktNoiseEvent, loudness) == 12);
EKT_LAYOUT(offsetof(EktNoiseEvent, radius) == 16);
EKT_LAYOUT(offsetof(EktNoiseEvent, source_id) == 20);
EKT_LAYOUT(offsetof(EktNoiseEvent, reserved) == 24);

EKT_LAYOUT(sizeof(EktPerceiveInput) == 224);
EKT_LAYOUT64(EKT_ALIGNOF(EktPerceiveInput) == 4);
EKT_LAYOUT(offsetof(EktPerceiveInput, row) == 0);
EKT_LAYOUT(offsetof(EktPerceiveInput, flags) == 4);
EKT_LAYOUT(offsetof(EktPerceiveInput, pos) == 8);
EKT_LAYOUT(offsetof(EktPerceiveInput, facing) == 20);
EKT_LAYOUT(offsetof(EktPerceiveInput, hearing) == 32);
EKT_LAYOUT(offsetof(EktPerceiveInput, damage) == 36);
EKT_LAYOUT(offsetof(EktPerceiveInput, damage_from) == 40);
EKT_LAYOUT(offsetof(EktPerceiveInput, target_count) == 44);
EKT_LAYOUT(offsetof(EktPerceiveInput, targets) == 48);
EKT_LAYOUT(offsetof(EktPerceiveInput, reserved) == 208);

EKT_LAYOUT(sizeof(EktPerceptionBinding) == 64);
EKT_LAYOUT64(EKT_ALIGNOF(EktPerceptionBinding) == 4);
EKT_LAYOUT(offsetof(EktPerceptionBinding, columns) == 0);
EKT_LAYOUT(offsetof(EktPerceptionBinding, familiarity_slot) == 40);
EKT_LAYOUT(offsetof(EktPerceptionBinding, threat_slot) == 44);
EKT_LAYOUT(offsetof(EktPerceptionBinding, reserved) == 48);

EKT_LAYOUT(sizeof(EktSearchWaypoint) == 32);
EKT_LAYOUT64(EKT_ALIGNOF(EktSearchWaypoint) == 4);
EKT_LAYOUT(offsetof(EktSearchWaypoint, id) == 0);
EKT_LAYOUT(offsetof(EktSearchWaypoint, pos) == 4);
EKT_LAYOUT(offsetof(EktSearchWaypoint, reserved) == 16);

EKT_LAYOUT(sizeof(EktMemoryView) == 96);
EKT_LAYOUT64(EKT_ALIGNOF(EktMemoryView) == 4);
EKT_LAYOUT(offsetof(EktMemoryView, outputs) == 0);
EKT_LAYOUT(offsetof(EktMemoryView, last_known) == 40);
EKT_LAYOUT(offsetof(EktMemoryView, has_last_known) == 52);
EKT_LAYOUT(offsetof(EktMemoryView, last_target_id) == 56);
EKT_LAYOUT(offsetof(EktMemoryView, last_kind) == 60);
EKT_LAYOUT(offsetof(EktMemoryView, pulses) == 64);
EKT_LAYOUT(offsetof(EktMemoryView, stimulus_count) == 68);
EKT_LAYOUT(offsetof(EktMemoryView, searched_count) == 72);
EKT_LAYOUT(offsetof(EktMemoryView, known_count) == 76);
EKT_LAYOUT(offsetof(EktMemoryView, reserved) == 80);

EKT_LAYOUT(sizeof(EktStimulus) == 32);
EKT_LAYOUT64(EKT_ALIGNOF(EktStimulus) == 4);
EKT_LAYOUT(offsetof(EktStimulus, kind) == 0);
EKT_LAYOUT(offsetof(EktStimulus, source_id) == 4);
EKT_LAYOUT(offsetof(EktStimulus, pos) == 8);
EKT_LAYOUT(offsetof(EktStimulus, strength) == 20);
EKT_LAYOUT(offsetof(EktStimulus, age_pulses) == 24);
EKT_LAYOUT(offsetof(EktStimulus, reserved) == 28);

EKT_LAYOUT(sizeof(EktRoutineRow) == 80);
EKT_LAYOUT64(EKT_ALIGNOF(EktRoutineRow) == 4);
EKT_LAYOUT(offsetof(EktRoutineRow, needs) == 0);
EKT_LAYOUT(offsetof(EktRoutineRow, group_id) == 32);
EKT_LAYOUT(offsetof(EktRoutineRow, lead_group_id) == 36);
EKT_LAYOUT(offsetof(EktRoutineRow, block_id) == 40);
EKT_LAYOUT(offsetof(EktRoutineRow, order_code) == 44);
EKT_LAYOUT(offsetof(EktRoutineRow, order_issuer) == 48);
EKT_LAYOUT(offsetof(EktRoutineRow, order_ignored) == 52);
EKT_LAYOUT(offsetof(EktRoutineRow, issued_code) == 56);
EKT_LAYOUT(offsetof(EktRoutineRow, reserved) == 60);

EKT_LAYOUT(sizeof(EktOrderSlot) == 32);
EKT_LAYOUT64(EKT_ALIGNOF(EktOrderSlot) == 8);
EKT_LAYOUT(offsetof(EktOrderSlot, order_code) == 0);
EKT_LAYOUT(offsetof(EktOrderSlot, priority) == 4);
EKT_LAYOUT(offsetof(EktOrderSlot, issuer) == 8);
EKT_LAYOUT(offsetof(EktOrderSlot, reserved) == 12);
EKT_LAYOUT(offsetof(EktOrderSlot, issued_pulse) == 16);
EKT_LAYOUT(offsetof(EktOrderSlot, expires_pulse) == 24);

EKT_LAYOUT64(sizeof(EktRemoteOptions) == 200);
EKT_LAYOUT64(EKT_ALIGNOF(EktRemoteOptions) == 8);
EKT_LAYOUT64(offsetof(EktRemoteOptions, ring) == 0);
EKT_LAYOUT64(offsetof(EktRemoteOptions, engine) == 64);
EKT_LAYOUT64(offsetof(EktRemoteOptions, data_bytes) == 112);
EKT_LAYOUT64(offsetof(EktRemoteOptions, tick_budget_ns) == 120);
EKT_LAYOUT64(offsetof(EktRemoteOptions, startup_timeout_ns) == 128);
EKT_LAYOUT64(offsetof(EktRemoteOptions, request_timeout_ns) == 136);
EKT_LAYOUT64(offsetof(EktRemoteOptions, heartbeat_timeout_ns) == 144);
EKT_LAYOUT64(offsetof(EktRemoteOptions, host_path) == 152);
EKT_LAYOUT64(offsetof(EktRemoteOptions, gpu_mode) == 160);
EKT_LAYOUT64(offsetof(EktRemoteOptions, reserved_tail) == 168);

EKT_LAYOUT(sizeof(EktSyncStats) == 88);
EKT_LAYOUT64(EKT_ALIGNOF(EktSyncStats) == 8);
EKT_LAYOUT(offsetof(EktSyncStats, ticks_begun) == 0);
EKT_LAYOUT(offsetof(EktSyncStats, ticks_stored) == 8);
EKT_LAYOUT(offsetof(EktSyncStats, ticks_dropped) == 16);
EKT_LAYOUT(offsetof(EktSyncStats, ticks_truncated) == 24);
EKT_LAYOUT(offsetof(EktSyncStats, bytes_used) == 32);
EKT_LAYOUT(offsetof(EktSyncStats, capacity_bytes) == 40);
EKT_LAYOUT(offsetof(EktSyncStats, channels) == 48);
EKT_LAYOUT(offsetof(EktSyncStats, tick_open) == 52);
EKT_LAYOUT(offsetof(EktSyncStats, reserved_tail) == 56);

EKT_LAYOUT(sizeof(EktSyncDivergence) == 152);
EKT_LAYOUT64(EKT_ALIGNOF(EktSyncDivergence) == 8);
EKT_LAYOUT(offsetof(EktSyncDivergence, found) == 0);
EKT_LAYOUT(offsetof(EktSyncDivergence, what) == 4);
EKT_LAYOUT(offsetof(EktSyncDivergence, tick) == 8);
EKT_LAYOUT(offsetof(EktSyncDivergence, channel_id) == 16);
EKT_LAYOUT(offsetof(EktSyncDivergence, record_index) == 20);
EKT_LAYOUT(offsetof(EktSyncDivergence, entity_a) == 24);
EKT_LAYOUT(offsetof(EktSyncDivergence, entity_b) == 32);
EKT_LAYOUT(offsetof(EktSyncDivergence, kind_a) == 40);
EKT_LAYOUT(offsetof(EktSyncDivergence, kind_b) == 44);
EKT_LAYOUT(offsetof(EktSyncDivergence, byte_offset) == 48);
EKT_LAYOUT(offsetof(EktSyncDivergence, element_index) == 52);
EKT_LAYOUT(offsetof(EktSyncDivergence, bits_a) == 56);
EKT_LAYOUT(offsetof(EktSyncDivergence, bits_b) == 64);
EKT_LAYOUT(offsetof(EktSyncDivergence, count_a) == 72);
EKT_LAYOUT(offsetof(EktSyncDivergence, count_b) == 76);
EKT_LAYOUT(offsetof(EktSyncDivergence, common_ticks) == 80);
EKT_LAYOUT(offsetof(EktSyncDivergence, ticks_agreeing) == 88);
EKT_LAYOUT(offsetof(EktSyncDivergence, only_a) == 96);
EKT_LAYOUT(offsetof(EktSyncDivergence, only_b) == 104);
EKT_LAYOUT(offsetof(EktSyncDivergence, channels_differing) == 112);
EKT_LAYOUT(offsetof(EktSyncDivergence, reserved) == 116);
EKT_LAYOUT(offsetof(EktSyncDivergence, reserved_tail) == 120);

EKT_LAYOUT64(sizeof(EktCensusBuffers) == 96);
EKT_LAYOUT64(EKT_ALIGNOF(EktCensusBuffers) == 8);
EKT_LAYOUT64(offsetof(EktCensusBuffers, npc_ids) == 0);
EKT_LAYOUT64(offsetof(EktCensusBuffers, style_ids) == 8);
EKT_LAYOUT64(offsetof(EktCensusBuffers, archetype_ids) == 16);
EKT_LAYOUT64(offsetof(EktCensusBuffers, params) == 24);
EKT_LAYOUT64(offsetof(EktCensusBuffers, param_feature_ids) == 32);
EKT_LAYOUT64(offsetof(EktCensusBuffers, names) == 40);
EKT_LAYOUT64(offsetof(EktCensusBuffers, names_capacity) == 48);
EKT_LAYOUT64(offsetof(EktCensusBuffers, row_capacity) == 56);
EKT_LAYOUT64(offsetof(EktCensusBuffers, param_stride) == 60);
EKT_LAYOUT64(offsetof(EktCensusBuffers, reserved_tail) == 64);

EKT_LAYOUT(sizeof(EktCensusInfo) == 80);
EKT_LAYOUT64(EKT_ALIGNOF(EktCensusInfo) == 8);
EKT_LAYOUT(offsetof(EktCensusInfo, population) == 0);
EKT_LAYOUT(offsetof(EktCensusInfo, param_count) == 4);
EKT_LAYOUT(offsetof(EktCensusInfo, style_count) == 8);
EKT_LAYOUT(offsetof(EktCensusInfo, archetype_count) == 12);
EKT_LAYOUT(offsetof(EktCensusInfo, seed) == 16);
EKT_LAYOUT(offsetof(EktCensusInfo, digest) == 24);
EKT_LAYOUT(offsetof(EktCensusInfo, names_bytes) == 32);
EKT_LAYOUT(offsetof(EktCensusInfo, unfilled_rules) == 40);
EKT_LAYOUT(offsetof(EktCensusInfo, unfilled_npcs) == 44);
EKT_LAYOUT(offsetof(EktCensusInfo, reserved_tail) == 48);

EKT_LAYOUT64(sizeof(EktAllocator) == 64);
EKT_LAYOUT64(EKT_ALIGNOF(EktAllocator) == 8);
EKT_LAYOUT64(offsetof(EktAllocator, malloc_fn) == 0);
EKT_LAYOUT64(offsetof(EktAllocator, realloc_fn) == 8);
EKT_LAYOUT64(offsetof(EktAllocator, free_fn) == 16);
EKT_LAYOUT64(offsetof(EktAllocator, user) == 24);
EKT_LAYOUT64(offsetof(EktAllocator, reserved_tail) == 32);

EKT_LAYOUT(sizeof(EktMemoryStats) == 72);
EKT_LAYOUT64(EKT_ALIGNOF(EktMemoryStats) == 8);
EKT_LAYOUT(offsetof(EktMemoryStats, bytes_live) == 0);
EKT_LAYOUT(offsetof(EktMemoryStats, bytes_peak) == 8);
EKT_LAYOUT(offsetof(EktMemoryStats, allocations) == 16);
EKT_LAYOUT(offsetof(EktMemoryStats, frees) == 24);
EKT_LAYOUT(offsetof(EktMemoryStats, custom_allocator) == 32);
EKT_LAYOUT(offsetof(EktMemoryStats, reserved) == 36);
EKT_LAYOUT(offsetof(EktMemoryStats, reserved_tail) == 40);

EKT_LAYOUT64(sizeof(EktReplayCall) == 192);
EKT_LAYOUT64(EKT_ALIGNOF(EktReplayCall) == 8);
EKT_LAYOUT64(offsetof(EktReplayCall, struct_size) == 0);
EKT_LAYOUT64(offsetof(EktReplayCall, index) == 4);
EKT_LAYOUT64(offsetof(EktReplayCall, flags) == 8);
EKT_LAYOUT64(offsetof(EktReplayCall, left_out) == 12);
EKT_LAYOUT64(offsetof(EktReplayCall, rows) == 16);
EKT_LAYOUT64(offsetof(EktReplayCall, row_stride) == 20);
EKT_LAYOUT64(offsetof(EktReplayCall, input_len) == 24);
EKT_LAYOUT64(offsetof(EktReplayCall, input_format) == 28);
EKT_LAYOUT64(offsetof(EktReplayCall, candidate_count) == 32);
EKT_LAYOUT64(offsetof(EktReplayCall, reserved) == 36);
EKT_LAYOUT64(offsetof(EktReplayCall, state_version) == 40);
EKT_LAYOUT64(offsetof(EktReplayCall, inputs) == 48);
EKT_LAYOUT64(offsetof(EktReplayCall, npcs) == 56);
EKT_LAYOUT64(offsetof(EktReplayCall, candidate_runs) == 64);
EKT_LAYOUT64(offsetof(EktReplayCall, candidate_list) == 72);
EKT_LAYOUT64(offsetof(EktReplayCall, chosen) == 80);
EKT_LAYOUT64(offsetof(EktReplayCall, before) == 88);
EKT_LAYOUT64(offsetof(EktReplayCall, after) == 96);
EKT_LAYOUT64(offsetof(EktReplayCall, report) == 104);
EKT_LAYOUT64(offsetof(EktReplayCall, reserved_tail) == 176);

#undef EKT_LAYOUT32
#undef EKT_LAYOUT64
#undef EKT_ALIGNOF
#undef EKT_LAYOUT
#endif  // layout checks

#endif  // EKT_H

#endif  /* EKT_EXPERIMENTAL_H */
