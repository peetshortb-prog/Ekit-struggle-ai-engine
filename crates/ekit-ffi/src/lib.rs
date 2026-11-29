//! C ABI for `ekit-core`.
//!
//! Conventions:
//! * Every function returns a [`EktStatus`]; `EKT_STATUS_OK` (0) is success.
//!   On failure a human-readable message is stored per thread and can be read
//!   with [`ekt_last_error_message`].
//! * Objects are opaque handles created by `*_create` and released by
//!   `*_destroy`. Destroying `NULL` is a no-op. Using a handle after destroying
//!   it, or destroying it twice, is undefined behaviour (as in any C API).
//! * No Rust panic ever unwinds across the boundary: every entry point is
//!   wrapped in `catch_unwind` and reports `EKT_STATUS_PANIC` instead.
//! * Handles are not internally synchronised: do not call into the same
//!   engine from several threads at once. This includes the async ticket
//!   functions: submit, poll, wait, read and release on one engine must be
//!   serialised by the caller.
//! * `ekt_plan_run` performs no heap allocation and creates no GPU resources.
//! * Async frames (`ekt_plan_submit` ... `ekt_ticket_read`) use the same fixed
//!   ring: at most `frames_in_flight` frames can be outstanding, and a submit
//!   that would need a slot still owned by an unread ticket returns
//!   `EKT_STATUS_BUSY` instead of waiting. Tickets are plain values validated
//!   against the engine on every use; stale, foreign, already-read or
//!   released tickets return `EKT_STATUS_INVALID_TICKET`.
//! * Budgeted jobs (`ekt_plan_submit_budgeted` + `ekt_engine_tick` once per
//!   game frame) spread a plan's dispatches over many frames, submitting only
//!   about `budget_ns` of estimated GPU work per tick. They return the same
//!   tickets, readable once every dispatch has run. A job's ring slot stays
//!   reserved until its ticket is read or released.
//! * Dispatch cap (`ekt_plan_create` with `cap_ns`, or with a `slice` and
//!   `cap_ns` 0 for `EKT_DEFAULT_DISPATCH_CAP_NS`): every dispatch of the plan is *estimated*
//!   (conservative cost model) to run at most `cap_ns` on the GPU. This is an
//!   estimate-based bound, not preemption: a dispatch that runs slower than
//!   estimated still runs to completion. With GPU timing, overruns are
//!   counted (`EktTickReport::cap_overruns`, `ekt_engine_cap_stats`) and make
//!   the cost model more conservative for plans created afterwards
//!   (`ekt_plan_within_cap` tells when to re-create a plan).
//! * Optional helper process (`ekt_remote_*`): the engine runs in a
//!   separate `ekt-host` process so a GPU driver crash or hang cannot take
//!   the game down; see the `remote` module. The in-process API above is
//!   unchanged and remains the default.
//! * Row ops: `ekt_graph_unary` appends ReLU, softmax (last axis) and
//!   sum / max reductions (last axis or all elements). They run as bounded
//!   GPU passes, so they work with every plan kind (sliced, capped,
//!   budgeted) and in the helper process. `ekt_graph_op` takes only the
//!   two-operand ops.
//! * Plug-and-play NPC brain files and batched execution: `ekt_brain_*`
//!   loads a self-contained binary brain file (`EktBrain`), computes the exact
//!   `max_batch` from a `EktRingConfig`, builds the batched compute `EktGraph`,
//!   binds `EktTensorView` inputs without heap allocation, and selects actions
//!   under the action mask and confidence-threshold supervisor.

#![deny(unsafe_op_in_unsafe_fn)]
// Library code reports errors instead of panicking; tests may unwrap.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
// A reduced build (no `gpu`, no `remote`) keeps every entry point and type
// so the header stays one; the helpers that serve only the compiled-out
// bodies then go unused, and the early `return` of each stub becomes the
// tail of its function.
#![cfg_attr(
    not(all(feature = "gpu", feature = "remote")),
    allow(unused_imports, dead_code, clippy::needless_return)
)]

#[cfg(all(feature = "console", any(feature = "gpu", feature = "remote")))]
compile_error!(
    "the `console` feature is the CPU-only build: use `--no-default-features --features console`"
);

mod buffers;
mod console;
mod remote;
pub use buffers::*;
pub use console::*;
pub use remote::*;
mod sync;
pub use sync::*;
mod census;
pub use census::*;
mod replay_reader;
pub use replay_reader::*;

/// Every heap allocation of the library goes through here: the game's
/// allocator once `ekt_set_allocator` installed it, the system's otherwise
/// (see the `console` module). Only with the `alloc-hooks` feature (the C
/// libraries), so a Rust program linking the crate keeps its own.
#[cfg(feature = "alloc-hooks")]
#[global_allocator]
static EKT_GLOBAL_ALLOC: console::EktGlobalAlloc = console::EktGlobalAlloc;

use std::cell::{Cell, RefCell};
use std::ffi::{c_char, c_void, CStr};
use std::panic::AssertUnwindSafe;

// Marks the thread as inside the library, so a caught panic is logged, not
// printed.
use console::catch_unwind;
use std::path::Path;
use std::ptr;
use std::time::Duration;

#[cfg(feature = "gpu")]
use ekit_core::gpu::{AsyncTicket, ContextOptions, GpuContext, GpuEngine, GpuPlan};
use ekit_core::gpu::{
    EngineOptions, PlanOptions, RingConfig, SliceOptions, DEFAULT_DISPATCH_CAP,
    DEFAULT_TICK_BUDGET, MAX_DISPATCH_CAP,
};
use ekit_core::{
    Brain, BrainSlots, BudgetShares, CoreError, CpuThinker, CrowdCursor, Decision, Graph, Inputs,
    LifeAfter, LifeTable, NpcCandidates, ObservationAdapter, OrderBoard, OrderSlot, ReplayLog,
    RoutineRow, Shape, Squads, StageReport, ThinkArgs, ThinkCall, ThinkCallLife, ThinkOut,
    TrainLog, TrainOptions, ValueId, MAX_RANK,
};

/// Maximum number of inputs or outputs `ekt_plan_run` accepts per call
/// (bindings are kept in fixed stack arrays so the call never allocates).
pub const EKT_MAX_BINDINGS: usize = 16;

/// Maximum candidate targets nominated per NPC row.
pub const EKT_MAX_TARGETS: usize = 32;

/// Maximum candidate waypoints nominated per NPC row.
pub const EKT_MAX_WAYPOINTS: usize = 8;

/// Maximum verbs in one NPC's legal list (`EktNpcCandidates::legal_verbs`).
pub const EKT_MAX_LEGAL_VERBS: usize = 64;

/// Maximum per-target features a brain may declare in inline `EktNpcCandidates`
/// / `EktCandidate` storage.
pub const EKT_MAX_TARGET_FEATURES: usize = 4;

/// Maximum total target features a Format 20 brain may declare (`4` inline
/// plus up to `12` via `EktTargetFeaturesExtra`).
pub const EKT_MAX_TOTAL_TARGET_FEATURES: usize = 16;

/// Maximum extra side-array target features supplied via `EktTargetFeaturesExtra`.
pub const EKT_MAX_SIDE_TARGET_FEATURES: usize = 12;

/// Floats in `EktNpcCandidates::target_features`: `EKT_MAX_TARGETS *
/// EKT_MAX_TARGET_FEATURES`; feature `k` of target slot `t` is at
/// `t * EKT_MAX_TARGET_FEATURES + k`.
pub const EKT_TARGET_FEATURE_SLOTS: usize = 128;

/// ABI version. 1 is the frozen 1.0 interface: no struct changes size and no
/// function changes signature while it is 1. New functions, and new meanings
/// for reserved words (with 0 meaning the old behaviour), keep it at 1; only a
/// breaking change makes it 2. Check `ekt_abi_version() == EKT_ABI_VERSION` at
/// startup. (Pre-release builds counted 1 to 13 before the reset; none was
/// released.)
pub const EKT_ABI_VERSION: u32 = 1;

/// `verb_id`, `target_id` or `waypoint_id` when nothing legal was nominated for
/// that slot. Never one of the game's own ids.
pub const EKT_NO_ID: u32 = 0xFFFF_FFFFu32;

/// `EktThinkArgs::input_format`: `float` rows in `inputs` (the default).
pub const EKT_INPUT_F32: u32 = 0;

/// `EktThinkArgs::input_format`: Q16.16 `int32_t` rows in `fixed_inputs`
/// (value = raw / 65536). The raw integer is rounded to the nearest float
/// (ties to even), then scaled by 2^-16 (exact): exact for |value| <= 256.
pub const EKT_INPUT_Q16_16: u32 = 1;

/// `EktThinkArgs::input_format`: raw Q48.16 `int64_t` rows in
/// `fixed_inputs` (Photon Quantum's `FP.RawValue`; value = raw / 65536),
/// converted as `EKT_INPUT_Q16_16`.
pub const EKT_INPUT_Q48_16: u32 = 2;

/// `EktThinkArgs::outcomes`: nothing reported; the row decides as before.
pub const EKT_OUTCOME_NONE: u32 = 0;

/// `EktThinkArgs::outcomes`: the current action (`last_verb_id`) is still
/// running; decides as `EKT_OUTCOME_NONE`.
pub const EKT_OUTCOME_RUNNING: u32 = 1;

/// `EktThinkArgs::outcomes`: the current action finished well. It ends
/// this pulse: no `min_commit` holds it, no switch cost or keep bonus
/// applies, and its `cooldown` starts now.
pub const EKT_OUTCOME_SUCCEEDED: u32 = 2;

/// `EktThinkArgs::outcomes`: the current action failed. As
/// `EKT_OUTCOME_SUCCEEDED`, and its verb is not legal for this one pulse
/// unless it is the only legal verb (not under interrupt). The next pulse
/// it is legal again: give the verb a `cooldown` so a failing action is not
/// retried every other pulse. Codes above this fail the row
/// (`EKT_ROW_STATUS_RESERVED_SET`).
pub const EKT_OUTCOME_FAILED: u32 = 3;

/// `EktThinkArgs::flags`: skip the determinism checks (NPC id order, an
/// advancing tick). Off (0) by default: `ekt_think` refuses rows whose
/// `npc_id`s are not strictly increasing (`EKT_STATUS_NPC_ORDER`) and a
/// tick that does not advance on the thinker
/// (`EKT_STATUS_TICK_NOT_ADVANCING`). The deprecated think calls never
/// check.
pub const EKT_THINK_UNCHECKED: u64 = 1;

/// `EktThinkArgs::flags`: this call's tick is accepted whatever the
/// thinker's last tick was, and becomes its last tick. Set it on the first
/// call after the game went back on purpose (a loaded save, a new match),
/// on each thinker that decides (each worker's first `ekt_think_range`
/// too); never on every call, which would turn the tick check off. The
/// `npc_id` order check still runs. No effect with `EKT_THINK_UNCHECKED`.
/// Changes no decision and is not recorded in a replay. (A rollback does
/// not need it: `ekt_restore` puts the thinker's last tick back.)
pub const EKT_THINK_RESET_TICK: u64 = 2;

/// `EktThinkArgs::flags`: refuse the call before anything is decided if a
/// row would fail or names a legal verb outside the brain (row status 1 to
/// 6; a row with no legal verb, 7, is not a failure): `EKT_STATUS_BAD_ROW`,
/// and the message names the first such row, its `npc_id` and the reason.
/// Decisions, the life table and the thinker's last tick are left as they
/// were; `out_row_status`, when set, is still filled (a row that is not
/// bad reads 0 there: "no legal verb" is known only once a call decides).
/// On `ekt_think_range`
/// it refuses that range only. Changes no decision of a call it lets
/// through and is not recorded. For development builds.
pub const EKT_THINK_STRICT: u64 = 4;

/// `threads` of `ekt_thinker_create`: one thread per available core, at
/// most 64.
pub const EKT_THREADS_PER_CORE: u32 = 0xFFFF_FFFFu32;

/// Most candidates one `EktCandidateRun` may hold.
pub const EKT_MAX_RUN_CANDIDATES: u32 = 1024;

/// `EktThinkReport::think_options`: the call scored candidate runs.
pub const EKT_THINK_OPTION_CANDIDATES: u32 = 1;

/// `EktThinkReport::think_options`: the call was given action outcomes.
pub const EKT_THINK_OPTION_OUTCOMES: u32 = 2;

/// `EktThinkReport::think_options`: the call read fixed-point rows.
pub const EKT_THINK_OPTION_FIXED_POINT: u32 = 4;

/// `EktThinkReport::think_options`: the call passed extra side-array target features.
pub const EKT_THINK_OPTION_TARGET_SIDE: u32 = 32;

/// `EktWhy::version` this library writes.
pub const EKT_WHY_VERSION: u32 = 1;

/// Size of `EktWhy::verbs`.
pub const EKT_WHY_MAX_VERBS: usize = 4;

/// Most terms listed per verb of an `EktWhy`.
pub const EKT_WHY_TERMS_PER_VERB: usize = 4;

/// Size of `EktWhy::terms` (`EKT_WHY_MAX_VERBS * EKT_WHY_TERMS_PER_VERB`).
pub const EKT_WHY_MAX_TERMS: usize = 16;

/// Size of `EktWhy::vetoes`.
pub const EKT_WHY_MAX_VETOES: usize = 8;

/// `EktWhyTerm::kind`: an input column, `contribution = value * weight`.
pub const EKT_WHY_TERM_FEATURE: u32 = 0;

/// `EktWhyTerm::kind`: a `consider` line; `contribution` multiplies the
/// verb's score.
pub const EKT_WHY_TERM_CONSIDER: u32 = 1;

/// `EktWhyVeto::kind`: the row's mode does not allow the verb.
pub const EKT_WHY_VETO_MODE: u32 = 1;

/// `EktWhyVeto::kind`: the schedule block or the active order does not
/// allow it.
pub const EKT_WHY_VETO_ROUTINE: u32 = 2;

/// `EktWhyVeto::kind`: a consideration scored it 0 (`source` = the
/// `consider` line's index, `EKT_NO_ID` for a weight of 0).
pub const EKT_WHY_VETO_CONSIDER: u32 = 3;

/// `EktWhyVeto::kind`: `min_commit` holds the current verb (`source`).
pub const EKT_WHY_VETO_MIN_COMMIT: u32 = 4;

/// `EktWhyVeto::kind`: the verb is cooling down (`cooldown`).
pub const EKT_WHY_VETO_COOLDOWN: u32 = 5;

/// `EktWhyVeto::kind`: its action just failed (`EKT_OUTCOME_FAILED`).
pub const EKT_WHY_VETO_OUTCOME: u32 = 6;

/// `EktWhyVeto::kind`: a reason none of the codes above names (today a
/// squad role line). A later library may give such a reason its own code:
/// read a code you do not know as this one.
pub const EKT_WHY_VETO_OTHER: u32 = 7;

/// Plan storage of every goal and resident: the most steps a plan can have.
/// A brain sets its own `plan_len` (`1..=8`, default 4); `EktResidentInfo.plan`
/// is padded with `EKT_NO_ID` past it.
pub const EKT_PLAN_LEN: usize = 8;

/// Fixed number of remembered events per resident.
pub const EKT_MEMORY_LEN: usize = 8;

/// `u32` words of one resident's whole state as `ekt_life_save_rows` copies
/// it (goal, plan, clocks, the goal an interrupt saved, the event ring, the
/// planner state). The words are opaque: a replay record carries them
/// (replay format 11; 34 words without the planner state in formats 8 to
/// 10) and only the engine reads them.
pub const EKT_LIFE_ROW_WORDS: usize = 45;

/// `EktReplayReport::first_mismatch_kind`: nothing differed.
pub const EKT_REPLAY_MISMATCH_NONE: u32 = 0;
/// `EktReplayReport::first_mismatch_kind`: a decision differed.
pub const EKT_REPLAY_MISMATCH_DECISION: u32 = 1;
/// `EktReplayReport::first_mismatch_kind`: the call's report differed.
pub const EKT_REPLAY_MISMATCH_REPORT: u32 = 2;
/// `EktReplayReport::first_mismatch_kind`: a row's mode after the call.
pub const EKT_REPLAY_MISMATCH_MODE: u32 = 3;
/// `EktReplayReport::first_mismatch_kind`: a recorded perceive call wrote
/// other features.
pub const EKT_REPLAY_MISMATCH_PERCEPTION: u32 = 4;
/// `EktReplayReport::first_mismatch_kind`: a resident's state after the call
/// (goal, plan step, progress, memory ...): life re-ran differently.
pub const EKT_REPLAY_MISMATCH_RESIDENT: u32 = 5;
/// `EktReplayReport::first_mismatch_kind`: a row's squad state after the
/// call (role, token, target or their ages).
pub const EKT_REPLAY_MISMATCH_SQUAD: u32 = 6;
/// `EktReplayReport::first_mismatch_kind`: a row's routine state after the
/// call (needs, schedule block or order fields).
pub const EKT_REPLAY_MISMATCH_ROUTINE: u32 = 7;
/// `EktReplayReport::first_mismatch_kind`: a row's chosen candidate index
/// (a call recorded with `ekt_replay_record_think` and candidates, replay
/// format 12).
pub const EKT_REPLAY_MISMATCH_CANDIDATE: u32 = 8;

/// `ekt_brain_name` kinds: the brain's features (`0..feature_count`).
pub const EKT_NAME_FEATURE: u32 = 0;
/// `ekt_brain_name` kinds: verbs (actions), by brain action id.
pub const EKT_NAME_VERB: u32 = 1;
/// `ekt_brain_name` kinds: playstyles (`0..style_count`).
pub const EKT_NAME_STYLE: u32 = 2;
/// `ekt_brain_name` kinds: target features (`target_features = ...`).
pub const EKT_NAME_TARGET_FEATURE: u32 = 3;
/// `ekt_brain_name` kinds: events (`events = ...`).
pub const EKT_NAME_EVENT: u32 = 4;
/// `ekt_brain_name` kinds: goals (`goal <name>` blocks).
pub const EKT_NAME_GOAL: u32 = 5;
/// `ekt_brain_name` kinds: input columns as a brain file writes them: the
/// features, then each curve or `times` column (`threat_level curve step at=0.5`).
pub const EKT_NAME_INPUT: u32 = 6;
/// `ekt_brain_name` kinds: modes (`modes = ...`), by mode id; 0 names for a
/// brain without modes.
pub const EKT_NAME_MODE: u32 = 7;
/// `ekt_brain_name` kinds: token pools (`token <name> max <n>` lines), by
/// the id `EktSquadRow::token_id` carries.
pub const EKT_NAME_TOKEN: u32 = 8;
/// `ekt_brain_name` kinds: squad roles (`role <name>` lines), by the id
/// `EktSquadRow::role_id` carries.
pub const EKT_NAME_ROLE: u32 = 9;
/// `ekt_brain_name` kinds: needs (`need <name> decay ...`), by need id (the
/// index into `EktRoutineRow::needs`).
pub const EKT_NAME_NEED: u32 = 10;
/// `ekt_brain_name` kinds: schedule blocks, by block id
/// (`EktRoutineRow::block_id`).
pub const EKT_NAME_BLOCK: u32 = 11;
/// Floats in `EktRoutineRow::needs`: the most needs a brain may declare.
pub const EKT_MAX_NEEDS: usize = 8;
/// `EktRoutineRow::order_code` / `EktOrderSlot::order_code` value meaning
/// "no order".
pub const EKT_NO_ORDER: u32 = 0;
/// `ekt_brain_name` kinds: planner facts (`facts = ...`), by fact id (bit
/// `k` of the word `ekt_life_set_facts` takes); 0 names for a brain without
/// a planner.
pub const EKT_NAME_FACT: u32 = 12;
/// `ekt_brain_name` kinds: the source files of the brain's source map, by
/// the file index `ekt_brain_rule_span` gives: 0 the brain file itself
/// (empty for a brain loaded from a buffer), then each `include`d file as
/// written. 0 names for a brain without a source map.
pub const EKT_NAME_SOURCE_FILE: u32 = 13;
/// `ekt_brain_rule_span` kinds (bits 28..31 of a rule id): an `action` line.
pub const EKT_RULE_ACTION: u32 = 1;
/// Rule kind: an action's `feature` line (a = action, b = input column).
pub const EKT_RULE_TERM: u32 = 2;
/// Rule kind: a `consider` line (a = its index).
pub const EKT_RULE_CONSIDER: u32 = 3;
/// Rule kind: an action's `target` line (a = action, b = target feature).
pub const EKT_RULE_TARGET: u32 = 4;
/// Rule kind: the line that made a curve column (a = the curve's index).
pub const EKT_RULE_CURVE: u32 = 5;
/// Rule kind: an action's `min_commit` line (a = action).
pub const EKT_RULE_MIN_COMMIT: u32 = 6;
/// Rule kind: an action's `cooldown` line (a = action).
pub const EKT_RULE_COOLDOWN: u32 = 7;
/// Rule kind: a line of a `style` block, packed as `8 << 28 | style << 25 |
/// action << 13 | slot` (style 1 to 7; slot = the input column of a
/// `feature` line, 0x1fff for `bias` / `weight`, 0x1ff0 + k for `target`
/// k). `EktWhyTerm` carries it when the row's style set the weight.
pub const EKT_RULE_STYLE: u32 = 8;
/// Most planner facts one brain may declare: one 64-bit word per resident.
pub const EKT_MAX_FACTS: usize = 64;
/// Largest `plan_nodes` (planner expansions per search) a brain may set.
pub const EKT_MAX_PLAN_NODES: u32 = 1024;

/// `EktLifePlanInfo::status`: the goal is not `plan auto` (or none).
pub const EKT_PLANNER_NONE: u32 = 0;
/// `EktLifePlanInfo::status`: the plan in the resident's plan slots is current.
pub const EKT_PLANNER_READY: u32 = 1;
/// `EktLifePlanInfo::status`: a plan is needed and not made yet (the goal
/// just changed, or the call's planner node budget ran out); the plan slots
/// keep the previous plan.
pub const EKT_PLANNER_PENDING: u32 = 2;
/// `EktLifePlanInfo::status`: the last search found no plan; it is retried
/// when the facts change.
pub const EKT_PLANNER_FAILED: u32 = 3;
/// `EktLifePlanInfo::why`: no plan was made yet.
pub const EKT_PLANNER_WHY_NONE: u32 = 0;
/// `EktLifePlanInfo::why`: the goal was picked, interrupted into or resumed.
pub const EKT_PLANNER_WHY_GOAL_SET: u32 = 1;
/// `EktLifePlanInfo::why`: the next step's `pre` no longer held.
pub const EKT_PLANNER_WHY_STEP_FAILED: u32 = 2;
/// `EktLifePlanInfo::why`: a fact the plan read (a later step's `pre` or a
/// `want`) was not what the plan expected, or a failed search's facts
/// changed.
pub const EKT_PLANNER_WHY_FACT_CHANGED: u32 = 3;

/// `EktResidentInfo::deadline_pulse` value meaning "no deadline".
pub const EKT_NO_DEADLINE: u64 = 0xFFFF_FFFF_FFFF_FFFF;

/// `timeout_ns` value for `ekt_ticket_wait` meaning "no time limit".
pub const EKT_WAIT_INFINITE: u64 = 0xFFFF_FFFF_FFFF_FFFF;

/// Suggested `budget_ns` for `ekt_engine_tick`: 1 ms of GPU time per frame.
pub const EKT_DEFAULT_TICK_BUDGET_NS: u64 = 1_000_000;

/// `EktTickReport::previous_slice_gpu_ns` value meaning "not measured".
pub const EKT_NO_GPU_TIME: u64 = 0xFFFF_FFFF_FFFF_FFFF;

/// Per-dispatch GPU time cap of a sliced plan created with `cap_ns` 0: 2 ms.
pub const EKT_DEFAULT_DISPATCH_CAP_NS: u64 = 2_000_000;

/// Largest `cap_ns` `ekt_plan_create` accepts: 100 ms, far below the
/// 2 s default GPU timeout (TDR) of Windows.
pub const EKT_MAX_DISPATCH_CAP_NS: u64 = 100_000_000;

/// `EktRemoteOptions::gpu_mode`: the host needs a GPU.
pub const EKT_REMOTE_GPU_REQUIRED: u32 = 0;
/// `EktRemoteOptions::gpu_mode`: the host uses a GPU if it finds one.
pub const EKT_REMOTE_GPU_OPTIONAL: u32 = 1;
/// `EktRemoteOptions::gpu_mode`: the host never touches the GPU.
pub const EKT_REMOTE_GPU_OFF: u32 = 2;

/// Most targets one `EktPerceiveInput` carries.
pub const EKT_PERCEIVE_MAX_TARGETS: usize = 4;
/// Recent stimuli each memory row keeps (the oldest is replaced).
pub const EKT_MEMORY_MAX_STIMULI: usize = 8;
/// Searched spots each memory row keeps (the weakest is replaced).
pub const EKT_MEMORY_MAX_SEARCHED: usize = 16;
/// Characters each memory row knows (the weakest is replaced).
pub const EKT_MEMORY_MAX_KNOWN: usize = 8;
/// Number of perception outputs (`EktMemoryView::outputs`,
/// `EktPerceptionBinding::columns`).
pub const EKT_PERCEPTION_OUTPUTS: usize = 10;
/// Perception output: suspicion meter, 0 to 1 (adapter field
/// `perceive.suspicion`).
pub const EKT_PERCEPTION_SUSPICION: u32 = 0;
/// Perception output: how clearly the best-seen hostile target is seen
/// this pulse, 0 to 1 (`perceive.seen`).
pub const EKT_PERCEPTION_SEEN: u32 = 1;
/// Perception output: 1 if `seen >= seen_threshold` (`perceive.seen_player`).
pub const EKT_PERCEPTION_SEEN_PLAYER: u32 = 2;
/// Perception output: pulses since the last-known position was updated,
/// capped at `max_age` (`perceive.last_seen_age`).
pub const EKT_PERCEPTION_LAST_SEEN_AGE: u32 = 3;
/// Perception output: distance to the last-known position, `vision_range`
/// without one (`perceive.last_seen_dist`).
pub const EKT_PERCEPTION_LAST_SEEN_DIST: u32 = 4;
/// Perception output: loudest noise heard this pulse, 0 to 1
/// (`perceive.heard_noise`).
pub const EKT_PERCEPTION_HEARD_NOISE: u32 = 5;
/// Perception output: damage taken this pulse, 0 to 1 (`perceive.hurt`).
pub const EKT_PERCEPTION_HURT: u32 = 6;
/// Perception output: how searched the area around the last-known
/// position is, 0 to 1 (`perceive.searched_nearby`).
pub const EKT_PERCEPTION_SEARCHED_NEARBY: u32 = 7;
/// Perception output: 1 if there is a last-known position
/// (`perceive.has_last_known`).
pub const EKT_PERCEPTION_HAS_LAST_KNOWN: u32 = 8;
/// Perception output: highest threat among the characters known
/// (`perceive.max_threat`).
pub const EKT_PERCEPTION_MAX_THREAT: u32 = 9;
/// `EktPerceiveInput::flags`: the NPC is searching; its grid cell is marked
/// searched.
pub const EKT_PERCEIVE_SEARCHING: u32 = 1;
/// `EktStimulus::kind`: a sighting.
pub const EKT_STIMULUS_SIGHT: u32 = 1;
/// `EktStimulus::kind`: a noise.
pub const EKT_STIMULUS_SOUND: u32 = 2;
/// `EktStimulus::kind`: damage taken.
pub const EKT_STIMULUS_DAMAGE: u32 = 3;

/// Result code of every C entry point.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(not(ekt_core_h))]
pub enum EktStatus {
    /// Success.
    Ok = 0,
    /// A required pointer argument was NULL.
    NullPointer = 1,
    /// An argument was out of range or inconsistent (bad op, aliasing buffers, ...).
    InvalidArgument = 2,
    /// Shapes or buffer lengths do not match.
    ShapeMismatch = 3,
    /// A fixed capacity (ring segment, binding count, ...) would be exceeded.
    CapacityExceeded = 4,
    /// No GPU adapter is available.
    NoAdapter = 5,
    /// The GPU device or a buffer mapping reported an error.
    DeviceError = 6,
    /// A Rust panic was caught at the boundary. The handle involved should be
    /// considered unusable and destroyed.
    Panic = 7,
    /// The ring slot the frame needs still holds an unread async ticket (or a
    /// released one whose GPU work is unfinished). Nothing was submitted; read
    /// or release a ticket and retry.
    Busy = 8,
    /// The async frame has not finished on the GPU yet; the ticket stays valid.
    NotReady = 9,
    /// The ticket is stale, already read, released, from another engine, or
    /// was never issued.
    InvalidTicket = 10,
    /// The `ekt-host` helper process crashed, was killed or stopped
    /// answering (heartbeat timeout). Call `ekt_remote_respawn`
    /// (experimental).
    HostLost = 11,
    /// The `ekt-host` executable could not be found or started.
    HostSpawnFailed = 12,
    /// The helper process sent a malformed or unexpected message.
    ProtocolError = 13,
    /// A result was computed for a `state_version` the game has moved past.
    /// It was not applied; every NPC keeps its last decision.
    StaleState = 14,
    /// `ekt_set_allocator` (experimental) came too late (the library had
    /// already allocated) or a second time. Nothing changed: the allocator
    /// in use stays.
    AllocatorLocked = 15,
    /// The function's feature was compiled out of this library (a CPU-only
    /// build without the GPU engine or the helper process). Unlike
    /// `EKT_STATUS_NO_ADAPTER` (built in, but no device on this machine),
    /// retrying elsewhere does not help: link a library built with it.
    Unsupported = 16,
    /// `ekt_think` (checks on): the rows' `npc_id`s are not strictly
    /// increasing (an NPC listed twice, or out of order). Sort the rows by
    /// `npc_id`. Nothing was decided.
    NpcOrder = 17,
    /// `ekt_think` (checks on): the call's tick (`pulse` with a life table,
    /// else `state_version`) is not past the last checked call's on this
    /// thinker (`ekt_think_range`: not before it). Nothing was decided. If
    /// the game went back on purpose there are two fixes. After a loaded
    /// save or a new match: `EKT_THINK_RESET_TICK` on the first call. In a
    /// rollback: `ekt_restore` the snapshot of the frame gone back to (a
    /// snapshot of the thinker taken right after `ekt_thinker_create`,
    /// before any tick, puts back "no tick yet").
    TickNotAdvancing = 18,
    /// `ekt_restore`: the buffer is not a snapshot this library wrote, is
    /// cut short or corrupt, or was taken of tables of another size or
    /// tuning. Nothing was restored.
    BadSnapshot = 19,
    /// `ekt_think` with `EKT_THINK_STRICT`: a row would fail or names a
    /// legal verb outside the brain. Nothing was decided; the message names
    /// the row, its `npc_id` and the reason, and `out_row_status` (when
    /// set) has every row's code.
    BadRow = 20,
    /// Never returned. It fixes the enum at 32 bits on every compiler (even
    /// with `-fshort-enums`), so codes added after the freeze fit; treat any
    /// code you do not know as an error.
    ReservedMax = 0x7fff_ffff,
}

/// Graph operation codes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EktOp {
    /// Element-wise add.
    Add = 0,
    /// Element-wise multiply.
    Mul = 1,
    /// Row-major matmul `[m,k] x [k,n]`.
    Matmul = 2,
    /// `x < 0 ? 0 : x` element-wise (unary).
    Relu = 3,
    /// Softmax along the last axis, max-subtracted (unary). `-inf`
    /// entries give 0; an all `-inf` row gives NaN.
    Softmax = 4,
    /// Sum along the last axis, `[.., n] -> [.., 1]` (unary).
    SumLast = 5,
    /// Maximum along the last axis, `[.., n] -> [.., 1]` (unary).
    /// NaN handling is backend-defined.
    MaxLast = 6,
    /// Sum of all elements, `-> [1]` (unary).
    SumAll = 7,
    /// Maximum of all elements, `-> [1]` (unary).
    MaxAll = 8,
}

/// Map a C op code to a core op.
fn core_op(op: u32) -> Option<ekit_core::Op> {
    let core = ekit_core::Op::from_code(op)?;
    // EktOp and ekit_core::Op share their codes (checked in tests).
    Some(core)
}

/// Fixed ring sizes (bytes are per ring slot).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktRingConfig {
    /// Ring slots / frames in flight (>= 1).
    pub frames_in_flight: u32,
    /// Max kernel dispatches per frame (>= 1).
    pub max_dispatches: u32,
    /// Storage arena bytes per slot.
    pub arena_bytes: u64,
    /// Upload staging bytes per slot.
    pub upload_bytes: u64,
    /// Readback staging bytes per slot.
    pub readback_bytes: u64,
    /// Reserved for fields added after the ABI freeze. Must be 0 (the
    /// `*_default` function and `{0}` both give 0).
    pub reserved_tail: [u64; 4],
}

/// Engine options for `ekt_engine_create`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EktEngineOptions {
    /// Non-zero: time every frame and tick slice with GPU timestamp queries
    /// when the adapter supports them (needed for the tick cost model to
    /// calibrate itself; without it the conservative prior is used).
    pub gpu_timing: u32,
    /// Must be 0.
    pub reserved: u32,
    /// Max bytes one kernel binding window may cover; 0 = the device limit.
    pub max_binding_bytes: u64,
    /// Reserved for fields added after the ABI freeze. Must be 0 (the
    /// `*_default` function and `{0}` both give 0).
    pub reserved_tail: [u64; 4],
}

/// How finely `ekt_plan_create` cuts work into dispatches.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktSliceOptions {
    /// Max elements per element-wise dispatch (>= 1). Row ops (ReLU, softmax,
    /// reductions) use it as their cap in units of rows x (columns rounded up
    /// to 64); a row-op dispatch is never smaller than 64 units.
    pub max_elementwise_elems: u32,
    /// Must be 0.
    pub reserved: u32,
    /// Max padded multiply-adds per matmul dispatch: rows x cols x k with rows
    /// and cols rounded up to whole kernel tiles and k to whole K-steps.
    /// Matmuls are split by rows, then columns, then K (partial sums are
    /// accumulated in the output). A dispatch is never smaller than one tile
    /// and one K-step.
    pub max_matmul_macs: u64,
    /// Reserved for fields added after the ABI freeze. Must be 0 (the
    /// `*_default` function and `{0}` both give 0).
    pub reserved_tail: [u64; 4],
}

/// What one `ekt_engine_tick` call did.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktTickReport {
    /// Dispatches submitted by this tick (0 if it only polled).
    pub dispatches: u32,
    /// 1 if nothing was submitted because the previous slice is still
    /// running on the GPU.
    pub waiting_for_gpu: u32,
    /// 1 if this tick submitted the last dispatches of a job.
    pub finished_submitting: u32,
    /// Budgeted jobs that still have dispatches to submit.
    pub jobs_pending: u32,
    /// Dispatches in the previous slice (collected by this tick), else 0.
    pub previous_slice_dispatches: u32,
    /// Always 0.
    pub reserved: u32,
    /// Estimated GPU time of what this tick submitted, in ns.
    pub estimated_gpu_ns: u64,
    /// Measured GPU time of the previous slice, or `EKT_NO_GPU_TIME`.
    pub previous_slice_gpu_ns: u64,
    /// Longest single dispatch of the previous slice, attributed from its
    /// measured time in proportion to the estimates (exact for a one-dispatch
    /// slice, e.g. `budget_ns == 0`), or `EKT_NO_GPU_TIME`.
    pub previous_slice_max_dispatch_ns: u64,
    /// Engine total of dispatches of capped plans whose GPU time exceeded
    /// their plan's cap (needs GPU timing).
    pub cap_overruns: u64,
    /// Engine-wide longest attributed dispatch of a capped plan so far, or
    /// `EKT_NO_GPU_TIME`.
    pub worst_dispatch_ns: u64,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// Read-only view of caller memory holding `len` floats.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg(not(ekt_core_h))]
pub struct EktTensorView {
    /// Pointer to `len` contiguous floats (may be NULL only if `len == 0`).
    pub data: *const f32,
    /// Number of floats.
    pub len: usize,
}

/// Writable view of caller memory holding `len` floats.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktTensorViewMut {
    /// Pointer to `len` contiguous floats (may be NULL only if `len == 0`).
    pub data: *mut f32,
    /// Number of floats.
    pub len: usize,
}

/// Handle to an async frame from `ekt_plan_submit`. Plain data: copy it
/// freely, but it is valid only for the engine that issued it and only until
/// it is read or released. An all-zero ticket is never valid.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktTicket {
    /// Issuing engine (never 0 for a real ticket).
    pub engine_id: u64,
    /// Ring slot generation at submit time.
    pub generation: u64,
    /// Ring slot index.
    pub slot: u32,
    /// Always 0 (a ticket with another value is `EKT_STATUS_INVALID_TICKET`).
    pub reserved: u32,
}

/// A ticket the caller passed back: its reserved word must still be 0.
#[cfg(feature = "gpu")]
fn ticket_in(t: EktTicket) -> Result<AsyncTicket, EktStatus> {
    if t.reserved != 0 {
        return Err(fail(
            EktStatus::InvalidTicket,
            "ticket reserved word is not 0",
        ));
    }
    Ok(t.into())
}

#[cfg(feature = "gpu")]
impl From<EktTicket> for AsyncTicket {
    fn from(t: EktTicket) -> Self {
        AsyncTicket {
            engine_id: t.engine_id,
            generation: t.generation,
            slot: t.slot,
        }
    }
}

/// Opaque engine handle (device + fixed GPU ring + pipelines).
pub struct EktEngine {
    #[cfg(feature = "gpu")]
    inner: GpuEngine,
}

/// Opaque GPU side of a CPU thinker: the brain's layers as a prepared
/// plan for a batch size, for `ekt_thinker_think_gpu`.
pub struct EktGpuThinker {
    #[cfg(feature = "gpu")]
    inner: ekit_core::gpu::GpuThinker,
}

/// Opaque graph-builder handle.
pub struct EktGraph {
    inner: Graph,
}

/// Opaque compiled-plan handle.
pub struct EktPlan {
    #[cfg(feature = "gpu")]
    inner: GpuPlan,
}

/// Opaque NPC role brain handle.
#[cfg(not(ekt_core_h))]
pub struct EktBrain {
    inner: Brain,
}

/// Opaque observation-adapter handle.
#[cfg(not(ekt_core_h))]
pub struct EktAdapter {
    inner: ObservationAdapter,
}

/// Opaque replay log: a fixed ring of recorded CPU decision calls for one
/// brain + adapter pair.
#[cfg(not(ekt_core_h))]
pub struct EktReplay {
    inner: ReplayLog,
    /// The adapter it was created with (`ekt_replay_record_think` refuses
    /// a call through another).
    adapter: ObservationAdapter,
}

/// Opaque share table: one tick budget split across brains by weight, the
/// split set as data at init.
pub struct EktShares {
    inner: BudgetShares,
}

/// Opaque squad table: who follows whom in one population.
pub struct EktSquads {
    inner: Squads,
}

/// Opaque training log: a fixed ring of decided rows with their rewards, for
/// the out-of-band training job.
pub struct EktTrain {
    inner: TrainLog,
}

/// Opaque deterministic CPU thinker handle.
#[cfg(not(ekt_core_h))]
pub struct EktThinker {
    inner: CpuThinker,
    /// Full rows `ekt_thinker_think_compact` expands into: sized at create
    /// (`COMPACT_DEFAULT_ROWS`, at most `max_batch`), grown only by
    /// `ekt_thinker_reserve_compact` or a bigger compact batch.
    compact: Vec<NpcCandidates>,
}

/// Compact rows a thinker can expand from create on, without allocating:
/// 1,024 full rows (about 1.1 MiB), or `max_batch` if smaller.
const COMPACT_DEFAULT_ROWS: u32 = 1024;

/// A compact expansion buffer of `rows` full rows (`CapacityExceeded` if
/// the memory is not there).
fn compact_buf(rows: usize) -> Result<Vec<NpcCandidates>, EktStatus> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(rows).map_err(|_| {
        fail(
            EktStatus::CapacityExceeded,
            "not enough memory for the compact rows",
        )
    })?;
    buf.resize(rows, NpcCandidates::default());
    Ok(buf)
}

/// Grow `buf` to `rows` full rows (no-op if it holds that many).
fn grow_compact(buf: &mut Vec<NpcCandidates>, rows: usize) -> Result<(), EktStatus> {
    if buf.len() < rows {
        buf.try_reserve_exact(rows - buf.len()).map_err(|_| {
            fail(
                EktStatus::CapacityExceeded,
                "not enough memory for the compact rows",
            )
        })?;
        buf.resize(rows, NpcCandidates::default());
    }
    Ok(())
}

/// Opaque crowd cursor: round-robin position and adaptive row cap over one
/// population for `ekt_thinker_think_budget`.
pub struct EktCrowd {
    inner: CrowdCursor,
}

/// Opaque resident table for long-term life.
#[cfg(not(ekt_core_h))]
pub struct EktLife {
    inner: LifeTable,
}

/// Opaque perception memory table: per-NPC suspicion, last-known position,
/// recent stimuli, searched spots and known characters, for a fixed number
/// of rows. The table and every call that makes or fills one
/// (`ekt_memory_*` (experimental), `ekt_perceive_*` (experimental)) are
/// outside the 1.0 core: a core program passes NULL where a call takes one.
#[cfg(not(ekt_core_h))]
pub struct EktMemory {
    inner: ekit_core::MemoryTable,
}

/// Snapshot of one resident's long-term life.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EktResidentInfo {
    /// Active goal id (`ekt_brain_goal_id`), or `EKT_NO_ID`.
    pub goal_id: u32,
    /// Target the goal is aimed at (best nominated target when picked), or `EKT_NO_ID`.
    pub goal_target_id: u32,
    /// Plan verb ids, `EKT_NO_ID` past the plan's end.
    pub plan: [u32; EKT_PLAN_LEN],
    /// Index of the next plan step.
    pub plan_step: u32,
    /// Non-zero while an interrupt holds the resident on `interrupt_goal`.
    pub interrupted: u32,
    /// Progress toward the goal's `complete_at`.
    pub progress: f32,
    /// Pulses spent on the active goal.
    pub pulses_on_goal: u32,
    /// Pulse at which the goal is dropped (`EKT_NO_DEADLINE` = never).
    pub deadline_pulse: u64,
    /// The last events the game pushed, oldest first; `memory_len` are valid.
    pub memory: [u32; EKT_MEMORY_LEN],
    /// Number of valid `memory` entries (`0..=EKT_MEMORY_LEN`).
    pub memory_len: u32,
    /// Reserved, `0`.
    pub reserved: u32,
}

/// Opaque hot-swap slots: two brain + adapter pairs with a checked flip at a
/// pulse boundary.
pub struct EktSlots {
    inner: BrainSlots,
    /// C handles of each slot's pair, refreshed by a successful stage.
    brains: [EktBrain; 2],
    adapters: [EktAdapter; 2],
}

/// What a successful `ekt_slots_stage_*` checked.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktStageReport {
    /// Held-out rows replayed through the live and the staged pair.
    pub replay_rows: u32,
    /// Rows whose verb or target differ between the two pairs.
    pub changed_rows: u32,
    /// `brain_version` of the staged brain.
    pub brain_version: u32,
    /// Reserved, `0`.
    pub reserved: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// What `ekt_engine_warmup` ran. Index `g` of the time arrays is
/// warmup graph `g`: 0 add, 1 mul, 2 matmul (naive), 3 matmul (tiled), 4 relu,
/// 5 row sum, 6 softmax; 7 is unused (`0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktWarmupReport {
    /// Graphs run (7).
    pub graphs: u32,
    /// Dispatches submitted in total (both runs of every graph).
    pub dispatches: u32,
    /// Wall-clock nanoseconds of the whole warmup.
    pub wall_ns: u64,
    /// Wall-clock nanoseconds of each graph's first run; a driver that
    /// compiles a pipeline at its first dispatch shows the hitch here.
    pub first_run_ns: [u64; 8],
    /// The same graphs run a second time (the steady-state cost).
    pub second_run_ns: [u64; 8],
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// What one `ekt_thinker_think_budget` frame did.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktBudgetReport {
    /// NPCs considered this frame (`rows_processed + rows_failed + rows_no_legal`).
    pub rows_decided: u32,
    /// Rows that received a new decision.
    pub rows_processed: u32,
    /// Rows with bad observation data (kept their decision).
    pub rows_failed: u32,
    /// Rows with no legal verb (kept their decision).
    pub rows_no_legal: u32,
    /// Sampled trace entries recorded this frame (row order from `first_row`).
    pub trace_count: u32,
    /// Index of the first NPC decided this frame (the walk wraps at the population).
    pub first_row: u32,
    /// Index the next frame starts at.
    pub next_row: u32,
    /// Row cap the next budgeted frame plans with.
    pub next_row_cap: u32,
    /// Thinker calls this frame (more than one when the walk wraps or the
    /// frame is split to fit the budget or `max_batch`).
    pub chunks: u32,
    /// `1` if this frame took longer than its budget, else `0`.
    pub overrun: u32,
    /// The budget this frame was given (`0` in fixed-rows mode).
    pub budget_ns: u64,
    /// Measured time this frame took. Subtract it from a shared frame budget
    /// before the next brain's call.
    pub spent_ns: u64,
    /// The game's `state_version`, echoed for `ekt_budget_apply`.
    pub state_version: u64,
    /// `1` if measured time chose how many NPCs this frame decided (a crowd
    /// set to the wall-clock budget with `ekt_crowd_set_fixed_rows(crowd,
    /// 0)`): the frame is not repeatable. `0` for a fixed-rows frame. (Was
    /// the first reserved word, always 0.)
    pub wall_clock: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail2: [u32; 7],
}

/// What `ekt_engine_measure_cutoff` measured on this machine. Index
/// `i < sizes_measured` of the arrays is one batch size.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktCutoffReport {
    /// Batch sizes timed (`0..=8`).
    pub sizes_measured: u32,
    /// The smallest measured batch size from which the GPU path was faster at
    /// every larger measured size too; `UINT32_MAX` if the GPU never won.
    /// Also set on the thinker (`ekt_thinker_gpu_cutoff_rows`).
    pub cutoff_rows: u32,
    /// Largest batch size the engine's ring fits for this brain.
    pub gpu_max_batch: u32,
    /// Timed runs per size per path (the median is kept).
    pub runs: u32,
    /// Wall-clock nanoseconds of the whole measurement.
    pub wall_ns: u64,
    /// The batch sizes timed, ascending (64, 128, ...).
    pub rows: [u32; 8],
    /// Median nanoseconds of one CPU `ekt_thinker_think_cpu` of `rows[i]` rows.
    pub cpu_ns: [u64; 8],
    /// Median nanoseconds of one `ekt_thinker_think_gpu` call of `rows[i]` rows
    /// (the layers on the GPU: upload, dispatches, readback; the CPU decision
    /// on the logits), one style present.
    pub gpu_ns: [u64; 8],
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// Where a share table's current frame stands (`ekt_shares_report`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktSharesReport {
    /// Nanoseconds the frame began with.
    pub budget_ns: u64,
    /// Nanoseconds reported spent so far this frame.
    pub spent_ns: u64,
    /// Nanoseconds still unassigned.
    pub remaining_ns: u64,
    /// Brains that have reported this frame.
    pub brains_done: u32,
    /// `1` if the spent time exceeded the frame's budget.
    pub overrun: u32,
    /// Frames begun.
    pub frames: u64,
    /// Frames that overran.
    pub overruns: u64,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// What one `ekt_squads_apply` did.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktFollowReport {
    /// Followers in the table.
    pub followers: u32,
    /// Followers that copied their leader's decision.
    pub copied: u32,
    /// Followers that kept their last decision because the leader's action is
    /// not in their legal list (or the leader has no decision yet).
    pub kept: u32,
    /// Reserved, `0`.
    pub reserved: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// One NPC's squad state for `ekt_thinker_think_squad`: the game keeps one
/// per NPC beside its `EktDecision` and passes it back every pulse. Start
/// each with `ekt_squad_row_default` (every id `EKT_NO_ID`, every age 0)
/// and set `squad_id`; after that the engine writes every field but
/// `squad_id`. A zeroed row is not the default: it says role 0, token 0 and
/// target 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EktSquadRow {
    /// Input: the squad this NPC belongs to this pulse (any game number).
    /// Rows of one batch with the same `squad_id` share out the brain's
    /// roles. `EKT_NO_ID`: no squad, so no role.
    pub squad_id: u32,
    /// In/out: the role held (`EKT_NAME_ROLE` id), or `EKT_NO_ID`.
    pub role_id: u32,
    /// In/out: pulses `role_id` has been held (`0` = since this pulse).
    pub role_age_pulses: u32,
    /// In/out: the token pool this NPC holds a token of (`EKT_NAME_TOKEN`
    /// id), or `EKT_NO_ID`. A holder keeps it next pulse first, while it
    /// still wants the pool (per target: at the same target).
    pub token_id: u32,
    /// In/out: the target aimed at (the decision's `target_id`), or
    /// `EKT_NO_ID`; what the brain's target hysteresis keeps the NPC on.
    pub target_id: u32,
    /// In/out: pulses `target_id` has been aimed at (`0` = since this pulse).
    pub target_age_pulses: u32,
    /// Reserved, must be 0: a row with a non-zero word fails (it keeps its
    /// decision and squad state).
    pub reserved: [u32; 2],
}

/// What `ekt_replay_check_file` found.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg(not(ekt_core_h))]
pub struct EktReplayReport {
    /// Records in the file.
    pub records: u32,
    /// Rows re-decided in total.
    pub rows: u32,
    /// Records whose decisions or report differ from the file.
    pub mismatched_records: u32,
    /// First differing record (`UINT32_MAX` if none).
    pub first_mismatch_record: u32,
    /// First differing row of that record (`UINT32_MAX` if none, or if the
    /// report differed).
    pub first_mismatch_row: u32,
    /// Records the log dropped before the file was written (ring full).
    pub dropped_before: u32,
    /// Wall-clock nanoseconds of the replay.
    pub wall_ns: u64,
    /// What differed first: `EKT_REPLAY_MISMATCH_*` (`_NONE` when nothing
    /// did).
    pub first_mismatch_kind: u32,
    /// Records of calls on the life path (replay format 8 and later).
    pub life_records: u32,
    /// Life records whose residents started from a state the previous
    /// records and the recorded life events do not explain: the table
    /// changed between calls without being recorded (`ekt_life_push_event`
    /// instead of `ekt_life_push_event_recorded` (experimental)), or calls
    /// are missing in
    /// between (a live buffer with gaps). Not a mismatch: each call
    /// re-decides from the state it carries.
    pub unrecorded_life_records: u32,
    /// The first such record (`UINT32_MAX` if none).
    pub first_unrecorded_life_record: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail2: [u32; 4],
}

/// What `ekt_train_file` did.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EktTrainReport {
    /// Rows in the file.
    pub rows: u32,
    /// Rows used: finite reward, a legal chosen verb, a style the brain has.
    pub rows_used: u32,
    /// Rows skipped.
    pub rows_skipped: u32,
    /// Passes over the rows.
    pub passes: u32,
    /// Weights (features and biases, all styles) that changed.
    pub weights_changed: u32,
    /// Rows the log dropped before the file was written (ring full).
    pub dropped_before: u32,
    /// Mean reward of the rows used.
    pub mean_reward: f32,
    /// Largest absolute change of one weight.
    pub max_abs_change: f32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// Reason why a decision was selected or vetoed by the supervisor.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(not(ekt_core_h))]
pub enum EktTraceReason {
    /// The brain's top verb was legal and confident; it won.
    Chosen = 0,
    /// The brain's top verb was masked (`mask <= 0.0`); the best legal verb won.
    Masked = 1,
    /// The best legal verb was under `confidence_threshold` but already was
    /// `safe_action`, so the supervisor changed nothing.
    LowConfidence = 2,
    /// The game raised an interrupt: `survive_action` was forced if it was legal
    /// toward a legal target, otherwise the best legal verb was kept.
    Interrupt = 3,
    /// An interrupt cleared and the resident resumed its previous goal.
    ResumedGoal = 4,
    /// The best legal verb was under `confidence_threshold`; the supervisor
    /// replaced it with `safe_action`.
    SupervisorVeto = 5,
    /// `variety` picked another of the most likely legal verbs than the best.
    Varied = 6,
}

/// What happened to one row of a think call (`EktThinkArgs::out_row_status`,
/// `EktWhy::status`). Codes 1 to 5 fail the row: it keeps its last decision
/// and counts in `rows_failed`. Codes 0, 6 and 8 to 15 are decided rows (6
/// and 8 to 15 carry a note); 7 kept its decision for want of a legal verb.
/// A later library may add codes: a new code from 8 to 15 is a decided row
/// with a note, a new code of 16 or more is a failed row. Read a code you
/// do not know by that band.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg(not(ekt_core_h))]
pub enum EktRowStatus {
    /// Decided.
    Ok = 0,
    /// The observation row was short, long or not finite (or the adapter
    /// refused it).
    BadObservation = 1,
    /// A reserved word of the candidates was set.
    ReservedSet = 2,
    /// `legal_count` above `EKT_MAX_LEGAL_VERBS`.
    TooManyLegal = 3,
    /// A mode the brain lacks (or a mode on a brain without modes).
    BadMode = 4,
    /// A style the brain lacks.
    BadStyle = 5,
    /// Decided, but some legal verb ids were outside the brain and were
    /// ignored. A strict thinker refuses the batch instead.
    UnknownVerb = 6,
    /// Valid, but no legal verb was left: it kept its last decision.
    NoLegalVerb = 7,
    /// Decided, with a note: a legal verb's logit or score was not finite
    /// (each feature finite, the weighted sum overflowing to +inf or -inf,
    /// as with inputs near +-3e38), so the row got the supervisor's
    /// fallback with score 0, or the best verb that stayed finite. Not a
    /// failure: it is not counted in `rows_failed` (the report counts it in
    /// `rows_nonfinite`) and `EKT_THINK_STRICT` does not refuse it.
    Nonfinite = 8,
    /// Never written. It fixes the enum at 32 bits on every compiler (even
    /// with `-fshort-enums`), so codes added after the freeze fit.
    ReservedMax = 0x7fff_ffff,
}

/// Three-ID decision output for one NPC row.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(not(ekt_core_h))]
pub struct EktDecision {
    /// Index into this row's legal list (`0..legal_count`): the verb is
    /// `legal_verbs[verb_id]` of the candidates sent with this batch. A fresh
    /// decision is always in that list. A kept decision (failed row, or no
    /// legal verb) keeps `action_id`, target, waypoint and score, and its
    /// `verb_id` is re-indexed into this batch's list: `EKT_NO_ID` when the
    /// kept verb is no longer listed.
    pub verb_id: u32,
    /// The brain's action id of the chosen verb (`legal_verbs[verb_id]`), for
    /// names and logs.
    pub action_id: u32,
    /// Chosen target ID from the NPC's nominated `target_ids`, or `EKT_NO_ID`.
    pub target_id: u32,
    /// Chosen next-step waypoint ID from the NPC's nominated `waypoint_ids`, or `EKT_NO_ID`.
    pub waypoint_id: u32,
    /// Confidence of the chosen verb among the legal verbs (`0.0..=1.0`).
    pub score: f32,
}

/// One sampled decision trace record stored in the fixed trace buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(not(ekt_core_h))]
pub struct EktTraceEntry {
    /// Game-supplied NPC identifier.
    pub npc_id: u32,
    /// Active long-term goal ID: from the resident table on the life path when
    /// the brain has goals (`EKT_NO_ID` when none), else copied from the candidates.
    pub goal_id: u32,
    /// Current step index (`0..EKT_PLAN_LEN`) in the resident's plan.
    pub plan_step: u32,
    /// The brain's action id of the chosen verb (`0..action_count`).
    pub action_id: u32,
    /// Chosen target ID.
    pub target_id: u32,
    /// Chosen waypoint ID.
    pub waypoint_id: u32,
    /// Winning score (`0.0..=1.0`).
    pub score: f32,
    /// Index (`0..feature_count`) of the feature that most moved the winning
    /// score, or `EKT_NO_ID` when no feature pushed it ahead (its bias decided,
    /// or the scores were not finite). Target terms (`target_scores`,
    /// `target_features`) are not attributed: when a target decided the verb
    /// this names the largest NPC feature or is `EKT_NO_ID`.
    pub top_feature_id: u32,
    /// `EktTraceReason` code (new codes may be added; treat unknown ones as "chosen").
    pub reason: u32,
    /// Number of pulses the current goal has been active.
    pub goal_age_pulses: u32,
    /// The playstyle that scored this row: the row's `style_id`, the mode's
    /// `style`, or the brain's `interrupt_style` while the row's interrupt
    /// flag was up.
    pub style_id: u32,
    /// The mode the row was decided in (after any transition); 0 for a
    /// brain without modes.
    pub mode_id: u32,
    /// The mode the row was in before this pulse (`mode_id` when no
    /// transition fired).
    pub mode_from_id: u32,
    /// The transition that fired this pulse, counted from 1 in file order;
    /// 0 = none.
    pub mode_transition: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail2: [u32; 1],
}

/// Per-NPC candidate targets (up to 32), candidate waypoints (up to 8), and supervisor flags.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg(not(ekt_core_h))]
pub struct EktNpcCandidates {
    /// Game-side NPC identifier.
    pub npc_id: u32,
    /// Non-zero if an emergency interrupt forces `survive_action`.
    pub interrupt: u32,
    /// Non-zero if this NPC's decision should be recorded into the fixed trace buffer.
    pub trace_sample: u32,
    /// Active long-term goal ID (copied into trace).
    pub goal_id: u32,
    /// Active plan step `0..EKT_PLAN_LEN` (copied into trace).
    pub plan_step: u32,
    /// Pulses spent on the active goal (copied into trace).
    pub goal_age_pulses: u32,
    /// Playstyle slice this row is scored with (`0..style_count`: the index
    /// of its name, `ekt_brain_name` with `EKT_NAME_STYLE`; `0` is the
    /// default). While `interrupt` is up and
    /// the brain names an `interrupt_style`, that style is used instead, and
    /// this one returns when the flag clears. A style the brain lacks fails
    /// the row (it keeps its last decision).
    pub style_id: u32,
    /// Verb the NPC is doing now, as a **brain action id** (the last decision's
    /// `action_id`, not its `verb_id` index), or `EKT_NO_ID` if none. Every
    /// other verb pays the brain's `switch_cost`.
    pub last_verb_id: u32,
    /// Nominated target IDs (`0..EKT_MAX_TARGETS`).
    pub target_ids: [u32; EKT_MAX_TARGETS],
    /// Game-nominated utility/affinity for each target candidate (`0..EKT_MAX_TARGETS`).
    pub target_scores: [f32; EKT_MAX_TARGETS],
    /// Bitmask of legal target slots (bit `t` == 1 means `target_ids[t]` is legal).
    pub target_mask: u32,
    /// Nominated waypoint IDs (`0..EKT_MAX_WAYPOINTS`).
    pub waypoint_ids: [u32; EKT_MAX_WAYPOINTS],
    /// Game-computed movement cost for each waypoint (`0..EKT_MAX_WAYPOINTS`; lower cost wins).
    pub waypoint_costs: [f32; EKT_MAX_WAYPOINTS],
    /// Bitmask of legal waypoint slots (bit `w` == 1 means `waypoint_ids[w]` is legal).
    pub waypoint_mask: u32,
    /// Number of entries in `legal_verbs` (`0..=EKT_MAX_LEGAL_VERBS`). `0` means
    /// no verb is legal this pulse: the row keeps its last decision.
    pub legal_count: u32,
    /// The verbs the game allows this pulse, as brain action ids (from
    /// `ekt_brain_verb_id`). The decision's `verb_id` is an index into this list.
    pub legal_verbs: [u32; EKT_MAX_LEGAL_VERBS],
    /// Per-target features: feature `k` (in the brain's `target_features`
    /// order) of target slot `t` is `target_features[t * EKT_MAX_TARGET_FEATURES + k]`.
    /// The brain scores every legal verb against every legal target with them.
    pub target_features: [f32; EKT_TARGET_FEATURE_SLOTS],
    /// Pulses the NPC has been doing `last_verb_id` (`0` = it started this
    /// pulse). Read by the brain's `min_commit` and `cooldown` lines; a brain
    /// without them ignores it.
    pub verb_age_pulses: u32,
    /// The verb the NPC did before `last_verb_id`, as a brain action id, or
    /// `EKT_NO_ID`. It ended `verb_age_pulses` pulses ago; the brain's
    /// `cooldown` lines read it. Set it to `EKT_NO_ID` when unknown: `0` is a
    /// verb.
    pub prev_verb_id: u32,
    /// Per-row seed for the brain's `variety = N`: 0 always picks the best
    /// verb; any other value picks among the N most likely legal verbs,
    /// weighted by probability, the same way on every machine. Send a value
    /// that changes per NPC and pulse (for example a hash of the match seed,
    /// the NPC and the pulse) to vary, or a constant to replay.
    pub variety_seed: u32,
    /// The NPC's mode, for a brain with `modes = ...` (`0` = the initial
    /// mode): send back the `mode_id` the last call returned for this NPC
    /// (`EktThinkArgs::out_modes`). Must be 0 for a brain without modes; a
    /// mode
    /// the brain lacks fails the row.
    pub mode_id: u32,
    /// Pulses the NPC has been decided in `mode_id` (`0` for a fresh NPC):
    /// send back the last call's `mode_age_pulses`. Must be 0 for a brain
    /// without modes.
    pub mode_age_pulses: u32,
    /// Reserved for fields added after the ABI freeze. Must be 0: a row with
    /// a non-zero word fails (it keeps its last decision), so a game built
    /// for a later version is never silently misread.
    pub reserved2: [u32; 1],
}

/// One NPC of a compact batch (`ekt_thinker_think_compact`): the scalar
/// fields of `EktNpcCandidates`, and where the row's targets, waypoints and
/// legal verbs start in the batch's flat arrays. 96 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EktCompactRow {
    /// Game-side NPC identifier.
    pub npc_id: u32,
    /// Non-zero while an interrupt forces `survive_action`.
    pub interrupt: u32,
    /// Non-zero to trace this row.
    pub trace_sample: u32,
    /// Game-tracked goal id (copied into the trace).
    pub goal_id: u32,
    /// Game-tracked plan step (copied into the trace).
    pub plan_step: u32,
    /// Pulses on the goal (copied into the trace).
    pub goal_age_pulses: u32,
    /// Playstyle id (`ekt_brain_style_id`).
    pub style_id: u32,
    /// Brain action id of what the NPC is doing now, or `EKT_NO_ID`.
    pub last_verb_id: u32,
    /// Pulses on `last_verb_id`.
    pub verb_age_pulses: u32,
    /// The verb before `last_verb_id`, or `EKT_NO_ID`.
    pub prev_verb_id: u32,
    /// Seed for the brain's `variety`.
    pub variety_seed: u32,
    /// Index of the row's first target in the targets array.
    pub first_target: u32,
    /// Number of targets (`0..=EKT_MAX_TARGETS`); every one listed is legal.
    pub target_count: u32,
    /// Index of the row's first waypoint in the waypoints array.
    pub first_waypoint: u32,
    /// Number of waypoints (`0..=EKT_MAX_WAYPOINTS`); every one listed is legal.
    pub waypoint_count: u32,
    /// Index of the row's first legal verb in the legal-verbs array.
    pub first_legal: u32,
    /// Number of legal verbs (`0..=EKT_MAX_LEGAL_VERBS`; 0 keeps the last decision).
    pub legal_count: u32,
    /// The NPC's mode (`EktNpcCandidates::mode_id`).
    pub mode_id: u32,
    /// Pulses in that mode (`EktNpcCandidates::mode_age_pulses`).
    pub mode_age_pulses: u32,
    /// Reserved for fields added after the ABI freeze. Must be 0.
    pub reserved: [u32; 5],
}

/// One nominated target of a compact row. 24 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EktCompactTarget {
    /// Game target id.
    pub id: u32,
    /// Game score for it (as `EktNpcCandidates::target_scores`).
    pub score: f32,
    /// Its target features, in the brain's `target_features` order.
    pub features: [f32; EKT_MAX_TARGET_FEATURES],
}

/// One candidate waypoint of a compact row. 8 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct EktCompactWaypoint {
    /// Game waypoint id.
    pub id: u32,
    /// Movement cost (lower wins).
    pub cost: f32,
}

/// Summary of one think call (`ekt_think`, `ekt_think_range`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg(not(ekt_core_h))]
pub struct EktThinkReport {
    /// Rows that received a new decision.
    pub rows_processed: u32,
    /// Rows skipped due to short/corrupt observation data, or a `legal_count`
    /// over `EKT_MAX_LEGAL_VERBS` (kept previous decision).
    pub rows_failed: u32,
    /// Rows where no verb was legal (kept previous decision; a masked verb is never returned).
    pub rows_no_legal: u32,
    /// Number of sampled `EktTraceEntry` records written in this call.
    pub trace_count: u32,
    /// `0` when executed on the deterministic CPU thinker, `1` if routed to GPU.
    pub used_gpu: u32,
    /// Reserved, always `0`.
    pub reserved: u32,
    /// Measured wall-clock CPU execution time of this batch in nanoseconds.
    pub measured_cpu_ns: u64,
    /// The game's `state_version` this batch was computed for (echoed).
    pub state_version: u64,
    /// `1` when the call was split across the thinker's worker threads
    /// (the `threads` of `ekt_thinker_create`), `0` when it ran on the calling thread
    /// alone. `ekt_think` splits only a call with no option set (no
    /// candidates, outcomes, fixed-point rows, why or life); to run any
    /// other call in parallel, split it with `ekt_think_range`.
    pub used_threads: u32,
    /// The `ekt_think` options the call used that change decisions
    /// (`EKT_THINK_OPTION_*` bits; 0 for every other call). Record such a
    /// call with `ekt_replay_record_think`; the older record calls refuse a
    /// report with any bit set (they have no room for the options).
    pub think_options: u32,
    /// Decided rows whose logits or score were not finite (row status
    /// `EKT_ROW_STATUS_NONFINITE`, or `EKT_ROW_STATUS_UNKNOWN_VERB` when that
    /// note came first): each got a decision, often the supervisor's
    /// fallback. Counted in `rows_processed`, never in `rows_failed`. To ask
    /// "did this frame blow up?", test
    /// `rows_failed + rows_nonfinite == batch_rows`: no row was decided
    /// normally. Was a reserved word: 0 from a library before it.
    pub rows_nonfinite: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail3: [u32; 5],
}

/// One game-supplied candidate (a point, a cover spot, an entity) a row's
/// verbs are scored against (`ekt_think`): the game's `score` plus the
/// brain's `target` lines on its `features`, as a target slot of
/// `EktNpcCandidates` is scored, but in a list of any length and without
/// the squad target hysteresis of target slots (no keep bonus for last
/// pulse's target).
///
/// Ties go to the first candidate in run order, so the order of a run is
/// part of the input: build each run in a deterministic order (by your
/// stable id, never by pointer or hash-map order), or two machines may pick
/// different winners. For example, sort the cover spots by id before
/// filling the run: `qsort(spots, n, sizeof *spots, by_id)`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(not(ekt_core_h))]
pub struct EktCandidate {
    /// The game's id for it; a decision that picks it returns it as
    /// `target_id`.
    pub id: u32,
    /// The brain action id it is for, or `EKT_NO_ID`: any verb of the row
    /// may pick it.
    pub action_id: u32,
    /// The game's own affinity for it (as `target_scores`).
    pub score: f32,
    /// Its features, in the brain's `target_features` order: the brain's
    /// `target` lines (and their curves) score it.
    pub features: [f32; EKT_MAX_TARGET_FEATURES],
    /// Must be 0.
    pub reserved: u32,
}

/// One row's candidates: `candidate_list[first..first + count]`. Ties go to
/// the first candidate of the run: sort it deterministically (by stable
/// id; see `EktCandidate`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(not(ekt_core_h))]
pub struct EktCandidateRun {
    /// Index of the row's first candidate.
    pub first: u32,
    /// Number of candidates (`0..=EKT_MAX_RUN_CANDIDATES`).
    pub count: u32,
}

/// Where a brain line is in its source text. All zero = not known (the
/// brain carries no source map); line and column count from 1. The file is
/// the rule's: `ekt_brain_rule_span` (experimental) with the `rule_id`
/// next to the span.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(not(ekt_core_h))]
pub struct EktSourceSpan {
    /// Line, from 1; 0 = unknown.
    pub line: u32,
    /// Column, from 1; 0 = unknown.
    pub column: u32,
}

/// One of the top verbs of an `EktWhy`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(not(ekt_core_h))]
pub struct EktWhyVerb {
    /// Brain action id.
    pub action_id: u32,
    /// Its probability: the softmax over the row's legal verbs (after any
    /// `consider` factors). Under `scoring = considerations`, the softmax
    /// of `score / temperature`, or with `temperature = 0` 1 for the best
    /// legal verb and 0 for the rest; the score itself is `logit`.
    pub probability: f32,
    /// What its terms add up to before the softmax (the score under
    /// considerations).
    pub logit: f32,
    /// Its `bias` (one-layer utility brains; the weight under
    /// considerations; 0 otherwise).
    pub bias: f32,
    /// Its best target's or candidate's term (utility brains).
    pub target_term: f32,
    /// `- switch_cost` or `+ keep_bonus`.
    pub switch_term: f32,
    /// The mode's `bias` line for it.
    pub mode_term: f32,
    /// The rest of `logit`: goal, memory, routine and role terms, a
    /// multi-layer brain's network output, and rounding.
    pub other_term: f32,
    /// Product of its `consider` factors (1 without any).
    pub consider: f32,
    /// The target or candidate id it aims at, or `EKT_NO_ID`.
    pub target_id: u32,
    /// That candidate's index in the row's run, or `EKT_NO_ID`.
    pub candidate_index: u32,
    /// Its terms: `EktWhy::terms[term_first..term_first + term_count]`.
    pub term_first: u32,
    /// Number of its terms (the largest by magnitude, at most
    /// `EKT_WHY_TERMS_PER_VERB`).
    pub term_count: u32,
    /// The stable id of its `action` line (for `ekt_brain_rule_span`
    /// (experimental)), 0 when the brain has no source map.
    pub rule_id: u32,
}

/// One term of a verb of an `EktWhy`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(not(ekt_core_h))]
pub struct EktWhyTerm {
    /// The verb it belongs to.
    pub action_id: u32,
    /// `EKT_WHY_TERM_FEATURE` or `EKT_WHY_TERM_CONSIDER`.
    pub kind: u32,
    /// The input column (feature terms) or the `consider` line's index.
    pub input: u32,
    /// The feature it reads.
    pub feature: u32,
    /// The value it read.
    pub value: f32,
    /// The weight (feature terms) or the curve's response (considerations).
    pub weight: f32,
    /// What it adds to the logit (feature terms) or multiplies the score by
    /// (considerations).
    pub contribution: f32,
    /// The brain line it comes from: the action's `feature` line, the
    /// row's style's `<action> feature` line when that style set the weight
    /// (`EKT_RULE_STYLE`), or the `consider` line (all zero without a source
    /// map).
    pub span: EktSourceSpan,
    /// That line's stable id (for `ekt_brain_rule_span` (experimental)), 0
    /// when unknown.
    pub rule_id: u32,
}

/// One verb of the row's legal list the brain took out this pulse.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg(not(ekt_core_h))]
pub struct EktWhyVeto {
    /// The verb taken out.
    pub action_id: u32,
    /// `EKT_WHY_VETO_*`.
    pub kind: u32,
    /// Kind-specific: the `consider` line, the verb `min_commit` holds, or
    /// `EKT_NO_ID`.
    pub source: u32,
    /// The brain line that vetoed it: the `consider` line, or the
    /// `min_commit` / `cooldown` line (all zero for other kinds or without a
    /// source map).
    pub span: EktSourceSpan,
    /// That line's stable id (for `ekt_brain_rule_span` (experimental)), 0
    /// when unknown.
    pub rule_id: u32,
    /// Always 0.
    pub reserved2: [u32; 2],
}

/// Why one row decided what it did (`EktThinkArgs::out_why`), version
/// `EKT_WHY_VERSION`. Fixed size; written without allocating.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg(not(ekt_core_h))]
pub struct EktWhy {
    /// `sizeof(EktWhy)` of the version written.
    pub struct_size: u32,
    /// `EKT_WHY_VERSION`.
    pub version: u32,
    /// The row's `npc_id`.
    pub npc_id: u32,
    /// The row's `EktRowStatus` code.
    pub status: u32,
    /// The supervisor's `EktTraceReason` (0 for a row not decided).
    pub reason: u32,
    /// The row's mode after the call.
    pub mode_id: u32,
    /// The style it was scored with.
    pub style_id: u32,
    /// The outcome the call was given for it (`EKT_OUTCOME_*`).
    pub outcome: u32,
    /// The decision's verb (`EKT_NO_ID` for a row not decided, which keeps
    /// its decision).
    pub action_id: u32,
    /// The decision's target (`EKT_NO_ID` for none).
    pub target_id: u32,
    /// The chosen candidate's index in the row's run (`EKT_NO_ID` for none).
    pub candidate_index: u32,
    /// Entries of `verbs` used: the legal verbs, best first, lowest id on
    /// ties.
    pub verb_count: u32,
    /// Entries of `terms` used.
    pub term_count: u32,
    /// Entries of `vetoes` used (in action id order).
    pub veto_count: u32,
    /// Vetoes that fired, listed or not.
    pub vetoes_total: u32,
    /// Always 0.
    pub reserved0: u32,
    /// The top verbs.
    pub verbs: [EktWhyVerb; EKT_WHY_MAX_VERBS],
    /// Their terms.
    pub terms: [EktWhyTerm; EKT_WHY_MAX_TERMS],
    /// The vetoes.
    pub vetoes: [EktWhyVeto; EKT_WHY_MAX_VETOES],
    /// Always 0.
    pub reserved_tail: [u32; 8],
}

/// Side arrays of extra target features (`4..16`, for brains declaring 5 to 16
/// `target_features`; passed via `EktThinkArgs::target_features_extra`).
///
/// `struct_size` must be `sizeof(EktTargetFeaturesExtra)`. `count` is the
/// number of extra target features per slot/candidate (`0..=12`, and at
/// least `brain_target_features - 4`). `row_features` holds
/// `batch_rows * 32 * count` floats in `[row][slot][extra_idx]` order (`NULL`
/// when empty or scoring candidate runs), and `cand_features` holds
/// `candidate_count * count` floats in `[candidate][extra_idx]` order (`NULL`
/// when empty). `reserved` must be 0.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg(not(ekt_core_h))]
pub struct EktTargetFeaturesExtra {
    pub struct_size: u32,
    pub count: u32,
    pub row_features: *const f32,
    pub cand_features: *const f32,
    pub reserved: [u64; 4],
}

/// Everything one `ekt_think` call reads and where it writes. Start from
/// `EKT_THINK_ARGS_INIT` (or zero it and set `struct_size =
/// sizeof(EktThinkArgs)`), then fill what you use: every optional pointer
/// left NULL (and count 0) is off and decides as before.
///
/// Versioning: `struct_size` is the size the caller was compiled with. A
/// smaller size (an older header) is accepted when it ends where a field
/// starts, at or past `offsetof(EktThinkArgs, out_traces)`: every field at
/// or past `struct_size` reads as 0 (off), so a program built against an
/// older header keeps working with a newer library. `flags` reads as 0
/// too, and 0 is its default: a caller whose header ends before `flags`
/// gets the determinism checks, as every caller that leaves `flags` 0
/// does. A larger size (a newer header) is accepted when every byte past
/// this library's `sizeof(EktThinkArgs)` is 0.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg(all(not(ekt_core_h), not(target_pointer_width = "32")))]
pub struct EktThinkArgs {
    /// `sizeof(EktThinkArgs)` as the caller was compiled (see Versioning
    /// above).
    pub struct_size: u32,
    /// Rows in the batch (`0..=max_batch` for `ekt_think`; 0 is an empty
    /// call that decides nothing, see `ekt_think`).
    pub batch_rows: u32,
    /// The brain the thinker was created for.
    pub brain: *const EktBrain,
    /// NULL: `inputs` holds features; else the adapter the rows go through.
    pub adapter: *const EktAdapter,
    /// `float` rows (`input_format` `EKT_INPUT_F32`): `row_stride` raw
    /// fields per row with an adapter, `feature_count` features without.
    /// `inputs.len` must be exactly `batch_rows` times that
    /// (`EKT_STATUS_SHAPE_MISMATCH` otherwise; nothing is decided). Empty
    /// for fixed-point rows.
    pub inputs: EktTensorView,
    /// Raw fields per row with an adapter (its field count); ignored without.
    pub row_stride: usize,
    /// `batch_rows` rows: each NPC's legal verbs, targets, waypoints, clocks.
    pub npcs: *const EktNpcCandidates,
    /// `batch_rows` decisions, in/out: each NPC's last decision on entry; a
    /// row that fails or has no legal verb keeps it.
    pub out_decisions: *mut EktDecision,
    /// Up to `max_traces_out` sampled traces (NULL when 0).
    pub out_traces: *mut EktTraceEntry,
    /// Room in `out_traces`.
    pub max_traces_out: usize,
    /// NULL or where the report goes.
    pub out_report: *mut EktThinkReport,
    /// The game's world version, echoed in the report.
    pub state_version: u64,
    /// NULL, or the life table: the residents' goals, plans and remembered
    /// events, which the call reads and advances.
    pub life: *mut EktLife,
    /// With `life`: `batch_rows` resident indices.
    pub residents: *const u32,
    /// With `life`: the game's pulse counter.
    pub pulse: u64,
    /// `EKT_INPUT_F32` (0), `EKT_INPUT_Q16_16` or `EKT_INPUT_Q48_16`.
    pub input_format: u32,
    /// With `out_why`: `sizeof(EktWhy)` as the caller was compiled, which
    /// must be the size of a published `EktWhy` version (today only version
    /// 1's). The library writes that version, `why_size` bytes per row. 0
    /// otherwise.
    pub why_size: u32,
    /// Fixed-point rows (`int32_t` or `int64_t` by `input_format`), laid out
    /// as `inputs`. NULL for float rows.
    pub fixed_inputs: *const c_void,
    /// Values in `fixed_inputs`: exactly `batch_rows` rows, as `inputs.len`.
    pub fixed_input_len: usize,
    /// NULL, or `batch_rows` runs: candidate scoring. Each row's verbs are
    /// scored against its run of `candidate_list` instead of its target
    /// slots (`target_*` of its `EktNpcCandidates` are not read). Ties go to
    /// the first candidate in run order: sort each run deterministically.
    pub candidate_runs: *const EktCandidateRun,
    /// The candidates the runs point into (NULL when `candidate_count` is 0).
    pub candidate_list: *const EktCandidate,
    /// Entries in `candidate_list`.
    pub candidate_count: usize,
    /// NULL, or `batch_rows` outputs: the chosen candidate's index in each
    /// row's run (`EKT_NO_ID` for none or a kept decision).
    pub out_candidate: *mut u32,
    /// NULL, or `batch_rows` outcomes (`EKT_OUTCOME_*`) of each row's
    /// current action.
    pub outcomes: *const u32,
    /// NULL, or `batch_rows` why snapshots of `why_size` bytes each.
    pub out_why: *mut EktWhy,
    /// `EKT_THINK_*` flags; 0 = the determinism checks on.
    pub flags: u64,
    /// NULL (off), or `batch_rows` entries: what happened to each row, an
    /// `EktRowStatus` code as a `uint32_t`. Written when the call returns
    /// `EKT_STATUS_OK`; a call refused before it looked at the rows writes
    /// nothing. `ekt_think_range` writes only its range's entries. Changes
    /// no decision and sets no `think_options` bit.
    pub out_row_status: *mut u32,
    /// NULL (off), or `batch_rows` entries: each row's mode after the call.
    /// Store each and send its `mode_id` and `mode_age_pulses` back in the
    /// NPC's next `EktNpcCandidates`. Written when the call returns
    /// `EKT_STATUS_OK`; `ekt_think_range` writes only its range's entries.
    /// Changes no decision and sets no `think_options` bit.
    pub out_modes: *mut EktModeState,
    /// NULL (off), or side arrays of extra target features (`4..16`) for
    /// Format 20 brains. Sets `EKT_THINK_OPTION_TARGET_SIDE`.
    pub target_features_extra: *const EktTargetFeaturesExtra,
    /// Must be 0.
    pub reserved3: [u64; 4],
}

/// `EktThinkArgs` where pointers are 32 bits (`EKT_POINTER_32`): the same
/// fields with the same meaning as above, in the same order, and after each
/// pointer the struct gained from its reserved words (`out_row_status`,
/// `out_modes`) a pad word that must be 0. The pointer and its pad take
/// the eight bytes of the reserved word they replaced, so `reserved2` and
/// the struct's size (176 bytes) stay where they were.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
#[cfg(all(not(ekt_core_h), target_pointer_width = "32"))]
pub struct EktThinkArgs {
    pub struct_size: u32,
    pub batch_rows: u32,
    pub brain: *const EktBrain,
    pub adapter: *const EktAdapter,
    pub inputs: EktTensorView,
    pub row_stride: usize,
    pub npcs: *const EktNpcCandidates,
    pub out_decisions: *mut EktDecision,
    pub out_traces: *mut EktTraceEntry,
    pub max_traces_out: usize,
    pub out_report: *mut EktThinkReport,
    pub state_version: u64,
    pub life: *mut EktLife,
    pub residents: *const u32,
    pub pulse: u64,
    pub input_format: u32,
    pub why_size: u32,
    pub fixed_inputs: *const c_void,
    pub fixed_input_len: usize,
    pub candidate_runs: *const EktCandidateRun,
    pub candidate_list: *const EktCandidate,
    pub candidate_count: usize,
    pub out_candidate: *mut u32,
    pub outcomes: *const u32,
    pub out_why: *mut EktWhy,
    pub flags: u64,
    pub out_row_status: *mut u32,
    /// Must be 0.
    pub out_row_status_pad: u32,
    pub out_modes: *mut EktModeState,
    /// Must be 0.
    pub out_modes_pad: u32,
    pub target_features_extra: *const EktTargetFeaturesExtra,
    /// Must be 0.
    pub target_features_extra_pad: u32,
    pub reserved3: [u64; 4],
}

// `EktThinkArgs` has one size per pointer width, whatever fields its
// reserved words become: 256 bytes with 64-bit pointers, 176 with 32-bit
// ones (a pointer added there is followed by a pad word, so it takes the
// eight bytes of the reserved word it replaces).
const _: () = assert!(
    std::mem::size_of::<EktThinkArgs>()
        == if cfg!(target_pointer_width = "64") {
            256
        } else {
            176
        }
);

/// One input column times its weight, for one verb (`ekt_explain_row`).
///
/// Under `scoring = considerations` a verb has no weighted columns: each
/// term is one of its considerations, in the order the engine multiplies
/// them. `input` is the feature id of a `consider` line, or `EKT_NO_ID` for
/// a target line (then `feature` is the target feature id and `value` the
/// chosen target's); `weight` is the curve's response clamped to 0..1 and
/// `contribution` the compensated factor that multiplies the score.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EktExplainTerm {
    /// Input column: a feature id, or `feature_count + i` for the brain's
    /// `i`-th curve column.
    pub input: u32,
    /// The feature the column reads (a curve column's feature).
    pub feature: u32,
    /// The column's value for this row (after the adapter and the curve).
    pub value: f32,
    /// The verb's weight on it, in the row's style.
    pub weight: f32,
    /// `value * weight`.
    pub contribution: f32,
    /// Written as 0.
    pub reserved: u32,
}

/// Everything behind one verb's score (`ekt_explain_row`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EktExplainVerb {
    /// Brain action id.
    pub action_id: u32,
    /// 1 if the verb was in the row's legal list.
    pub legal: u32,
    /// The target this verb aims at, or `EKT_NO_ID`.
    pub target_id: u32,
    /// 1 if `min_commit` or `cooldown` removed the verb this pulse.
    pub timing_veto: u32,
    /// The verb's bias, in the row's style (under `scoring =
    /// considerations`, its `weight`).
    pub bias: f32,
    /// The best target's term (game score plus target-feature weights).
    pub target_term: f32,
    /// Goal term (`goal_weight * advance` + plan bonus); 0 without a life table.
    pub goal_term: f32,
    /// `remember` lines that fired; 0 without a life table.
    pub memory_term: f32,
    /// `- switch_cost` or `+ keep_bonus`.
    pub switch_term: f32,
    /// Product of the verb's `consider` factors (1 without any; 0 vetoes).
    /// Under `scoring = considerations`, the product of all its factors,
    /// and `logit` is `bias * consider` plus the goal, memory and switch
    /// terms: the verb's score.
    pub consider: f32,
    /// The score the terms add up to (before the mask and the softmax).
    pub logit: f32,
    /// The engine's probability for this verb (0 if it could not win).
    pub probability: f32,
    /// Index of the verb's first term in the terms array.
    pub first_term: u32,
    /// Number of the verb's terms there.
    pub term_count: u32,
    /// The row's mode's `bias` line for this verb, included in `logit` (0
    /// without one).
    pub mode_term: f32,
    /// Written as 0.
    pub reserved_tail: [u32; 3],
}

/// Summary of `ekt_explain_row`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EktExplainReport {
    /// The engine's decision for the row.
    pub decision: EktDecision,
    /// The supervisor's reason (`EktTraceReason`).
    pub reason: u32,
    /// The style the row was scored with.
    pub style_id: u32,
    /// Verbs written (the brain's action count).
    pub verb_count: u32,
    /// Terms written in all.
    pub term_count: u32,
    /// The mode the row was decided in (0 without modes). Its legal list
    /// narrows each verb's `legal`.
    pub mode_id: u32,
    /// The mode before this pulse (`mode_id` when no transition fired).
    pub mode_from_id: u32,
    /// The transition that fired, from 1 in file order; 0 = none.
    /// `ekt_explain_mode` says why.
    pub mode_transition: u32,
    /// Pulses in `mode_id`, this one included.
    pub mode_age_pulses: u32,
    /// Written as 0.
    pub reserved_tail: [u32; 4],
}

/// One target feature's contribution for `ekt_explain_target` (experimental).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EktExplainTargetFeature {
    /// Target feature id (`0..tf`).
    pub feature_id: u32,
    /// Raw target input value.
    pub value: f32,
    /// Value after the verb's `target_curve` (or `value` when uncurved).
    pub response: f32,
    /// Weight on this target feature for `(style_id, action_id)`.
    pub weight: f32,
    /// `weight * response` (0 when `weight == 0`).
    pub contribution: f32,
}

/// Query struct passed to `ekt_explain_target` (experimental).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktExplainTarget {
    /// Must be `sizeof(EktExplainTarget)`.
    pub struct_size: u32,
    /// Verb/action id (`0..action_count`).
    pub action_id: u32,
    /// Style id (`0..style_count`, e.g. `EktWhy::row_style`).
    pub style_id: u32,
    /// Target id (`target_ids[slot]` or `candidate.id`, echoed in report).
    pub target_id: u32,
    /// Base game-supplied score for this target.
    pub target_score: f32,
    /// First 4 inline target feature values (`EKT_MAX_TARGET_FEATURES`).
    pub target_features: [f32; EKT_MAX_TARGET_FEATURES],
    /// Number of extra target features at `extra_features` (`0..=12`).
    pub extra_count: u32,
    /// NULL when `extra_count == 0`, else pointer to `extra_count` floats (`4..tf`).
    pub extra_features: *const f32,
    /// Must be 0.
    pub reserved: [u64; 2],
}

/// Per-target breakdown written by `ekt_explain_target` (experimental).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktExplainTargetReport {
    /// Caller sets to `sizeof(EktExplainTargetReport)` (or larger); library writes its size.
    pub struct_size: u32,
    pub action_id: u32,
    pub style_id: u32,
    pub target_id: u32,
    pub target_score: f32,
    /// Sum of `target_score` and every `features[0..count].contribution` (0 when non-finite).
    pub target_term: f32,
    /// Entries filled in `features` (`brain` target feature count, `0..=16`).
    pub count: u32,
    /// Written as 0.
    pub reserved0: u32,
    pub features: [EktExplainTargetFeature; EKT_MAX_TOTAL_TARGET_FEATURES],
    /// Written as 0.
    pub reserved: [u64; 2],
}

/// One NPC row's mode after a think call (`EktThinkArgs::out_modes`). Store
/// it
/// and send `mode_id` and `mode_age_pulses` back in the NPC's next
/// `EktNpcCandidates`. A failed row keeps what it sent; all zero for a
/// brain without modes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg(not(ekt_core_h))]
pub struct EktModeState {
    /// The mode the row was decided in (after any transition).
    pub mode_id: u32,
    /// Pulses decided in `mode_id`, this one included (1 on the pulse a
    /// transition entered it).
    pub mode_age_pulses: u32,
    /// The mode before this pulse (`mode_id` when no transition fired).
    pub from_mode_id: u32,
    /// The transition that fired, counted from 1 in file order; 0 = none.
    pub transition: u32,
    /// Written as 0.
    pub reserved_tail: [u32; 4],
}

/// One resident's planner state (`ekt_life_plan_info`), as the last life
/// call left it. The plan itself is `EktResidentInfo.plan` / `plan_step`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EktLifePlanInfo {
    /// The facts the game last reported (`ekt_life_set_facts`).
    pub facts: u64,
    /// The facts the current plan (or failed search) started from.
    pub plan_facts: u64,
    /// The pulse the plan was made.
    pub planned_pulse: u64,
    /// `EKT_PLANNER_*` status.
    pub status: u32,
    /// `EKT_PLANNER_WHY_*`: why the plan was (last) made.
    pub why: u32,
    /// The plan's cost: its steps' costs summed in step order.
    pub cost: f32,
    /// Nodes the search that made it expanded.
    pub nodes_expanded: u32,
    /// Non-zero when that search stopped at `plan_nodes` without a plan.
    pub hit_node_cap: u32,
    /// Written as 0.
    pub reserved: u32,
}

/// What the planner did in a thinker's last life call
/// (`ekt_thinker_planner_report`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktPlannerReport {
    /// Searches that found a plan.
    pub plans_made: u32,
    /// Searches that found none (none within `plan_len` steps, or
    /// `plan_nodes` was hit).
    pub plans_failed: u32,
    /// Rows that needed a plan but were left for a later call because the
    /// node budget left could not pay a full search; they keep their
    /// previous plan.
    pub plans_deferred: u32,
    /// Nodes expanded by every search of the call.
    pub nodes_expanded: u32,
    /// The call's node budget (`0` = none).
    pub node_budget: u32,
    /// Written as 0.
    pub reserved: u32,
}

thread_local! {
    /// The thread's last message when it fits in `LAST_ERROR_ROOM` bytes
    /// (every per-tick message does): a fixed array, so neither writing it
    /// nor the thread's first use allocates (no heap, and no destructor for
    /// std to register on the thread's first call).
    static LAST_ERROR_SHORT: RefCell<ShortMessage> = const { RefCell::new(ShortMessage::EMPTY) };
    /// A longer message (a file error with its context): read when
    /// `LAST_ERROR_SHORT` says it overflowed. Touched only by such a message.
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
    /// A static message (`fail_static`): read before the others. No heap
    /// and no destructor, so setting it never allocates.
    static LAST_ERROR_STATIC: Cell<Option<&'static str>> = const { Cell::new(None) };
}

/// Bytes a thread keeps for its last message without the heap: enough for
/// the messages of the per-tick calls.
const LAST_ERROR_ROOM: usize = 256;

/// A message of at most `LAST_ERROR_ROOM` bytes, or the mark that it did
/// not fit (`long`: the message is in `LAST_ERROR`).
struct ShortMessage {
    bytes: [u8; LAST_ERROR_ROOM],
    len: usize,
    long: bool,
}

impl ShortMessage {
    const EMPTY: Self = Self {
        bytes: [0; LAST_ERROR_ROOM],
        len: 0,
        long: false,
    };

    fn as_str(&self) -> &str {
        // Whole `str` pieces are written, so this is always UTF-8.
        std::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }
}

impl std::fmt::Write for ShortMessage {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        let end = self.len + s.len();
        if self.long || end > LAST_ERROR_ROOM {
            self.long = true;
            return Err(std::fmt::Error);
        }
        self.bytes[self.len..end].copy_from_slice(s.as_bytes());
        self.len = end;
        Ok(())
    }
}

fn set_last_error(msg: &str) {
    set_last_error_fmt(format_args!("{msg}"));
}

/// Format the thread's last error. A message of up to `LAST_ERROR_ROOM`
/// bytes goes into the thread's fixed array, so a call, failing or not,
/// allocates nothing, from the first call on a new thread on: a game that
/// sends a bad batch every tick must not pay the allocator every tick. A
/// longer message (load-time file errors) goes into a heap buffer that
/// keeps its capacity.
fn set_last_error_fmt(msg: std::fmt::Arguments<'_>) {
    use std::fmt::Write as _;
    LAST_ERROR_STATIC.with(|s| s.set(None));
    // A copy for the log sink, taken while the cell is borrowed: the sink
    // may call back into the library, which must find the cell free.
    let mut copy = [0u8; LAST_ERROR_ROOM];
    let short = LAST_ERROR_SHORT.with(|c| {
        let mut m = c.borrow_mut();
        m.len = 0;
        m.long = false;
        let _ = m.write_fmt(msg);
        if m.long {
            m.len = 0;
            return None;
        }
        copy[..m.len].copy_from_slice(&m.bytes[..m.len]);
        Some(m.len)
    });
    match short {
        Some(0) => {}
        Some(n) => {
            // Copied from whole `str` pieces: UTF-8.
            if let Ok(text) = std::str::from_utf8(&copy[..n]) {
                console::log_message(EKT_LOG_DEBUG, text);
            }
        }
        None => {
            // Taken out while it is written and logged, as above.
            let mut buf = LAST_ERROR.with(|e| std::mem::take(&mut *e.borrow_mut()));
            buf.clear();
            // Writing to a `String` cannot fail.
            let _ = buf.write_fmt(msg);
            console::log_message(EKT_LOG_DEBUG, &buf);
            LAST_ERROR.with(|e| *e.borrow_mut() = buf);
        }
    }
}

fn map_err(e: CoreError) -> EktStatus {
    match e {
        // The refusal a game meets when it goes back in time on purpose:
        // say what to do, the status alone sends people to
        // EKT_THINK_UNCHECKED, which also drops the order check.
        CoreError::TickNotAdvancing { .. } => set_last_error_fmt(format_args!(
            "{e}. Going back on purpose? After a load or a new match set \
             EKT_THINK_RESET_TICK on the first call; in a rollback ekt_restore the \
             frame's snapshot"
        )),
        // The status text already says "shape mismatch" / "capacity
        // exceeded", and a C caller prints it before the message: the
        // message is the detail alone, as the library's own messages are.
        CoreError::ShapeMismatch(m) | CoreError::CapacityExceeded(m) => set_last_error(m),
        _ => set_last_error_fmt(format_args!("{e}")),
    }
    match e {
        CoreError::InvalidShape(_)
        | CoreError::ShapeMismatch(_)
        | CoreError::LengthMismatch { .. } => EktStatus::ShapeMismatch,
        CoreError::CapacityExceeded(_) => EktStatus::CapacityExceeded,
        CoreError::InvalidId(_)
        | CoreError::InvalidInput(_)
        | CoreError::InvalidBrain(_)
        | CoreError::InvalidAdapter(_)
        | CoreError::FileSyntax { .. }
        | CoreError::File { .. }
        | CoreError::Replay(_) => EktStatus::InvalidArgument,
        CoreError::StaleState { .. } => EktStatus::StaleState,
        CoreError::InvalidRow { .. } => EktStatus::InvalidArgument,
        CoreError::BadRow { .. } => EktStatus::BadRow,
        CoreError::NpcOrder { .. } => EktStatus::NpcOrder,
        CoreError::TickNotAdvancing { .. } => EktStatus::TickNotAdvancing,
        #[cfg(feature = "gpu")]
        CoreError::StaleTicket => EktStatus::InvalidTicket,
        #[cfg(feature = "gpu")]
        CoreError::Busy => EktStatus::Busy,
        #[cfg(feature = "gpu")]
        CoreError::NotReady => EktStatus::NotReady,
        #[cfg(feature = "gpu")]
        CoreError::NoAdapter(_) => EktStatus::NoAdapter,
        #[cfg(feature = "gpu")]
        CoreError::DeviceRequest(_) | CoreError::Device(_) | CoreError::Map(_) => {
            EktStatus::DeviceError
        }
        // `CoreError` is non-exhaustive; a variant added later is a bad
        // argument until it gets its own status.
        _ => EktStatus::InvalidArgument,
    }
}

/// The status every GPU entry point returns in a build without the `gpu`
/// cargo feature: the header and the symbols are the same, only the device
/// is missing.
#[cfg(not(feature = "gpu"))]
fn not_built_gpu() -> EktStatus {
    fail(
        EktStatus::Unsupported,
        "this ekt was built without GPU support (cargo feature `gpu`)",
    )
}

fn fail(status: EktStatus, msg: &str) -> EktStatus {
    set_last_error(msg);
    status
}

/// [`fail`] with a formatted message, written without a temporary string.
fn fail_fmt(status: EktStatus, msg: std::fmt::Arguments<'_>) -> EktStatus {
    set_last_error_fmt(msg);
    status
}

/// `fail` that allocates nothing, for calls that must not allocate before
/// the game's allocator is in (`ekt_set_allocator`, `ekt_memory_stats`): an
/// allocation there would lock the system allocator in for good. Not logged.
fn fail_static(status: EktStatus, msg: &'static str) -> EktStatus {
    LAST_ERROR_STATIC.with(|s| s.set(Some(msg)));
    status
}

/// Run `f`, converting `Err` into a status and any panic into `EKT_STATUS_PANIC`.
///
/// Float exceptions are masked for the call and the host's control word
/// and flags put back after it: a host thread that traps on them (debug
/// builds of some engines) must not take a hardware trap inside the
/// library, which no `catch_unwind` would see. The float modes stay the
/// host's here; the decision calls set their own (`ekit_core::fpenv`).
fn guard(f: impl FnOnce() -> Result<(), EktStatus>) -> EktStatus {
    let _fp = ekit_core::fpenv::FpGuard::mask_exceptions();
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            set_last_error("");
            EktStatus::Ok
        }
        Ok(Err(s)) => s,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("panic");
            set_last_error_fmt(format_args!("internal panic: {msg}"));
            EktStatus::Panic
        }
    }
}

/// [`std::slice::from_raw_parts`] behind an alignment check: a misaligned
/// array pointer (`what` names the argument) is
/// `EKT_STATUS_INVALID_ARGUMENT`, never undefined behaviour.
///
/// # Safety
/// As for `from_raw_parts`, except alignment: `p` non-null and valid for
/// `n` reads of `T` for `'a`.
unsafe fn aligned_slice<'a, T>(p: *const T, n: usize, what: &str) -> Result<&'a [T], EktStatus> {
    if !p.is_aligned() {
        return Err(fail_fmt(
            EktStatus::InvalidArgument,
            format_args!("{what} is misaligned for its element type"),
        ));
    }
    // SAFETY: aligned (checked); the rest is the caller's contract.
    Ok(unsafe { std::slice::from_raw_parts(p, n) })
}

/// [`aligned_slice`] for a slice the call writes.
///
/// # Safety
/// As for `from_raw_parts_mut`, except alignment: `p` non-null, valid for
/// `n` reads and writes of `T` for `'a`, and not aliased.
unsafe fn aligned_slice_mut<'a, T>(
    p: *mut T,
    n: usize,
    what: &str,
) -> Result<&'a mut [T], EktStatus> {
    if !p.is_aligned() {
        return Err(fail_fmt(
            EktStatus::InvalidArgument,
            format_args!("{what} is misaligned for its element type"),
        ));
    }
    // SAFETY: aligned (checked); the rest is the caller's contract.
    Ok(unsafe { std::slice::from_raw_parts_mut(p, n) })
}

/// Write `value` through `out`, failing on NULL.
///
/// # Safety
/// `out` must be NULL or valid for a write of `T`.
unsafe fn write_out<T>(out: *mut T, value: T) -> Result<(), EktStatus> {
    if out.is_null() {
        return Err(fail(EktStatus::NullPointer, "output pointer is NULL"));
    }
    // SAFETY: non-null checked above; validity for writes is the caller's
    // documented contract.
    unsafe { out.write(value) };
    Ok(())
}

/// Return `EKT_ABI_VERSION`.
#[no_mangle]
pub extern "C" fn ekt_abi_version() -> u32 {
    EKT_ABI_VERSION
}

/// Static, NUL-terminated description of a status code. Never NULL.
/// Takes the code as an integer so unknown values from C are well-defined.
#[no_mangle]
pub extern "C" fn ekt_status_str(status: i32) -> *const c_char {
    let s: &'static [u8] = match status {
        0 => b"ok\0",
        1 => b"null pointer\0",
        2 => b"invalid argument\0",
        3 => b"shape mismatch\0",
        4 => b"capacity exceeded\0",
        5 => b"no GPU adapter\0",
        6 => b"GPU device error\0",
        7 => b"internal panic\0",
        8 => b"ring busy\0",
        9 => b"not ready\0",
        10 => b"invalid ticket\0",
        11 => b"helper process lost\0",
        12 => b"helper process could not be started\0",
        13 => b"helper process protocol error\0",
        14 => b"stale state_version: result not applied\0",
        15 => b"allocator locked: ekt_set_allocator must come first, once\0",
        16 => b"not supported by this build\0",
        17 => b"npc ids not strictly increasing\0",
        18 => b"tick does not advance\0",
        19 => b"bad snapshot\0",
        20 => b"bad row (EKT_THINK_STRICT): nothing decided\0",
        _ => b"unknown status\0",
    };
    s.as_ptr().cast()
}

/// The longest prefix of the UTF-8 `bytes` that has at most `max` bytes and
/// ends on a character boundary: a truncated copy never ends in half a
/// character.
fn utf8_fit(bytes: &[u8], max: usize) -> usize {
    if bytes.len() <= max {
        return bytes.len();
    }
    let mut n = max;
    // `bytes[n]` is the first byte left out; a continuation byte there means
    // the character it belongs to started inside the copy.
    while n > 0 && bytes[n] & 0xC0 == 0x80 {
        n -= 1;
    }
    n
}

/// Copy the calling thread's last error message into `buf` (NUL-terminated,
/// truncated to at most `buf_len - 1` bytes, never inside a character).
/// Returns the full message length in bytes excluding the NUL, so a caller
/// can retry with a larger buffer. `buf` may be NULL when `buf_len == 0`.
/// The message is UTF-8. Every ekt call that returns
/// a `EktStatus` replaces it (a successful call clears it to ""), so read it
/// right after the failing call, on the same thread. 0 means no message.
///
/// # Safety
/// `buf` must be NULL or valid for writes of `buf_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn ekt_last_error_message(buf: *mut c_char, buf_len: usize) -> usize {
    catch_unwind(|| {
        let copy = |bytes: &[u8]| {
            if !buf.is_null() && buf_len > 0 {
                let n = utf8_fit(bytes, buf_len - 1);
                // SAFETY: `buf` is non-null and valid for `buf_len` bytes by
                // contract; we write `n + 1 <= buf_len` bytes, and `bytes` is
                // the library's own storage so the ranges cannot overlap.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
                    buf.add(n).write(0);
                }
            }
            bytes.len()
        };
        if let Some(s) = LAST_ERROR_STATIC.with(Cell::get) {
            return copy(s.as_bytes());
        }
        let short = LAST_ERROR_SHORT.with(|m| {
            let m = m.borrow();
            (!m.long).then(|| copy(m.as_str().as_bytes()))
        });
        short.unwrap_or_else(|| LAST_ERROR.with(|e| copy(e.borrow().as_bytes())))
    })
    .unwrap_or(0)
}

/// Fill `out` with the default ring configuration.
///
/// # Safety
/// `out` must be NULL or valid for a write of `EktRingConfig`.
#[no_mangle]
pub unsafe extern "C" fn ekt_ring_config_default(out: *mut EktRingConfig) -> EktStatus {
    guard(|| {
        let d = RingConfig::default();
        let c = EktRingConfig {
            reserved_tail: Default::default(),
            frames_in_flight: d.frames_in_flight,
            max_dispatches: d.max_dispatches,
            arena_bytes: d.arena_bytes,
            upload_bytes: d.upload_bytes,
            readback_bytes: d.readback_bytes,
        };
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out, c) }
    })
}

/// `EktRingConfig::reserved_tail` must be 0.
fn ring_tail_ok(c: &EktRingConfig) -> Result<(), EktStatus> {
    if c.reserved_tail != [0; 4] {
        return Err(fail(EktStatus::InvalidArgument, "reserved_tail must be 0"));
    }
    Ok(())
}

/// Write the default `EktEngineOptions` (no GPU timing, the device's binding
/// limit, reserved words 0) to `*out`.
///
/// # Safety
/// `out` must be valid for a write (NULL rejected).
#[no_mangle]
pub unsafe extern "C" fn ekt_engine_options_default(out: *mut EktEngineOptions) -> EktStatus {
    // SAFETY: forwarded caller contract.
    guard(|| unsafe { write_out(out, EktEngineOptions::default()) })
}

/// Create a headless GPU engine. All GPU memory (the fixed ring) is allocated
/// here. `config` may be NULL for the `ekt_ring_config_default` ring and
/// `options` NULL for `ekt_engine_options_default`. With `gpu_timing` set, the
/// device is created with timestamp queries when the adapter has them;
/// otherwise timing is off. On success `*out` receives the handle; on failure
/// `*out` is set to NULL.
///
/// # Safety
/// `config` and `options` must be NULL or point to valid structs; `out` must
/// be valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_engine_create(
    config: *const EktRingConfig,
    options: *const EktEngineOptions,
    out: *mut *mut EktEngine,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (config, options, out);
        if !out.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out.write(ptr::null_mut()) };
        }
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: `out` is non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let cfg = if config.is_null() {
            RingConfig::default()
        } else {
            // SAFETY: non-null and points to a valid config by contract.
            let c = unsafe { &*config };
            ring_tail_ok(c)?;
            RingConfig {
                frames_in_flight: c.frames_in_flight,
                arena_bytes: c.arena_bytes,
                upload_bytes: c.upload_bytes,
                readback_bytes: c.readback_bytes,
                max_dispatches: c.max_dispatches,
            }
        };
        let o = if options.is_null() {
            EktEngineOptions::default()
        } else {
            // SAFETY: non-null and points to valid options by contract.
            unsafe { *options }
        };
        if o.reserved != 0 || o.reserved_tail != [0; 4] {
            return Err(fail(EktStatus::InvalidArgument, "reserved must be 0"));
        }
        let timing = o.gpu_timing != 0;
        let ctx = GpuContext::new_headless(&ContextOptions {
            timestamp_queries: timing,
            ..ContextOptions::default()
        })
        .map_err(map_err)?;
        let engine = GpuEngine::new_with(
            ctx,
            cfg,
            EngineOptions {
                gpu_timing: timing,
                max_binding_bytes: (o.max_binding_bytes != 0).then_some(o.max_binding_bytes),
            },
        )
        .map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktEngine { inner: engine }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    });
}

/// Destroy an engine. NULL is a no-op.
///
/// # Safety
/// `engine` must be NULL or a live handle from `ekt_engine_create` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn ekt_engine_destroy(engine: *mut EktEngine) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the pointer came from `Box::into_raw` in `ekt_engine_create`
        // and ownership is transferred back exactly once by contract.
        drop(unsafe { Box::from_raw(engine) });
    }));
}

/// Number of GPU buffers the engine has ever created. It is fixed after
/// `ekt_engine_create`; it never grows while running plans.
///
/// # Safety
/// `engine` must be a live handle; `out` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_engine_buffer_creations(
    engine: *const EktEngine,
    out: *mut u64,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, out);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL is rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out, e.inner.buffer_creations()) }
    });
}

/// Create an empty graph.
///
/// # Safety
/// `out` must be valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_graph_create(out: *mut *mut EktGraph) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = out;
        if !out.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out.write(ptr::null_mut()) };
        }
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        let h = Box::into_raw(Box::new(EktGraph {
            inner: Graph::new(),
        }));
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out, h) }.inspect_err(|_| {
            // SAFETY: `h` was just produced by Box::into_raw and never shared.
            drop(unsafe { Box::from_raw(h) });
        })
    });
}

/// Destroy a graph. NULL is a no-op.
///
/// # Safety
/// `graph` must be NULL or a live handle from `ekt_graph_create` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn ekt_graph_destroy(graph: *mut EktGraph) {
    if graph.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(graph) });
    }));
}

/// Declare an input of the given shape (`rank` in 1..=4). Writes the value id
/// to `*out_value`.
///
/// # Safety
/// `graph` must be a live handle, `dims` valid for `rank` reads, `out_value`
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_graph_input(
    graph: *mut EktGraph,
    dims: *const u32,
    rank: usize,
    out_value: *mut u32,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (graph, dims, rank, out_value);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "graph is NULL"))?;
        if dims.is_null() {
            return Err(fail(EktStatus::NullPointer, "dims is NULL"));
        }
        if rank == 0 || rank > MAX_RANK {
            return Err(fail(EktStatus::ShapeMismatch, "rank must be in 1..=4"));
        }
        // SAFETY: `dims` is non-null and valid for `rank` (<= 4) u32 reads by contract.
        let dims = unsafe { aligned_slice(dims, rank, "dims")? };
        let shape = Shape::new(dims).map_err(map_err)?;
        let v = g.inner.input(shape).map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_value, v.0) }
    });
}

/// Append `op(a, b)` and write the result value id to `*out_value`.
/// `op` is a `EktOp` passed as an integer so that out-of-range values from C
/// are rejected instead of being undefined behaviour.
///
/// # Safety
/// `graph` must be a live handle and `out_value` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_graph_op(
    graph: *mut EktGraph,
    op: u32,
    a: u32,
    b: u32,
    out_value: *mut u32,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (graph, op, a, b, out_value);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "graph is NULL"))?;
        let (a, b) = (ValueId(a), ValueId(b));
        let v = match op {
            x if x == EktOp::Add as u32 => g.inner.add(a, b),
            x if x == EktOp::Mul as u32 => g.inner.mul(a, b),
            x if x == EktOp::Matmul as u32 => g.inner.matmul(a, b),
            x if core_op(x).is_some() => {
                return Err(fail(
                    EktStatus::InvalidArgument,
                    "op takes one operand: use ekt_graph_unary",
                ))
            }
            _ => return Err(fail(EktStatus::InvalidArgument, "unknown op code")),
        }
        .map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_value, v.0) }
    });
}

/// Append the one-operand op `op(a)` (`EKT_OP_RELU`, `EKT_OP_SOFTMAX`,
/// `EKT_OP_SUM_LAST`, `EKT_OP_MAX_LAST`, `EKT_OP_SUM_ALL`, `EKT_OP_MAX_ALL`)
/// and write the result value id to `*out_value`. Two-operand codes and
/// unknown codes return `EKT_STATUS_INVALID_ARGUMENT`.
///
/// # Safety
/// `graph` must be a live handle and `out_value` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_graph_unary(
    graph: *mut EktGraph,
    op: u32,
    a: u32,
    out_value: *mut u32,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (graph, op, a, out_value);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "graph is NULL"))?;
        let op = core_op(op).ok_or_else(|| fail(EktStatus::InvalidArgument, "unknown op code"))?;
        if !op.is_unary() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "op takes two operands: use ekt_graph_op",
            ));
        }
        let v = g.inner.unary(op, ValueId(a)).map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_value, v.0) }
    });
}

/// Mark a value as an output (outputs are bound in marking order).
///
/// # Safety
/// `graph` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_graph_mark_output(graph: *mut EktGraph, value: u32) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (graph, value);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "graph is NULL"))?;
        g.inner.mark_output(ValueId(value)).map_err(map_err)
    });
}

/// Compile `graph` (tiled matmul) into a plan, the same rule as
/// `ekt_remote_plan_create`:
/// * `slice` NULL and `cap_ns` 0: one dispatch per op (fastest whole-frame
///   runs with `ekt_plan_run` / `ekt_plan_submit`);
/// * `slice` set and `cap_ns` 0: every op cut into small dispatches (see
///   `EktSliceOptions`) under the default per-dispatch cap
///   `EKT_DEFAULT_DISPATCH_CAP_NS`, so `ekt_engine_tick` can spread it over
///   frames;
/// * `cap_ns` > 0: no single dispatch is *estimated* to run longer than
///   `cap_ns` of GPU time, also applying the work caps of `slice` if set.
///
/// Element-wise ops are chunked; matmuls are split by rows, then columns,
/// then K (partial sums accumulated in the output); a tiled matmul whose
/// smallest block cannot fit uses the naive kernel. Every plan works with
/// every execution path (`ekt_plan_run`, `ekt_plan_submit`,
/// `ekt_plan_submit_budgeted`). Results are bit-identical to the one-dispatch
/// plan unless a matmul is split along K (then equal to rounding).
///
/// Estimates use the engine's conservative cost model at creation time.
/// This bounds estimates, it does not preempt the GPU (see the crate notes
/// on the dispatch cap). Errors: `EKT_STATUS_INVALID_ARGUMENT` if `cap_ns`
/// is above `EKT_MAX_DISPATCH_CAP_NS`; `EKT_STATUS_CAPACITY_EXCEEDED` if an
/// op cannot be split under the cap (or would need more than
/// `max_dispatches` dispatches).
///
/// # Safety
/// `engine` and `graph` must be live handles; `slice` NULL or valid; `out`
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_plan_create(
    engine: *const EktEngine,
    graph: *const EktGraph,
    slice: *const EktSliceOptions,
    cap_ns: u64,
    out: *mut *mut EktPlan,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, graph, slice, cap_ns, out);
        if !out.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out.write(ptr::null_mut()) };
        }
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null, writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let g = unsafe { graph.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "graph is NULL"))?;
        // SAFETY: forwarded caller contract.
        let so = unsafe { slice_options(slice) }?;
        let plan = match (so, cap_ns) {
            (None, 0) => e.inner.prepare(&g.inner),
            (Some(so), 0) => e.inner.prepare_sliced(&g.inner, PlanOptions::default(), so),
            (so, cap) => e.inner.prepare_capped(
                &g.inner,
                PlanOptions::default(),
                so,
                Duration::from_nanos(cap),
            ),
        }
        .map_err(map_err)?;
        let h = Box::into_raw(Box::new(EktPlan { inner: plan }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    });
}

/// Fill `out` with the default slice options (65536 elements per
/// element-wise dispatch, 2^20 multiply-adds per matmul dispatch).
///
/// # Safety
/// `out` must be NULL or valid for a write of `EktSliceOptions`.
#[no_mangle]
pub unsafe extern "C" fn ekt_slice_options_default(out: *mut EktSliceOptions) -> EktStatus {
    guard(|| {
        let d = SliceOptions::default();
        let s = EktSliceOptions {
            reserved_tail: Default::default(),
            max_elementwise_elems: d.max_elementwise_elems,
            reserved: 0,
            max_matmul_macs: d.max_matmul_macs,
        };
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out, s) }
    })
}

/// `EktSliceOptions` -> `SliceOptions` (`None` for NULL).
///
/// # Safety
/// `slice` must be NULL or valid for a read.
unsafe fn slice_options(slice: *const EktSliceOptions) -> Result<Option<SliceOptions>, EktStatus> {
    if slice.is_null() {
        return Ok(None);
    }
    // SAFETY: non-null and valid by contract.
    let c = unsafe { *slice };
    if c.reserved != 0 || c.reserved_tail != [0; 4] {
        return Err(fail(EktStatus::InvalidArgument, "reserved must be 0"));
    }
    Ok(Some(SliceOptions {
        max_elementwise_elems: c.max_elementwise_elems,
        max_matmul_macs: c.max_matmul_macs,
    }))
}

/// Set `*out_within` to 1 if every dispatch of `plan` is still estimated to
/// fit the cap it was created under (always 1 for uncapped plans), else 0:
/// after the watchdog saw an overrun, re-create the plan outside the frame
/// loop to get finer dispatches. Does not allocate.
///
/// # Safety
/// `engine` and `plan` must be live handles; `out_within` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_plan_within_cap(
    engine: *const EktEngine,
    plan: *const EktPlan,
    out_within: *mut u32,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, out_within);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "plan is NULL"))?;
        let v = u32::from(e.inner.plan_within_cap(&p.inner));
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_within, v) }
    });
}

/// Dispatch-cap watchdog counters: dispatches of capped plans whose measured
/// (attributed) GPU time exceeded their plan's cap, and the longest such
/// dispatch time seen (`EKT_NO_GPU_TIME` if none was measured). Covers tick
/// slices and timed frames of capped plans; needs GPU timing. Either output
/// may be NULL. Does not allocate.
///
/// # Safety
/// `engine` must be a live handle; outputs NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_engine_cap_stats(
    engine: *const EktEngine,
    out_overruns: *mut u64,
    out_worst_dispatch_ns: *mut u64,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, out_overruns, out_worst_dispatch_ns);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        if !out_overruns.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_overruns.write(e.inner.cap_overruns()) };
        }
        if !out_worst_dispatch_ns.is_null() {
            // SAFETY: as above.
            unsafe { out_worst_dispatch_ns.write(ns_or_none(e.inner.worst_dispatch_ns())) };
        }
        Ok(())
    });
}

fn ns_or_none(ns: Option<f64>) -> u64 {
    ns.map_or(EKT_NO_GPU_TIME, |ns| ns.max(0.0).round() as u64)
}

/// Destroy a plan. NULL is a no-op.
///
/// # Safety
/// `plan` must be NULL or a live handle from `ekt_plan_create` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn ekt_plan_destroy(plan: *mut EktPlan) {
    if plan.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(plan) });
    }));
}

fn byte_range(ptr: usize, len: usize) -> Result<(usize, usize), EktStatus> {
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| fail(EktStatus::InvalidArgument, "tensor view too large"))?;
    let end = ptr.checked_add(bytes).ok_or_else(|| {
        fail(
            EktStatus::InvalidArgument,
            "tensor view wraps address space",
        )
    })?;
    Ok((ptr, end))
}

fn overlaps(a: (usize, usize), b: (usize, usize)) -> bool {
    a.0 < b.1 && b.0 < a.1
}

/// Upload `inputs`, run the plan on the GPU and read results into `outputs`.
/// Inputs/outputs are bound positionally to the graph's inputs / marked
/// outputs and each `len` must equal the value's element count. Output views
/// must not overlap each other or any input view. At most `EKT_MAX_BINDINGS`
/// of each. Performs no heap allocation and creates no GPU resources.
/// Returns `EKT_STATUS_BUSY` (nothing run) if the ring slot it needs is owned
/// by an unread async ticket from `ekt_plan_submit`.
///
/// # Safety
/// `engine`/`plan` must be live handles. `inputs` must be valid for
/// `n_inputs` reads and `outputs` for `n_outputs` reads (either may be NULL
/// when its count is 0). Every view's `data` must be valid for `len` floats
/// (reads for inputs, writes for outputs), suitably aligned, and not mutated
/// by other threads during the call.
#[no_mangle]
pub unsafe extern "C" fn ekt_plan_run(
    engine: *mut EktEngine,
    plan: *const EktPlan,
    inputs: *const EktTensorView,
    n_inputs: usize,
    outputs: *const EktTensorViewMut,
    n_outputs: usize,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, inputs, n_inputs, outputs, n_outputs);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "plan is NULL"))?;
        if n_inputs > EKT_MAX_BINDINGS || n_outputs > EKT_MAX_BINDINGS {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "more than EKT_MAX_BINDINGS views",
            ));
        }
        if (n_inputs > 0 && inputs.is_null()) || (n_outputs > 0 && outputs.is_null()) {
            return Err(fail(EktStatus::NullPointer, "view array is NULL"));
        }
        let in_views: &[EktTensorView] = if n_inputs == 0 {
            &[]
        } else {
            // SAFETY: non-null and valid for `n_inputs` (<= 16) reads by contract.
            unsafe { aligned_slice(inputs, n_inputs, "inputs")? }
        };
        let out_views: &[EktTensorViewMut] = if n_outputs == 0 {
            &[]
        } else {
            // SAFETY: non-null and valid for `n_outputs` (<= 16) reads by contract.
            unsafe { aligned_slice(outputs, n_outputs, "outputs")? }
        };

        // Validate pointers and aliasing before creating any Rust references.
        let mut in_ranges = [(0usize, 0usize); EKT_MAX_BINDINGS];
        for (i, v) in in_views.iter().enumerate() {
            if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
                return Err(fail(
                    EktStatus::InvalidArgument,
                    "input view NULL or misaligned",
                ));
            }
            in_ranges[i] = byte_range(v.data as usize, v.len)?;
        }
        let mut out_ranges = [(0usize, 0usize); EKT_MAX_BINDINGS];
        for (i, v) in out_views.iter().enumerate() {
            if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
                return Err(fail(
                    EktStatus::InvalidArgument,
                    "output view NULL or misaligned",
                ));
            }
            let r = byte_range(v.data as usize, v.len)?;
            let clash = in_ranges[..in_views.len()].iter().any(|&q| overlaps(r, q))
                || out_ranges[..i].iter().any(|&q| overlaps(r, q));
            if clash {
                return Err(fail(
                    EktStatus::InvalidArgument,
                    "output view overlaps another view",
                ));
            }
            out_ranges[i] = r;
        }

        let mut ins: [&[f32]; EKT_MAX_BINDINGS] = [&[]; EKT_MAX_BINDINGS];
        for (slot, v) in ins.iter_mut().zip(in_views) {
            if v.len > 0 {
                // SAFETY: non-null, aligned, valid for `len` reads and not
                // mutated during the call (caller contract); the byte length
                // was checked to be <= isize::MAX.
                *slot = unsafe { aligned_slice(v.data, v.len, "v.data")? };
            }
        }
        let mut outs: [&mut [f32]; EKT_MAX_BINDINGS] = std::array::from_fn(|_| &mut [][..]);
        for (slot, v) in outs.iter_mut().zip(out_views) {
            if v.len > 0 {
                // SAFETY: non-null, aligned, valid for `len` writes (caller
                // contract); checked above not to overlap any input or other
                // output view, so this `&mut` is unique.
                *slot = unsafe { aligned_slice_mut(v.data, v.len, "v.data")? };
            }
        }
        e.inner
            .run(&p.inner, &ins[..n_inputs], &mut outs[..n_outputs])
            .map_err(map_err)
    });
}

// ------------------------------------------------------------------ async

/// Validate a C input view array and borrow it as Rust slices (no allocation).
///
/// # Safety
/// Same contract as the `inputs`/`n_inputs` arguments of `ekt_plan_run`; the
/// returned slices must not outlive the call that received the views.
unsafe fn bind_inputs<'a>(
    inputs: *const EktTensorView,
    n_inputs: usize,
) -> Result<[&'a [f32]; EKT_MAX_BINDINGS], EktStatus> {
    if n_inputs > EKT_MAX_BINDINGS {
        return Err(fail(
            EktStatus::CapacityExceeded,
            "more than EKT_MAX_BINDINGS views",
        ));
    }
    if n_inputs > 0 && inputs.is_null() {
        return Err(fail(EktStatus::NullPointer, "view array is NULL"));
    }
    let views: &[EktTensorView] = if n_inputs == 0 {
        &[]
    } else {
        // SAFETY: non-null and valid for `n_inputs` (<= 16) reads by contract.
        unsafe { aligned_slice(inputs, n_inputs, "inputs")? }
    };
    for v in views {
        if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "input view NULL or misaligned",
            ));
        }
        byte_range(v.data as usize, v.len)?;
    }
    let mut ins: [&[f32]; EKT_MAX_BINDINGS] = [&[]; EKT_MAX_BINDINGS];
    for (slot, v) in ins.iter_mut().zip(views) {
        if v.len > 0 {
            // SAFETY: non-null, aligned, valid for `len` reads and not mutated
            // during the call (caller contract); byte length <= isize::MAX.
            *slot = unsafe { aligned_slice(v.data, v.len, "v.data")? };
        }
    }
    Ok(ins)
}

/// Validate a C output view array (no overlaps) and borrow it mutably.
///
/// # Safety
/// Same contract as the `outputs`/`n_outputs` arguments of `ekt_plan_run`.
unsafe fn bind_outputs<'a>(
    outputs: *const EktTensorViewMut,
    n_outputs: usize,
) -> Result<[&'a mut [f32]; EKT_MAX_BINDINGS], EktStatus> {
    if n_outputs > EKT_MAX_BINDINGS {
        return Err(fail(
            EktStatus::CapacityExceeded,
            "more than EKT_MAX_BINDINGS views",
        ));
    }
    if n_outputs > 0 && outputs.is_null() {
        return Err(fail(EktStatus::NullPointer, "view array is NULL"));
    }
    let views: &[EktTensorViewMut] = if n_outputs == 0 {
        &[]
    } else {
        // SAFETY: non-null and valid for `n_outputs` (<= 16) reads by contract.
        unsafe { aligned_slice(outputs, n_outputs, "outputs")? }
    };
    let mut ranges = [(0usize, 0usize); EKT_MAX_BINDINGS];
    for (i, v) in views.iter().enumerate() {
        if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "output view NULL or misaligned",
            ));
        }
        let r = byte_range(v.data as usize, v.len)?;
        if ranges[..i].iter().any(|&q| overlaps(r, q)) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "output view overlaps another view",
            ));
        }
        ranges[i] = r;
    }
    let mut outs: [&mut [f32]; EKT_MAX_BINDINGS] = std::array::from_fn(|_| &mut [][..]);
    for (slot, v) in outs.iter_mut().zip(views) {
        if v.len > 0 {
            // SAFETY: non-null, aligned, valid for `len` writes (caller
            // contract) and checked not to overlap any other output view.
            *slot = unsafe { aligned_slice_mut(v.data, v.len, "v.data")? };
        }
    }
    Ok(outs)
}

/// Submit one frame without waiting for any earlier frame. Inputs are copied
/// into the GPU ring before this returns, so the caller may reuse them
/// immediately. On success `*out_ticket` identifies the frame; on any failure
/// it is zeroed (an all-zero ticket is never valid).
///
/// Returns `EKT_STATUS_BUSY` without submitting when the next ring slot is
/// still owned by an unread ticket (with the default 2-slot ring: when two
/// frames are already outstanding), or by a released ticket whose GPU work has
/// not finished. Performs no heap allocation for the ticket and creates no
/// GPU resources. Not thread-safe: serialise all calls on one engine.
///
/// # Safety
/// `engine`/`plan` must be live handles; `inputs` must be valid for `n_inputs`
/// reads (NULL allowed when 0) and each view's `data` valid for `len` float
/// reads; `out_ticket` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_plan_submit(
    engine: *mut EktEngine,
    plan: *const EktPlan,
    inputs: *const EktTensorView,
    n_inputs: usize,
    out_ticket: *mut EktTicket,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, inputs, n_inputs, out_ticket);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out_ticket.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_ticket is NULL"));
        }
        // SAFETY: non-null, writable by contract.
        unsafe { out_ticket.write(EktTicket::default()) };
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "plan is NULL"))?;
        // SAFETY: forwarded caller contract.
        let ins = unsafe { bind_inputs(inputs, n_inputs) }?;
        let t = e
            .inner
            .submit_async(&p.inner, &ins[..n_inputs])
            .map_err(map_err)?;
        let ticket = EktTicket {
            engine_id: t.engine_id,
            generation: t.generation,
            slot: t.slot,
            reserved: 0,
        };
        // SAFETY: as above.
        unsafe { out_ticket.write(ticket) };
        Ok(())
    });
}

/// Non-blocking check: `*out_ready` is set to 1 if the frame's results can be
/// read now, 0 otherwise. Drives the device with a non-blocking poll.
/// Not thread-safe: serialise all calls on one engine.
///
/// # Safety
/// `engine` must be a live handle; `out_ready` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_ticket_poll(
    engine: *mut EktEngine,
    ticket: EktTicket,
    out_ready: *mut u32,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, ticket, out_ready);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out_ready.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_ready is NULL"));
        }
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        let ready = e.inner.poll_async(ticket_in(ticket)?).map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_ready, u32::from(ready)) }
    });
}

/// Block until the frame is readable or `timeout_ns` nanoseconds pass
/// (`EKT_WAIT_INFINITE` = no limit). `*out_ready` is 1 if ready, 0 on
/// timeout (a timeout is not an error). `out_ready` may be NULL.
/// Not thread-safe: serialise all calls on one engine.
///
/// # Safety
/// `engine` must be a live handle; `out_ready` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_ticket_wait(
    engine: *mut EktEngine,
    ticket: EktTicket,
    timeout_ns: u64,
    out_ready: *mut u32,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, ticket, timeout_ns, out_ready);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        let timeout = (timeout_ns != EKT_WAIT_INFINITE).then(|| Duration::from_nanos(timeout_ns));
        let ready = e
            .inner
            .wait_async(ticket_in(ticket)?, timeout)
            .map_err(map_err)?;
        if !out_ready.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_ready.write(u32::from(ready)) };
        }
        Ok(())
    });
}

/// Copy a finished frame's outputs into `outputs` and free its ring slot.
/// Outputs are bound positionally like `ekt_plan_run` and must not overlap
/// each other; `plan` must be the plan the frame was submitted with.
///
/// Returns `EKT_STATUS_NOT_READY` if the GPU has not finished (ticket stays
/// valid), a shape/argument error if the views are wrong (ticket stays
/// valid), and `EKT_STATUS_INVALID_TICKET` for a stale, foreign, released or
/// already-read ticket. On success the ticket is consumed.
/// Performs no heap allocation. Not thread-safe: serialise all calls on one
/// engine.
///
/// # Safety
/// `engine`/`plan` must be live handles; `outputs` valid for `n_outputs`
/// reads (NULL allowed when 0) and each view's `data` valid for `len` float
/// writes.
#[no_mangle]
pub unsafe extern "C" fn ekt_ticket_read(
    engine: *mut EktEngine,
    plan: *const EktPlan,
    ticket: EktTicket,
    outputs: *const EktTensorViewMut,
    n_outputs: usize,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, ticket, outputs, n_outputs);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "plan is NULL"))?;
        // SAFETY: forwarded caller contract.
        let mut outs = unsafe { bind_outputs(outputs, n_outputs) }?;
        e.inner
            .read_async(&p.inner, ticket_in(ticket)?, &mut outs[..n_outputs])
            .map_err(map_err)
    });
}

/// Discard a frame without reading it. Its ring slot is reused once the GPU
/// has finished it. The ticket is consumed. Not thread-safe: serialise all
/// calls on one engine.
///
/// # Safety
/// `engine` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_ticket_release(
    engine: *mut EktEngine,
    ticket: EktTicket,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, ticket);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        e.inner.release_async(ticket_in(ticket)?).map_err(map_err)
    });
}

// --------------------------------------------------------------- budgeted

/// Start a budgeted job: inputs are copied into a ring slot now (the caller
/// may reuse them immediately), but no compute is submitted until
/// `ekt_engine_tick`. `*out_ticket` is a normal async ticket: poll/wait
/// report 0 and read returns `EKT_STATUS_NOT_READY` until the GPU has run
/// every dispatch; then read it with `ekt_ticket_read` (or release it).
/// The job's ring slot stays reserved until then: other frames use the
/// remaining slots and get `EKT_STATUS_BUSY` only if none is usable.
/// Returns `EKT_STATUS_BUSY` (nothing submitted, ticket zeroed) if no slot
/// is free. Not thread-safe: serialise all calls on one engine.
///
/// # Safety
/// Same as `ekt_plan_submit`.
#[no_mangle]
pub unsafe extern "C" fn ekt_plan_submit_budgeted(
    engine: *mut EktEngine,
    plan: *const EktPlan,
    inputs: *const EktTensorView,
    n_inputs: usize,
    out_ticket: *mut EktTicket,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, inputs, n_inputs, out_ticket);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out_ticket.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_ticket is NULL"));
        }
        // SAFETY: non-null, writable by contract.
        unsafe { out_ticket.write(EktTicket::default()) };
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "plan is NULL"))?;
        // SAFETY: forwarded caller contract.
        let ins = unsafe { bind_inputs(inputs, n_inputs) }?;
        let t = e
            .inner
            .submit_budgeted(&p.inner, &ins[..n_inputs])
            .map_err(map_err)?;
        let ticket = EktTicket {
            engine_id: t.engine_id,
            generation: t.generation,
            slot: t.slot,
            reserved: 0,
        };
        // SAFETY: as above.
        unsafe { out_ticket.write(ticket) };
        Ok(())
    });
}

/// Call once per game frame. Never blocks on the GPU. If the previous slice
/// is still running, only polls (`waiting_for_gpu = 1`). Otherwise submits
/// the oldest budgeted job's next dispatches, as many as the cost model
/// estimates fit in `budget_ns` of GPU time (at least one, since a dispatch
/// cannot be split), as one compute pass. With no job pending it does
/// nothing. `out_report` may be NULL. Creates no GPU resources. Not
/// thread-safe: serialise all calls on one engine.
///
/// # Safety
/// `engine` must be a live handle; `out_report` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_engine_tick(
    engine: *mut EktEngine,
    budget_ns: u64,
    out_report: *mut EktTickReport,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, budget_ns, out_report);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if !out_report.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_report.write(EktTickReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        let r = e
            .inner
            .tick(Duration::from_nanos(budget_ns))
            .map_err(map_err)?;
        if !out_report.is_null() {
            let rep = EktTickReport {
                reserved_tail: Default::default(),
                dispatches: r.dispatches,
                waiting_for_gpu: u32::from(r.waiting_for_gpu),
                finished_submitting: u32::from(r.finished_submitting),
                jobs_pending: r.jobs_pending,
                previous_slice_dispatches: r.previous_slice_dispatches,
                reserved: 0,
                estimated_gpu_ns: r.estimated_gpu_ns.max(0.0).round() as u64,
                previous_slice_gpu_ns: ns_or_none(r.previous_slice_gpu_ns),
                previous_slice_max_dispatch_ns: ns_or_none(r.previous_slice_max_dispatch_ns),
                cap_overruns: r.cap_overruns,
                worst_dispatch_ns: ns_or_none(r.worst_dispatch_ns),
            };
            // SAFETY: as above.
            unsafe { out_report.write(rep) };
        }
        Ok(())
    });
}

const _: () = assert!(DEFAULT_TICK_BUDGET.as_nanos() == EKT_DEFAULT_TICK_BUDGET_NS as u128);
const _: () = assert!(DEFAULT_DISPATCH_CAP.as_nanos() == EKT_DEFAULT_DISPATCH_CAP_NS as u128);
const _: () = assert!(MAX_DISPATCH_CAP.as_nanos() == EKT_MAX_DISPATCH_CAP_NS as u128);

// ------------------------------------------------------------------- brain

/// Load and validate a brain from memory (`len` bytes at `bytes`) and write the
/// opaque handle to `*out`. On failure `*out` is set to NULL. The bytes are a
/// readable utility text brain, or a binary `UAEBRN01` brain (for example from
/// an offline job). Files on disk go through `ekt_brain_load_file`, which only
/// accepts the text form.
///
/// # Safety
/// `bytes` must be valid for `len` byte reads (NULL rejected); `out` must be
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_load(
    bytes: *const u8,
    len: usize,
    out: *mut *mut EktBrain,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: `out` is non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if bytes.is_null() {
            return Err(fail(EktStatus::NullPointer, "bytes is NULL"));
        }
        if len > isize::MAX as usize {
            return Err(fail(EktStatus::InvalidArgument, "brain buffer too large"));
        }
        // SAFETY: `bytes` is non-null and valid for `len` reads by contract.
        let slice = unsafe { aligned_slice(bytes, len, "bytes")? };
        let brain = if slice.starts_with(&ekit_core::brain::BRAIN_MAGIC.to_le_bytes()) {
            Brain::from_bytes(slice).map_err(map_err)?
        } else {
            let text = std::str::from_utf8(slice).map_err(|_| {
                fail(
                    EktStatus::InvalidArgument,
                    "brain buffer is neither UAEBRN01 binary nor valid UTF-8 text",
                )
            })?;
            Brain::from_text(text).map_err(map_err)?
        };
        let handle = Box::into_raw(Box::new(EktBrain { inner: brain }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Debug builds only: the addresses of the brain and adapter handles that
/// live hot-swap slots lend out through `ekt_slots_live`. Destroying one is a
/// caller bug (the slots own them); the destroy calls refuse it here
/// instead of freeing memory they do not own.
#[cfg(debug_assertions)]
static BORROWED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());

/// Record (`lend = true`) or forget the handles of one slots object.
#[cfg(debug_assertions)]
fn track_borrowed(addrs: [usize; 4], lend: bool) {
    let mut b = BORROWED.lock().unwrap_or_else(|e| e.into_inner());
    if lend {
        b.extend(addrs);
    } else {
        b.retain(|a| !addrs.contains(a));
    }
}

/// Whether `addr` is a handle lent by `ekt_slots_live` (always `false` in
/// a release build, which does not track them). Sets the last error if so.
fn refuse_borrowed(addr: usize, what: &str) -> bool {
    #[cfg(debug_assertions)]
    {
        let b = BORROWED.lock().unwrap_or_else(|e| e.into_inner());
        if b.contains(&addr) {
            set_last_error(&format!(
                "{what} is borrowed from ekt_slots_live and owned by the slots: \
                 not destroyed (destroy the slots instead)"
            ));
            return true;
        }
    }
    let _ = (addr, what);
    false
}

/// Destroy a brain handle. NULL is a no-op. Never pass a handle from
/// `ekt_slots_live` (experimental): it is borrowed (a debug build refuses
/// it and sets the last error).
///
/// # Safety
/// `brain` must be NULL or a live handle from `ekt_brain_load` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_destroy(brain: *mut EktBrain) {
    if brain.is_null() || refuse_borrowed(brain as usize, "brain") {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw in `ekt_brain_load` and
        // ownership is transferred back once by contract.
        drop(unsafe { Box::from_raw(brain) });
    }));
}

/// Query a brain's dimensions and supervisor settings. Any output pointer may
/// be NULL if the caller does not need that field.
///
/// # Safety
/// `brain` must be a live handle; any non-NULL output pointer must be valid
/// for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_info(
    brain: *const EktBrain,
    out_feature_count: *mut u32,
    out_action_count: *mut u32,
    out_style_count: *mut u32,
    out_safe_action_id: *mut u32,
    out_confidence_threshold: *mut f32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if !out_feature_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_feature_count.write(b.inner.feature_count()) };
        }
        if !out_action_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_action_count.write(b.inner.action_count()) };
        }
        if !out_style_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_style_count.write(b.inner.style_count()) };
        }
        if !out_safe_action_id.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_safe_action_id.write(b.inner.safe_action_id()) };
        }
        if !out_confidence_threshold.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_confidence_threshold.write(b.inner.confidence_threshold()) };
        }
        Ok(())
    })
}

/// Compute the maximum NPC batch size (`batch_rows`) that fits inside `ring`
/// (or the `ekt_ring_config_default` ring when `ring` is NULL) without resizing the ring.
/// Writes the result to `*out_max_batch`.
///
/// # Safety
/// `brain` must be a live handle; `ring` NULL or valid for a read;
/// `out_max_batch` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_max_batch(
    brain: *const EktBrain,
    ring: *const EktRingConfig,
    out_max_batch: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_max_batch.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_max_batch is NULL"));
        }
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let cfg = if ring.is_null() {
            RingConfig::default()
        } else {
            // SAFETY: non-null and valid by contract.
            let c = unsafe { &*ring };
            ring_tail_ok(c)?;
            RingConfig {
                frames_in_flight: c.frames_in_flight,
                arena_bytes: c.arena_bytes,
                upload_bytes: c.upload_bytes,
                readback_bytes: c.readback_bytes,
                max_dispatches: c.max_dispatches,
            }
        };
        let mb = b.inner.max_batch(&cfg);
        // SAFETY: non-null and writable by contract.
        unsafe { out_max_batch.write(mb) };
        Ok(())
    })
}

/// Build the batched compute graph for `batch_rows` NPC rows (`>= 1`) and write
/// the new `EktGraph` handle to `*out_graph` (destroy with `ekt_graph_destroy`).
/// The resulting graph can be compiled with `ekt_plan_create` or
/// `ekt_remote_plan_create`.
///
/// # Safety
/// `brain` must be a live handle; `out_graph` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_build_graph(
    brain: *const EktBrain,
    batch_rows: u32,
    out_graph: *mut *mut EktGraph,
) -> EktStatus {
    guard(|| {
        if out_graph.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_graph is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out_graph.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let g = b.inner.build_graph(batch_rows).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktGraph { inner: g }));
        // SAFETY: as above.
        unsafe { out_graph.write(handle) };
        Ok(())
    })
}

/// Populate `out_views` with `[features, mask, W_0, b_0, ..., W_{L-1}, b_{L-1}]`
/// for a batch of `batch_rows` NPC rows without heap allocation, and write the
/// number of populated views to `*out_n_views`. The weight views borrow
/// directly from `brain`, so `brain` must outlive the `ekt_plan_run` /
/// `ekt_plan_submit*` / `ekt_remote_submit` call that consumes `out_views`.
///
/// # Safety
/// `brain` must be a live handle; `features.data` and `mask.data` valid for
/// their `len` float reads; `out_views` valid for `max_views` writes;
/// `out_n_views` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_bind_inputs(
    brain: *const EktBrain,
    batch_rows: u32,
    features: EktTensorView,
    mask: EktTensorView,
    out_views: *mut EktTensorView,
    max_views: usize,
    out_n_views: *mut usize,
) -> EktStatus {
    guard(|| {
        if out_n_views.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_n_views is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out_n_views.write(0) };
        if out_views.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_views is NULL"));
        }
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let pair = [features, mask];
        // SAFETY: `pair` is a valid 2-element stack array; caller guarantees `features` and `mask`.
        let bound_pair = unsafe { bind_inputs(pair.as_ptr(), 2) }?;
        let mut slices: [&[f32]; EKT_MAX_BINDINGS] = [&[]; EKT_MAX_BINDINGS];
        let n = b
            .inner
            .bind_inputs(bound_pair[0], bound_pair[1], batch_rows, &mut slices)
            .map_err(map_err)?;
        if max_views < n {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "max_views is smaller than brain input count",
            ));
        }
        for (i, s) in slices[..n].iter().enumerate() {
            // SAFETY: `out_views` is valid for `max_views >= n` writes by contract.
            unsafe {
                out_views.add(i).write(EktTensorView {
                    data: s.as_ptr(),
                    len: s.len(),
                });
            }
        }
        // SAFETY: as above.
        unsafe { out_n_views.write(n) };
        Ok(())
    })
}

/// `ekt_brain_bind_inputs` with playstyle `style`'s weight slice (step 7):
/// the same graph scores a batch of rows that share one style with that
/// style's weights. Group the rows by style (the brain's `interrupt_style`
/// for rows whose interrupt flag is up) and run one pass per group.
/// `EKT_STATUS_INVALID_ARGUMENT` for a style the brain lacks.
///
/// # Safety
/// As `ekt_brain_bind_inputs`.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_bind_inputs_styled(
    brain: *const EktBrain,
    style: u32,
    batch_rows: u32,
    features: EktTensorView,
    mask: EktTensorView,
    out_views: *mut EktTensorView,
    max_views: usize,
    out_n_views: *mut usize,
) -> EktStatus {
    guard(|| {
        if out_n_views.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_n_views is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out_n_views.write(0) };
        if out_views.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_views is NULL"));
        }
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let pair = [features, mask];
        // SAFETY: `pair` is a valid 2-element stack array; caller guarantees `features` and `mask`.
        let bound_pair = unsafe { bind_inputs(pair.as_ptr(), 2) }?;
        let mut slices: [&[f32]; EKT_MAX_BINDINGS] = [&[]; EKT_MAX_BINDINGS];
        let n = b
            .inner
            .bind_inputs_styled(style, bound_pair[0], bound_pair[1], batch_rows, &mut slices)
            .map_err(map_err)?;
        if max_views < n {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "max_views is smaller than brain input count",
            ));
        }
        for (i, sl) in slices[..n].iter().enumerate() {
            // SAFETY: `out_views` is valid for `max_views >= n` writes by contract.
            unsafe {
                out_views.add(i).write(EktTensorView {
                    data: sl.as_ptr(),
                    len: sl.len(),
                });
            }
        }
        // SAFETY: as above.
        unsafe { out_n_views.write(n) };
        Ok(())
    })
}

/// Apply the action mask and confidence-threshold supervisor to `scores`
/// (`[batch_rows, action_count]`), writing one winning action ID per row into
/// `out_actions` (`n_actions_out == batch_rows`). Masked-out actions
/// (`mask <= 0.0`) have their score zeroed in `scores` and never win.
///
/// # Safety
/// `brain` must be a live handle; `mask.data` valid for `mask.len` float reads;
/// `scores.data` valid for `scores.len` float reads and writes; `out_actions`
/// valid for `n_actions_out` `u32` writes and must not overlap `scores`.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_select_actions(
    brain: *const EktBrain,
    batch_rows: u32,
    mask: EktTensorView,
    scores: EktTensorViewMut,
    out_actions: *mut u32,
    n_actions_out: usize,
) -> EktStatus {
    guard(|| {
        if out_actions.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_actions is NULL"));
        }
        if !out_actions.is_aligned() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "out_actions is misaligned",
            ));
        }
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let mask_arr = [mask];
        // SAFETY: valid 1-element stack array; caller contract on `mask`.
        let mask_in = unsafe { bind_inputs(mask_arr.as_ptr(), 1) }?;
        let scores_arr = [scores];
        // SAFETY: valid 1-element stack array; caller contract on `scores`.
        let scores_out = unsafe { bind_outputs(scores_arr.as_ptr(), 1) }?;
        let act_range = byte_range(out_actions as usize, n_actions_out)?;
        let score_range = byte_range(scores.data as usize, scores.len)?;
        if overlaps(act_range, score_range) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "out_actions overlaps scores",
            ));
        }
        // SAFETY: non-null, aligned, non-overlapping, valid for `n_actions_out` writes.
        let actions_slice =
            unsafe { aligned_slice_mut(out_actions, n_actions_out, "out_actions")? };
        b.inner
            .select_actions(mask_in[0], scores_out[0], actions_slice, batch_rows)
            .map_err(map_err)
    })
}

/// Load and check a readable utility text brain file from disk at `path`
/// (NUL-terminated UTF-8 path) and write the handle to `*out`. A binary
/// brain blob is refused here.
///
/// # Safety
/// `path` must be a valid NUL-terminated string; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_load_file(
    path: *const c_char,
    out: *mut *mut EktBrain,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if path.is_null() {
            return Err(fail(EktStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let cstr = unsafe { CStr::from_ptr(path) };
        let s = cstr
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))?;
        let brain = Brain::load_path(Path::new(s)).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktBrain { inner: brain }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Check a brain file on disk without replacing any live state. On failure,
/// `ekt_last_error_message` holds the plain validation error.
///
/// # Safety
/// `path` must be a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_check_file(path: *const c_char) -> EktStatus {
    guard(|| {
        if path.is_null() {
            return Err(fail(EktStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let cstr = unsafe { CStr::from_ptr(path) };
        let s = cstr
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))?;
        Brain::check_path(Path::new(s)).map_err(map_err)
    })
}

/// Look up the action/verb ID (`0..action_count`) by its NUL-terminated `name`
/// from the loaded brain file. Returns `EKT_STATUS_INVALID_ARGUMENT` if `name`
/// is not an action in `brain`.
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_verb_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_verb_id(
    brain: *const EktBrain,
    name: *const c_char,
    out_verb_id: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_verb_id.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_verb_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(EktStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .verb_id(s)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "unknown verb name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_verb_id.write(id) };
        Ok(())
    })
}

/// Look up an event id (`0..event count`) by its NUL-terminated `name`
/// (`events = ...` in the brain file). Push that id with
/// `ekt_life_push_event`; the brain's `remember` lines read it. Returns
/// `EKT_STATUS_INVALID_ARGUMENT` if `brain` declares no such event.
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_event_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_event_id(
    brain: *const EktBrain,
    name: *const c_char,
    out_event_id: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_event_id.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_event_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(EktStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .event_id(s)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "unknown event name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_event_id.write(id) };
        Ok(())
    })
}

/// Look up a playstyle id (`0..style_count`) by its NUL-terminated `name`
/// (`styles = ...` in the brain file; a brain without that line has one
/// style, `default`). Returns `EKT_STATUS_INVALID_ARGUMENT` if `name` is not
/// a style in `brain`. Put the id in `EktNpcCandidates::style_id`.
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_style_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_style_id(
    brain: *const EktBrain,
    name: *const c_char,
    out_style_id: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_style_id.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_style_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(EktStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .style_id(s)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "unknown style name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_style_id.write(id) };
        Ok(())
    })
}

/// Look up the feature ID (`0..feature_count`) by its NUL-terminated `name`
/// from the loaded brain file. Returns `EKT_STATUS_INVALID_ARGUMENT` if `name`
/// is not a feature in `brain`.
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_feature_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_feature_id(
    brain: *const EktBrain,
    name: *const c_char,
    out_feature_id: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_feature_id.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_feature_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(EktStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .feature_id(s)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "unknown feature name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_feature_id.write(id) };
        Ok(())
    })
}

/// Look up a per-target feature index (`0..target_feature_count`, the `k` in
/// `target_features[t * EKT_MAX_TARGET_FEATURES + k]`) by its NUL-terminated
/// `name` from the brain's `target_features = ...` line.
/// `EKT_STATUS_INVALID_ARGUMENT` if `name` is not one.
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_index` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_target_feature_id(
    brain: *const EktBrain,
    name: *const c_char,
    out_index: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_index.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_index is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(EktStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .target_feature_id(s)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "unknown target feature name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_index.write(id) };
        Ok(())
    })
}

/// Copy the NUL-terminated name of `feature_id` (`0..feature_count`) into
/// `buf` (up to `buf_len` bytes, always NUL-terminated when `buf_len > 0`).
/// If `out_len` is non-NULL, writes the full name length in bytes (excluding NUL).
///
/// # Safety
/// `brain` must be a live handle; `buf` valid for `buf_len` writes (NULL allowed
/// when `buf_len == 0`); `out_len` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_feature_name(
    brain: *const EktBrain,
    feature_id: u32,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let name = b
            .inner
            .feature_names()
            .get(feature_id as usize)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "feature_id out of range"))?;
        let bytes = name.as_bytes();
        if !out_len.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_len.write(bytes.len()) };
        }
        if buf_len > 0 {
            if buf.is_null() {
                return Err(fail(EktStatus::NullPointer, "buf is NULL"));
            }
            let n = utf8_fit(bytes, buf_len - 1);
            // SAFETY: `buf` is non-null and valid for `buf_len` writes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, n);
                buf.add(n).write(0);
            }
        }
        Ok(())
    })
}

/// The names of one kind (`EKT_NAME_*`) in `brain`, as a list:
/// `ekt_brain_name_count` writes how many there are, and `ekt_brain_name`
/// copies the NUL-terminated name at `index` into `buf` (up to `buf_len`
/// bytes, always NUL-terminated when `buf_len > 0`; `*out_len`, if non-NULL,
/// is the full length excluding NUL). A verb's index is its brain action id,
/// so `ekt_brain_name(brain, EKT_NAME_VERB, decision.action_id, ...)` names a
/// decision. An unknown kind or an index past the count is
/// `EKT_STATUS_INVALID_ARGUMENT`.
///
/// # Safety
/// `brain` must be a live handle; `out_count` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_name_count(
    brain: *const EktBrain,
    kind: u32,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if out_count.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_count is NULL"));
        }
        let n = brain_names(&b.inner, kind)?.len();
        // SAFETY: non-null and writable by contract.
        unsafe { out_count.write(n as u32) };
        Ok(())
    })
}

/// See `ekt_brain_name_count`.
///
/// # Safety
/// `brain` must be a live handle; `buf` valid for `buf_len` writes (NULL allowed
/// when `buf_len == 0`); `out_len` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_name(
    brain: *const EktBrain,
    kind: u32,
    index: u32,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let names = brain_names(&b.inner, kind)?;
        let name = names
            .get(index as usize)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "index out of range"))?;
        let bytes = name.as_bytes();
        if !out_len.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_len.write(bytes.len()) };
        }
        if buf_len > 0 {
            if buf.is_null() {
                return Err(fail(EktStatus::NullPointer, "buf is NULL"));
            }
            let n = utf8_fit(bytes, buf_len - 1);
            // SAFETY: `buf` is non-null and valid for `buf_len` writes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, n);
                buf.add(n).write(0);
            }
        }
        Ok(())
    })
}

/// The names of one `EKT_NAME_*` kind.
fn brain_names(b: &Brain, kind: u32) -> Result<std::borrow::Cow<'_, [String]>, EktStatus> {
    use std::borrow::Cow;
    Ok(match kind {
        EKT_NAME_FEATURE => Cow::Borrowed(b.feature_names()),
        EKT_NAME_VERB => Cow::Borrowed(b.action_names()),
        EKT_NAME_STYLE => Cow::Borrowed(b.style_names()),
        EKT_NAME_TARGET_FEATURE => Cow::Borrowed(b.target_feature_names()),
        EKT_NAME_EVENT => Cow::Borrowed(b.event_names()),
        EKT_NAME_GOAL => Cow::Owned(b.goals().iter().map(|g| g.name.clone()).collect()),
        EKT_NAME_INPUT => Cow::Owned((0..b.input_count()).map(|c| b.input_label(c)).collect()),
        EKT_NAME_MODE => Cow::Owned(b.mode_names()),
        EKT_NAME_TOKEN => Cow::Owned(
            b.coordination()
                .tokens
                .iter()
                .map(|t| t.name.clone())
                .collect(),
        ),
        EKT_NAME_ROLE => Cow::Owned(
            b.coordination()
                .roles
                .iter()
                .map(|r| r.name.clone())
                .collect(),
        ),
        EKT_NAME_NEED => Cow::Owned(b.routine().needs.iter().map(|n| n.name.clone()).collect()),
        EKT_NAME_BLOCK => Cow::Owned(
            b.routine()
                .schedule
                .iter()
                .flat_map(|s| s.blocks.iter().map(|x| x.name.clone()))
                .collect(),
        ),
        EKT_NAME_FACT => Cow::Borrowed(&b.planner().facts),
        EKT_NAME_SOURCE_FILE => Cow::Borrowed(&b.source_map().files),
        _ => return Err(fail(EktStatus::InvalidArgument, "unknown name kind")),
    })
}

/// The brain hash (EKIT-BRAINHASH v1, `spec/brain-v1.md`): SHA-256 of the
/// brain's canonical binary form, 32 bytes into `out_hash`. Comments, blank
/// lines, spacing and where lines are do not change it; anything that can
/// change a decision does (a weight, a curve, the order of `consider` lines
/// or of curve columns, a name). Compare it between machines or against
/// the hash a replay was recorded with. `out_hash` is zeroed on failure.
///
/// # Safety
/// `brain` must be a live handle; `out_hash` valid for 32 writes.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_hash(brain: *const EktBrain, out_hash: *mut u8) -> EktStatus {
    guard(|| {
        if out_hash.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_hash is NULL"));
        }
        // SAFETY: non-null, valid for 32 writes by contract.
        let out = unsafe { std::slice::from_raw_parts_mut(out_hash, 32) };
        out.fill(0);
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        out.copy_from_slice(&b.inner.brain_hash());
        Ok(())
    })
}

/// Where rule `rule_id` is in the brain's source: `*out_file` (an index
/// for `ekt_brain_name` with `EKT_NAME_SOURCE_FILE`) and `*out_span` (line
/// and column, from 1). Rule ids come from `EktWhy` (`rule_id` of a verb,
/// term or veto) or are built as `kind << 28 | a << 14 | b` from
/// `EKT_RULE_*` (`EKT_RULE_STYLE` packs differently; `spec/brain-v1.md`,
/// "Source map"). Ids are positional (action, column, curve or `consider`
/// index): they survive edits to comments, blank lines and unrelated
/// blocks, but an id is only valid together with the brain hash
/// (`ekt_brain_hash`) of the brain that produced it. Resolving an id
/// against a brain with another hash is unsupported: it may name another
/// rule. A tool that stores ids (with a replay, a desync report) stores the
/// hash too and compares it with `ekt_brain_hash` of `brain` before
/// calling this. `EKT_STATUS_INVALID_ARGUMENT` when the brain has no such
/// rule (or no source map); outputs are zeroed on failure. Allocates
/// nothing.
///
/// # Safety
/// `brain` must be a live handle; `out_file` and `out_span` NULL or valid
/// for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_rule_span(
    brain: *const EktBrain,
    rule_id: u32,
    out_file: *mut u32,
    out_span: *mut EktSourceSpan,
) -> EktStatus {
    guard(|| {
        if (!out_file.is_null() && !out_file.is_aligned())
            || (!out_span.is_null() && !out_span.is_aligned())
        {
            return Err(fail(EktStatus::InvalidArgument, "an output is misaligned"));
        }
        // SAFETY: NULL or valid for a write by contract.
        unsafe {
            if !out_file.is_null() {
                out_file.write(0);
            }
            if !out_span.is_null() {
                out_span.write(EktSourceSpan::default());
            }
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let r = *b
            .inner
            .source_map()
            .rule(rule_id)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "the brain has no such rule"))?;
        // SAFETY: as above.
        unsafe {
            if !out_file.is_null() {
                out_file.write(r.file);
            }
            if !out_span.is_null() {
                out_span.write(EktSourceSpan {
                    line: r.line,
                    column: r.column,
                });
            }
        }
        Ok(())
    })
}

/// Lint `brain`: lines that load fine but may not do what they look like
/// (`remember` and `goal` lines a plain think call ignores, features and
/// target features nothing weighs, events no `remember` line uses, verbs
/// that can never be legal or never win under the declared `range` lines,
/// curves outside those ranges, styles that change nothing, weights that
/// saturate the softmax, twin verbs, idle `variety`; see
/// `ekit_core::lint`). A message about a line starts with it (`line 12:`).
/// Writes one `code: message` line per finding, each ending in `\n`, into
/// `buf` (up to `buf_len` bytes, always NUL-terminated when `buf_len > 0`).
/// `*out_len` (may be NULL) is the full text length in bytes (excluding
/// NUL); `*out_count` (may be NULL) the number of findings, 0 for a clean
/// brain. Call with `buf_len == 0` to size the buffer.
///
/// # Safety
/// `brain` must be a live handle; `buf` valid for `buf_len` writes (NULL allowed
/// when `buf_len == 0`); `out_len` and `out_count` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_lint(
    brain: *const EktBrain,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let found = ekit_core::lint::lint(&b.inner);
        let mut text = String::new();
        for w in &found {
            text.push_str(w.code);
            text.push_str(": ");
            text.push_str(&w.message);
            text.push('\n');
        }
        let bytes = text.as_bytes();
        if !out_len.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_len.write(bytes.len()) };
        }
        if !out_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_count.write(found.len() as u32) };
        }
        if buf_len > 0 {
            if buf.is_null() {
                return Err(fail(EktStatus::NullPointer, "buf is NULL"));
            }
            let n = utf8_fit(bytes, buf_len - 1);
            // SAFETY: `buf` is non-null and valid for `buf_len` writes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, n);
                buf.add(n).write(0);
            }
        }
        Ok(())
    })
}

/// Load and validate a plain-text observation adapter file at `path` against
/// `brain` and write the handle to `*out`.
///
/// # Safety
/// `path` must be a valid NUL-terminated string; `brain` a live handle; `out`
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_adapter_load_file(
    path: *const c_char,
    brain: *const EktBrain,
    out: *mut *mut EktAdapter,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if path.is_null() {
            return Err(fail(EktStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))?;
        let ad = ObservationAdapter::load_path(Path::new(s), &b.inner).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktAdapter { inner: ad }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Load and validate a plain-text observation adapter buffer (`len` UTF-8 bytes
/// at `text`) against `brain` and write the handle to `*out`.
///
/// # Safety
/// `text` must be valid for `len` byte reads; `brain` a live handle; `out`
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_adapter_load_text(
    text: *const c_char,
    len: usize,
    brain: *const EktBrain,
    out: *mut *mut EktAdapter,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if text.is_null() {
            return Err(fail(EktStatus::NullPointer, "text is NULL"));
        }
        if len > isize::MAX as usize {
            return Err(fail(EktStatus::InvalidArgument, "adapter buffer too large"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: non-null and valid for `len` reads by contract.
        let slice = unsafe { aligned_slice(text.cast::<u8>(), len, "text")? };
        let s = std::str::from_utf8(slice).map_err(|_| {
            fail(
                EktStatus::InvalidArgument,
                "adapter text is not valid UTF-8",
            )
        })?;
        let ad = ObservationAdapter::from_text(s, &b.inner).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktAdapter { inner: ad }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Check an observation adapter file on disk against `brain` without replacing
/// any live state.
///
/// # Safety
/// `path` must be a valid NUL-terminated string; `brain` a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_adapter_check_file(
    path: *const c_char,
    brain: *const EktBrain,
) -> EktStatus {
    guard(|| {
        if path.is_null() {
            return Err(fail(EktStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))?;
        ObservationAdapter::check_path(Path::new(s), &b.inner).map_err(map_err)
    })
}

/// Destroy an observation adapter handle. NULL is a no-op. Never pass a
/// handle from `ekt_slots_live` (experimental): it is borrowed (a debug
/// build refuses it and sets the last error).
///
/// # Safety
/// `adapter` must be NULL or a live handle from `ekt_adapter_load_*`.
#[no_mangle]
pub unsafe extern "C" fn ekt_adapter_destroy(adapter: *mut EktAdapter) {
    if adapter.is_null() || refuse_borrowed(adapter as usize, "adapter") {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(adapter) });
    }));
}

/// Create a pre-allocated deterministic CPU thinker workspace for `brain`
/// supporting up to `max_batch` rows and `max_trace` sampled trace records per
/// call. Both must be at most 16777216 (`1 << 24`); a larger value returns
/// `EKT_STATUS_CAPACITY_EXCEEDED` without allocating. `threads` threads decide
/// each `ekt_think` call: `0` and `1` both mean the calling thread only (no
/// thread is started, one workspace), so a zeroed setting never starts a
/// thread; `2` to `64` mean that many; a larger value means 64, except
/// `EKT_THREADS_PER_CORE`: one per available core, at most 64.
///
/// The `threads - 1` worker threads are started here, once, and park between
/// calls; a think call wakes them and waits for them, but never starts a
/// thread and never allocates. A batch below 512 rows stays on the calling
/// thread. Decisions, report and traces are bit-identical to one thread.
/// A call with a life table or any option (candidate scoring, outcomes,
/// fixed-point rows, why snapshots, chosen candidates) always runs on the
/// calling thread; split such a batch yourself with `ekt_think_range`. If
/// the game forbids a library's own threads, pass `1`.
/// `ekt_thinker_destroy` stops and joins the workers.
///
/// # Safety
/// `brain` must be a live handle; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_create(
    brain: *const EktBrain,
    max_batch: u32,
    max_trace: u32,
    threads: u32,
    out: *mut *mut EktThinker,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let t = CpuThinker::with_threads(&b.inner, max_batch, max_trace, core_threads(threads))
            .map_err(map_err)?;
        let compact = compact_buf(max_batch.min(COMPACT_DEFAULT_ROWS) as usize)?;
        let handle = Box::into_raw(Box::new(EktThinker { inner: t, compact }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// The C API's `threads` as `CpuThinker::with_threads` takes it. In C, `0`
/// is the calling thread alone, as `1` is: a zeroed config struct or a
/// forgotten argument must not start threads in a game whose engine
/// forbids a library its own. One per core is asked for by name
/// (`EKT_THREADS_PER_CORE`), which is the Rust API's `0`.
pub(crate) fn core_threads(threads: u32) -> u32 {
    match threads {
        0 => 1,
        EKT_THREADS_PER_CORE => 0,
        n => n,
    }
}

/// Threads that decide each plain `ekt_think` call: 1 plus the worker
/// threads.
///
/// # Safety
/// `thinker` must be a live handle; `out_threads` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_threads(
    thinker: *const EktThinker,
    out_threads: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_threads, t.inner.threads()) }
    })
}

/// The batch size from which `ekt_thinker_think_cpu` callers should send a
/// batch to the GPU instead: `batch_rows >= cutoff`. `UINT32_MAX` (the
/// default) means never. Set by `ekt_engine_measure_cutoff`, or by
/// `ekt_thinker_set_gpu_cutoff_rows`. The thinker itself never submits GPU
/// work; this is the measured advice.
///
/// # Safety
/// `thinker` must be a live handle; `out_rows` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_gpu_cutoff_rows(
    thinker: *const EktThinker,
    out_rows: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_rows, t.inner.gpu_cutoff_rows()) }
    })
}

/// Set the GPU cutoff by hand (for example from a value a previous run of
/// `ekt_engine_measure_cutoff` saved to disk). `UINT32_MAX` = never.
///
/// # Safety
/// `thinker` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_set_gpu_cutoff_rows(
    thinker: *mut EktThinker,
    cutoff: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        t.inner.set_gpu_cutoff_rows(cutoff);
        Ok(())
    })
}

/// Every verb's score for `row` of the most recent `ekt_thinker_think_cpu` /
/// `ekt_thinker_think_budget` call on this thinker: the softmax probability of
/// each brain action, `action_count` floats by action id, written to `out`
/// (`max_out` must hold them all). The decision's `score` is the chosen
/// verb's value divided by the sum over the legal verbs: this is what a trace
/// viewer draws as score bars. `EKT_STATUS_INVALID_ARGUMENT` for a row the
/// call did not score here: past the batch, a failed row or a row with no
/// legal verb (both keep their decision), or any row of a thinker with more
/// than one thread (inspect with a one-thread thinker). Writes `*out_count`
/// (may be NULL).
///
/// # Safety
/// `thinker` must be a live handle; `out` valid for `max_out` writes;
/// `out_count` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_row_scores(
    thinker: *const EktThinker,
    row: u32,
    out: *mut f32,
    max_out: usize,
    out_count: *mut usize,
) -> EktStatus {
    guard(|| {
        if !out_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_count.write(0) };
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        let p = t.inner.row_scores(row).ok_or_else(|| {
            fail(
                EktStatus::InvalidArgument,
                "row was not scored by the last call on this thinker",
            )
        })?;
        if max_out < p.len() {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "max_out is smaller than action_count",
            ));
        }
        // SAFETY: non-null, valid for `max_out >= p.len()` writes by contract.
        unsafe { ptr::copy_nonoverlapping(p.as_ptr(), out, p.len()) };
        if !out_count.is_null() {
            // SAFETY: as above.
            unsafe { out_count.write(p.len()) };
        }
        Ok(())
    })
}

/// Explain one NPC row: per verb, the bias, every feature or curve term
/// (value x weight), the best target's term, the goal and memory terms (with
/// `life`), the switch cost or keep bonus, the `consider` factor, any timing
/// veto, the logit they add up to, and the engine's probability; plus the
/// engine's decision and the supervisor's reason. This is the data a
/// decision debugger draws. It runs the CPU thinker on this one row (on a
/// copy of the life table: `life` is not changed); the terms add up to the
/// logit within float rounding, the probability and the decision are the
/// engine's own. One-layer (text) brains only. Debug and tools use: it
/// allocates.
///
/// `raw` holds the row's raw fields (`raw_len` = the adapter's field count)
/// or, with `adapter` NULL, its features. `prev` is the row's live decision.
/// `life` NULL skips goals and memory; otherwise `resident` and `pulse` are
/// the row's. `verbs` takes the brain's action count, `terms` every non-zero
/// term; with too little room the counts are still written to
/// `out_report` and `EKT_STATUS_CAPACITY_EXCEEDED` is returned.
///
/// # Safety
/// `brain` live; `adapter` and `life` NULL or live; `raw` valid for
/// `raw_len` floats; `cand` valid; `verbs` valid for `max_verbs` and
/// `terms` for `max_terms` writes (either may be NULL with 0); `out_report`
/// valid for a write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_explain_row(
    brain: *const EktBrain,
    adapter: *const EktAdapter,
    raw: *const f32,
    raw_len: usize,
    cand: *const EktNpcCandidates,
    prev: EktDecision,
    life: *const EktLife,
    resident: u32,
    pulse: u64,
    verbs: *mut EktExplainVerb,
    max_verbs: usize,
    terms: *mut EktExplainTerm,
    max_terms: usize,
    out_report: *mut EktExplainReport,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: NULL or live by contract.
        let ad = unsafe { adapter.as_ref() }.map(|a| &a.inner);
        // SAFETY: NULL or live by contract.
        let lf = unsafe { life.as_ref() }.map(|l| (&l.inner, resident, pulse));
        if raw.is_null() || cand.is_null() || out_report.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "raw, cand or out_report is NULL",
            ));
        }
        if (verbs.is_null() && max_verbs > 0) || (terms.is_null() && max_terms > 0) {
            return Err(fail(EktStatus::NullPointer, "verbs or terms is NULL"));
        }
        // SAFETY: valid for `raw_len` reads by contract.
        let raw = unsafe { aligned_slice(raw, raw_len, "raw")? };
        // SAFETY: `EktNpcCandidates` and `NpcCandidates`, `EktDecision` and
        // `Decision` have identical `#[repr(C)]` layouts (asserted below).
        let c = unsafe { &*cand.cast::<NpcCandidates>() };
        // SAFETY: as above.
        let p: Decision = unsafe { std::mem::transmute::<EktDecision, Decision>(prev) };
        let x = ekit_core::explain::explain_row(&b.inner, ad, raw, c, p, lf).map_err(map_err)?;
        // Under `scoring = considerations` a verb's terms are its
        // considerations (see `EktExplainTerm`).
        let cons = b.inner.scoring() == ekit_core::Scoring::Considerations;
        let verb_terms: Vec<Vec<EktExplainTerm>> = x
            .verbs
            .iter()
            .map(|v| {
                if cons {
                    v.factors
                        .iter()
                        .map(|f| EktExplainTerm {
                            input: if f.target { EKT_NO_ID } else { f.feature },
                            feature: f.feature,
                            value: f.value,
                            weight: f.response,
                            contribution: f.factor,
                            reserved: 0,
                        })
                        .collect()
                } else {
                    v.terms
                        .iter()
                        .map(|term| EktExplainTerm {
                            input: term.input,
                            feature: term.feature,
                            value: term.value,
                            weight: term.weight,
                            contribution: term.contribution,
                            reserved: 0,
                        })
                        .collect()
                }
            })
            .collect();
        let n_terms: usize = verb_terms.iter().map(Vec::len).sum();
        let report = EktExplainReport {
            // SAFETY: identical layouts (asserted below).
            decision: unsafe { std::mem::transmute::<Decision, EktDecision>(x.decision) },
            reason: x.reason,
            style_id: x.style,
            verb_count: x.verbs.len() as u32,
            term_count: n_terms as u32,
            mode_id: x.mode.mode_id,
            mode_from_id: x.mode.from_mode_id,
            mode_transition: x.mode.transition,
            mode_age_pulses: x.mode.mode_age_pulses,
            reserved_tail: [0; 4],
        };
        // SAFETY: non-null, valid for a write by contract.
        unsafe { out_report.write(report) };
        if x.verbs.len() > max_verbs || n_terms > max_terms {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "verbs or terms too small: see out_report for the counts",
            ));
        }
        let mut t = 0usize;
        for (i, (v, vt)) in x.verbs.iter().zip(&verb_terms).enumerate() {
            let ev = EktExplainVerb {
                action_id: v.action,
                legal: u32::from(v.legal),
                target_id: v.target_id,
                timing_veto: u32::from(v.timing_veto),
                bias: v.bias,
                target_term: v.target_term,
                goal_term: v.goal_term,
                memory_term: v.memory_term,
                switch_term: v.switch_term,
                consider: v.consider,
                logit: v.logit,
                probability: v.probability,
                first_term: t as u32,
                term_count: vt.len() as u32,
                mode_term: v.mode_term,
                reserved_tail: [0; 3],
            };
            // SAFETY: `i < max_verbs` checked above; valid by contract.
            unsafe { verbs.add(i).write(ev) };
            for &et in vt {
                // SAFETY: `t < n_terms <= max_terms` checked above.
                unsafe { terms.add(t).write(et) };
                t += 1;
            }
        }
        Ok(())
    })
}

/// Why a row is in its mode: the mode part of `ekt_explain_row` as plain
/// lines (`mode searching: entered from suspicious by transition 5 ...`,
/// then one line per transition out of the row's mode: fired, held by
/// `min_stay`, waiting for its `after`, or which condition failed, with the
/// values it read). Same arguments as `ekt_explain_row` (`prev` the row's
/// live decision; no life table: modes do not read it). Writes the text
/// into `buf` (up to `buf_len` bytes, always NUL-terminated when
/// `buf_len > 0`); `*out_len` (may be NULL) is its full length. Empty for a
/// brain without modes. Tools use: it allocates.
///
/// # Safety
/// As `ekt_explain_row`; `buf` valid for `buf_len` writes (NULL allowed
/// when `buf_len == 0`); `out_len` NULL or valid for a write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_explain_mode(
    brain: *const EktBrain,
    adapter: *const EktAdapter,
    raw: *const f32,
    raw_len: usize,
    cand: *const EktNpcCandidates,
    prev: EktDecision,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: NULL or live by contract.
        let ad = unsafe { adapter.as_ref() }.map(|a| &a.inner);
        if raw.is_null() || cand.is_null() {
            return Err(fail(EktStatus::NullPointer, "raw or cand is NULL"));
        }
        // SAFETY: valid for `raw_len` reads by contract.
        let raw = unsafe { aligned_slice(raw, raw_len, "raw")? };
        // SAFETY: identical `#[repr(C)]` layouts (asserted below).
        let c = unsafe { &*cand.cast::<NpcCandidates>() };
        // SAFETY: as above.
        let p: Decision = unsafe { std::mem::transmute::<EktDecision, Decision>(prev) };
        let x = ekit_core::explain::explain_row(&b.inner, ad, raw, c, p, None).map_err(map_err)?;
        let text = ekit_core::explain::mode_text(&b.inner, c, &x);
        let bytes = text.as_bytes();
        if !out_len.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_len.write(bytes.len()) };
        }
        if buf_len > 0 {
            if buf.is_null() {
                return Err(fail(EktStatus::NullPointer, "buf is NULL"));
            }
            let n = utf8_fit(bytes, buf_len - 1);
            // SAFETY: `buf` is non-null and valid for `buf_len` writes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, n);
                buf.add(n).write(0);
            }
        }
        Ok(())
    })
}

/// Why each target feature contributed what it did for one `(style, action, target)`
/// (`ekt_explain_target`, experimental).
///
/// Pass `query` with `struct_size = sizeof(EktExplainTarget)`, the target's
/// `target_score`, its first 4 `target_features`, and `extra_count` /
/// `extra_features` when the brain declares `5..=16` target features.
/// `out_report->struct_size` must be `>= sizeof(EktExplainTargetReport)`.
/// Under utility scoring, `target_score` plus `features[0..count].contribution`
/// equals `out_report->target_term` (matching `EktWhyVerb::target_term`).
///
/// # Safety
/// `brain`, `query`, and `out_report` must be valid aligned pointers;
/// `query->extra_features` NULL when `extra_count == 0` else valid for
/// `extra_count` float reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_explain_target(
    brain: *const EktBrain,
    query: *const EktExplainTarget,
    out_report: *mut EktExplainTargetReport,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if query.is_null() {
            return Err(fail(EktStatus::NullPointer, "query is NULL"));
        }
        if !query.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "query is misaligned"));
        }
        let known_q = std::mem::size_of::<EktExplainTarget>();
        // SAFETY: non-null, aligned, first word readable by contract.
        let q_size = unsafe { query.cast::<u32>().read() } as usize;
        if q_size != known_q {
            return Err(fail(
                EktStatus::InvalidArgument,
                "query->struct_size does not match sizeof(EktExplainTarget)",
            ));
        }
        // SAFETY: `q_size == known_q`, non-null, aligned.
        let q = unsafe { query.read() };
        if q.reserved != [0; 2] {
            return Err(fail(EktStatus::InvalidArgument, "query->reserved is not 0"));
        }
        if out_report.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_report is NULL"));
        }
        if !out_report.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
        }
        let known_r = std::mem::size_of::<EktExplainTargetReport>();
        // SAFETY: non-null, aligned, first word readable by contract.
        let r_size = unsafe { out_report.cast::<u32>().read() } as usize;
        if r_size < known_r {
            return Err(fail(
                EktStatus::InvalidArgument,
                "out_report->struct_size is smaller than sizeof(EktExplainTargetReport)",
            ));
        }
        let extra_count = q.extra_count as usize;
        if extra_count > EKT_MAX_SIDE_TARGET_FEATURES {
            return Err(fail(
                EktStatus::ShapeMismatch,
                "query->extra_count exceeds EKT_MAX_SIDE_TARGET_FEATURES (12)",
            ));
        }
        if extra_count == 0 && !q.extra_features.is_null() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "query->extra_features set with extra_count == 0",
            ));
        }
        let mut all_features = [0.0f32; EKT_MAX_TOTAL_TARGET_FEATURES];
        all_features[..EKT_MAX_TARGET_FEATURES].copy_from_slice(&q.target_features);
        if extra_count > 0 {
            // SAFETY: validated non-null/aligned/valid for `extra_count` reads by contract.
            let extra =
                unsafe { aligned_slice(q.extra_features, extra_count, "query->extra_features")? };
            all_features[EKT_MAX_TARGET_FEATURES..EKT_MAX_TARGET_FEATURES + extra_count]
                .copy_from_slice(extra);
        }
        let explained = ekit_core::explain::explain_target(
            &b.inner,
            q.style_id,
            q.action_id,
            q.target_id,
            q.target_score,
            &all_features[..EKT_MAX_TARGET_FEATURES + extra_count],
        )
        .map_err(map_err)?;
        let mut rep = EktExplainTargetReport {
            struct_size: known_r as u32,
            action_id: explained.action,
            style_id: explained.style,
            target_id: explained.target_id,
            target_score: explained.target_score,
            target_term: explained.target_term,
            count: explained.features.len() as u32,
            reserved0: 0,
            features: [EktExplainTargetFeature::default(); EKT_MAX_TOTAL_TARGET_FEATURES],
            reserved: [0; 2],
        };
        for (dst, src) in rep.features.iter_mut().zip(&explained.features) {
            *dst = EktExplainTargetFeature {
                feature_id: src.feature,
                value: src.value,
                response: src.response,
                weight: src.weight,
                contribution: src.contribution,
            };
        }
        // SAFETY: non-null, aligned, valid for `known_r` writes checked above.
        unsafe { out_report.write(rep) };
        Ok(())
    })
}

/// Every row's mode after the thinker's last decision call
/// (`ekt_thinker_think_cpu`, `_life`, `_compact` or `_gpu`; threads
/// included), in batch order: one `EktModeState` per row. Store each and
/// send its `mode_id` and `mode_age_pulses` back in the NPC's next
/// `EktNpcCandidates`, the way `last_verb_id` comes from the last decision.
/// `*out_count` (may be NULL) is the number of rows; it is 0 after an
/// `ekt_thinker_think_budget` frame (whose rows span several calls: decide
/// a mode brain's rows with plain calls) or a call that failed. With
/// `max_rows` smaller than that count nothing is copied and
/// `EKT_STATUS_CAPACITY_EXCEEDED` is returned. All zero for a brain
/// without modes. Allocates nothing.
///
/// # Safety
/// `thinker` must be a live handle; `out` valid for `max_rows` writes (NULL
/// allowed when `max_rows == 0`); `out_count` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_modes(
    thinker: *const EktThinker,
    out: *mut EktModeState,
    max_rows: u32,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        let m = t.inner.row_modes();
        if !out_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_count.write(m.len() as u32) };
        }
        if m.len() > max_rows as usize {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "max_rows is smaller than the last call's rows",
            ));
        }
        if m.is_empty() {
            return Ok(());
        }
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: `out` is valid for `max_rows >= m.len()` writes; the C and
        // core structs share their `#[repr(C)]` layout (asserted below).
        unsafe { ptr::copy_nonoverlapping(m.as_ptr().cast::<EktModeState>(), out, m.len()) };
        Ok(())
    })
}

/// Every row's `EktRowStatus` code after the thinker's last decision call
/// (`ekt_thinker_think_cpu`, `_life`, `_compact` or `_gpu`; threads
/// included), in batch order: one `uint32_t` per row. `*out_count` (may be
/// NULL) is the number of rows; it is 0 after an `ekt_thinker_think_budget`
/// frame or a call that failed before looking at rows. After a strict
/// refusal it holds every row's checks. With `max_rows` smaller than that
/// count nothing is copied and `EKT_STATUS_CAPACITY_EXCEEDED` is returned.
/// Allocates nothing.
///
/// # Safety
/// `thinker` must be a live handle; `out` valid for `max_rows` writes (NULL
/// allowed when `max_rows == 0`); `out_count` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_row_status(
    thinker: *const EktThinker,
    out: *mut u32,
    max_rows: u32,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        let st = t.inner.row_status();
        if !out_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_count.write(st.len() as u32) };
        }
        if st.len() > max_rows as usize {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "max_rows is smaller than the last call's rows",
            ));
        }
        if st.is_empty() {
            return Ok(());
        }
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        for (i, &s) in st.iter().enumerate() {
            // SAFETY: `out` is valid for `max_rows >= st.len()` writes.
            unsafe { out.add(i).write(s as u32) };
        }
        Ok(())
    })
}

/// The first bad row of the thinker's last decision call: a row whose
/// status fails it (codes 1 to 5) or `EKT_ROW_STATUS_UNKNOWN_VERB`.
/// `*out_row` is `EKT_NO_ID` and `*out_status` `EKT_ROW_STATUS_OK` when
/// there is none. After a strict refusal this is the row that refused it.
///
/// # Safety
/// `thinker` must be a live handle; `out_row` and `out_status` NULL or
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_first_bad_row(
    thinker: *const EktThinker,
    out_row: *mut u32,
    out_status: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        let (row, st) = t
            .inner
            .first_bad_row()
            .map_or((EKT_NO_ID, 0), |(r, s)| (r, s as u32));
        // SAFETY: each non-null output is writable by contract.
        unsafe {
            if !out_row.is_null() {
                out_row.write(row);
            }
            if !out_status.is_null() {
                out_status.write(st);
            }
        }
        Ok(())
    })
}

/// Strict mode (`strict` 1; 0 is the default): a decision call with a bad
/// row (see `ekt_thinker_first_bad_row`) returns
/// `EKT_STATUS_INVALID_ARGUMENT` naming the first one, and decides nothing,
/// instead of failing just that row. Read the row and reason with
/// `ekt_thinker_first_bad_row`. An `ekt_thinker_think_budget` frame stops at
/// the chunk with the bad row; the chunks before it are decided. Any other
/// `strict` value is `EKT_STATUS_INVALID_ARGUMENT`.
///
/// # Safety
/// `thinker` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_set_strict(
    thinker: *mut EktThinker,
    strict: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let t = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        if strict > 1 {
            return Err(fail(EktStatus::InvalidArgument, "strict must be 0 or 1"));
        }
        t.inner.set_strict(strict == 1);
        Ok(())
    })
}

/// Look up a mode id by its NUL-terminated `name` (`modes = ...` order; 0 is
/// the initial mode). `EKT_STATUS_INVALID_ARGUMENT` if `brain` has no such
/// mode.
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_mode_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_mode_id(
    brain: *const EktBrain,
    name: *const c_char,
    out_mode_id: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_mode_id.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_mode_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(EktStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .mode_id(s)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "unknown mode name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_mode_id.write(id) };
        Ok(())
    })
}

/// Destroy a CPU thinker handle. NULL is a no-op.
///
/// # Safety
/// `thinker` must be NULL or a live handle from `ekt_thinker_create*`.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_destroy(thinker: *mut EktThinker) {
    if thinker.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(thinker) });
    }));
}

/// Decide a batch: the one think call of the 1.0 API. `args` holds every
/// input and output (see `EktThinkArgs`): the rows, the decisions, and the
/// optional life table, candidate scoring, action outcomes, fixed-point
/// rows and why snapshots. An option left NULL / 0 is off, and the call
/// decides exactly as it does without that option, bit for bit.
///
/// Refused before anything is decided: a `struct_size` that is not a size
/// of `EktThinkArgs` (see its Versioning note), or bytes past this
/// library's struct that are not 0, a non-zero `reserved` word, an unknown
/// `flags` bit, an unknown `input_format`, rows that are not exactly
/// `batch_rows` rows long (`EKT_STATUS_SHAPE_MISMATCH`), a `why_size` that is not a
/// published `EktWhy` size, a candidate run past the end of
/// `candidate_list` or longer than `EKT_MAX_RUN_CANDIDATES`, a candidate's
/// reserved word set. A row with an outcome above `EKT_OUTCOME_FAILED`
/// fails (it keeps its decision).
///
/// Determinism checks (on unless `flags` has `EKT_THINK_UNCHECKED`, so on
/// for a caller whose `struct_size` ends before `flags`), also before
/// anything is decided: rows whose `npc_id`s are not strictly increasing
/// (`EKT_STATUS_NPC_ORDER`), and a tick (`pulse` with a life table, else
/// `state_version`) not greater than the last checked call's on this
/// thinker (`EKT_STATUS_TICK_NOT_ADVANCING`). `ekt_restore` puts the
/// thinker's last tick back with the rest of a snapshot. A game that goes
/// back without a snapshot (a loaded save, a new match) sets
/// `EKT_THINK_RESET_TICK` on the first call after it: that call's tick is
/// accepted and becomes the last tick. Not on every call: that is the tick
/// check turned off.
///
/// An empty batch (`batch_rows == 0`) succeeds and is not a tick: the
/// report is written zeroed with `state_version` echoed, no other output is
/// written, every array may be NULL, `inputs.len` and `fixed_input_len`
/// must be 0 (`EKT_STATUS_SHAPE_MISMATCH` otherwise), and there is no tick
/// check, no change to the thinker's last tick and no life pulse. With
/// `EKT_THINK_STRICT` it is refused (`EKT_STATUS_SHAPE_MISMATCH`), so a
/// development build still catches a count that was never filled.
///
/// Threads: a thinker with worker threads splits only a call with no
/// option set (the report says `used_threads = 1`); a call with any option
/// runs on the calling thread. Split such a call yourself with
/// `ekt_think_range`, one thinker per worker. Allocates nothing and reads
/// no clock (the report's `measured_cpu_ns` is 0).
///
/// Replays: `ekt_replay_record_think` records a call with every option
/// (replay format 12). The report says which options a call used
/// (`think_options`). A why snapshot changes no decision and is not
/// recorded.
///
/// # Safety
/// `thinker` a live handle used by one thread; `args` valid for
/// `args->struct_size` bytes; every pointer in it NULL (where allowed) or
/// valid for its count, outputs not overlapping inputs or each other.
#[no_mangle]
pub unsafe extern "C" fn ekt_think(
    thinker: *mut EktThinker,
    args: *const EktThinkArgs,
) -> EktStatus {
    // SAFETY: forwarded caller contract.
    guard(|| unsafe { think_with_args(thinker, args, None) })
}

/// `ekt_think` on rows `first_row..first_row + row_count` of `args` only,
/// so a job system can split a batch: every array of `args` covers all
/// `batch_rows` rows (which may exceed the thinker's `max_batch`;
/// `row_count` may not), and only the range's entries are read or written.
/// Rows are independent, so any split, decided in any order on thinkers
/// created for the same brain (one per worker, used by one thread at a
/// time), writes the same bits as one `ekt_think` call. Workers may run
/// at the same time on disjoint ranges of the same output arrays: a call
/// touches only its range's entries of `out_decisions`, `out_candidate`
/// and `out_why`. The report and traces are the range's own: give each
/// worker its own copy of `args` with its own `out_report` and
/// `out_traces`.
///
/// `EKT_STATUS_INVALID_ARGUMENT` for a range outside the batch or with
/// `life` set (a life batch is decided by one `ekt_think` call). An empty
/// range (`row_count == 0`, `first_row` at most `batch_rows`, so the tail
/// worker of a split may get `first_row == batch_rows`) succeeds as an
/// empty `ekt_think` does: report zeroed with `state_version` echoed,
/// nothing else read or written, not a tick; `EKT_THINK_STRICT` refuses it.
/// A range that starts past the batch is still outside it.
///
/// Determinism checks (as `ekt_think`, unless `EKT_THINK_UNCHECKED`): the
/// `npc_id` order check covers the range's rows and the boundary with the
/// row before `first_row`, so the ranges of a split batch check each
/// adjacent pair once (O(batch_rows) in all). The tick check accepts the
/// thinker's current tick as well as a newer one (the ranges of one batch
/// may share a thinker); only a later `ekt_think`, or a range call with a
/// newer tick, advances it. A batch repeated through range calls with the
/// same tick is therefore not detected: a game that decides each tick in
/// one call should use `ekt_think`.
///
/// # Safety
/// As `ekt_think`. Ranges decided at the same time must not overlap.
#[no_mangle]
pub unsafe extern "C" fn ekt_think_range(
    thinker: *mut EktThinker,
    args: *const EktThinkArgs,
    first_row: u32,
    row_count: u32,
) -> EktStatus {
    // SAFETY: forwarded caller contract.
    guard(|| unsafe { think_with_args(thinker, args, Some((first_row, row_count))) })
}

/// A caller array of `n` `T` as a slice: NULL only when `n == 0`.
///
/// # Safety
/// `p` valid for `n` reads when `n > 0`.
unsafe fn opt_slice<'a, T>(p: *const T, n: usize, what: &str) -> Result<&'a [T], EktStatus> {
    if n == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err(fail(EktStatus::NullPointer, what));
    }
    // SAFETY: non-null, valid for `n` reads by contract.
    unsafe { aligned_slice(p, n, what) }
}

/// The byte range of `n` values of `T` at `p` (for overlap checks).
fn range_of<T>(p: *const T, n: usize) -> Result<(usize, usize), EktStatus> {
    let bytes = n
        .checked_mul(std::mem::size_of::<T>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| fail(EktStatus::InvalidArgument, "array too large"))?;
    let end = (p as usize)
        .checked_add(bytes)
        .ok_or_else(|| fail(EktStatus::InvalidArgument, "array wraps address space"))?;
    Ok((p as usize, end))
}

/// `why_size` values accepted: the size of each published `EktWhy`
/// version (index = version - 1). A later version appends its size; the
/// library then writes the version the caller's size names.
const EKT_WHY_SIZES: [usize; 1] = [std::mem::size_of::<EktWhy>()];

impl EktThinkArgs {
    /// Every field 0 / NULL (`struct_size` too).
    const ZERO: Self = Self {
        struct_size: 0,
        batch_rows: 0,
        brain: ptr::null(),
        adapter: ptr::null(),
        inputs: EktTensorView {
            data: ptr::null(),
            len: 0,
        },
        row_stride: 0,
        npcs: ptr::null(),
        out_decisions: ptr::null_mut(),
        out_traces: ptr::null_mut(),
        max_traces_out: 0,
        out_report: ptr::null_mut(),
        state_version: 0,
        life: ptr::null_mut(),
        residents: ptr::null(),
        pulse: 0,
        input_format: 0,
        why_size: 0,
        fixed_inputs: ptr::null(),
        fixed_input_len: 0,
        candidate_runs: ptr::null(),
        candidate_list: ptr::null(),
        candidate_count: 0,
        out_candidate: ptr::null_mut(),
        outcomes: ptr::null(),
        out_why: ptr::null_mut(),
        flags: 0,
        out_row_status: ptr::null_mut(),
        #[cfg(target_pointer_width = "32")]
        out_row_status_pad: 0,
        out_modes: ptr::null_mut(),
        #[cfg(target_pointer_width = "32")]
        out_modes_pad: 0,
        target_features_extra: ptr::null(),
        #[cfg(target_pointer_width = "32")]
        target_features_extra_pad: 0,
        reserved3: [0; 4],
    };

    /// The smaller `struct_size`s accepted (an older header's): where each
    /// field from `out_traces` on starts. A size ending at `flags` (a
    /// header from before it) reads `flags` as 0: the checks on.
    const FIELD_STARTS: [usize; 22] = {
        use std::mem::offset_of;
        [
            offset_of!(Self, out_traces),
            offset_of!(Self, max_traces_out),
            offset_of!(Self, out_report),
            offset_of!(Self, state_version),
            offset_of!(Self, life),
            offset_of!(Self, residents),
            offset_of!(Self, pulse),
            offset_of!(Self, input_format),
            offset_of!(Self, why_size),
            offset_of!(Self, fixed_inputs),
            offset_of!(Self, fixed_input_len),
            offset_of!(Self, candidate_runs),
            offset_of!(Self, candidate_list),
            offset_of!(Self, candidate_count),
            offset_of!(Self, out_candidate),
            offset_of!(Self, outcomes),
            offset_of!(Self, out_why),
            offset_of!(Self, flags),
            offset_of!(Self, out_row_status),
            offset_of!(Self, out_modes),
            offset_of!(Self, target_features_extra),
            offset_of!(Self, reserved3),
        ]
    };
}

/// Shared body of `ekt_think` and `ekt_think_range` (`range` = first row
/// and row count).
/// Read a caller's `EktThinkArgs` as its `struct_size` says (see its
/// Versioning note): fields past a shorter struct read as 0; a longer one
/// must be 0 past this library's struct; `reserved` 0, `flags` known.
unsafe fn read_think_args(args: *const EktThinkArgs) -> Result<EktThinkArgs, EktStatus> {
    if args.is_null() {
        return Err(fail(EktStatus::NullPointer, "args is NULL"));
    }
    if !args.is_aligned() {
        return Err(fail(EktStatus::InvalidArgument, "args is misaligned"));
    }
    let known = std::mem::size_of::<EktThinkArgs>();
    // SAFETY: non-null, aligned; the first word is valid by contract.
    let size = unsafe { args.cast::<u32>().read() } as usize;
    if size < known && !EktThinkArgs::FIELD_STARTS.contains(&size) {
        return Err(fail(
            EktStatus::InvalidArgument,
            "args->struct_size is not a size of EktThinkArgs (it must end where a field \
             starts, at or past out_traces)",
        ));
    }
    if size > known {
        // SAFETY: valid for `struct_size` bytes by contract.
        let tail =
            unsafe { std::slice::from_raw_parts(args.cast::<u8>().add(known), size - known) };
        if tail.iter().any(|&b| b != 0) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "args sets a field this library does not know (newer header?)",
            ));
        }
    }
    // An older caller's struct is shorter: copy the bytes it has and read
    // every field past them as 0 (off). Never read past `struct_size`.
    let mut a = EktThinkArgs::ZERO;
    // SAFETY: `args` valid for `size` bytes by contract; `a` is a distinct
    // local of `known >= size.min(known)` bytes; every field of
    // `EktThinkArgs` is valid for any bit pattern copied from a caller's
    // `EktThinkArgs` (integers and raw pointers).
    unsafe {
        ptr::copy_nonoverlapping(
            args.cast::<u8>(),
            ptr::addr_of_mut!(a).cast::<u8>(),
            size.min(known),
        );
    }
    if a.reserved3 != [0; 4] {
        return Err(fail(EktStatus::InvalidArgument, "args->reserved3 is not 0"));
    }
    #[cfg(target_pointer_width = "32")]
    if a.out_row_status_pad != 0 || a.out_modes_pad != 0 || a.target_features_extra_pad != 0 {
        return Err(fail(
            EktStatus::InvalidArgument,
            "args: the pad word after a pointer field is not 0",
        ));
    }
    if a.flags & !(EKT_THINK_UNCHECKED | EKT_THINK_RESET_TICK | EKT_THINK_STRICT) != 0 {
        return Err(fail(
            EktStatus::InvalidArgument,
            "args->flags has an unknown bit",
        ));
    }
    Ok(a)
}

/// Validate and bind an optional `EktTargetFeaturesExtra` pointer into
/// `(ExtraTargetFeatures, [row_byte_range, cand_byte_range])`.
///
/// # Safety
/// If `ptr` is non-NULL it must be aligned and readable for `struct_size` bytes,
/// and any non-NULL `row_features` / `cand_features` pointers must be aligned
/// and valid for `rows * 32 * count` / `cand_count * count` float reads.
type TargetFeaturesExtraRead<'a> = (
    Option<ekit_core::ExtraTargetFeatures<'a>>,
    [(usize, usize); 2],
);

unsafe fn read_target_features_extra<'a>(
    ptr: *const EktTargetFeaturesExtra,
    rows: usize,
    cand_count: usize,
    has_runs: bool,
) -> Result<TargetFeaturesExtraRead<'a>, EktStatus> {
    if ptr.is_null() {
        return Ok((None, [(0, 0), (0, 0)]));
    }
    if !ptr.is_aligned() {
        return Err(fail(
            EktStatus::InvalidArgument,
            "target_features_extra is misaligned",
        ));
    }
    let known = std::mem::size_of::<EktTargetFeaturesExtra>();
    // SAFETY: non-null, aligned; first word readable by contract.
    let size = unsafe { ptr.cast::<u32>().read() } as usize;
    if size != known {
        return Err(fail(
            EktStatus::InvalidArgument,
            "target_features_extra->struct_size does not match sizeof(EktTargetFeaturesExtra)",
        ));
    }
    // SAFETY: `size == known`, non-null, aligned.
    let ex = unsafe { ptr.read() };
    if ex.reserved != [0; 4] {
        return Err(fail(
            EktStatus::InvalidArgument,
            "target_features_extra->reserved is not 0",
        ));
    }
    let count = ex.count as usize;
    if count > EKT_MAX_SIDE_TARGET_FEATURES {
        return Err(fail(
            EktStatus::ShapeMismatch,
            "target_features_extra->count exceeds EKT_MAX_SIDE_TARGET_FEATURES (12)",
        ));
    }
    if count == 0 {
        if !ex.row_features.is_null() || !ex.cand_features.is_null() {
            return Err(fail(
                EktStatus::ShapeMismatch,
                "target_features_extra->count is 0 with non-NULL feature pointers",
            ));
        }
        return Ok((
            Some(ekit_core::ExtraTargetFeatures {
                count: 0,
                row_features: &[],
                cand_features: &[],
            }),
            [(0, 0), (0, 0)],
        ));
    }
    let (row_features, row_range) = if ex.row_features.is_null() {
        (&[][..], (0, 0))
    } else {
        let len = rows
            .checked_mul(ekit_core::MAX_TARGETS)
            .and_then(|n| n.checked_mul(count))
            .ok_or_else(|| {
                fail(
                    EktStatus::CapacityExceeded,
                    "extra row_features length overflow",
                )
            })?;
        // SAFETY: aligned, valid for `len` float reads by contract.
        let slice =
            unsafe { aligned_slice(ex.row_features, len, "target_features_extra->row_features")? };
        (slice, range_of(ex.row_features, len)?)
    };
    let (cand_features, cand_range) = if ex.cand_features.is_null() {
        (&[][..], (0, 0))
    } else {
        if !has_runs {
            return Err(fail(
                EktStatus::ShapeMismatch,
                "target_features_extra->cand_features provided without candidate_runs",
            ));
        }
        let len = cand_count.checked_mul(count).ok_or_else(|| {
            fail(
                EktStatus::CapacityExceeded,
                "extra cand_features length overflow",
            )
        })?;
        // SAFETY: aligned, valid for `len` float reads by contract.
        let slice = unsafe {
            aligned_slice(
                ex.cand_features,
                len,
                "target_features_extra->cand_features",
            )?
        };
        (slice, range_of(ex.cand_features, len)?)
    };
    Ok((
        Some(ekit_core::ExtraTargetFeatures {
            count,
            row_features,
            cand_features,
        }),
        [row_range, cand_range],
    ))
}

/// The rows of an `ekt_think` call are exactly the batch: `given` values
/// for `rows` rows of `width`. A buffer of another length means the
/// caller's row width and the brain's disagree (or its row count and
/// `batch_rows` do): deciding the rows that happen to fit would hide it.
///
/// Out of line, like the two copies below: a think call must fit a small
/// job-thread stack, and in an unoptimised build every local of
/// `think_with_args` is in its frame for the whole call.
#[inline(never)]
fn check_input_len(
    float_rows: bool,
    given: usize,
    rows: usize,
    width: usize,
) -> Result<(), EktStatus> {
    if rows.checked_mul(width) == Some(given) {
        return Ok(());
    }
    Err(fail_fmt(
        EktStatus::ShapeMismatch,
        format_args!(
            "{} is {given} values; batch_rows {rows} rows of {width} need exactly {}",
            if float_rows {
                "inputs.len"
            } else {
                "fixed_input_len"
            },
            rows as u128 * width as u128,
        ),
    ))
}

/// No output byte range of a think call overlaps an input's or another
/// output's (empty ranges aside).
#[inline(never)]
fn check_outputs_apart(outs: &[(usize, usize)], ins: &[(usize, usize)]) -> Result<(), EktStatus> {
    let nonempty = |r: &(usize, usize)| r.1 > r.0;
    for (i, o) in outs.iter().enumerate().filter(|(_, o)| nonempty(o)) {
        let clash = ins.iter().filter(|r| nonempty(r)).any(|r| overlaps(*o, *r))
            || outs[i + 1..]
                .iter()
                .filter(|r| nonempty(r))
                .any(|r| overlaps(*o, *r));
        if clash {
            return Err(fail(
                EktStatus::InvalidArgument,
                "an output of args overlaps an input or another output",
            ));
        }
    }
    Ok(())
}

/// The pointer checks of `args` that need no slice: no output overlaps an
/// input or another output, and the two per-row status arrays are aligned.
/// `b` is `batch_rows`; `in_range` the input rows' bytes; `runs`,
/// `outcomes` and `residents` what the call reads of those arrays.
#[inline(never)]
fn check_args_apart(
    a: &EktThinkArgs,
    b: usize,
    in_range: (usize, usize),
    runs: bool,
    outcomes: bool,
    residents: usize,
    extra_ranges: [(usize, usize); 2],
) -> Result<(), EktStatus> {
    let rows_if = |set: bool| if set { b } else { 0 };
    let outs = [
        range_of(a.out_decisions, b)?,
        range_of(a.out_candidate, rows_if(!a.out_candidate.is_null()))?,
        range_of(a.out_why, rows_if(!a.out_why.is_null()))?,
        range_of(a.out_traces, a.max_traces_out)?,
        range_of(a.out_report, usize::from(!a.out_report.is_null()))?,
        range_of(a.out_row_status, rows_if(!a.out_row_status.is_null()))?,
        range_of(a.out_modes, rows_if(!a.out_modes.is_null()))?,
    ];
    let ins = [
        in_range,
        range_of(a.npcs, b)?,
        range_of(a.candidate_runs, rows_if(runs))?,
        range_of(a.candidate_list, a.candidate_count)?,
        range_of(a.outcomes, rows_if(outcomes))?,
        range_of(a.residents, residents)?,
        extra_ranges[0],
        extra_ranges[1],
    ];
    check_outputs_apart(&outs, &ins)?;
    if !a.out_row_status.is_aligned() {
        return Err(fail(
            EktStatus::InvalidArgument,
            "out_row_status is misaligned for its element type",
        ));
    }
    if !a.out_modes.is_aligned() {
        return Err(fail(
            EktStatus::InvalidArgument,
            "out_modes is misaligned for its element type",
        ));
    }
    Ok(())
}

/// `EktThinkArgs::out_row_status` and `out_modes` after the call: the
/// thinker keeps a status and a mode per row of the call it just decided
/// (a range call: per row of the range), written at `lo..lo + n` of the
/// caller's arrays. The slices are made here, after the think call, so they
/// are not in `think_with_args`'s frame while it runs.
///
/// # Safety
/// Each pointer NULL, or aligned ([`check_args_apart`]) and valid for
/// `lo + n` writes that nothing else uses during the call.
#[inline(never)]
unsafe fn copy_row_status_and_modes(
    thinker: &CpuThinker,
    status: *mut u32,
    modes: *mut EktModeState,
    lo: usize,
    n: usize,
) {
    if !status.is_null() {
        // SAFETY: the function's contract.
        let out = unsafe { std::slice::from_raw_parts_mut(status.add(lo), n) };
        for (d, &s) in out.iter_mut().zip(thinker.row_status()) {
            *d = s as u32;
        }
    }
    if !modes.is_null() {
        // SAFETY: the function's contract; `EktModeState` mirrors the core
        // type.
        let out = unsafe {
            std::slice::from_raw_parts_mut(modes.cast::<ekit_core::ModeState>().add(lo), n)
        };
        for (d, &m) in out.iter_mut().zip(thinker.row_modes()) {
            *d = m;
        }
    }
}

unsafe fn think_with_args(
    thinker: *mut EktThinker,
    args: *const EktThinkArgs,
    range: Option<(u32, u32)>,
) -> Result<(), EktStatus> {
    // SAFETY: forwarded caller contract.
    let Some(p) = unsafe { prepare_think(thinker, args, range) }? else {
        // An empty batch or range: done, nothing decided.
        return Ok(());
    };
    let rep = match range {
        None => p.th.think(p.brain, p.args, p.out),
        Some((first, count)) => p.th.think_range(p.brain, p.args, p.out, first, count),
    };
    let rep = match rep {
        Ok(rep) => rep,
        Err(e) => {
            if matches!(e, CoreError::BadRow { .. }) {
                // The rows were looked at: every row's status is known.
                // SAFETY: as below.
                unsafe {
                    copy_row_status_and_modes(p.th, p.out_row_status, ptr::null_mut(), p.lo, p.n)
                };
            }
            return Err(map_err(e));
        }
    };
    // SAFETY: checked by `check_args_apart`; `lo + n <= b` entries valid
    // by contract, apart from every other array.
    unsafe { copy_row_status_and_modes(p.th, p.out_row_status, p.out_modes, p.lo, p.n) };
    let traces = p.th.traces();
    let n_copy = traces.len().min(p.max_traces_out);
    if n_copy > 0 {
        // SAFETY: non-null, aligned, valid for `max_traces_out` writes.
        unsafe {
            ptr::copy_nonoverlapping(
                traces.as_ptr().cast::<EktTraceEntry>(),
                p.out_traces,
                n_copy,
            );
        }
    }
    if !p.out_report.is_null() {
        let r = EktThinkReport {
            reserved_tail3: Default::default(),
            used_threads: rep.used_threads,
            think_options: rep.think_options,
            rows_nonfinite: rep.rows_nonfinite,
            rows_processed: rep.rows_processed,
            rows_failed: rep.rows_failed,
            rows_no_legal: rep.rows_no_legal,
            trace_count: n_copy as u32,
            used_gpu: rep.used_gpu,
            reserved: 0,
            measured_cpu_ns: rep.measured_cpu_ns,
            state_version: rep.state_version,
        };
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { p.out_report.write(r) };
    }
    Ok(())
}

/// A checked `EktThinkArgs`, ready for the core call.
struct PreparedThink<'a> {
    th: &'a mut CpuThinker,
    brain: &'a Brain,
    args: ThinkArgs<'a>,
    out: ThinkOut<'a>,
    out_traces: *mut EktTraceEntry,
    max_traces_out: usize,
    out_report: *mut EktThinkReport,
    out_row_status: *mut u32,
    out_modes: *mut EktModeState,
    /// The rows this call writes: `lo..lo + n` of the caller's arrays.
    lo: usize,
    n: usize,
}

/// An empty `ekt_think` (`batch_rows == 0`) or `ekt_think_range`
/// (`row_count == 0`): not a tick and nothing decided. It succeeds unless
/// `EKT_THINK_STRICT` is set (a count that was never filled is caught in a
/// development build), the range starts past the batch, or an empty batch
/// hands in input values for rows that are not there. The report (zeroed by the
/// caller) gets the call's `state_version`; no array is read or written,
/// so each may be NULL.
///
/// # Safety
/// `a.out_report` NULL, or aligned and writable (checked by the caller).
unsafe fn empty_call(a: &EktThinkArgs, first: u32) -> Result<(), EktStatus> {
    if a.flags & EKT_THINK_STRICT != 0 {
        return Err(fail(
            EktStatus::ShapeMismatch,
            "batch_rows (or row_count) must be >= 1 with EKT_THINK_STRICT",
        ));
    }
    if first > a.batch_rows {
        return Err(fail(
            EktStatus::InvalidArgument,
            "row range outside the batch",
        ));
    }
    // A range's arrays cover the whole batch; an empty batch has no rows.
    if a.batch_rows == 0 && (a.inputs.len != 0 || a.fixed_input_len != 0) {
        return Err(fail(
            EktStatus::ShapeMismatch,
            "an empty batch takes no input values (inputs.len and fixed_input_len must be 0)",
        ));
    }
    if !a.out_report.is_null() {
        let r = EktThinkReport {
            state_version: a.state_version,
            ..EktThinkReport::default()
        };
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { a.out_report.write(r) };
    }
    Ok(())
}

/// `think_with_args`'s checks. Its own function so that its locals are off
/// the stack while the thinker decides (unoptimized builds give every
/// temporary its own slot, and a console job thread's stack is small).
/// `None`: an empty batch or range, answered here (the report written,
/// nothing else).
unsafe fn prepare_think<'a>(
    thinker: *mut EktThinker,
    args: *const EktThinkArgs,
    range: Option<(u32, u32)>,
) -> Result<Option<PreparedThink<'a>>, EktStatus> {
    // SAFETY: caller contract on `args`.
    let a = unsafe { read_think_args(args) }?;
    if !a.out_report.is_null() {
        if !a.out_report.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
        }
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { a.out_report.write(EktThinkReport::default()) };
    }
    // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
    let th = unsafe { thinker.as_mut() }
        .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
    // SAFETY: NULL rejected; liveness is caller contract.
    let br =
        unsafe { a.brain.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
    // SAFETY: NULL or live by contract.
    let ad = unsafe { a.adapter.as_ref() }.map(|x| &x.inner);
    let b = a.batch_rows as usize;
    let (first, count) = range.unwrap_or((0, a.batch_rows));
    if count == 0 {
        // SAFETY: `a.out_report` checked above.
        unsafe { empty_call(&a, first) }?;
        return Ok(None);
    }
    // The range first: a range past the batch's end (one that wraps u32
    // too) is a range error whatever `max_batch` is.
    if u64::from(first) + u64::from(count) > u64::from(a.batch_rows) {
        return Err(fail(
            EktStatus::InvalidArgument,
            "row range outside the batch",
        ));
    }
    if count > th.inner.max_batch() {
        return Err(fail(
            EktStatus::CapacityExceeded,
            if range.is_some() {
                "row_count exceeds the thinker's max_batch"
            } else {
                "batch_rows exceeds the thinker's max_batch"
            },
        ));
    }
    if range.is_some() && !a.life.is_null() {
        return Err(fail(
            EktStatus::InvalidArgument,
            "ekt_think_range does not split life batches: use ekt_think",
        ));
    }
    if a.npcs.is_null() {
        return Err(fail(EktStatus::NullPointer, "npcs is NULL"));
    }
    if a.out_decisions.is_null() {
        return Err(fail(EktStatus::NullPointer, "out_decisions is NULL"));
    }
    if a.max_traces_out > 0 && a.out_traces.is_null() {
        return Err(fail(EktStatus::NullPointer, "out_traces is NULL"));
    }
    // Inputs.
    let float_rows = match a.input_format {
        EKT_INPUT_F32 => {
            if !a.fixed_inputs.is_null() || a.fixed_input_len != 0 {
                return Err(fail(
                    EktStatus::InvalidArgument,
                    "fixed_inputs set with input_format EKT_INPUT_F32",
                ));
            }
            true
        }
        EKT_INPUT_Q16_16 | EKT_INPUT_Q48_16 => {
            if a.inputs.len != 0 {
                return Err(fail(
                    EktStatus::InvalidArgument,
                    "inputs set with a fixed-point input_format",
                ));
            }
            false
        }
        _ => return Err(fail(EktStatus::InvalidArgument, "unknown input_format")),
    };
    let one = [a.inputs];
    // SAFETY: valid 1-element stack array; caller contract on the view.
    let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
    // SAFETY (all slices below): non-null where a count is non-zero,
    // aligned (checked), valid for their counts by contract; the Ekt*
    // types share their `#[repr(C)]` layout with the core types.
    let (inputs, in_range) = unsafe {
        match a.input_format {
            EKT_INPUT_Q16_16 => {
                let p = a.fixed_inputs.cast::<i32>();
                let s = opt_slice(p, a.fixed_input_len, "fixed_inputs is NULL or misaligned")?;
                (Inputs::Q16_16(s), range_of(p, a.fixed_input_len)?)
            }
            EKT_INPUT_Q48_16 => {
                let p = a.fixed_inputs.cast::<i64>();
                let s = opt_slice(p, a.fixed_input_len, "fixed_inputs is NULL or misaligned")?;
                (Inputs::Q48_16(s), range_of(p, a.fixed_input_len)?)
            }
            _ => (
                Inputs::F32(ins[0]),
                range_of(ins[0].as_ptr(), ins[0].len())?,
            ),
        }
    };
    debug_assert!(float_rows == matches!(inputs, Inputs::F32(_)));
    let width = match ad {
        Some(_) => a.row_stride,
        None => br.inner.feature_count() as usize,
    };
    check_input_len(float_rows, inputs.len(), b, width)?;
    let npcs: &[NpcCandidates] =
        unsafe { aligned_slice(a.npcs.cast::<NpcCandidates>(), b, "npcs")? };
    let runs: Option<&[ekit_core::CandidateRun]> = if a.candidate_runs.is_null() {
        if a.candidate_count != 0 {
            return Err(fail(
                EktStatus::InvalidArgument,
                "candidate_list set without candidate_runs",
            ));
        }
        None
    } else {
        Some(unsafe {
            aligned_slice(
                a.candidate_runs.cast::<ekit_core::CandidateRun>(),
                b,
                "candidate_runs",
            )?
        })
    };
    let list: &[ekit_core::Candidate] = unsafe {
        opt_slice(
            a.candidate_list.cast::<ekit_core::Candidate>(),
            a.candidate_count,
            "candidate_list is NULL or misaligned",
        )?
    };
    let outcomes: Option<&[u32]> = if a.outcomes.is_null() {
        None
    } else {
        Some(unsafe { aligned_slice(a.outcomes, b, "outcomes")? })
    };
    let residents: &[u32] = if a.life.is_null() {
        &[]
    } else {
        if a.residents.is_null() {
            return Err(fail(EktStatus::NullPointer, "residents is NULL"));
        }
        unsafe { aligned_slice(a.residents, b, "residents")? }
    };
    if !a.out_why.is_null() && !EKT_WHY_SIZES.contains(&(a.why_size as usize)) {
        return Err(fail(
            EktStatus::InvalidArgument,
            "why_size is not the size of a published EktWhy version",
        ));
    }
    if a.max_traces_out > 0 && !a.out_traces.is_aligned() {
        return Err(fail(EktStatus::InvalidArgument, "out_traces is misaligned"));
    }
    let (extra_tf, extra_ranges) = unsafe {
        read_target_features_extra(
            a.target_features_extra,
            b,
            a.candidate_count,
            runs.is_some(),
        )?
    };
    // No output may overlap an input or another output.
    check_args_apart(
        &a,
        b,
        in_range,
        runs.is_some(),
        outcomes.is_some(),
        residents.len(),
        extra_ranges,
    )?;
    // The `&mut` output slices cover only the rows this call writes
    // (`first..first + count`): `ekt_think_range` workers share the
    // caller's output arrays, so a slice over the whole batch would alias
    // another worker's. `first + count <= batch_rows` was checked above, so
    // each offset stays inside the caller's `batch_rows`-entry array.
    let (lo, n) = (first as usize, count as usize);
    // SAFETY: non-null (checked); `lo + n <= b` entries valid by contract.
    let decs: &mut [Decision] = unsafe {
        aligned_slice_mut(
            a.out_decisions.cast::<Decision>().add(lo),
            n,
            "out_decisions",
        )?
    };
    let out_candidate: Option<&mut [u32]> = if a.out_candidate.is_null() {
        None
    } else {
        // SAFETY: as above.
        Some(unsafe { aligned_slice_mut(a.out_candidate.add(lo), n, "out_candidate")? })
    };
    let why: Option<&mut [ekit_core::Why]> = if a.out_why.is_null() {
        None
    } else {
        // SAFETY: as above.
        Some(unsafe {
            aligned_slice_mut(a.out_why.cast::<ekit_core::Why>().add(lo), n, "out_why")?
        })
    };
    let mut targs = ThinkArgs::new(npcs, inputs)
        .maybe_adapter(ad, a.row_stride)
        .state_version(a.state_version)
        .checked(a.flags & EKT_THINK_UNCHECKED == 0)
        .reset_tick(a.flags & EKT_THINK_RESET_TICK != 0)
        .strict(a.flags & EKT_THINK_STRICT != 0);
    if let Some(r) = runs {
        targs = targs.candidates(r, list);
    }
    if let Some(o) = outcomes {
        targs = targs.outcomes(o);
    }
    if let Some(ex) = extra_tf {
        targs = targs.with_extra_target_features(ex);
    }
    if !a.life.is_null() {
        // SAFETY: non-null; liveness/exclusivity is caller contract.
        let lt = unsafe { &mut (*a.life).inner };
        targs = targs.life(lt, residents, a.pulse);
    }
    let out = ThinkOut {
        decisions: decs,
        candidate: out_candidate,
        why,
    };
    Ok(Some(PreparedThink {
        th: &mut th.inner,
        brain: &br.inner,
        args: targs,
        out,
        out_traces: a.out_traces,
        max_traces_out: a.max_traces_out,
        out_report: a.out_report,
        out_row_status: a.out_row_status,
        out_modes: a.out_modes,
        lo,
        n,
    }))
}

/// Deprecated: use `ekt_think` (the same decisions, bit for bit; this call
/// runs the same path). Kept because v0.1.0 declared it.
///
/// Run a deterministic, zero-allocation CPU batch decision pass over `batch_rows`
/// NPCs, writing `(verb_id, action_id, target_id, waypoint_id, score)` into `out_decisions`,
/// sampled traces into `out_traces` (up to `max_traces_out`), and the self-timed
/// report (`measured_cpu_ns`) into `*out_report`. `adapter` may be NULL when
/// `raw_or_features` already holds `[batch_rows * feature_count]` features.
///
/// Each row's candidates carry its legal list (`legal_verbs`, `legal_count`):
/// only those verbs can win, and `verb_id` is the index into that list. Every
/// legal verb is scored against every legal target (game `target_scores` plus
/// the brain's `target` weights on `target_features`); the chosen verb returns
/// its own best target.
///
/// `out_decisions` is in/out: on entry it holds each NPC's last decision, and a
/// row that fails (bad observation row, or no legal verb) keeps it, with
/// `verb_id` re-indexed into this batch's list (`EKT_NO_ID` if the kept verb is
/// no longer listed). `state_version`
/// is the game's world version for this batch; it is echoed in
/// `out_report->state_version` for `ekt_decisions_apply`.
///
/// # Safety
/// `thinker` and `brain` must be live handles; `adapter` NULL or a live handle;
/// `raw_or_features` valid for its `len` float reads;
/// `candidates` valid for `batch_rows` reads; `out_decisions` valid for
/// `batch_rows` writes; `out_traces` NULL (when `max_traces_out == 0`) or valid
/// for `max_traces_out` writes; `out_report` NULL or valid for a write.
#[deprecated(note = "use ekt_think")]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_thinker_think_cpu(
    thinker: *mut EktThinker,
    brain: *const EktBrain,
    state_version: u64,
    adapter: *const EktAdapter,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut EktDecision,
    out_traces: *mut EktTraceEntry,
    max_traces_out: usize,
    out_report: *mut EktThinkReport,
) -> EktStatus {
    // SAFETY: forwarded caller contract.
    guard(|| unsafe {
        think_common(
            thinker,
            brain,
            state_version,
            adapter,
            raw_or_features,
            row_stride,
            candidates,
            batch_rows,
            out_decisions,
            out_traces,
            max_traces_out,
            out_report,
            ThinkPath::Cpu,
        )
    })
}

/// `ekt_thinker_think_cpu` for a squad (brain format 16): the brain's
/// `token`, `role` and target hysteresis lines coordinate the rows of this
/// batch. `squad_rows` (`batch_rows` entries, in/out) is each row's
/// `EktSquadRow`, kept by the game beside its decision.
///
/// Roles are shared out per `squad_id` (role lines in order, the role's
/// `prefer` feature, last pulse's holder counting `role_switch_cost`
/// extra, then `npc_id`), and `role_bias` / `only_role` apply. Each verb's
/// target choice favours last pulse's target (`target_keep_bonus +
/// target_switch_cost`) and holds it for `target_min_commit` pulses. After
/// every row has picked, each token pool grants at most `max` tokens (per
/// target with `per_target`): last pulse's holders that still want it,
/// then by score, the verb's `token_priority` feature and `npc_id`; a row
/// left without one picks again without that verb. A row that keeps its
/// decision keeps its token while that decision needs it.
///
/// No result depends on row order (give each NPC of a batch its own
/// `npc_id`). A failed row keeps its decision and its squad row. CPU only,
/// on the caller's thread; allocates nothing. A brain without squad lines
/// decides exactly as with `ekt_thinker_think_cpu`.
///
/// # Safety
/// As `ekt_thinker_think_cpu`; `squad_rows` valid for `batch_rows` reads
/// and writes and not overlapping `candidates` or `out_decisions`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_thinker_think_squad(
    thinker: *mut EktThinker,
    brain: *const EktBrain,
    state_version: u64,
    adapter: *const EktAdapter,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    squad_rows: *mut EktSquadRow,
    batch_rows: u32,
    out_decisions: *mut EktDecision,
    out_traces: *mut EktTraceEntry,
    max_traces_out: usize,
    out_report: *mut EktThinkReport,
) -> EktStatus {
    // SAFETY: forwarded caller contract.
    guard(|| unsafe {
        think_common(
            thinker,
            brain,
            state_version,
            adapter,
            raw_or_features,
            row_stride,
            candidates,
            batch_rows,
            out_decisions,
            out_traces,
            max_traces_out,
            out_report,
            ThinkPath::Squad(squad_rows),
        )
    })
}

/// Fill `out` with the starting `EktSquadRow`: `squad_id` as given, every
/// other id `EKT_NO_ID`, every age 0.
///
/// # Safety
/// `out` must be valid for a write of `EktSquadRow` (NULL is refused).
#[no_mangle]
pub unsafe extern "C" fn ekt_squad_row_default(squad_id: u32, out: *mut EktSquadRow) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        if !out.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out is misaligned"));
        }
        let d = ekit_core::SquadRow {
            squad_id,
            ..ekit_core::SquadRow::default()
        };
        // SAFETY: non-null, aligned, valid for a write by contract; same layout.
        unsafe { out.cast::<ekit_core::SquadRow>().write(d) };
        Ok(())
    })
}

/// Deprecated: use `ekt_think` with `life` set (the same decisions, bit for
/// bit; this call runs the same path). Kept because v0.1.0 declared it.
///
/// `ekt_thinker_think_cpu` with long-term life.
///
/// `residents[r]` (`batch_rows` entries) is row `r`'s index in `life`; each
/// resident at most once per batch (not checked). For every valid row with at
/// least one legal verb the due life-goal
/// clock runs (no goal, goal complete, deadline passed, or the row's
/// `interrupt` flag started or cleared), every verb gets the active goal's
/// `goal_weight * advance` (+ `plan_bonus` for the plan's next step), and the
/// chosen verb advances the goal. When an interrupt clears, the saved goal is
/// active again with its progress; that pulse's trace says
/// `EKT_TRACE_REASON_RESUMED_GOAL` unless the reason is `INTERRUPT` or
/// `SUPERVISOR_VETO`. Rows with no legal verb do not touch their resident. The
/// trace's goal fields come from `life` when the brain has goals.
/// `pulse` is the game's sim pulse counter (drives deadlines). CPU only;
/// allocates nothing.
///
/// # Safety
/// As `ekt_thinker_think_cpu`; `life` a live handle used by one thread;
/// `residents` valid for `batch_rows` reads and not overlapping `out_decisions`.
#[deprecated(note = "use ekt_think with life")]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_thinker_think_life(
    thinker: *mut EktThinker,
    brain: *const EktBrain,
    life: *mut EktLife,
    residents: *const u32,
    pulse: u64,
    state_version: u64,
    adapter: *const EktAdapter,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut EktDecision,
    out_traces: *mut EktTraceEntry,
    max_traces_out: usize,
    out_report: *mut EktThinkReport,
) -> EktStatus {
    // SAFETY: forwarded caller contract.
    guard(|| unsafe {
        think_common(
            thinker,
            brain,
            state_version,
            adapter,
            raw_or_features,
            row_stride,
            candidates,
            batch_rows,
            out_decisions,
            out_traces,
            max_traces_out,
            out_report,
            ThinkPath::Life(life, residents, pulse),
        )
    })
}

/// Deprecated: use `ekt_think` (with candidate scoring for long target
/// lists). Kept because v0.1.0 declared it; it runs the same path.
///
/// `ekt_thinker_think_cpu` (or, with `life`, `ekt_thinker_think_life`) on
/// a compact batch: each NPC is one `EktCompactRow` (96 bytes) whose
/// targets, waypoints and legal verbs are runs of the flat `targets`,
/// `waypoints` and `legal_verbs` arrays, instead of a 1,156-byte
/// `EktNpcCandidates` with 32 target slots. Every listed target and
/// waypoint is legal. The batch decides bit for bit as the same rows written
/// in full. A row whose run is longer than its limit or past the end of its
/// array, or with a non-zero reserved word, fails the whole call
/// (`EKT_STATUS_CAPACITY_EXCEEDED` or `EKT_STATUS_INVALID_ARGUMENT`) before
/// anything is decided.
///
/// Allocates nothing for up to 1,024 rows (or `max_batch`, if smaller): the
/// expansion buffer is sized at create. For bigger compact batches call
/// `ekt_thinker_reserve_compact` once at load; otherwise the first such
/// call grows the buffer to its `batch_rows` (one allocation). `life` NULL
/// is the plain call (`residents` and `pulse` ignored).
///
/// # Safety
/// As `ekt_thinker_think_cpu` / `ekt_thinker_think_life`; `rows` valid for
/// `batch_rows` reads; `targets`, `waypoints` and `legal_verbs` valid for
/// their counts (NULL allowed for a count of 0).
#[deprecated(note = "use ekt_think with candidates")]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_thinker_think_compact(
    thinker: *mut EktThinker,
    brain: *const EktBrain,
    life: *mut EktLife,
    residents: *const u32,
    pulse: u64,
    state_version: u64,
    adapter: *const EktAdapter,
    raw_or_features: EktTensorView,
    row_stride: usize,
    rows: *const EktCompactRow,
    batch_rows: u32,
    targets: *const EktCompactTarget,
    target_count: usize,
    waypoints: *const EktCompactWaypoint,
    waypoint_count: usize,
    legal_verbs: *const u32,
    legal_count: usize,
    out_decisions: *mut EktDecision,
    out_traces: *mut EktTraceEntry,
    max_traces_out: usize,
    out_report: *mut EktThinkReport,
) -> EktStatus {
    guard(|| {
        /// A caller array as a slice: NULL is allowed for a count of 0.
        ///
        /// # Safety
        /// `p` valid for `n` reads when `n > 0`.
        unsafe fn arr<'a, T, U>(p: *const T, n: usize, what: &str) -> Result<&'a [U], EktStatus> {
            if n == 0 {
                return Ok(&[]);
            }
            if p.is_null() {
                return Err(fail(EktStatus::NullPointer, what));
            }
            if !p.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, what));
            }
            // SAFETY: non-null, aligned, valid for `n` reads by contract; `T`
            // and `U` have identical `#[repr(C)]` layout (asserted below).
            Ok(unsafe { std::slice::from_raw_parts(p.cast::<U>(), n) })
        }
        let max = {
            // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
            let th = unsafe { thinker.as_ref() }
                .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
            th.inner.max_batch() as usize
        };
        if batch_rows == 0 {
            return Err(fail(EktStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        if batch_rows as usize > max {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "batch_rows exceeds the thinker's max_batch",
            ));
        }
        let b = batch_rows as usize;
        // SAFETY: caller contract on each array and its count.
        let (rs, ts, ws, ls) = unsafe {
            (
                arr::<EktCompactRow, ekit_core::compact::CompactRow>(
                    rows,
                    b,
                    "rows is NULL or misaligned",
                )?,
                arr::<EktCompactTarget, ekit_core::compact::CompactTarget>(
                    targets,
                    target_count,
                    "targets is NULL or misaligned",
                )?,
                arr::<EktCompactWaypoint, ekit_core::compact::CompactWaypoint>(
                    waypoints,
                    waypoint_count,
                    "waypoints is NULL or misaligned",
                )?,
                arr::<u32, u32>(
                    legal_verbs,
                    legal_count,
                    "legal_verbs is NULL or misaligned",
                )?,
            )
        };
        // The expansion buffer is taken out of the thinker for the call, so the
        // full rows never alias the thinker think_common borrows.
        // SAFETY: non-null (checked above); exclusivity is caller contract.
        let mut buf = std::mem::take(unsafe { &mut (*thinker).compact });
        // Only past the reserved rows (see the doc): grows to this batch.
        if let Err(e) = grow_compact(&mut buf, b) {
            // SAFETY: as above.
            unsafe { (*thinker).compact = buf };
            return Err(e);
        }
        let result = ekit_core::compact::expand(rs, ts, ws, ls, &mut buf[..b])
            .map_err(map_err)
            .and_then(|()| {
                let path = if life.is_null() {
                    ThinkPath::Cpu
                } else {
                    ThinkPath::Life(life, residents, pulse)
                };
                // SAFETY: forwarded caller contract; `buf` holds `b` full rows.
                unsafe {
                    think_common(
                        thinker,
                        brain,
                        state_version,
                        adapter,
                        raw_or_features,
                        row_stride,
                        buf.as_ptr().cast::<EktNpcCandidates>(),
                        batch_rows,
                        out_decisions,
                        out_traces,
                        max_traces_out,
                        out_report,
                        path,
                    )
                }
            });
        // SAFETY: as above.
        unsafe { (*thinker).compact = buf };
        result
    })
}

/// Size the thinker's compact expansion buffer for `rows` compact rows
/// (at most its `max_batch`), so `ekt_thinker_think_compact` with up to that
/// many rows allocates nothing. A thinker holds 1,024 (or `max_batch`) from
/// create; call this at load for bigger compact batches. Never shrinks.
/// `EKT_STATUS_CAPACITY_EXCEEDED` above `max_batch` or without the memory
/// (about 1.1 KiB a row).
///
/// # Safety
/// `thinker` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_reserve_compact(
    thinker: *mut EktThinker,
    rows: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let t = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        if rows > t.inner.max_batch() {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "rows exceeds the thinker's max_batch",
            ));
        }
        grow_compact(&mut t.compact, rows as usize)
    })
}

/// Which thinker runs a `think_common` call.
enum ThinkPath {
    Cpu,
    /// `ekt_thinker_think_squad`: the rows' squad state (in/out).
    Squad(*mut EktSquadRow),
    /// `ekt_thinker_think_life`: the life table, the rows' residents, the pulse.
    Life(*mut EktLife, *const u32, u64),
    /// `ekt_thinker_think_routine`: the routine rows, the order board
    /// (NULL = none), the pulse.
    Routine(*mut EktRoutineRow, *mut EktOrderBoard, u64),
    /// `ekt_thinker_think_gpu`: the engine and the prepared GPU thinker.
    #[cfg(feature = "gpu")]
    Gpu(*mut EktEngine, *mut EktGpuThinker),
}

/// The `ThinkArgs` of a deprecated think call. Its own function so that
/// `think_common`'s stack frame, live for the whole decision, does not
/// hold each builder step's copy (unoptimized builds give every temporary
/// its own slot).
fn deprecated_args<'a>(
    cands: &'a [NpcCandidates],
    input: &'a [f32],
    ad: Option<&'a ObservationAdapter>,
    row_stride: usize,
    state_version: u64,
) -> ThinkArgs<'a> {
    ThinkArgs::new(cands, input)
        .maybe_adapter(ad, row_stride)
        .state_version(state_version)
        .timed(true)
}

/// Shared body of the think entry points (checks, then the core call).
#[allow(clippy::too_many_arguments)]
unsafe fn think_common(
    thinker: *mut EktThinker,
    brain: *const EktBrain,
    state_version: u64,
    adapter: *const EktAdapter,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut EktDecision,
    out_traces: *mut EktTraceEntry,
    max_traces_out: usize,
    out_report: *mut EktThinkReport,
    path: ThinkPath,
) -> Result<(), EktStatus> {
    {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(EktThinkReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let th = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        let br = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let ad = if adapter.is_null() {
            None
        } else {
            // SAFETY: non-null and live by contract.
            Some(&unsafe { &*adapter }.inner)
        };
        if candidates.is_null() {
            return Err(fail(EktStatus::NullPointer, "candidates is NULL"));
        }
        if !candidates.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "candidates is misaligned"));
        }
        if out_decisions.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_decisions is NULL"));
        }
        if !out_decisions.is_aligned() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "out_decisions is misaligned",
            ));
        }
        if max_traces_out > 0 {
            if out_traces.is_null() {
                return Err(fail(EktStatus::NullPointer, "out_traces is NULL"));
            }
            if !out_traces.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_traces is misaligned"));
            }
        }
        if batch_rows == 0 {
            return Err(fail(EktStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        if batch_rows > th.inner.max_batch() {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "batch_rows exceeds the thinker's max_batch",
            ));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let b = batch_rows as usize;
        let cand_range = byte_range(
            candidates as usize,
            b * (std::mem::size_of::<EktNpcCandidates>() / 4),
        )?;
        let dec_range = byte_range(
            out_decisions as usize,
            b * (std::mem::size_of::<EktDecision>() / 4),
        )?;
        if overlaps(cand_range, dec_range) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "out_decisions overlaps candidates",
            ));
        }
        let raw_range = byte_range(ins[0].as_ptr() as usize, ins[0].len())?;
        if overlaps(raw_range, dec_range) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "out_decisions overlaps raw_or_features",
            ));
        }
        if max_traces_out > 0 {
            let trace_range = byte_range(
                out_traces as usize,
                max_traces_out
                    .checked_mul(std::mem::size_of::<EktTraceEntry>() / 4)
                    .ok_or_else(|| fail(EktStatus::InvalidArgument, "max_traces_out overflow"))?,
            )?;
            if overlaps(dec_range, trace_range) || overlaps(cand_range, trace_range) {
                return Err(fail(
                    EktStatus::InvalidArgument,
                    "out_traces overlaps out_decisions or candidates",
                ));
            }
        }
        // `EktNpcCandidates` and `NpcCandidates`, `EktDecision` and `Decision`,
        // `EktTraceEntry` and `TraceEntry` have identical `#[repr(C)]` layout.
        // SAFETY: non-null, aligned, non-overlapping, and valid for `b` reads/writes by contract.
        let cands: &[NpcCandidates] =
            unsafe { aligned_slice(candidates.cast::<NpcCandidates>(), b, "candidates")? };
        let decs: &mut [Decision] =
            unsafe { aligned_slice_mut(out_decisions.cast::<Decision>(), b, "out_decisions")? };

        let rep = match path {
            ThinkPath::Squad(rows) => {
                if rows.is_null() {
                    return Err(fail(EktStatus::NullPointer, "squad_rows is NULL"));
                }
                if !rows.is_aligned() {
                    return Err(fail(EktStatus::InvalidArgument, "squad_rows is misaligned"));
                }
                let sq_range =
                    byte_range(rows as usize, b * (std::mem::size_of::<EktSquadRow>() / 4))?;
                if overlaps(sq_range, dec_range) || overlaps(sq_range, cand_range) {
                    return Err(fail(
                        EktStatus::InvalidArgument,
                        "squad_rows overlaps out_decisions or candidates",
                    ));
                }
                // SAFETY: non-null, aligned, non-overlapping, valid for `b`
                // reads/writes by contract; `EktSquadRow` and `SquadRow`
                // share their `#[repr(C)]` layout.
                let sq: &mut [ekit_core::SquadRow] = unsafe {
                    std::slice::from_raw_parts_mut(rows.cast::<ekit_core::SquadRow>(), b)
                };
                th.inner.think_squad(
                    &br.inner,
                    state_version,
                    ad,
                    ins[0],
                    row_stride,
                    cands,
                    sq,
                    decs,
                    batch_rows,
                )
            }
            // The deprecated calls run the `ekt_think` path.
            ThinkPath::Cpu => th.inner.think(
                &br.inner,
                deprecated_args(cands, ins[0], ad, row_stride, state_version),
                ThinkOut::new(decs),
            ),
            #[cfg(feature = "gpu")]
            ThinkPath::Gpu(engine, gpu) => {
                // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
                let e = unsafe { engine.as_mut() }
                    .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
                let g = unsafe { gpu.as_mut() }
                    .ok_or_else(|| fail(EktStatus::NullPointer, "gpu_thinker is NULL"))?;
                g.inner.think_batch(
                    &mut e.inner,
                    &br.inner,
                    &mut th.inner,
                    state_version,
                    ad,
                    ins[0],
                    row_stride,
                    cands,
                    decs,
                    batch_rows,
                )
            }
            ThinkPath::Life(lp, residents, pulse) => {
                // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
                let lt = unsafe { lp.as_mut() }
                    .ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
                if residents.is_null() {
                    return Err(fail(EktStatus::NullPointer, "residents is NULL"));
                }
                if !residents.is_aligned() {
                    return Err(fail(EktStatus::InvalidArgument, "residents is misaligned"));
                }
                let res_range = byte_range(residents as usize, b)?;
                if overlaps(res_range, dec_range) {
                    return Err(fail(
                        EktStatus::InvalidArgument,
                        "out_decisions overlaps residents",
                    ));
                }
                // SAFETY: non-null, aligned, valid for `b` reads by contract.
                let res = unsafe { aligned_slice(residents, b, "residents")? };
                th.inner.think(
                    &br.inner,
                    deprecated_args(cands, ins[0], ad, row_stride, state_version).life(
                        &mut lt.inner,
                        res,
                        pulse,
                    ),
                    ThinkOut::new(decs),
                )
            }
            ThinkPath::Routine(rows, board, pulse) => {
                if rows.is_null() {
                    return Err(fail(EktStatus::NullPointer, "routine_rows is NULL"));
                }
                if !rows.is_aligned() {
                    return Err(fail(
                        EktStatus::InvalidArgument,
                        "routine_rows is misaligned",
                    ));
                }
                let rows_range = byte_range(
                    rows as usize,
                    b * (std::mem::size_of::<EktRoutineRow>() / 4),
                )?;
                if overlaps(rows_range, dec_range)
                    || overlaps(rows_range, cand_range)
                    || overlaps(rows_range, raw_range)
                {
                    return Err(fail(
                        EktStatus::InvalidArgument,
                        "routine_rows overlaps candidates, out_decisions or raw_or_features",
                    ));
                }
                // SAFETY: NULL allowed (no board); liveness/exclusivity is
                // caller contract.
                let bd = unsafe { board.as_mut() }.map(|x| &mut x.inner);
                // SAFETY: non-null, aligned, valid for `b` reads and writes by
                // contract; `EktRoutineRow` and `RoutineRow` share their layout.
                let rr = unsafe { std::slice::from_raw_parts_mut(rows.cast::<RoutineRow>(), b) };
                th.inner.think_batch_routine(
                    &br.inner,
                    rr,
                    bd,
                    pulse,
                    state_version,
                    ad,
                    ins[0],
                    row_stride,
                    cands,
                    decs,
                    batch_rows,
                )
            }
        }
        .map_err(map_err)?;

        let traces = th.inner.traces();
        let n_copy = traces.len().min(max_traces_out);
        if n_copy > 0 {
            // SAFETY: `out_traces` is non-null, aligned, and valid for `max_traces_out` writes.
            unsafe {
                ptr::copy_nonoverlapping(
                    traces.as_ptr().cast::<EktTraceEntry>(),
                    out_traces,
                    n_copy,
                );
            }
        }
        if !out_report.is_null() {
            let r = EktThinkReport {
                reserved_tail3: Default::default(),
                used_threads: rep.used_threads,
                think_options: rep.think_options,
                rows_nonfinite: rep.rows_nonfinite,
                rows_processed: rep.rows_processed,
                rows_failed: rep.rows_failed,
                rows_no_legal: rep.rows_no_legal,
                trace_count: n_copy as u32,
                used_gpu: rep.used_gpu,
                reserved: 0,
                measured_cpu_ns: rep.measured_cpu_ns,
                state_version: rep.state_version,
            };
            // SAFETY: non-null and writable by contract.
            unsafe { out_report.write(r) };
        }
        Ok(())
    }
}

/// Copy `fresh` decisions into `live` only if the game is still at the
/// `state_version` the batch in `report` was computed for.
///
/// Returns `EKT_STATUS_STALE_STATE` and copies nothing when the versions
/// differ, so every NPC keeps its last decision. A report that does not
/// cover `rows` (for example the zeroed report of a failed call) is refused
/// with `EKT_STATUS_SHAPE_MISMATCH`. Use it when a batch is
/// computed on another thread or in `ekt-host` and the world may have moved
/// on before the result is read.
///
/// # Safety
/// `report` valid for a read; `fresh` and `live` valid for `rows` reads /
/// writes and not overlapping.
#[no_mangle]
pub unsafe extern "C" fn ekt_decisions_apply(
    report: *const EktThinkReport,
    current_state_version: u64,
    fresh: *const EktDecision,
    live: *mut EktDecision,
    rows: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; validity is caller contract.
        let rep = unsafe { report.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "report is NULL"))?;
        if fresh.is_null() || live.is_null() {
            return Err(fail(EktStatus::NullPointer, "fresh or live is NULL"));
        }
        if !fresh.is_aligned() || !live.is_aligned() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "decision buffer is misaligned",
            ));
        }
        let n = rows as usize;
        let words = n * (std::mem::size_of::<EktDecision>() / 4);
        if overlaps(
            byte_range(fresh as usize, words)?,
            byte_range(live as usize, words)?,
        ) {
            return Err(fail(EktStatus::InvalidArgument, "fresh overlaps live"));
        }
        let core_rep = ekit_core::ThinkReport {
            reserved_tail3: Default::default(),
            used_threads: rep.used_threads,
            think_options: rep.think_options,
            rows_nonfinite: rep.rows_nonfinite,
            rows_processed: rep.rows_processed,
            rows_failed: rep.rows_failed,
            rows_no_legal: rep.rows_no_legal,
            trace_count: rep.trace_count,
            used_gpu: rep.used_gpu,
            reserved: 0,
            measured_cpu_ns: rep.measured_cpu_ns,
            state_version: rep.state_version,
        };
        // SAFETY: non-null, aligned, non-overlapping and valid for `n` elements by contract;
        // `EktDecision` and `Decision` have identical `#[repr(C)]` layout.
        let f = unsafe { aligned_slice(fresh.cast::<Decision>(), n, "fresh")? };
        let l = unsafe { aligned_slice_mut(live.cast::<Decision>(), n, "live")? };
        ekit_core::thinker::apply_decisions(&core_rep, current_state_version, f, l).map_err(map_err)
    })
}

/// Per-tick AI state hash for lockstep and rollback games (EKIT-AIHASH v1):
/// one `uint64_t` over `rows` decisions, from `seed`. Every field of every
/// row counts, in row order, the score by its exact bits; a single differing
/// row always changes the hash. Pure integer arithmetic on the field values
/// (the same on every OS, CPU, endianness and float mode), no allocation,
/// well under a nanosecond a row. Pass the tick number as `seed` to key the
/// hash by tick, or the previous hash to chain ticks; `ekt_life_hash` adds
/// the long-term life state. The algorithm is written out in
/// `docs/lockstep.md` and never changes. `rows == 0` is valid (`decisions`
/// may then be NULL). `*out_hash` is written 0 on failure.
///
/// # Safety
/// `decisions` valid for `rows` reads (or NULL when `rows == 0`);
/// `out_hash` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_decisions_hash(
    decisions: *const EktDecision,
    rows: u32,
    seed: u64,
    out_hash: *mut u64,
) -> EktStatus {
    guard(|| {
        if out_hash.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_hash is NULL"));
        }
        if !out_hash.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out_hash is misaligned"));
        }
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out_hash.write(0) };
        let d: &[Decision] = if rows == 0 {
            &[]
        } else {
            if decisions.is_null() {
                return Err(fail(EktStatus::NullPointer, "decisions is NULL"));
            }
            if !decisions.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "decisions is misaligned"));
            }
            // SAFETY: non-null, aligned and valid for `rows` reads by contract;
            // `EktDecision` and `Decision` have identical `#[repr(C)]` layout.
            unsafe { aligned_slice(decisions.cast::<Decision>(), rows as usize, "decisions")? }
        };
        let h = ekit_core::decisions_hash(d, seed);
        // SAFETY: as above.
        unsafe { out_hash.write(h) };
        Ok(())
    })
}

/// Per-NPC decision hashes, for narrowing a desync to the NPC:
/// `out_hashes[r]` is `ekt_decisions_hash` of the one-row batch
/// `decisions[r]` from `seed`. When two peers' tick hashes differ, the rows
/// whose hashes differ are the NPCs that diverged; then
/// `ekt_thinker_row_inputs` names the input column and the row's `EktWhy`
/// the brain rule. Allocates nothing.
///
/// # Safety
/// `decisions` valid for `rows` reads and `out_hashes` for `rows` writes
/// (both may be NULL when `rows` is 0), not overlapping.
#[no_mangle]
pub unsafe extern "C" fn ekt_npc_hashes(
    decisions: *const EktDecision,
    rows: u32,
    seed: u64,
    out_hashes: *mut u64,
) -> EktStatus {
    guard(|| {
        if rows == 0 {
            return Ok(());
        }
        if decisions.is_null() || out_hashes.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "decisions or out_hashes is NULL",
            ));
        }
        // SAFETY: valid for `rows` by contract; `EktDecision` and
        // `Decision` share their `#[repr(C)]` layout.
        let d = unsafe { aligned_slice(decisions.cast::<Decision>(), rows as usize, "decisions")? };
        if overlaps(
            // byte_range counts 4-byte words.
            byte_range(decisions as usize, rows as usize * 5)?,
            byte_range(out_hashes as usize, rows as usize * 2)?,
        ) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "out_hashes overlaps decisions",
            ));
        }
        // SAFETY: as above, `rows` writes.
        let out = unsafe { aligned_slice_mut(out_hashes, rows as usize, "out_hashes")? };
        ekit_core::statehash::npc_hashes(d, seed, out);
        Ok(())
    })
}

/// The input columns row `row` of the thinker's last call was scored on
/// (features after the adapter, then each curve or `times` column, as
/// `ekt_brain_name` with `EKT_NAME_INPUT` names them) and their input hash
/// from `seed` (`spec/aihash-v1.md`, "Attribution"). Compare a desynced
/// NPC's input hash between peers; if it differs, the first column that
/// differs is the feature that diverged, else the inputs agree and the
/// decision's `EktWhy` rule ids point at the brain lines. `out_inputs` may
/// be NULL (`capacity` 0); `*out_count` gets the number of columns.
/// `EKT_STATUS_INVALID_ARGUMENT` for a row the last call did not score
/// (past the batch, failed, no legal verb, or a call on worker threads);
/// `EKT_STATUS_CAPACITY_EXCEEDED` when `capacity` is too small (the hash
/// and count are still written). Allocates nothing.
///
/// # Safety
/// `thinker` a live handle; `out_hash` and `out_count` NULL or valid for a
/// write; `out_inputs` valid for `capacity` writes.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_row_inputs(
    thinker: *const EktThinker,
    row: u32,
    seed: u64,
    out_hash: *mut u64,
    out_inputs: *mut f32,
    capacity: u32,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL or valid for a write by contract.
        unsafe {
            if !out_hash.is_null() {
                out_hash.write(0);
            }
            if !out_count.is_null() {
                out_count.write(0);
            }
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let th = unsafe { thinker.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        let cols = th.inner.row_inputs(row).ok_or_else(|| {
            fail(
                EktStatus::InvalidArgument,
                "the last call did not score this row on this thinker",
            )
        })?;
        // SAFETY: as above.
        unsafe {
            if !out_hash.is_null() {
                out_hash.write(ekit_core::statehash::inputs_hash(cols, seed));
            }
            if !out_count.is_null() {
                out_count.write(cols.len() as u32);
            }
        }
        if (capacity as usize) < cols.len() {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "out_inputs is smaller than the row's input columns",
            ));
        }
        if !cols.is_empty() {
            if out_inputs.is_null() {
                return Err(fail(EktStatus::NullPointer, "out_inputs is NULL"));
            }
            // SAFETY: valid for `capacity >= cols.len()` writes by contract.
            let out = unsafe { aligned_slice_mut(out_inputs, cols.len(), "out_inputs")? };
            out.copy_from_slice(cols);
        }
        Ok(())
    })
}

/// Steps a goal's plan may have in this brain: the file's `plan_len`
/// (`1..=EKT_PLAN_LEN`, 4 when the file does not say). `EktResidentInfo.plan`
/// is `EKT_NO_ID` past it.
///
/// # Safety
/// `brain` must be a live handle; `out_plan_len` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_plan_len(
    brain: *const EktBrain,
    out_plan_len: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_plan_len.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_plan_len is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { write_out(out_plan_len, b.inner.plan_len()) }
    })
}

/// Look up a goal id (`0..goal_count`) by its NUL-terminated `name` from the
/// loaded brain file. Returns `EKT_STATUS_INVALID_ARGUMENT` if `name` is not a
/// goal in `brain`.
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_goal_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_brain_goal_id(
    brain: *const EktBrain,
    name: *const c_char,
    out_goal_id: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_goal_id.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_goal_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(EktStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .goal_id(s)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "unknown goal name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_goal_id.write(id) };
        Ok(())
    })
}

/// Create the fixed resident table for `max_residents` residents (sized from
/// the game's own RAM budget; nothing grows later). At most 1048576
/// (`1 << 20`); a larger value returns `EKT_STATUS_CAPACITY_EXCEEDED` without
/// allocating.
///
/// # Safety
/// `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_create(max_residents: u32, out: *mut *mut EktLife) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let t = LifeTable::new(max_residents).map_err(map_err)?;
        let h = Box::into_raw(Box::new(EktLife { inner: t }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// Destroy a resident table. NULL is a no-op.
///
/// # Safety
/// `life` must be NULL or a live handle from `ekt_life_create`.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_destroy(life: *mut EktLife) {
    if life.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(life) });
    }));
}

/// Record an event the game reported for `resident` (betrayed, helped, won,
/// lost ...). Keeps the last `EKT_MEMORY_LEN`. The engine never invents
/// events.
///
/// # Safety
/// `life` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_push_event(
    life: *mut EktLife,
    resident: u32,
    event_id: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let l =
            unsafe { life.as_mut() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        l.inner.push_event(resident, event_id).map_err(map_err)
    })
}

/// Forget `resident` (it left the game); its slot can be reused.
///
/// # Safety
/// `life` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_clear(life: *mut EktLife, resident: u32) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let l =
            unsafe { life.as_mut() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        l.inner.clear(resident).map_err(map_err)
    })
}

/// `ekt_life_push_event`, recorded: the event goes into `replay` first (a
/// life event; the file becomes replay format 11), then into the table, so
/// the replay runs life forward through it. A game that records life calls
/// (`ekt_replay_record_life`) should push every event this way: the next
/// life record of the resident carries its state with the event anyway, but
/// an event pushed unrecorded shows up in the replay report's
/// `unrecorded_life_records`. On error nothing is recorded or changed.
/// Allocates nothing.
///
/// # Safety
/// `life` and `replay` must be live handles.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_push_event_recorded(
    life: *mut EktLife,
    replay: *mut EktReplay,
    resident: u32,
    event_id: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let l =
            unsafe { life.as_mut() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        // SAFETY: as above.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        l.inner
            .push_event_recorded(&mut r.inner, resident, event_id)
            .map_err(map_err)
    })
}

/// `ekt_life_clear`, recorded (see `ekt_life_push_event_recorded`).
///
/// # Safety
/// `life` and `replay` must be live handles.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_clear_recorded(
    life: *mut EktLife,
    replay: *mut EktReplay,
    resident: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let l =
            unsafe { life.as_mut() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        // SAFETY: as above.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        l.inner
            .clear_recorded(&mut r.inner, resident)
            .map_err(map_err)
    })
}

/// Copy the whole state of the `count` residents in `residents` into
/// `out_words`, `EKT_LIFE_ROW_WORDS` opaque words each, in order
/// (`out_len` words in all, at least `count * EKT_LIFE_ROW_WORDS`). Call it
/// right before a think call with a life table, with the call's residents:
/// that is the `life_before` of `ekt_replay_record_think` (and of a
/// live-stream life record). Allocates nothing.
///
/// # Safety
/// `life` must be a live handle; `residents` valid for `count` reads;
/// `out_words` valid for `out_len` writes.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_save_rows(
    life: *const EktLife,
    residents: *const u32,
    count: u32,
    out_words: *mut u32,
    out_len: usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let l =
            unsafe { life.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        // SAFETY: valid for `count` reads by contract.
        let rs = unsafe { ffi_slice::<u32, u32>(residents, count as usize, "residents is NULL") }?;
        let need = rs.len() * EKT_LIFE_ROW_WORDS;
        if out_len < need {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "out_words holds fewer than count * EKT_LIFE_ROW_WORDS words",
            ));
        }
        if need == 0 {
            return Ok(());
        }
        if out_words.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_words is NULL"));
        }
        if !out_words.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out_words is misaligned"));
        }
        // Check every resident before writing anything.
        if rs.iter().any(|&r| r >= l.inner.max_residents()) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "resident index out of range",
            ));
        }
        // SAFETY: non-null, aligned, valid for `out_len >= need` writes.
        let out = unsafe { std::slice::from_raw_parts_mut(out_words, need) };
        for (k, &r) in rs.iter().enumerate() {
            let w = l.inner.row_words(r).map_err(map_err)?;
            out[k * EKT_LIFE_ROW_WORDS..(k + 1) * EKT_LIFE_ROW_WORDS].copy_from_slice(&w);
        }
        Ok(())
    })
}

/// Read one resident's goal, plan, progress and memory.
///
/// # Safety
/// `life` must be a live handle; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_info(
    life: *const EktLife,
    resident: u32,
    out: *mut EktResidentInfo,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let l =
            unsafe { life.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        if !out.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out is misaligned"));
        }
        let i = l.inner.info(resident).map_err(map_err)?;
        let o = EktResidentInfo {
            goal_id: i.goal_id,
            goal_target_id: i.goal_target_id,
            plan: i.plan,
            plan_step: i.plan_step,
            interrupted: i.interrupted,
            progress: i.progress,
            pulses_on_goal: i.pulses_on_goal,
            deadline_pulse: i.deadline_pulse,
            memory: i.memory,
            memory_len: i.memory_len,
            reserved: 0,
        };
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out.write(o) };
        Ok(())
    })
}

/// EKIT-AIHASH v1 of every resident's long-term life (goal, target, plan,
/// step, progress, pulses, deadline, interrupt, the goal saved by an
/// interrupt, and the memory oldest first), from `seed`: the part of the AI's
/// state that the next decisions depend on, for a lockstep checksum next to
/// `ekt_decisions_hash` (pass that hash as `seed` to get one number per
/// tick). Allocates nothing. The word order is in `docs/lockstep.md`.
/// `*out_hash` is written 0 on failure.
///
/// # Safety
/// `life` must be a live handle; `out_hash` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_hash(
    life: *const EktLife,
    seed: u64,
    out_hash: *mut u64,
) -> EktStatus {
    guard(|| {
        if out_hash.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_hash is NULL"));
        }
        if !out_hash.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out_hash is misaligned"));
        }
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out_hash.write(0) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let l =
            unsafe { life.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        let h = l.inner.state_hash(seed);
        // SAFETY: as above.
        unsafe { out_hash.write(h) };
        Ok(())
    })
}

/// Copy every resident of `src` into `dst`, which must have been created
/// with the same `max_residents` (else `EKT_STATUS_SHAPE_MISMATCH` and `dst`
/// is unchanged): the rollback snapshot and restore of the long-term life.
/// Keep one spare table per saved tick, copy into it after the tick, and copy
/// back from it to re-simulate. Allocates nothing.
///
/// # Safety
/// `dst` and `src` must be live, distinct handles; `dst` not used by another
/// thread during the call.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_copy(dst: *mut EktLife, src: *const EktLife) -> EktStatus {
    guard(|| {
        if ptr::eq(dst.cast_const(), src) && !src.is_null() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "dst and src are the same table",
            ));
        }
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let d =
            unsafe { dst.as_mut() }.ok_or_else(|| fail(EktStatus::NullPointer, "dst is NULL"))?;
        // SAFETY: as above; distinct from `dst` (checked).
        let s =
            unsafe { src.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "src is NULL"))?;
        d.inner.copy_from(&s.inner).map_err(map_err)
    })
}

/// Report `resident`'s world facts for the planner: bit `k` is fact `k` of
/// the brain's `facts = ...` (`ekt_brain_name` with `EKT_NAME_FACT`). Set
/// them before `ekt_thinker_think_life`; they stay until set again
/// (`ekt_life_clear` zeroes them). A resident whose goal is `plan auto`
/// plans from them: its plan is made again when the next step's `pre`
/// fails or a fact the plan reads is not what it expected. Copied by
/// `ekt_life_copy` and hashed by `ekt_life_hash`. Replay: every life record
/// carries each resident's facts before and after the call (replay format
/// 11); set them with `ekt_life_set_facts_recorded` so the replay also sees
/// them between calls.
///
/// # Safety
/// `life` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_set_facts(
    life: *mut EktLife,
    resident: u32,
    facts: u64,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let l =
            unsafe { life.as_mut() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        l.inner.set_facts(resident, facts).map_err(map_err)
    })
}

/// `ekt_life_set_facts`, recorded (see `ekt_life_push_event_recorded`): the
/// facts go into `replay` first (a life event; the file becomes replay
/// format 11), then into the table. On error nothing is recorded or
/// changed. Allocates nothing.
///
/// # Safety
/// `life` and `replay` must be live handles.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_set_facts_recorded(
    life: *mut EktLife,
    replay: *mut EktReplay,
    resident: u32,
    facts: u64,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let l =
            unsafe { life.as_mut() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        // SAFETY: as above.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        l.inner
            .set_facts_recorded(&mut r.inner, resident, facts)
            .map_err(map_err)
    })
}

/// Read one resident's planner state: its facts, the facts its plan started
/// from, status, why the plan was made, cost, nodes and pulse.
///
/// # Safety
/// `life` must be a live handle; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_plan_info(
    life: *const EktLife,
    resident: u32,
    out: *mut EktLifePlanInfo,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let l =
            unsafe { life.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        if !out.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out is misaligned"));
        }
        let i = l.inner.plan_info(resident).map_err(map_err)?;
        let o = EktLifePlanInfo {
            facts: i.facts,
            plan_facts: i.plan_facts,
            planned_pulse: i.planned_pulse,
            status: i.status,
            why: i.why,
            cost: i.cost,
            nodes_expanded: i.nodes_expanded,
            hit_node_cap: i.hit_node_cap,
            reserved: 0,
        };
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out.write(o) };
        Ok(())
    })
}

/// Why `resident` follows its plan, as plain lines: its goal and wants,
/// the facts, the plan (steps, next step, cost, nodes, the pulse it was
/// made and why), or why there is none (nothing within `plan_len`, the node
/// cap, the call's node budget). `brain` is the brain the table was last
/// decided with. Writes the text into `buf` (up to `buf_len` bytes, always
/// NUL-terminated when `buf_len > 0`); `*out_len` (may be NULL) is its full
/// length. Tools use: it allocates.
///
/// # Safety
/// `brain` and `life` live handles; `buf` valid for `buf_len` writes (NULL
/// allowed when `buf_len == 0`); `out_len` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_life_explain_plan(
    brain: *const EktBrain,
    life: *const EktLife,
    resident: u32,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: as above.
        let l =
            unsafe { life.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        let text = ekit_core::explain::plan_text(&b.inner, &l.inner, resident).map_err(map_err)?;
        let bytes = text.as_bytes();
        if !out_len.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_len.write(bytes.len()) };
        }
        if buf_len > 0 {
            if buf.is_null() {
                return Err(fail(EktStatus::NullPointer, "buf is NULL"));
            }
            let n = bytes.len().min(buf_len - 1);
            // SAFETY: `buf` is non-null and valid for `buf_len` writes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, n);
                buf.add(n).write(0);
            }
        }
        Ok(())
    })
}

/// Cap the planner's node expansions per `ekt_thinker_think_life` call,
/// across all rows (`0`, the default, = no cap): a budget like a time
/// budget, but clock-free. Rows plan in batch order; a row that needs a
/// plan when less than its brain's `plan_nodes` is left is deferred
/// (`EKT_PLANNER_PENDING`): it keeps its previous plan and plans in a later
/// call. A row that does plan gets exactly the plan it would without a
/// budget. Which rows plan depends on the batch order: keep it fixed for
/// lockstep.
///
/// # Safety
/// `thinker` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_set_planner_budget(
    thinker: *mut EktThinker,
    nodes: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let t = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        t.inner.set_plan_budget(nodes);
        Ok(())
    })
}

/// What the planner did in the thinker's last decision call: plans made,
/// failed and deferred, nodes expanded, and the budget (only the budget is
/// non-zero after a call that is not `ekt_thinker_think_life`, or for a
/// brain without a planner).
///
/// # Safety
/// `thinker` must be a live handle; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_thinker_planner_report(
    thinker: *const EktThinker,
    out: *mut EktPlannerReport,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        if !out.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out is misaligned"));
        }
        let r = t.inner.plan_report();
        let o = EktPlannerReport {
            plans_made: r.plans_made,
            plans_failed: r.plans_failed,
            plans_deferred: r.plans_deferred,
            nodes_expanded: r.nodes_expanded,
            node_budget: r.node_budget,
            reserved: 0,
        };
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out.write(o) };
        Ok(())
    })
}

/// Create hot-swap slots from the live `brain` + `adapter` (both are copied;
/// the caller keeps and frees its handles) and the held-out replay rows:
/// `replay_raw` holds `replay_rows * row_stride` raw game fields and
/// `replay` the rows' candidates (`1..=16777216` rows). The live pair must
/// decide every row. A new pair is checked against these rows before it can
/// go live.
///
/// # Safety
/// `brain` and `adapter` must be live handles; `replay_raw` valid for its
/// `len` float reads; `replay` valid for `replay_rows` reads; `out` valid
/// for a pointer write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_slots_create(
    brain: *const EktBrain,
    adapter: *const EktAdapter,
    replay_raw: EktTensorView,
    row_stride: usize,
    replay: *const EktNpcCandidates,
    replay_rows: u32,
    out: *mut *mut EktSlots,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: as above.
        let a = unsafe { adapter.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "adapter is NULL"))?;
        if replay.is_null() {
            return Err(fail(EktStatus::NullPointer, "replay is NULL"));
        }
        if !replay.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "replay is misaligned"));
        }
        if replay_rows == 0 || replay_rows > ekit_core::MAX_THINKER_BATCH {
            return Err(fail(
                EktStatus::InvalidArgument,
                "replay_rows must be 1..=16777216",
            ));
        }
        let one = [replay_raw];
        // SAFETY: valid 1-element stack array; caller contract on the view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        // `EktNpcCandidates` and `NpcCandidates` have identical `#[repr(C)]` layout.
        // SAFETY: non-null, aligned and valid for `replay_rows` reads by contract.
        let cands = unsafe {
            aligned_slice(
                replay.cast::<NpcCandidates>(),
                replay_rows as usize,
                "replay",
            )?
        };
        let inner = BrainSlots::new(b.inner.clone(), a.inner.clone(), ins[0], row_stride, cands)
            .map_err(map_err)?;
        let h = Box::into_raw(Box::new(EktSlots {
            inner,
            brains: [
                EktBrain {
                    inner: b.inner.clone(),
                },
                EktBrain {
                    inner: b.inner.clone(),
                },
            ],
            adapters: [
                EktAdapter {
                    inner: a.inner.clone(),
                },
                EktAdapter {
                    inner: a.inner.clone(),
                },
            ],
        }));
        #[cfg(debug_assertions)]
        // SAFETY: `h` is the live box just made.
        track_borrowed(unsafe { slot_handles(&*h) }, true);
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// Destroy hot-swap slots. NULL is a no-op. Handles from `ekt_slots_live`
/// become invalid.
///
/// # Safety
/// `slots` must be NULL or a live handle from `ekt_slots_create`.
#[no_mangle]
pub unsafe extern "C" fn ekt_slots_destroy(slots: *mut EktSlots) {
    if slots.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        let s = unsafe { Box::from_raw(slots) };
        #[cfg(debug_assertions)]
        track_borrowed(slot_handles(&s), false);
        drop(s);
    }));
}

/// The addresses `ekt_slots_live` can lend out for `s`.
#[cfg(debug_assertions)]
fn slot_handles(s: &EktSlots) -> [usize; 4] {
    [
        &s.brains[0] as *const EktBrain as usize,
        &s.brains[1] as *const EktBrain as usize,
        &s.adapters[0] as *const EktAdapter as usize,
        &s.adapters[1] as *const EktAdapter as usize,
    ]
}

/// Finish a stage: on success copy the staged pair into its slot's C handles
/// and write the report.
fn finish_stage(
    s: &mut EktSlots,
    r: ekit_core::Result<StageReport>,
    out_report: *mut EktStageReport,
) -> Result<(), EktStatus> {
    let rep = r.map_err(map_err)?;
    let idle = 1 - s.inner.live_slot();
    if let Some((b, a)) = s.inner.slot(idle) {
        s.brains[idle] = EktBrain { inner: b.clone() };
        s.adapters[idle] = EktAdapter { inner: a.clone() };
    }
    if !out_report.is_null() {
        // SAFETY: non-null and writable by contract (alignment checked by the caller).
        unsafe {
            out_report.write(EktStageReport {
                reserved_tail: Default::default(),
                replay_rows: rep.replay_rows,
                changed_rows: rep.changed_rows,
                brain_version: rep.brain_version,
                reserved: 0,
            })
        };
    }
    Ok(())
}

/// Check that `out_report` is NULL or aligned, and zero it.
fn reset_report(out_report: *mut EktStageReport) -> Result<(), EktStatus> {
    if out_report.is_null() {
        return Ok(());
    }
    if !out_report.is_aligned() {
        return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
    }
    // SAFETY: non-null, aligned and writable by contract.
    unsafe { out_report.write(EktStageReport::default()) };
    Ok(())
}

/// Stage a new brain file + adapter file (NUL-terminated UTF-8 paths) for the
/// next `ekt_slots_flip`. Call it off the tick and off the daily pulse: it
/// parses both files, checks them against the live pair (same
/// `schema_version`, feature count, action and goal names, target features,
/// layer shapes and adapter fields) and replays the held-out rows. On any
/// error the live pair is untouched, nothing is staged, and
/// `ekt_last_error_message` says why. Handles from `ekt_slots_live` stay
/// valid until this call. `out_report` may be NULL.
///
/// # Safety
/// `slots` must be a live handle used by one thread; the paths valid
/// NUL-terminated strings; `out_report` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_slots_stage_files(
    slots: *mut EktSlots,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    out_report: *mut EktStageReport,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "slots is NULL"))?;
        // Any error from here on leaves nothing staged, as documented.
        s.inner.discard_staged();
        reset_report(out_report)?;
        if brain_path.is_null() || adapter_path.is_null() {
            return Err(fail(EktStatus::NullPointer, "a path is NULL"));
        }
        // SAFETY: non-null NUL-terminated strings by contract.
        let bp = unsafe { CStr::from_ptr(brain_path) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "brain_path is not valid UTF-8"))?;
        // SAFETY: as above.
        let ap = unsafe { CStr::from_ptr(adapter_path) }
            .to_str()
            .map_err(|_| {
                fail(
                    EktStatus::InvalidArgument,
                    "adapter_path is not valid UTF-8",
                )
            })?;
        let r = s.inner.stage_files(Path::new(bp), Path::new(ap));
        finish_stage(s, r, out_report)
    })
}

/// `ekt_slots_stage_files` from text buffers (`brain_len` and `adapter_len`
/// UTF-8 bytes).
///
/// # Safety
/// `slots` must be a live handle used by one thread; each text valid for
/// its length in byte reads; `out_report` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_slots_stage_text(
    slots: *mut EktSlots,
    brain_text: *const c_char,
    brain_len: usize,
    adapter_text: *const c_char,
    adapter_len: usize,
    out_report: *mut EktStageReport,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "slots is NULL"))?;
        // Any error from here on leaves nothing staged, as documented.
        s.inner.discard_staged();
        reset_report(out_report)?;
        if brain_text.is_null() || adapter_text.is_null() {
            return Err(fail(EktStatus::NullPointer, "a text is NULL"));
        }
        if brain_len > isize::MAX as usize || adapter_len > isize::MAX as usize {
            return Err(fail(EktStatus::InvalidArgument, "text buffer too large"));
        }
        // SAFETY: non-null and valid for the given lengths by contract.
        let bt = unsafe { aligned_slice(brain_text.cast::<u8>(), brain_len, "brain_text")? };
        // SAFETY: as above.
        let at = unsafe { aligned_slice(adapter_text.cast::<u8>(), adapter_len, "adapter_text")? };
        let bs = std::str::from_utf8(bt)
            .map_err(|_| fail(EktStatus::InvalidArgument, "brain text is not valid UTF-8"))?;
        let as_ = std::str::from_utf8(at).map_err(|_| {
            fail(
                EktStatus::InvalidArgument,
                "adapter text is not valid UTF-8",
            )
        })?;
        let r = s.inner.stage_text(bs, as_);
        finish_stage(s, r, out_report)
    })
}

/// At a pulse boundary: make the staged pair live. `*out_flipped` (may be
/// NULL) is 1 if it flipped, 0 if nothing was staged. Allocates nothing;
/// decisions, legal lists and `EktLife` tables stay valid. Fetch the new
/// handles with `ekt_slots_live` afterwards.
///
/// # Safety
/// `slots` must be a live handle used by one thread; `out_flipped` NULL or
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_slots_flip(slots: *mut EktSlots, out_flipped: *mut u32) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "slots is NULL"))?;
        let flipped = s.inner.flip();
        if !out_flipped.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_flipped.write(u32::from(flipped)) };
        }
        Ok(())
    })
}

/// The live brain and adapter handles (pass them to `ekt_thinker_think_*`)
/// and, if `out_generation` is not NULL, the number of flips so far. The
/// handles are borrowed: the slots own them, they stay valid until the next
/// `ekt_slots_stage_*` call or `ekt_slots_destroy`, and they must never be
/// passed to `ekt_brain_destroy` / `ekt_adapter_destroy` (a debug build of
/// the library refuses that and sets the last error).
///
/// # Safety
/// `slots` must be a live handle; `out_brain` and `out_adapter` valid for a
/// pointer write; `out_generation` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_slots_live(
    slots: *const EktSlots,
    out_brain: *mut *const EktBrain,
    out_adapter: *mut *const EktAdapter,
    out_generation: *mut u64,
) -> EktStatus {
    guard(|| {
        if out_brain.is_null() || out_adapter.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "out_brain or out_adapter is NULL",
            ));
        }
        // SAFETY: non-null and writable by contract.
        unsafe {
            out_brain.write(ptr::null());
            out_adapter.write(ptr::null());
        }
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let s = unsafe { slots.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "slots is NULL"))?;
        let live = s.inner.live_slot();
        // SAFETY: as above.
        unsafe {
            out_brain.write(&s.brains[live]);
            out_adapter.write(&s.adapters[live]);
        }
        if !out_generation.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_generation.write(s.inner.generation()) };
        }
        Ok(())
    })
}

/// Run every kernel pipeline once, then once more, on tiny graphs, so the
/// first `ekt_engine_tick` or `ekt_plan_run` of play is not the first
/// dispatch of any pipeline (a driver may compile a pipeline there: on
/// Windows WARP the tiled matmul's first dispatch has taken tens of seconds).
/// Call it at load, after `ekt_engine_create*`, before play. Blocks until the
/// GPU is done; creates no GPU buffers; not for the hot path. `out_report`
/// may be NULL.
///
/// # Safety
/// `engine` must be a live handle used by one thread; `out_report` NULL or
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_engine_warmup(
    engine: *mut EktEngine,
    out_report: *mut EktWarmupReport,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, out_report);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(EktWarmupReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        let r = e.inner.warmup().map_err(map_err)?;
        if !out_report.is_null() {
            // SAFETY: as above.
            unsafe {
                out_report.write(EktWarmupReport {
                    reserved_tail: Default::default(),
                    graphs: r.graphs,
                    dispatches: r.dispatches,
                    wall_ns: r.wall_ns,
                    first_run_ns: r.first_run_ns,
                    second_run_ns: r.second_run_ns,
                })
            };
        }
        Ok(())
    });
}

/// Measure, on this machine, the batch size from which `ekt_thinker_think_gpu`
/// (the same three ids) beats `thinker`'s CPU `ekt_thinker_think_cpu`, and set it
/// as the thinker's GPU cutoff (`ekt_thinker_gpu_cutoff_rows`). Call it at
/// load, after `ekt_engine_warmup`, before play; it blocks.
///
/// Batch sizes 64, 128, ... doubling up to `max_rows`, the thinker's
/// `max_batch` and what the ring fits, at most 8 sizes; each timed `runs`
/// times per path (at least 3, odd) on generated rows with every verb legal,
/// median kept. The GPU time is one `ekt_thinker_think_gpu` call (the layers
/// on the GPU: upload, dispatches, readback; the CPU decision on its logits),
/// with one style present: what the game pays for a GPU decision of a batch
/// of one style; a batch mixing k styles pays k passes. The cutoff is the
/// smallest measured size
/// from which the GPU stays faster at every larger measured size; if it never
/// is, the cutoff is `UINT32_MAX` and every batch stays on the CPU (the right
/// answer on a software adapter). Allocates host memory: load time only.
/// `out_report` may be NULL.
///
/// # Safety
/// `engine`, `brain` and `thinker` must be live handles used by one thread;
/// `out_report` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_engine_measure_cutoff(
    engine: *mut EktEngine,
    brain: *const EktBrain,
    thinker: *mut EktThinker,
    max_rows: u32,
    runs: u32,
    out_report: *mut EktCutoffReport,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, brain, thinker, max_rows, runs, out_report);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(EktCutoffReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let t = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        let r = e
            .inner
            .measure_cutoff(&b.inner, &mut t.inner, max_rows, runs)
            .map_err(map_err)?;
        if !out_report.is_null() {
            // SAFETY: as above; same `#[repr(C)]` layout.
            unsafe { out_report.cast::<ekit_core::gpu::CutoffReport>().write(r) };
        }
        Ok(())
    });
}

/// The GPU profile that returns the same three ids: prepare `brain`'s
/// layers as a GPU plan for batches of up to `rows` rows (`1..=` what the ring
/// fits, see `ekt_brain_max_batch`), with the staging buffers. Load time.
/// Then `ekt_thinker_think_gpu` runs the layers on the GPU and everything that
/// decides (adapter, masks, switch cost, target terms, softmax, supervisor,
/// the verb/target/waypoint pick, the trace) on the CPU with the CPU thinker's
/// own code, so the three ids are `ekt_thinker_think_cpu`'s except where two
/// verbs tie within the GPU's floating-point noise. One GPU pass per style
/// present in the batch. Use it from `ekt_thinker_gpu_cutoff_rows` up, after
/// `ekt_engine_measure_cutoff` measured this very path.
///
/// # Safety
/// `engine` and `brain` live; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_gpu_thinker_create(
    engine: *const EktEngine,
    brain: *const EktBrain,
    rows: u32,
    out: *mut *mut EktGpuThinker,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, brain, rows, out);
        if !out.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out.write(ptr::null_mut()) };
        }
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "engine is NULL"))?;
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let inner = ekit_core::gpu::GpuThinker::new(&e.inner, &b.inner, rows).map_err(map_err)?;
        let h = Box::into_raw(Box::new(EktGpuThinker { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    });
}

/// Destroy a GPU thinker. NULL is a no-op.
///
/// # Safety
/// `gpu_thinker` must be NULL or a live handle from `ekt_gpu_thinker_create`.
#[no_mangle]
pub unsafe extern "C" fn ekt_gpu_thinker_destroy(gpu_thinker: *mut EktGpuThinker) {
    if gpu_thinker.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: from Box::into_raw; released once by contract.
        drop(unsafe { Box::from_raw(gpu_thinker) });
    }));
}

/// Rows a GPU thinker was prepared for, and the GPU passes its last call
/// made (one per style present). Either output may be NULL.
///
/// # Safety
/// `gpu_thinker` live; non-NULL outputs valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_gpu_thinker_state(
    gpu_thinker: *const EktGpuThinker,
    out_rows: *mut u32,
    out_passes: *mut u32,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (gpu_thinker, out_rows, out_passes);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let g = unsafe { gpu_thinker.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "gpu_thinker is NULL"))?;
        // SAFETY: each non-null output is valid for a write by contract.
        unsafe {
            if !out_rows.is_null() {
                out_rows.write(g.inner.rows());
            }
            if !out_passes.is_null() {
                out_passes.write(g.inner.passes());
            }
        }
        Ok(())
    });
}

/// `ekt_thinker_think_cpu` with the brain's layers on the GPU: same
/// arguments plus the engine and a `ekt_gpu_thinker_create`d plan of at least
/// `batch_rows` rows; same report (`used_gpu = 1`, `measured_cpu_ns` the whole
/// call, GPU wait included), same traces, and the same three ids as the CPU
/// thinker except where two verbs tie within GPU floating-point noise. Blocks
/// for the GPU (one synchronous pass per style present); its own code
/// allocates nothing, wgpu's submission bookkeeping is what a plan run costs.
///
/// # Safety
/// As `ekt_thinker_think_cpu`; `engine` and `gpu_thinker` live handles used
/// by one thread.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_thinker_think_gpu(
    thinker: *mut EktThinker,
    brain: *const EktBrain,
    engine: *mut EktEngine,
    gpu_thinker: *mut EktGpuThinker,
    state_version: u64,
    adapter: *const EktAdapter,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut EktDecision,
    out_traces: *mut EktTraceEntry,
    max_traces_out: usize,
    out_report: *mut EktThinkReport,
) -> EktStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (
            thinker,
            brain,
            engine,
            gpu_thinker,
            state_version,
            adapter,
            raw_or_features,
            row_stride,
            candidates,
            batch_rows,
            out_decisions,
            out_traces,
            max_traces_out,
            out_report,
        );
        return not_built_gpu();
    }
    // SAFETY: forwarded caller contract.
    #[cfg(feature = "gpu")]
    return guard(|| unsafe {
        think_common(
            thinker,
            brain,
            state_version,
            adapter,
            raw_or_features,
            row_stride,
            candidates,
            batch_rows,
            out_decisions,
            out_traces,
            max_traces_out,
            out_report,
            ThinkPath::Gpu(engine, gpu_thinker),
        )
    });
}

/// Create a crowd cursor over `population` NPCs (at least 1) for
/// `ekt_thinker_think_budget`: the round-robin position (starting at NPC 0).
/// There is no population cap: the population is whatever the game sized its
/// arrays for. Every frame decides a fixed `min(256, population)` NPCs whatever
/// the time, so frames are repeatable; change the count with
/// `ekt_crowd_set_fixed_rows`. A wall-clock budget (frames sized by measured
/// time, not repeatable) is an explicit opt-in: `ekt_crowd_set_fixed_rows(crowd,
/// 0)`.
///
/// # Safety
/// `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_create(population: u32, out: *mut *mut EktCrowd) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let c = CrowdCursor::new(population).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktCrowd { inner: c }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Create a crowd cursor in priority mode: each frame decides the
/// NPCs with the highest `priority + starvation_boost * frames_since_think`
/// instead of walking round-robin. At most `max_rows` NPCs per frame
/// (`1..`), gathered into a scratch of `max_rows` rows of `row_stride` raw
/// floats (the stride `ekt_thinker_think_budget` will be given; the brain's
/// feature count when no adapter is used). Every priority starts at 0, the
/// boost at 1.0 per frame. The age term guarantees that the same near NPCs
/// cannot eat every frame: an NPC waiting is reached within a bounded number
/// of frames (about `(highest priority - its own) / boost`, while priorities
/// stay within ~2^24 boost units of each other). Same priorities, same ages,
/// same rows: fixed-rows mode stays repeatable. `ekt_thinker_think_budget`
/// and `ekt_remote_think_budget` take it unchanged; the report's `first_row`
/// is `UINT32_MAX`, and the frame is applied with `ekt_budget_apply_rows` and
/// `ekt_crowd_decided_rows`. Allocates here only. `population` is at most
/// 1048576 (`1 << 20`) and the scratch at most 1 GiB
/// (`min(max_rows, population) * row_stride` floats); more returns
/// `EKT_STATUS_CAPACITY_EXCEEDED` without allocating.
///
/// # Safety
/// `out` must be valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_create_prioritized(
    population: u32,
    max_rows: u32,
    row_stride: usize,
    out: *mut *mut EktCrowd,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let c = CrowdCursor::with_priority(population, max_rows, row_stride).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktCrowd { inner: c }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Set one NPC's priority (any finite number, the game's units: camera,
/// combat, quest ...). Priority mode only. Allocates nothing.
///
/// # Safety
/// `crowd` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_set_priority(
    crowd: *mut EktCrowd,
    row: u32,
    priority: f32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "crowd is NULL"))?;
        c.inner.set_priority(row, priority).map_err(map_err)
    })
}

/// Set every NPC's priority from `priorities` (`population` floats). A
/// non-finite value refuses the whole call. Allocates nothing.
///
/// # Safety
/// `crowd` live; `priorities` valid for its `len` reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_set_priorities(
    crowd: *mut EktCrowd,
    priorities: EktTensorView,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "crowd is NULL"))?;
        let one = [priorities];
        // SAFETY: valid 1-element stack array; caller contract on the view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        c.inner.set_priorities(ins[0]).map_err(map_err)
    })
}

/// Priority units added per frame an NPC waits (finite, `>= 0`; default 1.0).
/// `0` turns starvation protection off: pure priority order.
///
/// # Safety
/// `crowd` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_set_starvation_boost(
    crowd: *mut EktCrowd,
    boost_per_frame: f32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "crowd is NULL"))?;
        c.inner
            .set_starvation_boost(boost_per_frame)
            .map_err(map_err)
    })
}

/// One NPC's priority and frames since it was last decided (both 0 outside
/// priority mode or out of range). Either output may be NULL.
///
/// # Safety
/// `crowd` live; non-NULL outputs valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_priority_state(
    crowd: *const EktCrowd,
    row: u32,
    out_priority: *mut f32,
    out_frames_since_think: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "crowd is NULL"))?;
        // SAFETY: each non-null output is valid for a write by contract.
        unsafe {
            if !out_priority.is_null() {
                out_priority.write(c.inner.priority(row));
            }
            if !out_frames_since_think.is_null() {
                out_frames_since_think.write(c.inner.frames_since_think(row));
            }
        }
        Ok(())
    })
}

/// The rows the last priority frame decided, most important first
/// (`report.rows_decided` of them): `*out_rows` points into the cursor and
/// stays valid until the next frame or the cursor's destruction;
/// `*out_count` is their number (0, with `*out_rows` NULL, outside priority
/// mode or before the first frame). Feed them to `ekt_budget_apply_rows`.
///
/// # Safety
/// `crowd` live; `out_rows` and `out_count` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_decided_rows(
    crowd: *const EktCrowd,
    out_rows: *mut *const u32,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        if out_rows.is_null() || out_count.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "out_rows or out_count is NULL",
            ));
        }
        // SAFETY: non-null and writable by contract.
        unsafe {
            out_rows.write(ptr::null());
            out_count.write(0);
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "crowd is NULL"))?;
        let rows = c.inner.decided_rows();
        // SAFETY: as above.
        unsafe {
            out_rows.write(if rows.is_empty() {
                ptr::null()
            } else {
                rows.as_ptr()
            });
            out_count.write(rows.len() as u32);
        }
        Ok(())
    })
}

/// Destroy a crowd cursor. NULL is a no-op.
///
/// # Safety
/// `crowd` must be NULL or a live handle from `ekt_crowd_create`.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_destroy(crowd: *mut EktCrowd) {
    if crowd.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(crowd) });
    }));
}

/// `rows > 0`: every frame decides exactly `min(rows, population)` NPCs
/// round-robin and ignores time, so a strategy game's daily pulse is repeatable
/// (a new crowd has 256). `rows = 0`: opt in to the wall-clock budget: each
/// frame decides as many NPCs as fit its `budget_ns` by measured time, which is
/// not repeatable (`EktBudgetReport.wall_clock` is 1).
///
/// # Safety
/// `crowd` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_set_fixed_rows(crowd: *mut EktCrowd, rows: u32) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "crowd is NULL"))?;
        c.inner.set_fixed_rows(rows);
        Ok(())
    })
}

/// Start the next frame at NPC `row` (wraps), for example after the game
/// reordered its NPC arrays.
///
/// # Safety
/// `crowd` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_seek(crowd: *mut EktCrowd, row: u32) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "crowd is NULL"))?;
        c.inner.seek(row);
        Ok(())
    })
}

/// The cursor's state: NPC the next frame starts at, the row cap the next
/// budgeted frame plans with, the smoothed measured nanoseconds per row
/// (`0` before the first frame), and budgeted frames that overran. Any output
/// may be NULL.
///
/// # Safety
/// `crowd` must be a live handle; each non-NULL output valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_crowd_state(
    crowd: *const EktCrowd,
    out_next_row: *mut u32,
    out_row_cap: *mut u32,
    out_ns_per_row: *mut f64,
    out_overruns: *mut u64,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "crowd is NULL"))?;
        // SAFETY: each non-null output is valid for a write by contract.
        unsafe {
            if !out_next_row.is_null() {
                out_next_row.write(c.inner.next_row());
            }
            if !out_row_cap.is_null() {
                out_row_cap.write(c.inner.row_cap());
            }
            if !out_ns_per_row.is_null() {
                out_ns_per_row.write(c.inner.ns_per_row());
            }
            if !out_overruns.is_null() {
                out_overruns.write(c.inner.overruns());
            }
        }
        Ok(())
    })
}

/// Deprecated: use `ekt_think_range` for a fixed slice of a population per
/// frame. Kept because v0.1.0 declared it (it reads the wall clock).
///
/// Decide the crowd's next frame of NPCs (its fixed row count, or with a
/// wall-clock crowd as many as fit in `budget_ns`), starting where the last
/// frame stopped, and return. `raw_or_features`,
/// `candidates` and `decisions` hold the whole population (`population` rows,
/// laid out as for `ekt_thinker_think_cpu`); `decisions` is in/out, and NPCs
/// not reached this frame keep their entry. The walk wraps at the end of the
/// population. A frame always decides at least one NPC, splits its rows into
/// calls of at most the thinker's `max_batch` (so worker threads apply), and
/// stops before a call the measured rate says would not fit. A frame that
/// overruns shrinks the next frame's row cap; one that finishes its rows early
/// raises it. The traces of the frame's rows (first `max_trace`, row order from
/// `out_report->first_row`) go to `out_traces`; `out_report->trace_count` is
/// how many were written there (at most `max_traces_out`).
///
/// A fixed-rows crowd (the default) ignores time (`budget_ns` may be `0`) and
/// decides exactly its row count. A wall-clock crowd
/// (`ekt_crowd_set_fixed_rows(crowd, 0)`) needs `budget_ns > 0`
/// (`EKT_STATUS_SHAPE_MISMATCH` otherwise) and sets the report's `wall_clock`
/// to 1; the time checks above apply to it only. Several brains
/// share one frame budget by subtracting each report's `spent_ns` before the
/// next brain's call. Allocates nothing.
///
/// # Safety
/// `thinker`, `brain` and `crowd` must be live handles; `adapter` NULL or a
/// live handle; `raw_or_features` valid for its `len` float reads;
/// `candidates` valid for `population` reads; `decisions` valid for
/// `population` reads and writes; `out_traces` NULL (when `max_traces_out ==
/// 0`) or valid for `max_traces_out` writes; `out_report` NULL or valid for a
/// write.
#[deprecated(note = "use ekt_think_range")]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_thinker_think_budget(
    thinker: *mut EktThinker,
    brain: *const EktBrain,
    crowd: *mut EktCrowd,
    budget_ns: u64,
    state_version: u64,
    adapter: *const EktAdapter,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    decisions: *mut EktDecision,
    out_traces: *mut EktTraceEntry,
    max_traces_out: usize,
    out_report: *mut EktBudgetReport,
) -> EktStatus {
    guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(EktBudgetReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let th = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "thinker is NULL"))?;
        let br = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let cr = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "crowd is NULL"))?;
        let ad = if adapter.is_null() {
            None
        } else {
            // SAFETY: non-null and live by contract.
            Some(&unsafe { &*adapter }.inner)
        };
        if candidates.is_null() || decisions.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "candidates or decisions is NULL",
            ));
        }
        if !candidates.is_aligned() || !decisions.is_aligned() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "candidates or decisions is misaligned",
            ));
        }
        if max_traces_out > 0 {
            if out_traces.is_null() {
                return Err(fail(EktStatus::NullPointer, "out_traces is NULL"));
            }
            if !out_traces.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_traces is misaligned"));
            }
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = cr.inner.population() as usize;
        let cand_range = byte_range(
            candidates as usize,
            n * (std::mem::size_of::<EktNpcCandidates>() / 4),
        )?;
        let dec_range = byte_range(
            decisions as usize,
            n * (std::mem::size_of::<EktDecision>() / 4),
        )?;
        let raw_range = byte_range(ins[0].as_ptr() as usize, ins[0].len())?;
        if overlaps(cand_range, dec_range) || overlaps(raw_range, dec_range) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "decisions overlaps candidates or raw_or_features",
            ));
        }
        if max_traces_out > 0 {
            let trace_range = byte_range(
                out_traces as usize,
                max_traces_out
                    .checked_mul(std::mem::size_of::<EktTraceEntry>() / 4)
                    .ok_or_else(|| fail(EktStatus::InvalidArgument, "max_traces_out overflow"))?,
            )?;
            if overlaps(dec_range, trace_range) || overlaps(cand_range, trace_range) {
                return Err(fail(
                    EktStatus::InvalidArgument,
                    "out_traces overlaps decisions or candidates",
                ));
            }
        }
        // SAFETY: non-null, aligned, non-overlapping, valid for `n` elements by
        // contract; the C and core structs share their `#[repr(C)]` layout.
        let cands: &[NpcCandidates] =
            unsafe { aligned_slice(candidates.cast::<NpcCandidates>(), n, "candidates")? };
        let decs: &mut [Decision] =
            unsafe { aligned_slice_mut(decisions.cast::<Decision>(), n, "decisions")? };
        let rep = th
            .inner
            .think_budget(
                &br.inner,
                &mut cr.inner,
                budget_ns,
                state_version,
                ad,
                ins[0],
                row_stride,
                cands,
                decs,
            )
            .map_err(map_err)?;
        let traces = th.inner.traces();
        let n_copy = traces.len().min(max_traces_out);
        if n_copy > 0 {
            // SAFETY: `out_traces` is non-null, aligned, and valid for `max_traces_out` writes.
            unsafe {
                ptr::copy_nonoverlapping(
                    traces.as_ptr().cast::<EktTraceEntry>(),
                    out_traces,
                    n_copy,
                );
            }
        }
        if !out_report.is_null() {
            // As `ekt_thinker_think_cpu`: the count of traces written to `out_traces`.
            let rep = ekit_core::BudgetReport {
                trace_count: n_copy as u32,
                ..rep
            };
            // SAFETY: non-null, aligned and writable by contract; same `#[repr(C)]` layout.
            unsafe { out_report.cast::<ekit_core::BudgetReport>().write(rep) };
        }
        Ok(())
    })
}

/// Copy the NPCs a budgeted frame decided (`report->first_row`, wrapping, for
/// `report->rows_decided` rows) from `fresh` into `live` (both `rows` long,
/// the population), only while the game is still at `report->state_version`;
/// the other NPCs' entries in `live` are untouched. Returns
/// `EKT_STATUS_STALE_STATE` and copies nothing when the versions differ, and
/// `EKT_STATUS_SHAPE_MISMATCH` for a report that does not fit `rows`.
///
/// # Safety
/// `report` valid for a read; `fresh` and `live` valid for `rows` reads /
/// writes and not overlapping.
#[no_mangle]
pub unsafe extern "C" fn ekt_budget_apply(
    report: *const EktBudgetReport,
    current_state_version: u64,
    fresh: *const EktDecision,
    live: *mut EktDecision,
    rows: u32,
) -> EktStatus {
    guard(|| {
        if report.is_null() {
            return Err(fail(EktStatus::NullPointer, "report is NULL"));
        }
        if !report.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "report is misaligned"));
        }
        if fresh.is_null() || live.is_null() {
            return Err(fail(EktStatus::NullPointer, "fresh or live is NULL"));
        }
        if !fresh.is_aligned() || !live.is_aligned() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "decision buffer is misaligned",
            ));
        }
        let n = rows as usize;
        let words = n * (std::mem::size_of::<EktDecision>() / 4);
        if overlaps(
            byte_range(fresh as usize, words)?,
            byte_range(live as usize, words)?,
        ) {
            return Err(fail(EktStatus::InvalidArgument, "fresh overlaps live"));
        }
        // SAFETY: non-null, aligned and readable by contract; `EktBudgetReport`
        // and `BudgetReport` share their `#[repr(C)]` layout.
        let core_rep: ekit_core::BudgetReport =
            unsafe { ptr::read(report.cast::<ekit_core::BudgetReport>()) };
        // SAFETY: non-null, aligned, non-overlapping and valid for `n` elements by contract.
        let f = unsafe { aligned_slice(fresh.cast::<Decision>(), n, "fresh")? };
        let l = unsafe { aligned_slice_mut(live.cast::<Decision>(), n, "live")? };
        ekit_core::apply_budget(&core_rep, current_state_version, f, l).map_err(map_err)
    })
}

/// `ekt_budget_apply` for a priority frame: copy the NPCs in `decided_rows`
/// (`row_count` of them, from `ekt_crowd_decided_rows`; must equal
/// `report->rows_decided`) from `fresh` into `live` (both `rows` long, the
/// population), only while the game is still at `report->state_version`. A
/// row out of range refuses the whole call before anything is copied.
///
/// # Safety
/// `report` valid for a read; `decided_rows` valid for `row_count` reads;
/// `fresh` and `live` valid for `rows` reads / writes and not overlapping.
#[no_mangle]
pub unsafe extern "C" fn ekt_budget_apply_rows(
    report: *const EktBudgetReport,
    current_state_version: u64,
    decided_rows: *const u32,
    row_count: u32,
    fresh: *const EktDecision,
    live: *mut EktDecision,
    rows: u32,
) -> EktStatus {
    guard(|| {
        if report.is_null() {
            return Err(fail(EktStatus::NullPointer, "report is NULL"));
        }
        if !report.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "report is misaligned"));
        }
        if fresh.is_null() || live.is_null() || decided_rows.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "fresh, live or decided_rows is NULL",
            ));
        }
        if !fresh.is_aligned() || !live.is_aligned() || !decided_rows.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "a buffer is misaligned"));
        }
        let n = rows as usize;
        let words = n * (std::mem::size_of::<EktDecision>() / 4);
        let live_r = byte_range(live as usize, words)?;
        if overlaps(byte_range(fresh as usize, words)?, live_r)
            || overlaps(
                byte_range(decided_rows as usize, row_count as usize)?,
                live_r,
            )
        {
            return Err(fail(EktStatus::InvalidArgument, "an input overlaps live"));
        }
        // SAFETY: non-null, aligned and readable by contract; `EktBudgetReport`
        // and `BudgetReport` share their `#[repr(C)]` layout.
        let core_rep: ekit_core::BudgetReport =
            unsafe { ptr::read(report.cast::<ekit_core::BudgetReport>()) };
        // SAFETY: non-null, aligned, non-overlapping and valid by contract.
        let dr = unsafe { aligned_slice(decided_rows, row_count as usize, "decided_rows")? };
        let f = unsafe { aligned_slice(fresh.cast::<Decision>(), n, "fresh")? };
        let l = unsafe { aligned_slice_mut(live.cast::<Decision>(), n, "live")? };
        ekit_core::apply_budget_rows(&core_rep, current_state_version, dr, f, l).map_err(map_err)
    })
}

/// Several brains share one tick budget; the split is data. One
/// weight per brain (`count` of them, `1..=64`, each finite and `> 0`);
/// combat brains get a larger weight than ambient ones. Each frame:
/// `ekt_shares_begin(frame_ns)`, then for every brain in index order
/// `ekt_shares_slice` (its nanoseconds: its share of what is left, so time an
/// early brain did not use flows to the later ones and an overrun shrinks
/// their slices, not the frame), the brain's `ekt_thinker_think_budget` with
/// that slice, and `ekt_shares_spent` with the report's `spent_ns`. A slice of
/// `0` means the frame is used up: skip that brain (or run it with fixed
/// rows). Allocates here only.
///
/// # Safety
/// `weights` valid for `count` reads; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_shares_create(
    weights: *const f32,
    count: u32,
    out: *mut *mut EktShares,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if weights.is_null() {
            return Err(fail(EktStatus::NullPointer, "weights is NULL"));
        }
        if !weights.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "weights is misaligned"));
        }
        if count as usize > ekit_core::MAX_SHARE_BRAINS {
            return Err(fail(EktStatus::ShapeMismatch, "count exceeds 64 brains"));
        }
        // SAFETY: non-null, aligned and valid for `count` reads by contract.
        let w = unsafe { aligned_slice(weights, count as usize, "weights")? };
        let inner = BudgetShares::new(w).map_err(map_err)?;
        let h = Box::into_raw(Box::new(EktShares { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// `ekt_shares_create` from a text table: one `name weight` per line (`#`
/// comments, blank lines), for example `"combat 3\nambient 1"`. Look a brain
/// up with `ekt_shares_id`. A bad line is a plain, line-numbered error.
///
/// # Safety
/// `text` valid for `text_len` bytes; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_shares_load_text(
    text: *const c_char,
    text_len: usize,
    out: *mut *mut EktShares,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if text.is_null() {
            return Err(fail(EktStatus::NullPointer, "text is NULL"));
        }
        if text_len > isize::MAX as usize {
            return Err(fail(EktStatus::InvalidArgument, "text_len too large"));
        }
        // SAFETY: valid for `text_len` bytes by contract.
        let bytes = unsafe { aligned_slice(text.cast::<u8>(), text_len, "text")? };
        let txt = std::str::from_utf8(bytes)
            .map_err(|_| fail(EktStatus::InvalidArgument, "shares text is not UTF-8"))?;
        let inner = BudgetShares::from_text(txt).map_err(map_err)?;
        let h = Box::into_raw(Box::new(EktShares { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// Destroy a share table. NULL is a no-op.
///
/// # Safety
/// `shares` must be NULL or a live handle from `ekt_shares_create` /
/// `ekt_shares_load_text`.
#[no_mangle]
pub unsafe extern "C" fn ekt_shares_destroy(shares: *mut EktShares) {
    if shares.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: from Box::into_raw; released once by contract.
        drop(unsafe { Box::from_raw(shares) });
    }));
}

/// Index of the brain named `name` (NUL-terminated) in a table from
/// `ekt_shares_load_text`; `EKT_STATUS_INVALID_ARGUMENT` if absent.
///
/// # Safety
/// `shares` live; `name` NUL-terminated; `out_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_shares_id(
    shares: *const EktShares,
    name: *const c_char,
    out_id: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "shares is NULL"))?;
        if name.is_null() || out_id.is_null() {
            return Err(fail(EktStatus::NullPointer, "name or out_id is NULL"));
        }
        // SAFETY: NUL-terminated by contract.
        let n = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "name is not UTF-8"))?;
        let id = s
            .inner
            .id(n)
            .ok_or_else(|| fail(EktStatus::InvalidArgument, "no brain of that name"))?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_id, id as u32) }
    })
}

/// Start a frame of `budget_ns` (`> 0`).
///
/// # Safety
/// `shares` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_shares_begin(shares: *mut EktShares, budget_ns: u64) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "shares is NULL"))?;
        s.inner.begin(budget_ns).map_err(map_err)
    })
}

/// Nanoseconds for brain `brain` this frame (brains ask in index order, one
/// per frame); `0` = sit this frame out.
///
/// # Safety
/// `shares` live; `out_ns` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_shares_slice(
    shares: *const EktShares,
    brain: u32,
    out_ns: *mut u64,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "shares is NULL"))?;
        if out_ns.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_ns is NULL"));
        }
        let ns = s.inner.slice(brain as usize).map_err(map_err)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_ns, ns) }
    })
}

/// Record what brain `brain` spent (the budget report's `spent_ns`); it must
/// be the brain whose slice was just taken. `*out_overrun` (may be NULL) is 1
/// if the frame is now over budget.
///
/// # Safety
/// `shares` live; `out_overrun` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_shares_spent(
    shares: *mut EktShares,
    brain: u32,
    spent_ns: u64,
    out_overrun: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "shares is NULL"))?;
        let over = s.inner.spent(brain as usize, spent_ns).map_err(map_err)?;
        if !out_overrun.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { write_out(out_overrun, u32::from(over))? };
        }
        Ok(())
    })
}

/// Where the current frame stands.
///
/// # Safety
/// `shares` live; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_shares_report(
    shares: *const EktShares,
    out: *mut EktSharesReport,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "shares is NULL"))?;
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        if !out.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out is misaligned"));
        }
        let r = s.inner.report();
        // SAFETY: non-null, aligned and writable by contract; same `#[repr(C)]`
        // layout (const-asserted above).
        unsafe { out.cast::<ekit_core::SharesReport>().write(r) };
        Ok(())
    })
}

/// Create a squad table for `population` NPCs (at least 1), nobody following
/// anyone. A follower copies its leader's decision and takes no row of
/// thinking, on the CPU or the GPU: the visible crowd can be larger than the
/// think list. Sized here; never grows. `population` is at most 1048576
/// (`1 << 20`); a larger value returns `EKT_STATUS_CAPACITY_EXCEEDED` without
/// allocating.
///
/// # Safety
/// `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_squads_create(population: u32, out: *mut *mut EktSquads) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let s = Squads::new(population).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktSquads { inner: s }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Destroy a squad table. NULL is a no-op.
///
/// # Safety
/// `squads` must be NULL or a live handle from `ekt_squads_create`.
#[no_mangle]
pub unsafe extern "C" fn ekt_squads_destroy(squads: *mut EktSquads) {
    if squads.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(squads) });
    }));
}

/// Make NPC `follower` copy NPC `leader` from the next `ekt_squads_apply` on.
/// `EKT_STATUS_INVALID_ARGUMENT` when an index is out of range, the two are the
/// same NPC, `leader` is itself a follower, or `follower` leads someone (no
/// chains: a follower copies a thought decision, never another copy).
///
/// # Safety
/// `squads` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_squads_set_leader(
    squads: *mut EktSquads,
    follower: u32,
    leader: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { squads.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "squads is NULL"))?;
        s.inner.set_leader(follower, leader).map_err(map_err)
    })
}

/// NPC `npc` thinks for itself again (a no-op for a non-follower).
///
/// # Safety
/// `squads` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_squads_clear(squads: *mut EktSquads, npc: u32) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { squads.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "squads is NULL"))?;
        s.inner.clear(npc).map_err(map_err)
    })
}

/// The leader `npc` follows, or `EKT_NO_ID` if it follows no one. A follower
/// is a row the think list can skip. `EKT_STATUS_INVALID_ARGUMENT` for an
/// `npc` out of range.
///
/// # Safety
/// `squads` must be a live handle; `out_leader` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_squads_leader_of(
    squads: *const EktSquads,
    npc: u32,
    out_leader: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let q = unsafe { squads.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "squads is NULL"))?;
        if npc >= q.inner.population() {
            return Err(fail(EktStatus::InvalidArgument, "npc out of range"));
        }
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_leader, q.inner.leader_of(npc)) }
    })
}

/// Copy each leader's decision onto its followers. `candidates` and
/// `decisions` hold the whole population (`population` rows). Call it after
/// the leaders' decisions for this pulse are in `decisions` (after
/// `ekt_thinker_think_cpu`, `ekt_thinker_think_budget` or the GPU readback).
/// A follower whose legal list lacks the leader's action keeps its last
/// decision, with `verb_id` re-indexed into its own list: a verb the game did
/// not send a follower never comes back from it. Allocates nothing.
/// `out_report` may be NULL.
///
/// # Safety
/// `squads` must be a live handle; `candidates` valid for `population` reads;
/// `decisions` valid for `population` reads and writes, not overlapping
/// `candidates`; `out_report` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_squads_apply(
    squads: *const EktSquads,
    candidates: *const EktNpcCandidates,
    decisions: *mut EktDecision,
    out_report: *mut EktFollowReport,
) -> EktStatus {
    guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(EktFollowReport::default()) };
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { squads.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "squads is NULL"))?;
        if candidates.is_null() || decisions.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "candidates or decisions is NULL",
            ));
        }
        if !candidates.is_aligned() || !decisions.is_aligned() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "candidates or decisions is misaligned",
            ));
        }
        let n = s.inner.population() as usize;
        let cand_range = byte_range(
            candidates as usize,
            n * (std::mem::size_of::<EktNpcCandidates>() / 4),
        )?;
        let dec_range = byte_range(
            decisions as usize,
            n * (std::mem::size_of::<EktDecision>() / 4),
        )?;
        if overlaps(cand_range, dec_range) {
            return Err(fail(
                EktStatus::InvalidArgument,
                "decisions overlaps candidates",
            ));
        }
        // SAFETY: non-null, aligned, non-overlapping, valid for `n` elements by
        // contract; the C and core structs share their `#[repr(C)]` layout.
        let cands: &[NpcCandidates] =
            unsafe { aligned_slice(candidates.cast::<NpcCandidates>(), n, "candidates")? };
        let decs: &mut [Decision] =
            unsafe { aligned_slice_mut(decisions.cast::<Decision>(), n, "decisions")? };
        let rep = s.inner.apply(cands, decs).map_err(map_err)?;
        if !out_report.is_null() {
            // SAFETY: as above; same `#[repr(C)]` layout.
            unsafe { out_report.cast::<ekit_core::FollowReport>().write(rep) };
        }
        Ok(())
    })
}

/// Create a replay log for `brain` + `adapter`: a ring
/// of `capacity_bytes` (at most 1 GiB) that must fit one record of
/// `max_rows` rows. Recording copies plain data and allocates nothing; when
/// the ring is full the oldest records go, so the log holds the latest calls.
/// The file is compacted when it is written (replay format 13).
///
/// The whole ring is allocated and zero-filled here, so its memory is
/// committed at create (a 1 GiB ring: about 1 GiB and 0.2 s), not as it
/// fills. It holds each call as plain rows: about 1,216 bytes a row with
/// 5 raw fields (1,196 bytes of candidates and decisions, 4 bytes a raw
/// field), plus 64 bytes a call (88 for a think record); a think record
/// adds 16 bytes a row for modes, 364 for a life call, 8 a row and 32 a
/// candidate for candidate lists, 4 each for outcomes and chosen
/// candidates, and 4 a field more for Q48.16 rows; a perception record 968
/// bytes an input. Size it as
/// `ticks * (rows * bytes_a_row + 64)`: a 1 GiB ring holds 88 ticks of
/// 10,000 rows (about 1.5 s at 60 Hz), 440 of 2,000. For a longer history
/// record fewer rows or fewer ticks, or write the ring out and start a new
/// one; `docs/integration.md` ("How big is a recording") has the table.
/// The log is bound to this pair: after a hot-swap, write it and create a
/// new one.
///
/// # Safety
/// `brain` and `adapter` must be live handles; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_create(
    brain: *const EktBrain,
    adapter: *const EktAdapter,
    capacity_bytes: usize,
    max_rows: u32,
    out: *mut *mut EktReplay,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let a = unsafe { adapter.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "adapter is NULL"))?;
        let log = ReplayLog::new(&b.inner, &a.inner, capacity_bytes, max_rows).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktReplay {
            inner: log,
            adapter: a.inner.clone(),
        }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Destroy a replay log. NULL is a no-op.
///
/// # Safety
/// `replay` must be NULL or a live handle from `ekt_replay_create`.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_destroy(replay: *mut EktReplay) {
    if replay.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(replay) });
    }));
}

/// Record one plain `ekt_think` call (no life table): the inputs it was
/// given (`state_version`, `raw_or_features` with `row_stride` floats per
/// row, `candidates` = the call's `npcs`, and `before`, the decisions it
/// started from) and what it returned (`after`, `report`); all row arrays
/// are `batch_rows` long. `row_stride` must be the adapter's field count
/// (`EKT_STATUS_SHAPE_MISMATCH` otherwise, nothing recorded);
/// `raw_or_features` is stored as given (rows it does not cover failed in
/// the call and fail again when re-decided). Drops the oldest records to
/// make room; a call larger than the whole ring is refused with
/// `EKT_STATUS_CAPACITY_EXCEEDED`. Allocates nothing.
///
/// It does not store the candidate, outcome or fixed-point options: a call
/// that used one (`report->think_options` not 0) is refused with
/// `EKT_STATUS_INVALID_ARGUMENT` and nothing is recorded; record it with
/// `ekt_replay_record_think`. The why snapshot changes no decision and
/// records fine.
///
/// # Safety
/// `replay` must be a live handle; `raw_or_features` valid for its `len`
/// reads; `candidates`, `before` and `after` valid for `batch_rows` reads;
/// `report` valid for a read.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_replay_record(
    replay: *mut EktReplay,
    state_version: u64,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    before: *const EktDecision,
    after: *const EktDecision,
    report: *const EktThinkReport,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        if candidates.is_null() || before.is_null() || after.is_null() || report.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "candidates, before, after or report is NULL",
            ));
        }
        if !candidates.is_aligned()
            || !before.is_aligned()
            || !after.is_aligned()
            || !report.is_aligned()
        {
            return Err(fail(
                EktStatus::InvalidArgument,
                "a row array is misaligned",
            ));
        }
        if batch_rows == 0 {
            return Err(fail(EktStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = batch_rows as usize;
        // SAFETY: non-null, aligned, valid for `n` reads by contract; the C and
        // core structs share their `#[repr(C)]` layout.
        let (cands, bef, aft, rep) = unsafe {
            (
                aligned_slice(candidates.cast::<NpcCandidates>(), n, "candidates")?,
                aligned_slice(before.cast::<Decision>(), n, "before")?,
                aligned_slice(after.cast::<Decision>(), n, "after")?,
                ptr::read(report.cast::<ekit_core::ThinkReport>()),
            )
        };
        r.inner
            .record(state_version, ins[0], row_stride, cands, bef, aft, &rep)
            .map_err(map_err)
    })
}

/// `ekt_replay_record` plus each row's mode after the call (`modes`,
/// `batch_rows` long, from `ekt_thinker_modes`), so `ekt_replay_check_file`
/// checks the modes bit for bit too (replay format 6). Use it for a brain
/// with modes.
///
/// # Safety
/// As `ekt_replay_record`; `modes` valid for `batch_rows` reads.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_replay_record_modes(
    replay: *mut EktReplay,
    state_version: u64,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    before: *const EktDecision,
    after: *const EktDecision,
    report: *const EktThinkReport,
    modes: *const EktModeState,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        if candidates.is_null()
            || before.is_null()
            || after.is_null()
            || report.is_null()
            || modes.is_null()
        {
            return Err(fail(
                EktStatus::NullPointer,
                "candidates, before, after, report or modes is NULL",
            ));
        }
        if !candidates.is_aligned()
            || !before.is_aligned()
            || !after.is_aligned()
            || !report.is_aligned()
            || !modes.is_aligned()
        {
            return Err(fail(
                EktStatus::InvalidArgument,
                "a row array is misaligned",
            ));
        }
        if batch_rows == 0 {
            return Err(fail(EktStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = batch_rows as usize;
        // SAFETY: non-null, aligned, valid for `n` reads by contract; the C and
        // core structs share their `#[repr(C)]` layout.
        let (cands, bef, aft, rep, ms) = unsafe {
            (
                aligned_slice(candidates.cast::<NpcCandidates>(), n, "candidates")?,
                aligned_slice(before.cast::<Decision>(), n, "before")?,
                aligned_slice(after.cast::<Decision>(), n, "after")?,
                ptr::read(report.cast::<ekit_core::ThinkReport>()),
                aligned_slice(modes.cast::<ekit_core::ModeState>(), n, "modes")?,
            )
        };
        r.inner
            .record_modes(state_version, ins[0], row_stride, cands, bef, aft, &rep, ms)
            .map_err(map_err)
    })
}

/// Record one `ekt_thinker_think_squad` call: as `ekt_replay_record`, plus
/// each row's `EktSquadRow` before the call (`squad_before`, what was
/// passed in) and after it (`squad_after`, what it wrote), so
/// `ekt_replay_check_file` re-decides the tokens, roles and target
/// hysteresis bit for bit (replay format 9). Allocates nothing.
///
/// # Safety
/// As `ekt_replay_record`; `squad_before` and `squad_after` valid for
/// `batch_rows` reads.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_replay_record_squad(
    replay: *mut EktReplay,
    state_version: u64,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    before: *const EktDecision,
    after: *const EktDecision,
    squad_before: *const EktSquadRow,
    squad_after: *const EktSquadRow,
    report: *const EktThinkReport,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        if candidates.is_null()
            || before.is_null()
            || after.is_null()
            || squad_before.is_null()
            || squad_after.is_null()
            || report.is_null()
        {
            return Err(fail(
                EktStatus::NullPointer,
                "candidates, before, after, squad_before, squad_after or report is NULL",
            ));
        }
        if !candidates.is_aligned()
            || !before.is_aligned()
            || !after.is_aligned()
            || !squad_before.is_aligned()
            || !squad_after.is_aligned()
            || !report.is_aligned()
        {
            return Err(fail(
                EktStatus::InvalidArgument,
                "a row array is misaligned",
            ));
        }
        if batch_rows == 0 {
            return Err(fail(EktStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = batch_rows as usize;
        // SAFETY: non-null, aligned, valid for `n` reads by contract; the C and
        // core structs share their `#[repr(C)]` layout.
        let (cands, bef, aft, sb, sa, rep) = unsafe {
            (
                std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), n),
                std::slice::from_raw_parts(before.cast::<Decision>(), n),
                std::slice::from_raw_parts(after.cast::<Decision>(), n),
                std::slice::from_raw_parts(squad_before.cast::<ekit_core::SquadRow>(), n),
                std::slice::from_raw_parts(squad_after.cast::<ekit_core::SquadRow>(), n),
                ptr::read(report.cast::<ekit_core::ThinkReport>()),
            )
        };
        r.inner
            .record_squad(
                state_version,
                ins[0],
                row_stride,
                cands,
                bef,
                aft,
                sb,
                sa,
                &rep,
            )
            .map_err(map_err)
    })
}

/// Record one `ekt_think` call with a life table (replay format 11): what
/// `ekt_replay_record` stores, each row's mode after the call (`modes`,
/// `batch_rows` long from `ekt_thinker_modes`, or NULL for a brain without
/// modes), the call's `pulse` and `residents`, each row's resident state
/// before the call (`life_before`, `batch_rows * EKT_LIFE_ROW_WORDS` words
/// that `ekt_life_save_rows` copied right before the think call) and after
/// it (read from `life` now). `ekt_replay_check_file` re-decides the call
/// from `life_before` and checks the decisions, the modes and every
/// resident's state after the call bit for bit; it needs nothing recorded
/// before the call, so a trimmed window or a stream that dropped calls
/// re-decides too. Push events with `ekt_life_push_event_recorded` and
/// forget residents with `ekt_life_clear_recorded` so the replay also sees
/// them between calls. Allocates nothing. As `ekt_replay_record`, an
/// `ekt_think` call that used candidates, outcomes or fixed-point rows is
/// refused (`EKT_STATUS_INVALID_ARGUMENT`): record it with
/// `ekt_replay_record_think`.
///
/// # Safety
/// As `ekt_replay_record`; `modes` NULL or valid for `batch_rows` reads;
/// `residents` valid for `batch_rows` reads; `life_before` valid for
/// `batch_rows * EKT_LIFE_ROW_WORDS` reads; `life` a live handle.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_replay_record_life(
    replay: *mut EktReplay,
    state_version: u64,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    before: *const EktDecision,
    after: *const EktDecision,
    report: *const EktThinkReport,
    modes: *const EktModeState,
    pulse: u64,
    residents: *const u32,
    life_before: *const u32,
    life: *const EktLife,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        // SAFETY: as above.
        let l =
            unsafe { life.as_ref() }.ok_or_else(|| fail(EktStatus::NullPointer, "life is NULL"))?;
        if candidates.is_null() || before.is_null() || after.is_null() || report.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "candidates, before, after or report is NULL",
            ));
        }
        if !candidates.is_aligned()
            || !before.is_aligned()
            || !after.is_aligned()
            || !report.is_aligned()
            || !modes.is_aligned()
        {
            return Err(fail(
                EktStatus::InvalidArgument,
                "a row array is misaligned",
            ));
        }
        if batch_rows == 0 {
            return Err(fail(EktStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = batch_rows as usize;
        // SAFETY: valid by contract.
        let rs = unsafe { ffi_slice::<u32, u32>(residents, n, "residents is NULL") }?;
        // SAFETY: as above.
        let lb = unsafe {
            ffi_slice::<u32, u32>(life_before, n * EKT_LIFE_ROW_WORDS, "life_before is NULL")
        }?;
        // SAFETY: non-null, aligned, valid for `n` reads by contract; the C and
        // core structs share their `#[repr(C)]` layout.
        let (cands, bef, aft, rep) = unsafe {
            (
                std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), n),
                std::slice::from_raw_parts(before.cast::<Decision>(), n),
                std::slice::from_raw_parts(after.cast::<Decision>(), n),
                ptr::read(report.cast::<ekit_core::ThinkReport>()),
            )
        };
        let ms = if modes.is_null() {
            None
        } else {
            // SAFETY: non-null, aligned, valid for `n` reads by contract.
            Some(unsafe { std::slice::from_raw_parts(modes.cast::<ekit_core::ModeState>(), n) })
        };
        r.inner
            .record_life(
                state_version,
                ins[0],
                row_stride,
                cands,
                bef,
                aft,
                &rep,
                ms,
                pulse,
                rs,
                lb,
                &l.inner,
            )
            .map_err(map_err)
    })
}

/// Record one `ekt_think` call after it returned `EKT_STATUS_OK`, from the
/// same `args` (a format-12 think record when it used an option): the rows as given
/// (floats, or the Q16.16 / Q48.16 integers), `npcs`, the candidate runs
/// and list, the outcomes, the chosen candidates (`out_candidate`, when
/// set), the determinism-checks flag, the decisions it wrote
/// (`out_decisions`) and its report (`out_report`, required), plus what the
/// args do not hold: `before`, the decisions the call started from
/// (`batch_rows`, copied before the call: `out_decisions` is in/out);
/// `modes`, each row's mode after the call (the array the call filled
/// through `args->out_modes`), or NULL;
/// and for a life call (`args->life` set) `life_before`, each row's resident
/// state before the call (`batch_rows * EKT_LIFE_ROW_WORDS` words from
/// `ekt_life_save_rows`), the states after are read from `args->life` now.
/// `ekt_replay_check_file` re-decides the call with every option and
/// checks the decisions, the report, the modes, the chosen candidates
/// (`EKT_REPLAY_MISMATCH_CANDIDATE`) and the resident states bit for bit.
/// The why snapshot (`out_why`) and traces are not recorded. An empty
/// call (`batch_rows == 0`) decided nothing: it returns OK and records
/// nothing. A call with
/// none of candidates, outcomes, chosen candidates or fixed-point rows is
/// stored as the record the older record calls wrote (replay formats 7 to
/// 11; `expand_replay` gives a file of that format back). `args->adapter` must be the replay's
/// adapter (the one given to `ekt_replay_create`, or one equal to it):
/// `EKT_STATUS_INVALID_ARGUMENT` otherwise (also for NULL), since the
/// replay re-decides every call with its own adapter. `row_stride` must be
/// the adapter's field count and the inputs (`inputs.len`, or
/// `fixed_input_len` for fixed-point rows) exactly `batch_rows *
/// row_stride` values: `EKT_STATUS_SHAPE_MISMATCH` otherwise, nothing
/// recorded. A batch decided with
/// `ekt_think_range` is recorded once, whole, after every range returned:
/// the whole batch's `args` (as given to the ranges), `before` copied
/// before the first range ran, `modes` as the ranges filled it through
/// `out_modes` (or NULL), and `out_report`
/// pointing at one report that sums the ranges' `rows_processed`,
/// `rows_failed` and `rows_no_legal`, with their (shared) `state_version`
/// and `think_options`. Drops the oldest records to make room; a call
/// larger than the whole ring is refused with
/// `EKT_STATUS_CAPACITY_EXCEEDED`. Allocates nothing.
///
/// # Safety
/// `replay` a live handle; `args` as for `ekt_think` (after the call);
/// `before` valid for `batch_rows` reads; `modes` NULL or valid for
/// `batch_rows` reads; `life_before` valid for `batch_rows *
/// EKT_LIFE_ROW_WORDS` reads when `args->life` is set (ignored otherwise).
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_record_think(
    replay: *mut EktReplay,
    args: *const EktThinkArgs,
    before: *const EktDecision,
    modes: *const EktModeState,
    life_before: *const u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        // SAFETY: caller contract on `args`.
        let a = unsafe { read_think_args(args) }?;
        if a.batch_rows == 0 {
            // An empty `ekt_think` decided nothing and was not a tick:
            // nothing to record (its arrays may be NULL).
            return Ok(());
        }
        // SAFETY: NULL or a live handle by contract.
        let same = unsafe { a.adapter.as_ref() }.is_some_and(|ad| ad.inner == r.adapter);
        if !same {
            return Err(fail(
                EktStatus::InvalidArgument,
                "args->adapter is not the replay's adapter (or NULL): the replay re-decides with its own",
            ));
        }
        if a.out_report.is_null() || a.npcs.is_null() || a.out_decisions.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "args->out_report, npcs or out_decisions is NULL",
            ));
        }
        let b = a.batch_rows as usize;
        // SAFETY (all slices below): non-null where a count is non-zero,
        // aligned (checked), valid for their counts by contract; the Ekt*
        // types share their `#[repr(C)]` layout with the core types.
        let rep = unsafe {
            aligned_slice(
                a.out_report.cast::<ekit_core::ThinkReport>(),
                1,
                "out_report",
            )?[0]
        };
        let one = [a.inputs];
        // SAFETY: valid 1-element stack array; caller contract on the view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let inputs = unsafe {
            match a.input_format {
                EKT_INPUT_F32 => Inputs::F32(ins[0]),
                EKT_INPUT_Q16_16 => Inputs::Q16_16(opt_slice(
                    a.fixed_inputs.cast::<i32>(),
                    a.fixed_input_len,
                    "fixed_inputs is NULL or misaligned",
                )?),
                EKT_INPUT_Q48_16 => Inputs::Q48_16(opt_slice(
                    a.fixed_inputs.cast::<i64>(),
                    a.fixed_input_len,
                    "fixed_inputs is NULL or misaligned",
                )?),
                _ => return Err(fail(EktStatus::InvalidArgument, "unknown input_format")),
            }
        };
        // The rule `ekt_think` applies (the args carry the replay's adapter,
        // so the width is `row_stride`); the core checks it again, with the
        // stride against the adapter's field count.
        check_input_len(
            a.input_format == EKT_INPUT_F32,
            inputs.len(),
            b,
            a.row_stride,
        )?;
        let npcs: &[NpcCandidates] =
            unsafe { aligned_slice(a.npcs.cast::<NpcCandidates>(), b, "npcs")? };
        let after: &[Decision] =
            unsafe { aligned_slice(a.out_decisions.cast::<Decision>(), b, "out_decisions")? };
        let bef: &[Decision] =
            unsafe { ffi_slice::<EktDecision, Decision>(before, b, "before is NULL")? };
        let mut call = ThinkCall::new(
            a.state_version,
            inputs,
            a.row_stride,
            npcs,
            bef,
            after,
            &rep,
        )
        .checked(a.flags & EKT_THINK_UNCHECKED == 0);
        if !a.candidate_runs.is_null() {
            let runs = unsafe {
                aligned_slice(
                    a.candidate_runs.cast::<ekit_core::CandidateRun>(),
                    b,
                    "candidate_runs",
                )?
            };
            let list = unsafe {
                opt_slice(
                    a.candidate_list.cast::<ekit_core::Candidate>(),
                    a.candidate_count,
                    "candidate_list is NULL or misaligned",
                )?
            };
            call = call.candidates(runs, list);
        } else if a.candidate_count != 0 {
            return Err(fail(
                EktStatus::InvalidArgument,
                "candidate_list set without candidate_runs",
            ));
        }
        if !a.outcomes.is_null() {
            call = call.outcomes(unsafe { aligned_slice(a.outcomes, b, "outcomes")? });
        }
        if !a.out_candidate.is_null() {
            call = call.out_candidate(unsafe {
                aligned_slice(a.out_candidate.cast_const(), b, "out_candidate")?
            });
        }
        if !modes.is_null() {
            call = call
                .modes(unsafe { aligned_slice(modes.cast::<ekit_core::ModeState>(), b, "modes")? });
        }
        // SAFETY: NULL or live by contract.
        if let Some(l) = unsafe { a.life.as_ref() } {
            if a.residents.is_null() {
                return Err(fail(EktStatus::NullPointer, "args->residents is NULL"));
            }
            let residents = unsafe { aligned_slice(a.residents, b, "residents")? };
            let lb = unsafe {
                ffi_slice::<u32, u32>(life_before, b * EKT_LIFE_ROW_WORDS, "life_before is NULL")?
            };
            call = call.life(ThinkCallLife {
                pulse: a.pulse,
                residents,
                before: lb,
                after: LifeAfter::Table(&l.inner),
            });
        }
        let (extra_tf, _) = unsafe {
            read_target_features_extra(
                a.target_features_extra,
                b,
                a.candidate_count,
                !a.candidate_runs.is_null(),
            )?
        };
        if let Some(ex) = extra_tf {
            call = call.extra_target_features(ex);
        }
        r.inner.record_think(&call).map_err(map_err)
    })
}

/// The planner node budget the life calls recorded from now on ran with:
/// pass the thinker's (`ekt_thinker_set_planner_budget`) so the replay
/// defers the same rows (replay format 11 stores it in each life record).
/// `0`, the default, = none.
///
/// # Safety
/// `replay` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_set_planner_budget(
    replay: *mut EktReplay,
    nodes: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        r.inner.set_plan_budget(nodes);
        Ok(())
    })
}

/// Records held, and records dropped because the ring was full. Either
/// output may be NULL.
///
/// # Safety
/// `replay` must be a live handle; each non-NULL output valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_state(
    replay: *const EktReplay,
    out_records: *mut u64,
    out_dropped: *mut u64,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let r = unsafe { replay.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        // SAFETY: each non-null output is valid for a write by contract.
        unsafe {
            if !out_records.is_null() {
                out_records.write(r.inner.records());
            }
            if !out_dropped.is_null() {
                out_dropped.write(r.inner.dropped());
            }
        }
        Ok(())
    })
}

/// Write the log to `path` as one self-contained file: the brain, the
/// adapter and the recorded calls, oldest first. This file is the bug
/// report: `ekt_replay_check_file` re-decides it anywhere. It is replay
/// format 13 (compact frames, `spec/replay-v13.md`, coded from the ring's
/// records as it is written, frame by frame: the file never exists whole
/// in memory) when the log holds a call, and the empty format-6 file when
/// it holds none.
///
/// Call it off the pulse: it codes the whole ring (about 0.3 s for a full
/// 1 GiB ring of realistic calls) and allocates, before it opens the file,
/// scratch that scales with the largest recorded call, not with the ring:
/// the previous record of each kind (about one record), room for one coded
/// frame of the largest record (2.25 times its size, the most a frame can
/// take), a copy of a record that wraps the ring's end (when one does) and
/// a 64 KiB write buffer: 3.3 to 4.3 times the largest record (a record is
/// about 1,216 bytes a row: 8 to 11 MiB at 2,000 rows, 40 to 52 MiB at
/// 10,000). Every allocation asks
/// the allocator (the game's, once `ekt_set_allocator` (experimental)
/// installed it) and takes
/// no for an answer: a refusal returns `EKT_STATUS_CAPACITY_EXCEEDED`
/// ("not enough memory to write the replay file") with the file untouched,
/// never an abort. A crash handler with no memory to spare writes the sync
/// log (`ekt_sync_write`) instead, which allocates nothing.
///
/// # Safety
/// `replay` must be a live handle; `path` a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_write(
    replay: *const EktReplay,
    path: *const c_char,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let r = unsafe { replay.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        if path.is_null() {
            return Err(fail(EktStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))?;
        r.inner.write(Path::new(s)).map_err(map_err)
    })
}

/// `ekt_replay_write` of the last `keep_calls` recorded calls only, with
/// the perception and life events recorded before each of them: what a
/// crash dump that keeps the last seconds writes (count the calls in the
/// window, pass that). The calls left out count as dropped before the file
/// was written. Every record re-decides without the ones before it (a life
/// record carries its residents' state), so the window re-decides exactly
/// as the whole recording would. Off the pulse: it streams the window's
/// frames from the ring as `ekt_replay_write` does, with the same scratch
/// (sized by the window's largest call) and the same
/// `EKT_STATUS_CAPACITY_EXCEEDED` when the allocator refuses it.
///
/// # Safety
/// `replay` must be a live handle; `path` a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_write_last(
    replay: *const EktReplay,
    keep_calls: u64,
    path: *const c_char,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let r = unsafe { replay.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        // SAFETY: NUL-terminated by contract.
        let s = unsafe { path_arg(path) }?;
        r.inner
            .write_last(Path::new(s), keep_calls)
            .map_err(map_err)
    })
}

/// Trim a replay file: write `path`'s last `keep_calls` calls to
/// `out_path` (they may be the same file), as `ekt_replay_write_last`
/// does for a live log. Any replay format reads; the window keeps the
/// file's format. A file that does not decode is refused
/// (`EKT_STATUS_INVALID_ARGUMENT`) and nothing is written.
///
/// # Safety
/// `path` and `out_path` valid NUL-terminated strings.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_trim_file(
    path: *const c_char,
    keep_calls: u64,
    out_path: *const c_char,
) -> EktStatus {
    guard(|| {
        // SAFETY: NUL-terminated by contract.
        let i = unsafe { path_arg(path) }?;
        // SAFETY: as above.
        let o = unsafe { path_arg(out_path) }?;
        let bytes = std::fs::read(i)
            .map_err(|e| fail(EktStatus::InvalidArgument, &format!("replay read {i}: {e}")))?;
        let out = ekit_core::trim_replay(&bytes, keep_calls).map_err(map_err)?;
        std::fs::write(o, out).map_err(|e| {
            fail(
                EktStatus::InvalidArgument,
                &format!("replay write {o}: {e}"),
            )
        })
    })
}

/// A path argument as UTF-8.
///
/// # Safety
/// `p` NULL or a valid NUL-terminated string.
unsafe fn path_arg<'a>(p: *const c_char) -> Result<&'a str, EktStatus> {
    if p.is_null() {
        return Err(fail(EktStatus::NullPointer, "path is NULL"));
    }
    // SAFETY: non-null NUL-terminated string by contract.
    unsafe { CStr::from_ptr(p) }
        .to_str()
        .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))
}

/// Open a replay file, re-decide every record with the brain and adapter it
/// carries on the deterministic CPU thinker, and compare bit for bit
/// (decisions; the report's counts and `state_version`; recorded modes and
/// perceived features; for a life record, every resident's state after the
/// call, and its state before the call against what the previous records
/// and the recorded life events left, counted in `unrecorded_life_records`).
/// The first mismatch is named in `*out_report`, with its kind
/// (`EKT_REPLAY_MISMATCH_*`). Every replay format from 1 to 13 reads. A file that cannot be read or decoded returns
/// `EKT_STATUS_INVALID_ARGUMENT` with a plain message.
///
/// # Safety
/// `path` a valid NUL-terminated string; `out_report` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_check_file(
    path: *const c_char,
    out_report: *mut EktReplayReport,
) -> EktStatus {
    guard(|| {
        if out_report.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_report is NULL"));
        }
        if !out_report.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
        }
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out_report.write(EktReplayReport::default()) };
        if path.is_null() {
            return Err(fail(EktStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))?;
        let rep = ekit_core::replay_file(Path::new(s)).map_err(map_err)?;
        // SAFETY: as above; same `#[repr(C)]` layout.
        unsafe { out_report.cast::<ekit_core::ReplayReport>().write(rep) };
        Ok(())
    })
}

/// `ekt_replay_check_file`, and the digest of every decision it re-decided:
/// FNV-1a 64 over each decision's `verb_id`, `action_id`, `target_id`,
/// `waypoint_id` and the score's bits (4 little-endian bytes each), oldest
/// record first; after a life record's decisions (replay format 8) also the
/// `ekt_life_hash` (seed 0) of its residents after the call, as 8
/// little-endian bytes, so a goal, plan step or memory that diverged changes
/// it (files without life digest as before). Two machines that re-decide a
/// replay to the same digest decided every row to the same bits; the
/// desync-check kit
/// (`examples/c/desync_check.c`) compares it with the committed golden
/// digests. `*out_digest` is written 0 on failure.
///
/// # Safety
/// `path` a valid NUL-terminated string; `out_report` and `out_digest`
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_replay_digest_file(
    path: *const c_char,
    out_report: *mut EktReplayReport,
    out_digest: *mut u64,
) -> EktStatus {
    guard(|| {
        if out_report.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_report is NULL"));
        }
        if out_digest.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_digest is NULL"));
        }
        if !out_report.is_aligned() || !out_digest.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "an output is misaligned"));
        }
        // SAFETY: non-null, aligned and writable by contract.
        unsafe {
            out_report.write(EktReplayReport::default());
            out_digest.write(0);
        }
        if path.is_null() {
            return Err(fail(EktStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))?;
        let (rep, digest) = ekit_core::replay_file_with_digest(Path::new(s)).map_err(map_err)?;
        // SAFETY: as above; same `#[repr(C)]` layout.
        unsafe {
            out_report.cast::<ekit_core::ReplayReport>().write(rep);
            out_digest.write(digest);
        }
        Ok(())
    })
}

/// Create a training log for `brain` (on request): a ring
/// of `capacity_bytes` (at most 1 GiB) of decided rows with their rewards.
/// Recording allocates nothing; when the ring is full the oldest rows go.
/// Learning never happens here: `ekt_train_write` saves the log, the offline
/// `ekt_train_file` turns it into a new brain file, and that file goes in
/// only through `ekt_slots_stage_*`, which replays a held-out batch first.
///
/// # Safety
/// `brain` must be a live handle; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_train_create(
    brain: *const EktBrain,
    capacity_bytes: usize,
    out: *mut *mut EktTrain,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        let log = TrainLog::new(&b.inner, capacity_bytes).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(EktTrain { inner: log }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Destroy a training log. NULL is a no-op.
///
/// # Safety
/// `train` must be NULL or a live handle from `ekt_train_create`.
#[no_mangle]
pub unsafe extern "C" fn ekt_train_destroy(train: *mut EktTrain) {
    if train.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(train) });
    }));
}

/// Record one decided batch with the reward the game later assigned to each
/// row (`rewards[r]`; NaN = unknown, the row is kept but skipped by
/// training). `raw_or_features` and `row_stride` are as the think call got
/// them (`adapter` NULL = features); `candidates`, `decisions` and `rewards`
/// are `batch_rows` long. A row with short data or no verb is not recorded.
/// Writes the rows recorded to `*out_recorded` (may be NULL). Allocates
/// nothing.
///
/// # Safety
/// `train` must be a live handle; `adapter` NULL or live; `raw_or_features`
/// valid for its `len` reads; the row arrays valid for `batch_rows` reads;
/// `out_recorded` NULL or valid for a write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_train_record(
    train: *mut EktTrain,
    state_version: u64,
    adapter: *const EktAdapter,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    decisions: *const EktDecision,
    rewards: *const f32,
    out_recorded: *mut u32,
) -> EktStatus {
    guard(|| {
        if !out_recorded.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_recorded.write(0) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let t = unsafe { train.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "train is NULL"))?;
        let ad = if adapter.is_null() {
            None
        } else {
            // SAFETY: non-null and live by contract.
            Some(&unsafe { &*adapter }.inner)
        };
        if candidates.is_null() || decisions.is_null() || rewards.is_null() {
            return Err(fail(
                EktStatus::NullPointer,
                "candidates, decisions or rewards is NULL",
            ));
        }
        if !candidates.is_aligned() || !decisions.is_aligned() || !rewards.is_aligned() {
            return Err(fail(
                EktStatus::InvalidArgument,
                "a row array is misaligned",
            ));
        }
        if batch_rows == 0 {
            return Err(fail(EktStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = batch_rows as usize;
        // SAFETY: non-null, aligned, valid for `n` reads by contract; the C and
        // core structs share their `#[repr(C)]` layout.
        let (cands, decs, rew) = unsafe {
            (
                aligned_slice(candidates.cast::<NpcCandidates>(), n, "candidates")?,
                aligned_slice(decisions.cast::<Decision>(), n, "decisions")?,
                aligned_slice(rewards, n, "rewards")?,
            )
        };
        let recorded = t
            .inner
            .record_batch(state_version, ad, ins[0], row_stride, cands, decs, rew)
            .map_err(map_err)?;
        if !out_recorded.is_null() {
            // SAFETY: as above.
            unsafe { out_recorded.write(recorded) };
        }
        Ok(())
    })
}

/// Rows held, and rows dropped because the ring was full. Either output may
/// be NULL.
///
/// # Safety
/// `train` must be a live handle; each non-NULL output valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_train_state(
    train: *const EktTrain,
    out_rows: *mut u64,
    out_dropped: *mut u64,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { train.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "train is NULL"))?;
        // SAFETY: each non-null output is valid for a write by contract.
        unsafe {
            if !out_rows.is_null() {
                out_rows.write(t.inner.rows());
            }
            if !out_dropped.is_null() {
                out_dropped.write(t.inner.dropped());
            }
        }
        Ok(())
    })
}

/// Write the log to `path` as one file: the brain and the rows, oldest
/// first. Call it off the pulse (it allocates the file image).
///
/// # Safety
/// `train` must be a live handle; `path` a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn ekt_train_write(train: *const EktTrain, path: *const c_char) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { train.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "train is NULL"))?;
        if path.is_null() {
            return Err(fail(EktStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))?;
        t.inner.write(Path::new(s)).map_err(map_err)
    })
}

/// The offline training job: read the training log at `log_path` and the
/// readable one-layer brain at `brain_path`, move each verb's score toward
/// the reward the rows paid for it (least squares, `learning_rate` in
/// `(0, 1]`, `passes` in `1..=1000`, no weight moving more than `max_change`
/// in total), and write the new brain as text to `out_path`. Run it outside
/// the game; install the result only through `ekt_slots_stage_files`. The
/// same log and settings give the same file. `out_report` may be NULL.
///
/// # Safety
/// The paths are valid NUL-terminated strings; `out_report` NULL or valid for
/// a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_train_file(
    log_path: *const c_char,
    brain_path: *const c_char,
    out_path: *const c_char,
    learning_rate: f32,
    passes: u32,
    max_change: f32,
    out_report: *mut EktTrainReport,
) -> EktStatus {
    guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(EktTrainReport::default()) };
        }
        if log_path.is_null() || brain_path.is_null() || out_path.is_null() {
            return Err(fail(EktStatus::NullPointer, "a path is NULL"));
        }
        // SAFETY: non-null NUL-terminated strings by contract.
        let path = |p: *const c_char| {
            unsafe { CStr::from_ptr(p) }
                .to_str()
                .map_err(|_| fail(EktStatus::InvalidArgument, "path is not valid UTF-8"))
        };
        let (lp, bp, op) = (path(log_path)?, path(brain_path)?, path(out_path)?);
        let rep = ekit_core::train_file(
            Path::new(lp),
            Path::new(bp),
            Path::new(op),
            TrainOptions {
                learning_rate,
                passes,
                max_change,
            },
        )
        .map_err(map_err)?;
        if !out_report.is_null() {
            // SAFETY: as above; same `#[repr(C)]` layout.
            unsafe { out_report.cast::<ekit_core::TrainReport>().write(rep) };
        }
        Ok(())
    })
}

// ------------------------------------------------- perception and memory

/// Tuning of a memory table (`ekt_memory_create`), fixed at creation. Fill
/// it with `ekt_memory_config_default` and change what you need. Distances
/// are in the game's units; cosines are of half-angles from the facing
/// direction. Every value must be finite.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktMemoryConfig {
    /// Farthest a target can be seen (`> 0`).
    pub vision_range: f32,
    /// Within this distance a target is seen whatever the facing (`>= 0`).
    pub vision_near: f32,
    /// Cosine of the full-sight cone's half-angle (`-1..=1`).
    pub vision_cos_fov: f32,
    /// Cosine of the peripheral cone's half-angle (`<= vision_cos_fov`);
    /// between the cones sight falls from `peripheral_weight` to 0.
    pub vision_cos_peripheral: f32,
    /// Sight at the inner edge of the peripheral band, `0..=1`.
    pub peripheral_weight: f32,
    /// Sight multiplier in total darkness, `0..=1`.
    pub light_floor: f32,
    /// `seen` at or above this is a sighting (`seen_player = 1`, the
    /// last-known position moves), `0..=1`.
    pub seen_threshold: f32,
    /// How much a noise counts towards suspicion (`>= 0`).
    pub hearing_weight: f32,
    /// A noise at or above this is a stimulus and, without a sighting,
    /// moves the last-known position, `0..=1`.
    pub hearing_threshold: f32,
    /// Suspicion added per pulse at stimulus 1 (`>= 0`).
    pub suspicion_rise: f32,
    /// Suspicion is multiplied by this every pulse (`0..=1`; see
    /// `ekt_memory_half_life_decay`).
    pub suspicion_decay: f32,
    /// Familiarity added per pulse a character is seen, times how clearly.
    pub familiarity_rise: f32,
    /// Familiarity is multiplied by this every pulse (`0..=1`).
    pub familiarity_decay: f32,
    /// Threat added per pulse a hostile character is seen, times how
    /// clearly.
    pub threat_sight: f32,
    /// Threat added to the character that dealt damage, times the damage.
    pub threat_damage: f32,
    /// Threat is multiplied by this every pulse (`0..=1`).
    pub threat_decay: f32,
    /// Side of a searched-spot grid cell (`> 0`).
    pub search_cell: f32,
    /// A searched spot's weight is multiplied by this every pulse (`0..=1`).
    pub search_decay: f32,
    /// Radius around the last-known position that `searched_nearby` counts
    /// and `ekt_memory_propose_search` proposes in (`>= 0`).
    pub search_radius: f32,
    /// Summed spot weight within `search_radius` that reads as
    /// `searched_nearby = 1` (`> 0`).
    pub search_full: f32,
    /// Waypoints in a cell searched at least this much are skipped (`0..=1`).
    pub search_skip: f32,
    /// Cap of `last_seen_age`, and its value without a last-known position
    /// (`>= 1`).
    pub max_age: u32,
    /// Reserved; must be 0.
    pub reserved: [u32; 10],
}

/// One character an NPC may perceive this pulse.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktPerceiveTarget {
    /// The character's id (`EKT_NO_ID` = empty), as in `target_ids`.
    pub target_id: u32,
    /// 1 if it counts for suspicion and the last-known position (the
    /// player); 0 for a friend or bystander, who only gains familiarity.
    pub hostile: u32,
    /// 1 if the game's line-of-sight test to it was blocked.
    pub occluded: u32,
    /// Its position.
    pub pos: [f32; 3],
    /// Light on it, 0 (dark) to 1 (lit).
    pub light: f32,
    /// How hidden it is by cover or crouching, 0 to 1.
    pub cover: f32,
    /// Reserved; must be 0.
    pub reserved: [u32; 2],
}

/// A noise made this pulse; every NPC of the call may hear it.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktNoiseEvent {
    /// Where it was made.
    pub pos: [f32; 3],
    /// How loud at the source, 0 to 1.
    pub loudness: f32,
    /// Distance at which it fades to nothing (`> 0`).
    pub radius: f32,
    /// Who made it (`EKT_NO_ID` if no one in particular).
    pub source_id: u32,
    /// Reserved; must be 0.
    pub reserved: [u32; 2],
}

/// What one NPC perceives this pulse: the raw world facts.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktPerceiveInput {
    /// The NPC's memory row (`0..rows`), at most once per call.
    pub row: u32,
    /// `EKT_PERCEIVE_SEARCHING` or 0.
    pub flags: u32,
    /// The NPC's eye position.
    pub pos: [f32; 3],
    /// The way it looks (any length; zero sees only within `vision_near`).
    pub facing: [f32; 3],
    /// How well it hears, 0 (deaf) to 1.
    pub hearing: f32,
    /// Damage taken this pulse, 0 to 1.
    pub damage: f32,
    /// The character that dealt it (`EKT_NO_ID` if unknown).
    pub damage_from: u32,
    /// Used entries of `targets` (`0..=EKT_PERCEIVE_MAX_TARGETS`).
    pub target_count: u32,
    /// The characters it may perceive.
    pub targets: [EktPerceiveTarget; EKT_PERCEIVE_MAX_TARGETS],
    /// Reserved; must be 0.
    pub reserved: [u32; 4],
}

/// Which raw column each perception output is written to, and which target
/// features get familiarity and threat (`ekt_memory_bind`; plain data, may
/// be filled by hand).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktPerceptionBinding {
    /// Per output (`EKT_PERCEPTION_*`): its raw column, or `EKT_NO_ID`.
    pub columns: [u32; EKT_PERCEPTION_OUTPUTS],
    /// Target feature slot for familiarity, or `EKT_NO_ID`.
    pub familiarity_slot: u32,
    /// Target feature slot for threat, or `EKT_NO_ID`.
    pub threat_slot: u32,
    /// Reserved; must be 0.
    pub reserved: [u32; 4],
}

/// A candidate search waypoint (a navmesh point or cover spot).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktSearchWaypoint {
    /// The game's waypoint id (`EKT_NO_ID` = skip).
    pub id: u32,
    /// Its position.
    pub pos: [f32; 3],
    /// Reserved; must be 0.
    pub reserved: [u32; 4],
}

/// A summary of one memory row (`ekt_memory_view`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktMemoryView {
    /// The outputs of the row's last perceive, by `EKT_PERCEPTION_*` index.
    pub outputs: [f32; EKT_PERCEPTION_OUTPUTS],
    /// The last-known position (zeros without one).
    pub last_known: [f32; 3],
    /// 1 if there is a last-known position.
    pub has_last_known: u32,
    /// The character it belongs to, or `EKT_NO_ID`.
    pub last_target_id: u32,
    /// The stimulus that set it (`EKT_STIMULUS_*`; 0 = none).
    pub last_kind: u32,
    /// Perceive calls the row has had since creation or reset.
    pub pulses: u32,
    /// Stimuli held.
    pub stimulus_count: u32,
    /// Searched spots held.
    pub searched_count: u32,
    /// Characters known.
    pub known_count: u32,
    /// Written as 0.
    pub reserved: [u32; 4],
}

/// One remembered stimulus (`ekt_memory_stimulus`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct EktStimulus {
    /// `EKT_STIMULUS_SIGHT`, `_SOUND` or `_DAMAGE`.
    pub kind: u32,
    /// The character or noise source behind it, or `EKT_NO_ID`.
    pub source_id: u32,
    /// Where it came from.
    pub pos: [f32; 3],
    /// How strong, 0 to 1.
    pub strength: f32,
    /// Pulses since (0 = this pulse).
    pub age_pulses: u32,
    /// Written as 0.
    pub reserved: [u32; 1],
}

/// Read a `*const T` as `&[U]` of `n` items where `T` and `U` share their
/// `#[repr(C)]` layout; NULL is allowed for `n == 0`.
///
/// # Safety
/// `p` valid for `n` reads of `T`, and `T`, `U` layout-identical.
unsafe fn ffi_slice<'a, T, U>(p: *const T, n: usize, what: &str) -> Result<&'a [U], EktStatus> {
    if n == 0 {
        return Ok(&[]);
    }
    if p.is_null() {
        return Err(fail(EktStatus::NullPointer, what));
    }
    if !p.is_aligned() {
        return Err(fail(
            EktStatus::InvalidArgument,
            "a row array is misaligned",
        ));
    }
    // SAFETY: non-null, aligned, valid for `n` reads by contract; same layout.
    Ok(unsafe { std::slice::from_raw_parts(p.cast::<U>(), n) })
}

/// Fill `*out` with the default memory tuning (a human-sized guard in
/// metres: 20 m sight, an 80-degree full cone, suspicion decaying by 0.95
/// a pulse).
///
/// # Safety
/// `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_config_default(out: *mut EktMemoryConfig) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        let c = ekit_core::MemoryConfig::default();
        // SAFETY: non-null by check; same `#[repr(C)]` layout (asserted below).
        unsafe { out.cast::<ekit_core::MemoryConfig>().write(c) };
        Ok(())
    })
}

/// The per-pulse decay factor that halves a value in about `pulses` pulses
/// (`e^(-ln 2 / pulses)`, the same bits on every machine; 0 for 0), for the
/// `*_decay` fields of `EktMemoryConfig`.
#[no_mangle]
pub extern "C" fn ekt_memory_half_life_decay(pulses: u32) -> f32 {
    // Not behind `guard` (it returns the value), so it masks float
    // exceptions itself: the engine's `exp` is inexact by nature.
    let _fp = ekit_core::fpenv::FpGuard::mask_exceptions();
    ekit_core::perception::half_life_decay(pulses)
}

/// Create a memory table of `rows` NPC rows (`1..=1048576`, `1 << 20`), every
/// row fresh. A larger `rows` returns `EKT_STATUS_CAPACITY_EXCEEDED` without
/// allocating. The only allocation the table makes; nothing allocates per
/// pulse.
///
/// # Safety
/// `config` valid for a read; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_create(
    config: *const EktMemoryConfig,
    rows: u32,
    out: *mut *mut EktMemory,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if config.is_null() {
            return Err(fail(EktStatus::NullPointer, "config is NULL"));
        }
        // SAFETY: non-null; same `#[repr(C)]` layout.
        let c = unsafe { ptr::read_unaligned(config.cast::<ekit_core::MemoryConfig>()) };
        let inner = ekit_core::MemoryTable::new(&c, rows).map_err(map_err)?;
        let h = Box::into_raw(Box::new(EktMemory { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// Destroy a memory table. NULL is a no-op.
///
/// # Safety
/// `memory` must be NULL or a live handle from `ekt_memory_create`.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_destroy(memory: *mut EktMemory) {
    if memory.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(memory) });
    }));
}

/// Forget everything about `row` (an NPC that respawned or was replaced).
///
/// # Safety
/// `memory` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_reset_row(memory: *mut EktMemory, row: u32) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let m = unsafe { memory.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        m.inner.reset_row(row).map_err(map_err)
    })
}

/// How clearly an NPC at `npc_pos` (3 floats) looking along `facing` (3
/// floats, any length) sees `target`, 0 to 1, into `*out`: 0 if empty,
/// occluded or out of `vision_range`; else `(1 - dist / range) * angle *
/// light * (1 - cover)` (see "Perception and memory" in the README). The
/// same bits on every machine. What `ekt_memory_perceive` computes per
/// target; no table needed.
///
/// # Safety
/// `config` and `target` valid for a read; `npc_pos` and `facing` for 3
/// reads; `out` for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_perceive_vision(
    config: *const EktMemoryConfig,
    npc_pos: *const f32,
    facing: *const f32,
    target: *const EktPerceiveTarget,
    out: *mut f32,
) -> EktStatus {
    guard(|| {
        if config.is_null()
            || npc_pos.is_null()
            || facing.is_null()
            || target.is_null()
            || out.is_null()
        {
            return Err(fail(
                EktStatus::NullPointer,
                "config, npc_pos, facing, target or out is NULL",
            ));
        }
        // SAFETY: non-null; valid by contract; same `#[repr(C)]` layouts.
        let (c, p, f, t) = unsafe {
            (
                ptr::read_unaligned(config.cast::<ekit_core::MemoryConfig>()),
                ptr::read_unaligned(npc_pos.cast::<[f32; 3]>()),
                ptr::read_unaligned(facing.cast::<[f32; 3]>()),
                ptr::read_unaligned(target.cast::<ekit_core::PerceiveTarget>()),
            )
        };
        let v = ekit_core::perception::vision(&c, p, f, &t);
        // SAFETY: non-null, writable by contract.
        unsafe { out.write(v) };
        Ok(())
    })
}

/// How loud `noise` is to a listener at `pos` (3 floats) with `hearing` (0
/// to 1), 0 to 1, into `*out`: `loudness * hearing * (1 - d^2 / radius^2)`
/// inside `radius`, else 0. The same bits on every machine.
///
/// # Safety
/// `pos` valid for 3 reads; `noise` for a read; `out` for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_perceive_hearing(
    pos: *const f32,
    hearing: f32,
    noise: *const EktNoiseEvent,
    out: *mut f32,
) -> EktStatus {
    guard(|| {
        if pos.is_null() || noise.is_null() || out.is_null() {
            return Err(fail(EktStatus::NullPointer, "pos, noise or out is NULL"));
        }
        // SAFETY: non-null; valid by contract; same `#[repr(C)]` layout.
        let (p, n) = unsafe {
            (
                ptr::read_unaligned(pos.cast::<[f32; 3]>()),
                ptr::read_unaligned(noise.cast::<ekit_core::NoiseEvent>()),
            )
        };
        let v = ekit_core::perception::hearing(p, hearing, &n);
        // SAFETY: non-null, writable by contract.
        unsafe { out.write(v) };
        Ok(())
    })
}

/// One pulse of perception, before the think call: for each of the
/// `input_count` inputs, decay that row's meters and rings, then take in
/// what the NPC sees (its targets), hears (all `noise_count` noises) and
/// suffers (damage), and compute the row's outputs. Rows not named keep
/// their state. Call `ekt_memory_write_features` next. A bad input
/// (row out of range or named twice, a non-finite value, a reserved word
/// set) fails the whole call and changes nothing. Allocates nothing.
///
/// # Safety
/// `memory` live; `inputs` valid for `input_count` reads and `noises` for
/// `noise_count` (either NULL when its count is 0).
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_perceive(
    memory: *mut EktMemory,
    inputs: *const EktPerceiveInput,
    input_count: u32,
    noises: *const EktNoiseEvent,
    noise_count: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let m = unsafe { memory.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        // SAFETY: valid by contract; same `#[repr(C)]` layouts.
        let ins = unsafe {
            ffi_slice::<_, ekit_core::PerceiveInput>(inputs, input_count as usize, "inputs is NULL")
        }?;
        // SAFETY: as above.
        let ns = unsafe {
            ffi_slice::<_, ekit_core::NoiseEvent>(noises, noise_count as usize, "noises is NULL")
        }?;
        m.inner.perceive(ins, ns).map_err(map_err)
    })
}

/// Resolve where each perception output goes, into `*out`: with an
/// `adapter`, each field named `perceive.<output>` (`map
/// perceive.suspicion -> suspicion ...`) gets that output in the raw row;
/// with `adapter` NULL (think calls on feature rows), each output goes to
/// the brain feature of the same name. Target features named `familiarity`
/// and `threat` get those. Unmatched outputs are `EKT_NO_ID`. Call it once,
/// at load.
///
/// # Safety
/// `brain` live; `adapter` NULL or live; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_bind(
    brain: *const EktBrain,
    adapter: *const EktAdapter,
    out: *mut EktPerceptionBinding,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: NULL or live by contract.
        let bind = match unsafe { adapter.as_ref() } {
            Some(a) => ekit_core::PerceptionBinding::from_adapter(&b.inner, &a.inner),
            None => ekit_core::PerceptionBinding::from_features(&b.inner),
        };
        // SAFETY: non-null; same `#[repr(C)]` layout.
        unsafe {
            out.cast::<ekit_core::PerceptionBinding>()
                .write_unaligned(bind)
        };
        Ok(())
    })
}

/// `ekt_memory_perceive`, recorded: the call's inputs, each named row's
/// memory before it, `binding` and `first_row` go into `replay` first (a
/// perception record; the file becomes replay format 7), so
/// `ekt_replay_check_file` re-runs the perception bit for bit and checks
/// the features it wrote. `first_row`: the think call's row that
/// `inputs[0]` feeds (`inputs[i]` feeds `first_row + i`: write the features
/// for those rows, in input order), or `EKT_NO_ID` if the outputs feed no
/// recorded row. Record the think call after it as usual
/// (`ekt_replay_record` or `_modes`). On error nothing is recorded or
/// changed. Allocates nothing.
///
/// # Safety
/// As `ekt_memory_perceive`; `replay` live; `binding` valid for a read.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_memory_perceive_recorded(
    memory: *mut EktMemory,
    replay: *mut EktReplay,
    binding: *const EktPerceptionBinding,
    first_row: u32,
    inputs: *const EktPerceiveInput,
    input_count: u32,
    noises: *const EktNoiseEvent,
    noise_count: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let m = unsafe { memory.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        // SAFETY: as above.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        if binding.is_null() {
            return Err(fail(EktStatus::NullPointer, "binding is NULL"));
        }
        // SAFETY: non-null; same `#[repr(C)]` layout.
        let b = unsafe { ptr::read_unaligned(binding.cast::<ekit_core::PerceptionBinding>()) };
        // SAFETY: valid by contract; same `#[repr(C)]` layouts.
        let ins = unsafe {
            ffi_slice::<_, ekit_core::PerceiveInput>(inputs, input_count as usize, "inputs is NULL")
        }?;
        // SAFETY: as above.
        let ns = unsafe {
            ffi_slice::<_, ekit_core::NoiseEvent>(noises, noise_count as usize, "noises is NULL")
        }?;
        m.inner
            .perceive_recorded(&mut r.inner, &b, first_row, ins, ns)
            .map_err(map_err)
    })
}

/// Copy the outputs of the `row_count` memory rows in `memory_rows` into
/// `raw` (`row_count` rows of `row_stride` floats, `raw_len` floats in
/// all): raw row `i` gets memory row `memory_rows[i]`'s outputs in the
/// binding's columns; other columns are left as the game wrote them.
/// Allocates nothing.
///
/// # Safety
/// `memory` live; `binding` valid for a read; `memory_rows` for
/// `row_count` reads; `raw` for `raw_len` writes.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_write_features(
    memory: *const EktMemory,
    binding: *const EktPerceptionBinding,
    memory_rows: *const u32,
    row_count: u32,
    raw: *mut f32,
    raw_len: usize,
    row_stride: usize,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let m = unsafe { memory.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        if binding.is_null() {
            return Err(fail(EktStatus::NullPointer, "binding is NULL"));
        }
        // SAFETY: non-null; same `#[repr(C)]` layout.
        let b = unsafe { ptr::read_unaligned(binding.cast::<ekit_core::PerceptionBinding>()) };
        // SAFETY: valid by contract.
        let rows = unsafe {
            ffi_slice::<u32, u32>(memory_rows, row_count as usize, "memory_rows is NULL")
        }?;
        if raw_len == 0 {
            return m
                .inner
                .write_features(&b, rows, &mut [], row_stride)
                .map_err(map_err);
        }
        if raw.is_null() {
            return Err(fail(EktStatus::NullPointer, "raw is NULL"));
        }
        // SAFETY: non-null, valid for `raw_len` writes by contract.
        let dst = unsafe { aligned_slice_mut(raw, raw_len, "raw")? };
        m.inner
            .write_features(&b, rows, dst, row_stride)
            .map_err(map_err)
    })
}

/// Write familiarity and threat into `cands` (`row_count` rows; `cands[i]`
/// belongs to memory row `memory_rows[i]`): for every legal target slot
/// (`target_mask`), what the row knows of that `target_ids` character (0
/// for a stranger) goes to the binding's target feature slots. Allocates
/// nothing.
///
/// # Safety
/// `memory` live; `binding` valid for a read; `memory_rows` and `cands`
/// valid for `row_count` reads (and `cands` for writes).
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_write_target_features(
    memory: *const EktMemory,
    binding: *const EktPerceptionBinding,
    memory_rows: *const u32,
    row_count: u32,
    cands: *mut EktNpcCandidates,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let m = unsafe { memory.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        if binding.is_null() {
            return Err(fail(EktStatus::NullPointer, "binding is NULL"));
        }
        // SAFETY: non-null; same `#[repr(C)]` layout.
        let b = unsafe { ptr::read_unaligned(binding.cast::<ekit_core::PerceptionBinding>()) };
        let n = row_count as usize;
        // SAFETY: valid by contract.
        let rows = unsafe { ffi_slice::<u32, u32>(memory_rows, n, "memory_rows is NULL") }?;
        if n == 0 {
            return Ok(());
        }
        if cands.is_null() {
            return Err(fail(EktStatus::NullPointer, "cands is NULL"));
        }
        if !cands.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "cands is misaligned"));
        }
        // SAFETY: non-null, aligned, valid for `n` reads and writes; same layout.
        let cs = unsafe { aligned_slice_mut(cands.cast::<NpcCandidates>(), n, "cands")? };
        m.inner.write_target_features(&b, rows, cs).map_err(map_err)
    })
}

/// Mark the grid cell of `pos` (3 floats) searched for `row`, as an
/// `EKT_PERCEIVE_SEARCHING` pulse does for the NPC's own cell (a locker the
/// guard opened).
///
/// # Safety
/// `memory` live; `pos` valid for 3 reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_mark_searched(
    memory: *mut EktMemory,
    row: u32,
    pos: *const f32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let m = unsafe { memory.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        if pos.is_null() {
            return Err(fail(EktStatus::NullPointer, "pos is NULL"));
        }
        // SAFETY: non-null, valid for 3 reads by contract.
        let p = unsafe { ptr::read_unaligned(pos.cast::<[f32; 3]>()) };
        m.inner.mark_searched(row, p).map_err(map_err)
    })
}

/// Search waypoints for `row`: of the `waypoint_count` `waypoints`, those
/// within `search_radius` of its last-known position (its own position
/// without one) whose cell is not searched, nearest first (ties to the
/// lower id). Writes up to `max_ids` (at most `EKT_MAX_WAYPOINTS`) ids to
/// `out_ids` and their number to `*out_count`. Allocates nothing.
///
/// # Safety
/// `memory` live; `waypoints` valid for `waypoint_count` reads; `out_ids`
/// for `max_ids` writes; `out_count` for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_propose_search(
    memory: *const EktMemory,
    row: u32,
    waypoints: *const EktSearchWaypoint,
    waypoint_count: u32,
    out_ids: *mut u32,
    max_ids: u32,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let m = unsafe { memory.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        if out_count.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_count is NULL"));
        }
        // SAFETY: valid by contract; same `#[repr(C)]` layout.
        let wps = unsafe {
            ffi_slice::<_, ekit_core::SearchWaypoint>(
                waypoints,
                waypoint_count as usize,
                "waypoints is NULL",
            )
        }?;
        let mut ids = [EKT_NO_ID; EKT_MAX_WAYPOINTS];
        let cap = (max_ids as usize).min(EKT_MAX_WAYPOINTS);
        let n = m
            .inner
            .propose_search(row, wps, &mut ids[..cap])
            .map_err(map_err)?;
        if n > 0 {
            if out_ids.is_null() {
                return Err(fail(EktStatus::NullPointer, "out_ids is NULL"));
            }
            // SAFETY: non-null, valid for `max_ids >= n` writes by contract.
            unsafe { ptr::copy_nonoverlapping(ids.as_ptr(), out_ids, n) };
        }
        // SAFETY: non-null by check.
        unsafe { out_count.write(n as u32) };
        Ok(())
    })
}

/// `ekt_memory_propose_search` straight into `cand`'s waypoint slots:
/// `waypoint_ids` get the proposals, `waypoint_costs` their distance from
/// the search centre, `waypoint_mask` one bit per proposal (the rest
/// cleared). `*out_count` (may be NULL) is how many.
///
/// # Safety
/// `memory` live; `waypoints` valid for `waypoint_count` reads; `cand` for
/// a read and a write; `out_count` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_fill_search(
    memory: *const EktMemory,
    row: u32,
    waypoints: *const EktSearchWaypoint,
    waypoint_count: u32,
    cand: *mut EktNpcCandidates,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let m = unsafe { memory.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        if cand.is_null() {
            return Err(fail(EktStatus::NullPointer, "cand is NULL"));
        }
        if !cand.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "cand is misaligned"));
        }
        // SAFETY: valid by contract; same `#[repr(C)]` layout.
        let wps = unsafe {
            ffi_slice::<_, ekit_core::SearchWaypoint>(
                waypoints,
                waypoint_count as usize,
                "waypoints is NULL",
            )
        }?;
        // SAFETY: non-null, aligned, valid by contract; same layout.
        let c = unsafe { &mut *cand.cast::<NpcCandidates>() };
        let n = m.inner.fill_search(row, wps, c).map_err(map_err)?;
        if !out_count.is_null() {
            // SAFETY: non-null, writable by contract.
            unsafe { out_count.write(n as u32) };
        }
        Ok(())
    })
}

/// A summary of `row` into `*out`: its outputs, last-known position and
/// ring sizes.
///
/// # Safety
/// `memory` live; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_view(
    memory: *const EktMemory,
    row: u32,
    out: *mut EktMemoryView,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let m = unsafe { memory.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        let v = m.inner.view(row).map_err(map_err)?;
        // SAFETY: non-null; same `#[repr(C)]` layout.
        unsafe { out.cast::<ekit_core::MemoryView>().write_unaligned(v) };
        Ok(())
    })
}

/// `row`'s `index`-th most recent stimulus (0 = newest) into `*out`;
/// `*out_found` is 1, or 0 (and `*out` untouched) when the row holds fewer.
///
/// # Safety
/// `memory` live; `out` and `out_found` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_stimulus(
    memory: *const EktMemory,
    row: u32,
    index: u32,
    out: *mut EktStimulus,
    out_found: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let m = unsafe { memory.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        if out.is_null() || out_found.is_null() {
            return Err(fail(EktStatus::NullPointer, "out or out_found is NULL"));
        }
        let s = m.inner.stimulus(row, index).map_err(map_err)?;
        if let Some(s) = s {
            // SAFETY: non-null; same `#[repr(C)]` layout.
            unsafe { out.cast::<ekit_core::Stimulus>().write_unaligned(s) };
        }
        // SAFETY: non-null by check.
        unsafe { out_found.write(u32::from(s.is_some())) };
        Ok(())
    })
}

/// What `row` knows of character `target_id`: its familiarity and threat,
/// each 0 to 1, into `*out_familiarity` and `*out_threat`, and 1 into
/// `*out_known`; for a stranger both values are 0 and `*out_known` is 0.
/// Any output may be NULL.
///
/// # Safety
/// `memory` live; the outputs NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_known_target(
    memory: *const EktMemory,
    row: u32,
    target_id: u32,
    out_familiarity: *mut f32,
    out_threat: *mut f32,
    out_known: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let m = unsafe { memory.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        let k = m.inner.known_target(row, target_id).map_err(map_err)?;
        let (f, t) = k.map_or((0.0, 0.0), |k| (k.familiarity, k.threat));
        // SAFETY: each non-null output is writable by contract.
        unsafe {
            if !out_familiarity.is_null() {
                out_familiarity.write(f);
            }
            if !out_threat.is_null() {
                out_threat.write(t);
            }
            if !out_known.is_null() {
                out_known.write(u32::from(k.is_some()));
            }
        }
        Ok(())
    })
}

/// EKIT-AIHASH v1 of every row's perception memory, from `seed`: the part
/// of the AI's state that later perceive calls and decisions depend on, for
/// a lockstep or rollback checksum next to `ekt_decisions_hash` and
/// `ekt_life_hash` (pass the previous hash as `seed` to get one number per
/// tick). Allocates nothing. The word order is in `docs/lockstep.md`.
/// `*out_hash` is written 0 on failure.
///
/// # Safety
/// `memory` must be a live handle; `out_hash` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_memory_hash(
    memory: *const EktMemory,
    seed: u64,
    out_hash: *mut u64,
) -> EktStatus {
    guard(|| {
        if out_hash.is_null() {
            return Err(fail(EktStatus::NullPointer, "out_hash is NULL"));
        }
        if !out_hash.is_aligned() {
            return Err(fail(EktStatus::InvalidArgument, "out_hash is misaligned"));
        }
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out_hash.write(0) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let m = unsafe { memory.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "memory is NULL"))?;
        let h = m.inner.state_hash(seed);
        // SAFETY: as above.
        unsafe { out_hash.write(h) };
        Ok(())
    })
}

/// Write everything a re-think depends on into `buf`: the thinker's last
/// checked tick, every resident of the life table and every row of the
/// perception memory table (each handle may be NULL, not all three). The
/// NPCs' own clocks and modes are in the game's `EktNpcCandidates` and roll
/// back with the game. With `buf` NULL (and `len` 0) only `*out_size` is
/// written: the bytes a snapshot of these handles takes. Otherwise `len`
/// must be at least that (`EKT_STATUS_CAPACITY_EXCEEDED`, with `*out_size`
/// still written) and `*out_size` gets the bytes written. The format is
/// versioned (`spec/snapshot-v1.md`); allocates nothing. Restore with
/// `ekt_restore` and the same handles.
///
/// # Safety
/// Each non-NULL handle must be live; `buf` NULL or valid for `len`
/// writes; `out_size` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_snapshot(
    thinker: *const EktThinker,
    life: *const EktLife,
    memory: *const EktMemory,
    buf: *mut u8,
    len: usize,
    out_size: *mut usize,
) -> EktStatus {
    guard(|| {
        if !out_size.is_null() {
            if !out_size.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_size is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_size.write(0) };
        }
        // SAFETY: NULL or live by contract.
        let (t, l, m) = unsafe { (thinker.as_ref(), life.as_ref(), memory.as_ref()) };
        if t.is_none() && l.is_none() && m.is_none() {
            return Err(fail(
                EktStatus::NullPointer,
                "thinker, life and memory are all NULL",
            ));
        }
        let (t, l, m) = (
            t.map(|x| &x.inner),
            l.map(|x| &x.inner),
            m.map(|x| &x.inner),
        );
        let n = ekit_core::snapshot::snapshot_size(t, l, m);
        if !out_size.is_null() {
            // SAFETY: as above.
            unsafe { out_size.write(n) };
        }
        if buf.is_null() {
            if len != 0 {
                return Err(fail(EktStatus::NullPointer, "buf is NULL"));
            }
            if out_size.is_null() {
                return Err(fail(
                    EktStatus::NullPointer,
                    "buf and out_size are both NULL",
                ));
            }
            return Ok(());
        }
        if len < n {
            return Err(fail(
                EktStatus::CapacityExceeded,
                "buf is smaller than the snapshot (*out_size)",
            ));
        }
        // SAFETY: non-null, valid for `len` writes by contract.
        let out = unsafe { std::slice::from_raw_parts_mut(buf, len) };
        ekit_core::snapshot::snapshot(t, l, m, out)
            .map(|_| ())
            .map_err(map_err)
    })
}

/// Put back what `ekt_snapshot` wrote, into the same kinds of handles (the
/// same ones NULL) of the same sizes: the thinker's last checked tick, the
/// life table, the memory table. The whole buffer is checked first (magic,
/// version, size, checksum, every row); on `EKT_STATUS_BAD_SNAPSHOT`
/// nothing changed. Allocates nothing. Snapshot at tick T, run, restore,
/// run the same ticks again: the same decisions and hashes, bit for bit.
///
/// # Safety
/// Each non-NULL handle must be live and not in use; `buf` valid for `len`
/// reads.
#[no_mangle]
pub unsafe extern "C" fn ekt_restore(
    thinker: *mut EktThinker,
    life: *mut EktLife,
    memory: *mut EktMemory,
    buf: *const u8,
    len: usize,
) -> EktStatus {
    guard(|| {
        if buf.is_null() {
            return Err(fail(EktStatus::NullPointer, "buf is NULL"));
        }
        // SAFETY: NULL or live and exclusive by contract.
        let (t, l, m) = unsafe { (thinker.as_mut(), life.as_mut(), memory.as_mut()) };
        if t.is_none() && l.is_none() && m.is_none() {
            return Err(fail(
                EktStatus::NullPointer,
                "thinker, life and memory are all NULL",
            ));
        }
        // SAFETY: non-null, valid for `len` reads by contract.
        let data = unsafe { std::slice::from_raw_parts(buf, len) };
        ekit_core::snapshot::restore(
            t.map(|x| &mut x.inner),
            l.map(|x| &mut x.inner),
            m.map(|x| &mut x.inner),
            data,
        )
        .map_err(|e| {
            map_err(e);
            EktStatus::BadSnapshot
        })
    })
}

/// Static, NUL-terminated name of perception output `output`
/// (`EKT_PERCEPTION_*`: `"suspicion"`, ...), the part after `perceive.` in
/// an adapter field; NULL for an unknown index.
#[no_mangle]
pub extern "C" fn ekt_perception_output_name(output: u32) -> *const c_char {
    let s: &'static [u8] = match output {
        0 => b"suspicion\0",
        1 => b"seen\0",
        2 => b"seen_player\0",
        3 => b"last_seen_age\0",
        4 => b"last_seen_dist\0",
        5 => b"heard_noise\0",
        6 => b"hurt\0",
        7 => b"searched_nearby\0",
        8 => b"has_last_known\0",
        9 => b"max_threat\0",
        _ => return ptr::null(),
    };
    s.as_ptr().cast()
}

/// Size of what `p` points at (for field sizes in a `const`).
const fn pointee_size<T>(_: *const T) -> usize {
    std::mem::size_of::<T>()
}

/// Compile-time proof that a C struct and the core struct the library
/// casts it to agree on size, alignment, and every field's offset and size.
/// The two patterns name every field with no `..`, so a field added to
/// either side fails to compile until it is listed here.
macro_rules! mirror {
    ($c:ident = $r:path { $($f:ident),+ $(,)? }) => {
        const _: () = {
            use std::mem::{align_of, offset_of, size_of, MaybeUninit};
            #[allow(dead_code)]
            fn every_field(c: $c, r: $r) {
                let $c { $($f: _),+ } = c;
                let $r { $($f: _),+ } = r;
            }
            assert!(size_of::<$c>() == size_of::<$r>(), concat!(stringify!($c), ": size"));
            assert!(align_of::<$c>() == align_of::<$r>(), concat!(stringify!($c), ": align"));
            let c = MaybeUninit::<$c>::uninit();
            let r = MaybeUninit::<$r>::uninit();
            let (c, r) = (c.as_ptr(), r.as_ptr());
            $(
                assert!(
                    offset_of!($c, $f) == offset_of!($r, $f),
                    concat!(stringify!($c), ".", stringify!($f), ": offset")
                );
                // SAFETY: only field addresses are taken; nothing is read.
                let (cf, rf) = unsafe { (&raw const (*c).$f, &raw const (*r).$f) };
                assert!(
                    pointee_size(cf) == pointee_size(rf),
                    concat!(stringify!($c), ".", stringify!($f), ": size")
                );
            )+
        };
    };
}

mirror!(
    EktResidentInfo = ekit_core::life::ResidentInfo {
        goal_id,
        goal_target_id,
        plan,
        plan_step,
        interrupted,
        progress,
        pulses_on_goal,
        deadline_pulse,
        memory,
        memory_len,
        reserved
    }
);
mirror!(
    EktBudgetReport = ekit_core::crowd::BudgetReport {
        rows_decided,
        rows_processed,
        rows_failed,
        rows_no_legal,
        trace_count,
        first_row,
        next_row,
        next_row_cap,
        chunks,
        overrun,
        budget_ns,
        spent_ns,
        state_version,
        wall_clock,
        reserved_tail2
    }
);
mirror!(
    EktCutoffReport = ekit_core::gpu::CutoffReport {
        sizes_measured,
        cutoff_rows,
        gpu_max_batch,
        runs,
        wall_ns,
        rows,
        cpu_ns,
        gpu_ns,
        reserved_tail
    }
);
mirror!(
    EktSharesReport = ekit_core::shares::SharesReport {
        budget_ns,
        spent_ns,
        remaining_ns,
        brains_done,
        overrun,
        frames,
        overruns,
        reserved_tail
    }
);
mirror!(
    EktFollowReport = ekit_core::squad::FollowReport {
        followers,
        copied,
        kept,
        reserved,
        reserved_tail
    }
);
mirror!(
    EktReplayReport = ekit_core::replay::ReplayReport {
        records,
        rows,
        mismatched_records,
        first_mismatch_record,
        first_mismatch_row,
        dropped_before,
        wall_ns,
        first_mismatch_kind,
        life_records,
        unrecorded_life_records,
        first_unrecorded_life_record,
        reserved_tail2
    }
);
mirror!(
    EktTrainReport = ekit_core::train::TrainReport {
        rows,
        rows_used,
        rows_skipped,
        passes,
        weights_changed,
        dropped_before,
        mean_reward,
        max_abs_change,
        reserved_tail
    }
);
mirror!(
    EktDecision = ekit_core::thinker::Decision {
        verb_id,
        action_id,
        target_id,
        waypoint_id,
        score
    }
);
mirror!(
    EktTraceEntry = ekit_core::thinker::TraceEntry {
        npc_id,
        goal_id,
        plan_step,
        action_id,
        target_id,
        waypoint_id,
        score,
        top_feature_id,
        reason,
        goal_age_pulses,
        style_id,
        mode_id,
        mode_from_id,
        mode_transition,
        reserved_tail2
    }
);
mirror!(
    EktNpcCandidates = ekit_core::thinker::NpcCandidates {
        npc_id,
        interrupt,
        trace_sample,
        goal_id,
        plan_step,
        goal_age_pulses,
        style_id,
        last_verb_id,
        target_ids,
        target_scores,
        target_mask,
        waypoint_ids,
        waypoint_costs,
        waypoint_mask,
        legal_count,
        legal_verbs,
        target_features,
        verb_age_pulses,
        prev_verb_id,
        variety_seed,
        mode_id,
        mode_age_pulses,
        reserved2
    }
);
mirror!(
    EktCompactRow = ekit_core::compact::CompactRow {
        npc_id,
        interrupt,
        trace_sample,
        goal_id,
        plan_step,
        goal_age_pulses,
        style_id,
        last_verb_id,
        verb_age_pulses,
        prev_verb_id,
        variety_seed,
        first_target,
        target_count,
        first_waypoint,
        waypoint_count,
        first_legal,
        legal_count,
        mode_id,
        mode_age_pulses,
        reserved
    }
);
mirror!(
    EktCompactTarget = ekit_core::compact::CompactTarget {
        id,
        score,
        features
    }
);
mirror!(EktCompactWaypoint = ekit_core::compact::CompactWaypoint { id, cost });
mirror!(
    EktThinkReport = ekit_core::thinker::ThinkReport {
        rows_processed,
        rows_failed,
        rows_no_legal,
        trace_count,
        used_gpu,
        reserved,
        measured_cpu_ns,
        state_version,
        used_threads,
        think_options,
        rows_nonfinite,
        reserved_tail3
    }
);
mirror!(
    EktModeState = ekit_core::modes::ModeState {
        mode_id,
        mode_age_pulses,
        from_mode_id,
        transition,
        reserved_tail
    }
);
mirror!(
    EktMemoryConfig = ekit_core::perception::MemoryConfig {
        vision_range,
        vision_near,
        vision_cos_fov,
        vision_cos_peripheral,
        peripheral_weight,
        light_floor,
        seen_threshold,
        hearing_weight,
        hearing_threshold,
        suspicion_rise,
        suspicion_decay,
        familiarity_rise,
        familiarity_decay,
        threat_sight,
        threat_damage,
        threat_decay,
        search_cell,
        search_decay,
        search_radius,
        search_full,
        search_skip,
        max_age,
        reserved
    }
);
mirror!(
    EktPerceiveTarget = ekit_core::perception::PerceiveTarget {
        target_id,
        hostile,
        occluded,
        pos,
        light,
        cover,
        reserved
    }
);
mirror!(
    EktNoiseEvent = ekit_core::perception::NoiseEvent {
        pos,
        loudness,
        radius,
        source_id,
        reserved
    }
);
mirror!(
    EktPerceiveInput = ekit_core::perception::PerceiveInput {
        row,
        flags,
        pos,
        facing,
        hearing,
        damage,
        damage_from,
        target_count,
        targets,
        reserved
    }
);
mirror!(
    EktPerceptionBinding = ekit_core::perception::PerceptionBinding {
        columns,
        familiarity_slot,
        threat_slot,
        reserved
    }
);
mirror!(EktSearchWaypoint = ekit_core::perception::SearchWaypoint { id, pos, reserved });
mirror!(
    EktMemoryView = ekit_core::perception::MemoryView {
        outputs,
        last_known,
        has_last_known,
        last_target_id,
        last_kind,
        pulses,
        stimulus_count,
        searched_count,
        known_count,
        reserved
    }
);
mirror!(
    EktStimulus = ekit_core::perception::Stimulus {
        kind,
        source_id,
        pos,
        strength,
        age_pulses,
        reserved
    }
);

const _: () = assert!(
    std::mem::size_of::<EktModeState>() == 32 && std::mem::size_of::<EktCompactRow>() == 96
);
// The args call's types share their layout with the core's.
const _: () = assert!(
    std::mem::size_of::<EktCandidate>() == std::mem::size_of::<ekit_core::Candidate>()
        && std::mem::size_of::<EktCandidate>() == 32
        && std::mem::offset_of!(EktCandidate, reserved)
            == std::mem::offset_of!(ekit_core::Candidate, token_slot_id)
        && std::mem::size_of::<EktCandidateRun>() == std::mem::size_of::<ekit_core::CandidateRun>()
        && std::mem::size_of::<EktWhy>() == std::mem::size_of::<ekit_core::Why>()
        && std::mem::size_of::<EktWhyVerb>() == std::mem::size_of::<ekit_core::WhyVerb>()
        && std::mem::size_of::<EktWhyTerm>() == std::mem::size_of::<ekit_core::WhyTerm>()
        && std::mem::size_of::<EktWhyVeto>() == std::mem::size_of::<ekit_core::WhyVeto>()
        && std::mem::offset_of!(EktWhy, verbs) == std::mem::offset_of!(ekit_core::Why, verbs)
        && std::mem::offset_of!(EktWhy, terms) == std::mem::offset_of!(ekit_core::Why, terms)
        && std::mem::offset_of!(EktWhy, vetoes) == std::mem::offset_of!(ekit_core::Why, vetoes)
        && std::mem::offset_of!(EktWhyTerm, span) == std::mem::offset_of!(ekit_core::WhyTerm, span)
        && std::mem::offset_of!(EktWhyVeto, span) == std::mem::offset_of!(ekit_core::WhyVeto, span)
        && std::mem::offset_of!(EktWhyVerb, candidate_index)
            == std::mem::offset_of!(ekit_core::WhyVerb, candidate_index)
        && EKT_WHY_VERSION == ekit_core::WHY_VERSION
        && EKT_WHY_MAX_VERBS == ekit_core::thinker::WHY_MAX_VERBS
        && EKT_WHY_TERMS_PER_VERB == ekit_core::thinker::WHY_TERMS_PER_VERB
        && EKT_WHY_MAX_TERMS == ekit_core::thinker::WHY_MAX_TERMS
        && EKT_WHY_MAX_VETOES == ekit_core::thinker::WHY_MAX_VETOES
        && EKT_WHY_TERM_FEATURE == ekit_core::thinker::WHY_TERM_FEATURE
        && EKT_WHY_TERM_CONSIDER == ekit_core::thinker::WHY_TERM_CONSIDER
        && EKT_WHY_VETO_MODE == ekit_core::thinker::WHY_VETO_MODE
        && EKT_WHY_VETO_ROUTINE == ekit_core::thinker::WHY_VETO_ROUTINE
        && EKT_WHY_VETO_CONSIDER == ekit_core::thinker::WHY_VETO_CONSIDER
        && EKT_WHY_VETO_MIN_COMMIT == ekit_core::thinker::WHY_VETO_MIN_COMMIT
        && EKT_WHY_VETO_COOLDOWN == ekit_core::thinker::WHY_VETO_COOLDOWN
        && EKT_WHY_VETO_OUTCOME == ekit_core::thinker::WHY_VETO_OUTCOME
        && EKT_WHY_VETO_OTHER == ekit_core::thinker::WHY_VETO_OTHER
        && EKT_OUTCOME_NONE == ekit_core::OUTCOME_NONE
        && EKT_OUTCOME_RUNNING == ekit_core::OUTCOME_RUNNING
        && EKT_OUTCOME_SUCCEEDED == ekit_core::OUTCOME_SUCCEEDED
        && EKT_OUTCOME_FAILED == ekit_core::OUTCOME_FAILED
        && EKT_MAX_RUN_CANDIDATES == ekit_core::MAX_RUN_CANDIDATES
        && EKT_RULE_ACTION == ekit_core::brain::RULE_ACTION
        && EKT_RULE_TERM == ekit_core::brain::RULE_TERM
        && EKT_RULE_CONSIDER == ekit_core::brain::RULE_CONSIDER
        && EKT_RULE_TARGET == ekit_core::brain::RULE_TARGET
        && EKT_RULE_CURVE == ekit_core::brain::RULE_CURVE
        && EKT_RULE_MIN_COMMIT == ekit_core::brain::RULE_MIN_COMMIT
        && EKT_RULE_COOLDOWN == ekit_core::brain::RULE_COOLDOWN
        && EKT_RULE_STYLE == ekit_core::brain::RULE_STYLE
);
// Codes match the core enum.
const _: () = assert!(
    EktRowStatus::Ok as u32 == ekit_core::RowStatus::Ok as u32
        && EktRowStatus::BadObservation as u32 == ekit_core::RowStatus::BadObservation as u32
        && EktRowStatus::ReservedSet as u32 == ekit_core::RowStatus::ReservedSet as u32
        && EktRowStatus::TooManyLegal as u32 == ekit_core::RowStatus::TooManyLegal as u32
        && EktRowStatus::BadMode as u32 == ekit_core::RowStatus::BadMode as u32
        && EktRowStatus::BadStyle as u32 == ekit_core::RowStatus::BadStyle as u32
        && EktRowStatus::UnknownVerb as u32 == ekit_core::RowStatus::UnknownVerb as u32
        && EktRowStatus::NoLegalVerb as u32 == ekit_core::RowStatus::NoLegalVerb as u32
        && EktRowStatus::Nonfinite as u32 == ekit_core::RowStatus::Nonfinite as u32
);
const _: () = assert!(
    EKT_PERCEIVE_MAX_TARGETS == ekit_core::MAX_PERCEIVE_TARGETS
        && EKT_MEMORY_MAX_STIMULI == ekit_core::MAX_STIMULI
        && EKT_MEMORY_MAX_SEARCHED == ekit_core::MAX_SEARCHED
        && EKT_MEMORY_MAX_KNOWN == ekit_core::MAX_KNOWN_TARGETS
        && EKT_PERCEPTION_OUTPUTS == ekit_core::PERCEPTION_OUTPUTS
        && EKT_PERCEIVE_SEARCHING == ekit_core::perception::PERCEIVE_SEARCHING
        && EKT_STIMULUS_DAMAGE == ekit_core::perception::STIMULUS_DAMAGE
        && EKT_PERCEPTION_MAX_THREAT as usize == ekit_core::perception::OUT_MAX_THREAT
);
const _: () =
    assert!(EKT_PLAN_LEN == ekit_core::PLAN_LEN && EKT_MEMORY_LEN == ekit_core::MEMORY_LEN);
const _: () = assert!(
    std::mem::size_of::<EktSquadRow>() == std::mem::size_of::<ekit_core::SquadRow>()
        && std::mem::offset_of!(EktSquadRow, reserved)
            == std::mem::offset_of!(ekit_core::SquadRow, reserved)
);
const _: () = assert!(
    EKT_LIFE_ROW_WORDS == ekit_core::LIFE_ROW_WORDS
        && std::mem::offset_of!(EktReplayReport, first_mismatch_kind)
            == std::mem::offset_of!(ekit_core::ReplayReport, first_mismatch_kind)
        && std::mem::offset_of!(EktReplayReport, life_records)
            == std::mem::offset_of!(ekit_core::ReplayReport, life_records)
        && EKT_REPLAY_MISMATCH_DECISION == ekit_core::replay::mismatch::DECISION
        && EKT_REPLAY_MISMATCH_REPORT == ekit_core::replay::mismatch::REPORT
        && EKT_REPLAY_MISMATCH_MODE == ekit_core::replay::mismatch::MODE
        && EKT_REPLAY_MISMATCH_PERCEPTION == ekit_core::replay::mismatch::PERCEPTION
        && EKT_REPLAY_MISMATCH_RESIDENT == ekit_core::replay::mismatch::RESIDENT
        && EKT_REPLAY_MISMATCH_SQUAD == ekit_core::replay::mismatch::SQUAD
        && EKT_REPLAY_MISMATCH_ROUTINE == ekit_core::replay::mismatch::ROUTINE
        && EKT_REPLAY_MISMATCH_CANDIDATE == ekit_core::replay::mismatch::CANDIDATE
        && std::mem::offset_of!(EktReplayReport, first_unrecorded_life_record)
            == std::mem::offset_of!(ekit_core::ReplayReport, first_unrecorded_life_record)
);
const _: () = assert!(
    std::mem::size_of::<EktLifePlanInfo>() == std::mem::size_of::<ekit_core::PlanInfo>()
        && std::mem::size_of::<EktLifePlanInfo>() == 48
        && std::mem::offset_of!(EktLifePlanInfo, status)
            == std::mem::offset_of!(ekit_core::PlanInfo, status)
        && std::mem::size_of::<EktPlannerReport>() == std::mem::size_of::<ekit_core::PlanReport>()
        && std::mem::size_of::<EktPlannerReport>() == 24
        && EKT_MAX_FACTS == ekit_core::MAX_FACTS
        && EKT_MAX_PLAN_NODES == ekit_core::MAX_PLAN_NODES
        && EKT_PLANNER_FAILED == ekit_core::PlanStatus::Failed as u32
        && EKT_PLANNER_PENDING == ekit_core::PlanStatus::Pending as u32
        && EKT_PLANNER_WHY_FACT_CHANGED == ekit_core::PlanWhy::FactChanged as u32
);

/// One NPC's routine state (brain format 17: needs and orders), kept by the
/// game beside the NPC's decision and passed to
/// `ekt_thinker_think_routine` every pulse; the call updates it in place.
/// Start a fresh NPC from `ekt_routine_row_default` (needs 0, no groups)
/// and set its groups. 80 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EktRoutineRow {
    /// In/out: need values in `[0, 1]` (0 = satisfied, 1 = desperate), by
    /// need id (`EKT_NAME_NEED`). Each decided pulse a need rises by its
    /// `decay` and falls by the chosen verb's `satisfied_by` amount. Slots
    /// past the brain's needs pass through unchanged.
    pub needs: [f32; EKT_MAX_NEEDS],
    /// In: the group whose orders this NPC follows, or `EKT_NO_ID`.
    pub group_id: u32,
    /// In: the group this NPC's `issue` lines post to, or `EKT_NO_ID`.
    pub lead_group_id: u32,
    /// Out: the schedule block the row was decided in (`EKT_NAME_BLOCK`),
    /// or `EKT_NO_ID`.
    pub block_id: u32,
    /// Out: the order active for this NPC this pulse (`ekt_order_code`),
    /// or `EKT_NO_ORDER`.
    pub order_code: u32,
    /// Out: the `npc_id` that issued it, or `EKT_NO_ID`.
    pub order_issuer: u32,
    /// Out: 1 when the brain's `ignore_orders` held, so the order's `legal`
    /// list did not bind (its other verbs paid the cost instead).
    pub order_ignored: u32,
    /// Out: the order this NPC posted this pulse, or `EKT_NO_ORDER`.
    pub issued_code: u32,
    /// Reserved for fields added later. Must be 0: a row with a non-zero
    /// word fails (it keeps its decision and its state).
    pub reserved: [u32; 5],
}

/// One group's order on an `EktOrderBoard`. 32 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EktOrderSlot {
    /// `ekt_order_code` of the order, or `EKT_NO_ORDER` for an empty slot.
    pub order_code: u32,
    /// Its priority (`issue ... priority <n>`).
    pub priority: u32,
    /// The `npc_id` that issued it.
    pub issuer: u32,
    /// Reserved, 0.
    pub reserved: u32,
    /// The pulse it was issued in.
    pub issued_pulse: u64,
    /// The last pulse it is active in (`issued_pulse + expires`).
    pub expires_pulse: u64,
}

/// Opaque order board: one order slot per group of a chain of command,
/// sized at creation.
pub struct EktOrderBoard {
    inner: OrderBoard,
}

/// Write a fresh NPC's routine row to `*out`: needs 0, `group_id` and
/// `lead_group_id` `EKT_NO_ID`, the out fields empty.
///
/// # Safety
/// `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_routine_row_default(out: *mut EktRoutineRow) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract; same layout.
        unsafe { out.cast::<RoutineRow>().write(RoutineRow::default()) };
        Ok(())
    })
}

/// The code an order travels under (`EktRoutineRow::order_code`,
/// `EktOrderSlot::order_code`): FNV-1a 32 of the NUL-terminated `name`
/// (never `EKT_NO_ORDER`). Brains agree on an order by its name.
///
/// # Safety
/// `name` a valid NUL-terminated string; `out_code` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_order_code(name: *const c_char, out_code: *mut u32) -> EktStatus {
    guard(|| {
        if name.is_null() || out_code.is_null() {
            return Err(fail(EktStatus::NullPointer, "name or out_code is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(EktStatus::InvalidArgument, "name is not valid UTF-8"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_code.write(ekit_core::order_code(s)) };
        Ok(())
    })
}

/// Create an order board for groups `0..max_groups` (at least 1), all
/// empty. One board serves one chain of command (or one side); pass it to
/// every `ekt_thinker_think_routine` call of that chain. `max_groups` is at
/// most 1048576 (`1 << 20`); a larger value returns
/// `EKT_STATUS_CAPACITY_EXCEEDED` without allocating.
///
/// # Safety
/// `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn ekt_order_board_create(
    max_groups: u32,
    out: *mut *mut EktOrderBoard,
) -> EktStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(EktStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let b = OrderBoard::new(max_groups).map_err(map_err)?;
        let h = Box::into_raw(Box::new(EktOrderBoard { inner: b }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// Destroy an order board. NULL is a no-op.
///
/// # Safety
/// `board` must be NULL or a live handle from `ekt_order_board_create`.
#[no_mangle]
pub unsafe extern "C" fn ekt_order_board_destroy(board: *mut EktOrderBoard) {
    if board.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(board) });
    }));
}

/// Copy every group's slot (for a save game or `ekt_replay_record_routine`)
/// into `out_slots`, up to `max_slots`; `*out_count` (may be NULL) is the
/// board's group count.
///
/// # Safety
/// `board` a live handle; `out_slots` valid for `max_slots` writes (NULL
/// allowed when `max_slots == 0`); `out_count` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_order_board_slots(
    board: *const EktOrderBoard,
    out_slots: *mut EktOrderSlot,
    max_slots: u32,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { board.as_ref() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "board is NULL"))?;
        let slots = b.inner.slots();
        if !out_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_count.write(slots.len() as u32) };
        }
        let n = slots.len().min(max_slots as usize);
        if n > 0 {
            if out_slots.is_null() {
                return Err(fail(EktStatus::NullPointer, "out_slots is NULL"));
            }
            if !out_slots.is_aligned() {
                return Err(fail(EktStatus::InvalidArgument, "out_slots is misaligned"));
            }
            // SAFETY: valid for `max_slots >= n` writes by contract; same layout.
            unsafe {
                ptr::copy_nonoverlapping(slots.as_ptr().cast::<EktOrderSlot>(), out_slots, n)
            };
        }
        Ok(())
    })
}

/// Set group `group`'s slot (loading a save game, a scripted order). An
/// all-zero slot empties it. `EKT_STATUS_INVALID_ARGUMENT` for a group past
/// the board.
///
/// # Safety
/// `board` a live handle; `slot` valid for a read.
#[no_mangle]
pub unsafe extern "C" fn ekt_order_board_set(
    board: *mut EktOrderBoard,
    group: u32,
    slot: *const EktOrderSlot,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let b = unsafe { board.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "board is NULL"))?;
        if slot.is_null() {
            return Err(fail(EktStatus::NullPointer, "slot is NULL"));
        }
        // SAFETY: non-null and readable by contract; same layout.
        let s = unsafe { ptr::read_unaligned(slot.cast::<OrderSlot>()) };
        b.inner.set(group, s).map_err(map_err)
    })
}

/// Empty every slot of `board`.
///
/// # Safety
/// `board` a live handle.
#[no_mangle]
pub unsafe extern "C" fn ekt_order_board_clear(board: *mut EktOrderBoard) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let b = unsafe { board.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "board is NULL"))?;
        b.inner.clear();
        Ok(())
    })
}

/// `ekt_thinker_think_cpu` with routines (brain format 17): needs and
/// orders, on the caller's thread.
///
/// `routine_rows` (`batch_rows` entries, in/out) is each row's
/// `EktRoutineRow`; `board` the order board of the rows' groups (NULL: no
/// order is read or posted); `pulse` the game's pulse counter. For every
/// row whose features and routine row are valid: the schedule block and
/// the active order of its `group_id` (as the board was when the call
/// started) narrow the legal verbs, unless `ignore_orders` holds (the
/// order's left-out verbs pay its cost instead); the block's and the
/// order's `bias` lines and each need term (`weight * curve(need)`) are
/// added; a decided row's needs take one step with the chosen verb, and the
/// chosen verb's `issue` line posts its order to the row's `lead_group_id`.
/// The posts are committed after every row: visible from `pulse + 1` on,
/// resolved by priority, then issuer `npc_id`, never by row order. A row
/// with a non-zero reserved word, a need of the brain's outside `[0, 1]`,
/// or a group past the board fails (keeps its decision and its needs).
/// Plain calls (`ekt_thinker_think_cpu`) apply the schedule but read every
/// need as 0 and no order. Allocates nothing.
///
/// # Safety
/// As `ekt_thinker_think_cpu`; `routine_rows` valid for `batch_rows` reads
/// and writes and not overlapping the other arrays; `board` NULL or a live
/// handle used by one thread.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_thinker_think_routine(
    thinker: *mut EktThinker,
    brain: *const EktBrain,
    routine_rows: *mut EktRoutineRow,
    board: *mut EktOrderBoard,
    pulse: u64,
    state_version: u64,
    adapter: *const EktAdapter,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut EktDecision,
    out_traces: *mut EktTraceEntry,
    max_traces_out: usize,
    out_report: *mut EktThinkReport,
) -> EktStatus {
    // SAFETY: forwarded caller contract.
    guard(|| unsafe {
        think_common(
            thinker,
            brain,
            state_version,
            adapter,
            raw_or_features,
            row_stride,
            candidates,
            batch_rows,
            out_decisions,
            out_traces,
            max_traces_out,
            out_report,
            ThinkPath::Routine(routine_rows, board, pulse),
        )
    })
}

/// Record one `ekt_thinker_think_routine` call: what
/// `ekt_replay_record_modes` stores (`modes` from `ekt_thinker_modes`, or
/// NULL for a brain without modes), plus `pulse`, every row's routine row
/// before (`rows_in`) and after (`rows_out`) the call, and the order board
/// as it was before the call (`board_before`, `board_groups` slots from
/// `ekt_order_board_slots`; NULL and 0 for a call without a board).
/// `ekt_replay_check_file` restores the board and re-decides decisions,
/// modes and routine rows bit for bit (replay format 10).
///
/// # Safety
/// As `ekt_replay_record`; `modes` NULL or valid for `batch_rows` reads;
/// `rows_in` and `rows_out` valid for `batch_rows` reads; `board_before`
/// valid for `board_groups` reads (NULL allowed when 0).
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn ekt_replay_record_routine(
    replay: *mut EktReplay,
    state_version: u64,
    pulse: u64,
    raw_or_features: EktTensorView,
    row_stride: usize,
    candidates: *const EktNpcCandidates,
    batch_rows: u32,
    before: *const EktDecision,
    after: *const EktDecision,
    report: *const EktThinkReport,
    modes: *const EktModeState,
    rows_in: *const EktRoutineRow,
    rows_out: *const EktRoutineRow,
    board_before: *const EktOrderSlot,
    board_groups: u32,
) -> EktStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(EktStatus::NullPointer, "replay is NULL"))?;
        if candidates.is_null()
            || before.is_null()
            || after.is_null()
            || report.is_null()
            || rows_in.is_null()
            || rows_out.is_null()
            || (board_groups > 0 && board_before.is_null())
        {
            return Err(fail(
                EktStatus::NullPointer,
                "candidates, before, after, report, rows_in, rows_out or board_before is NULL",
            ));
        }
        if !candidates.is_aligned()
            || !before.is_aligned()
            || !after.is_aligned()
            || !report.is_aligned()
            || !rows_in.is_aligned()
            || !rows_out.is_aligned()
            || (!modes.is_null() && !modes.is_aligned())
            || (board_groups > 0 && !board_before.is_aligned())
        {
            return Err(fail(
                EktStatus::InvalidArgument,
                "a row array is misaligned",
            ));
        }
        if batch_rows == 0 {
            return Err(fail(EktStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = batch_rows as usize;
        // Fallible: `batch_rows` is the caller's number (no abort on failure).
        let mut zero_modes = Vec::new();
        let zn = if modes.is_null() { n } else { 0 };
        zero_modes.try_reserve_exact(zn).map_err(|_| {
            fail(
                EktStatus::CapacityExceeded,
                "not enough memory for batch_rows default modes",
            )
        })?;
        zero_modes.resize(zn, ekit_core::ModeState::default());
        // SAFETY: non-null, aligned, valid for their counts by contract; the C
        // and core structs share their `#[repr(C)]` layout.
        let (cands, bef, aft, rep, ms, ri, ro, bd) = unsafe {
            (
                std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), n),
                std::slice::from_raw_parts(before.cast::<Decision>(), n),
                std::slice::from_raw_parts(after.cast::<Decision>(), n),
                ptr::read(report.cast::<ekit_core::ThinkReport>()),
                if modes.is_null() {
                    &zero_modes[..]
                } else {
                    std::slice::from_raw_parts(modes.cast::<ekit_core::ModeState>(), n)
                },
                std::slice::from_raw_parts(rows_in.cast::<RoutineRow>(), n),
                std::slice::from_raw_parts(rows_out.cast::<RoutineRow>(), n),
                if board_groups == 0 {
                    &[][..]
                } else {
                    std::slice::from_raw_parts(
                        board_before.cast::<OrderSlot>(),
                        board_groups as usize,
                    )
                },
            )
        };
        r.inner
            .record_routine(
                state_version,
                pulse,
                ins[0],
                row_stride,
                cands,
                bef,
                aft,
                &rep,
                ms,
                ri,
                ro,
                bd,
            )
            .map_err(map_err)
    })
}

/// Lint the brains of one chain of command together (`brains`, `count`
/// live handles): `order-unread` (an order some brain issues that no brain
/// reads with a `when order` line) and `order-never-issued` (a `when order`
/// line for an order no brain issues). Writes one `code: message` line per
/// finding into `buf` like `ekt_brain_lint` (`*out_len` the full length,
/// `*out_count` the findings; either may be NULL).
///
/// # Safety
/// `brains` valid for `count` reads of live handles; `buf` valid for
/// `buf_len` writes (NULL allowed when `buf_len == 0`); `out_len` and
/// `out_count` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn ekt_lint_orders(
    brains: *const *const EktBrain,
    count: u32,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
    out_count: *mut u32,
) -> EktStatus {
    guard(|| {
        if brains.is_null() && count > 0 {
            return Err(fail(EktStatus::NullPointer, "brains is NULL"));
        }
        let mut list: Vec<&Brain> = Vec::new();
        list.try_reserve_exact(count as usize).map_err(|_| {
            fail(
                EktStatus::CapacityExceeded,
                "not enough memory for count brains",
            )
        })?;
        for i in 0..count as usize {
            // SAFETY: valid for `count` reads by contract.
            let p = unsafe { *brains.add(i) };
            // SAFETY: NULL rejected; liveness is caller contract.
            let b = unsafe { p.as_ref() }
                .ok_or_else(|| fail(EktStatus::NullPointer, "a brain is NULL"))?;
            list.push(&b.inner);
        }
        let found = ekit_core::lint::lint_orders(&list);
        let mut text = String::new();
        for w in &found {
            text.push_str(w.code);
            text.push_str(": ");
            text.push_str(&w.message);
            text.push('\n');
        }
        let bytes = text.as_bytes();
        if !out_len.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_len.write(bytes.len()) };
        }
        if !out_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_count.write(found.len() as u32) };
        }
        if buf_len > 0 {
            if buf.is_null() {
                return Err(fail(EktStatus::NullPointer, "buf is NULL"));
            }
            let n = bytes.len().min(buf_len - 1);
            // SAFETY: `buf` is non-null and valid for `buf_len` writes.
            unsafe {
                ptr::copy_nonoverlapping(bytes.as_ptr().cast::<c_char>(), buf, n);
                buf.add(n).write(0);
            }
        }
        Ok(())
    })
}

const _: () = assert!(
    std::mem::size_of::<EktRoutineRow>() == std::mem::size_of::<RoutineRow>()
        && std::mem::size_of::<EktRoutineRow>() == 80
        && std::mem::offset_of!(EktRoutineRow, reserved)
            == std::mem::offset_of!(RoutineRow, reserved)
        && std::mem::size_of::<EktOrderSlot>() == std::mem::size_of::<OrderSlot>()
        && std::mem::size_of::<EktOrderSlot>() == 32
        && std::mem::offset_of!(EktOrderSlot, expires_pulse)
            == std::mem::offset_of!(OrderSlot, expires_pulse)
        && EKT_MAX_NEEDS == ekit_core::MAX_NEEDS
        && EKT_NO_ORDER == ekit_core::NO_ORDER
);

const _: () = assert!(
    EKT_MAX_LEGAL_VERBS == ekit_core::MAX_LEGAL_VERBS
        && EKT_MAX_TARGET_FEATURES == ekit_core::MAX_TARGET_FEATURES
        && EKT_MAX_TOTAL_TARGET_FEATURES == ekit_core::MAX_TOTAL_TARGET_FEATURES
        && EKT_MAX_SIDE_TARGET_FEATURES == ekit_core::MAX_SIDE_TARGET_FEATURES
        && EKT_TARGET_FEATURE_SLOTS == ekit_core::TARGET_FEATURE_SLOTS
        && EKT_THINK_OPTION_TARGET_SIDE == ekit_core::THINK_OPTION_TARGET_SIDE
);

#[cfg(test)]
mod tests {
    #[test]
    fn a_truncated_message_never_splits_a_character() {
        // "é" is 2 bytes, "€" 3.
        let s = "ab\u{e9}\u{20ac}";
        let b = s.as_bytes();
        let fits: Vec<usize> = (0..=b.len()).map(|m| utf8_fit(b, m)).collect();
        assert_eq!(fits, [0, 1, 2, 2, 4, 4, 4, 7]);
        set_last_error("caf\u{e9}");
        let mut buf = [0x7f as c_char; 5];
        // SAFETY: `buf` is valid for its length.
        let full = unsafe { ekt_last_error_message(buf.as_mut_ptr(), buf.len()) };
        assert_eq!(full, 5);
        // SAFETY: NUL-terminated by the call.
        let got = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
        assert_eq!(got.to_str().unwrap(), "caf", "the half 'é' is dropped");
    }

    use super::*;

    #[test]
    fn panics_are_caught_at_the_boundary() {
        let s = guard(|| panic!("boom"));
        assert_eq!(s, EktStatus::Panic);
        let mut buf = [0 as c_char; 64];
        // SAFETY: `buf` is valid for its length.
        unsafe { ekt_last_error_message(buf.as_mut_ptr(), buf.len()) };
        // SAFETY: NUL-terminated by the call.
        let got = unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) };
        assert!(got.to_str().unwrap().contains("boom"));
    }
}
