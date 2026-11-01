//! C ABI for `zephyr-ai-core`.
//!
//! Conventions:
//! * Every function returns a [`ZaiStatus`]; `ZAI_STATUS_OK` (0) is success.
//!   On failure a human-readable message is stored per thread and can be read
//!   with [`zai_last_error_message`].
//! * Objects are opaque handles created by `*_create` and released by
//!   `*_destroy`. Destroying `NULL` is a no-op. Using a handle after destroying
//!   it, or destroying it twice, is undefined behaviour (as in any C API).
//! * No Rust panic ever unwinds across the boundary: every entry point is
//!   wrapped in `catch_unwind` and reports `ZAI_STATUS_PANIC` instead.
//! * Handles are not internally synchronised: do not call into the same
//!   engine from several threads at once. This includes the async ticket
//!   functions: submit, poll, wait, read and release on one engine must be
//!   serialised by the caller.
//! * `zai_plan_run` performs no heap allocation and creates no GPU resources.
//! * Async frames (`zai_plan_submit` ... `zai_ticket_read`) use the same fixed
//!   ring: at most `frames_in_flight` frames can be outstanding, and a submit
//!   that would need a slot still owned by an unread ticket returns
//!   `ZAI_STATUS_BUSY` instead of waiting. Tickets are plain values validated
//!   against the engine on every use; stale, foreign, already-read or
//!   released tickets return `ZAI_STATUS_INVALID_TICKET`.
//! * Budgeted jobs (`zai_plan_submit_budgeted` + `zai_engine_tick` once per
//!   game frame) spread a plan's dispatches over many frames, submitting only
//!   about `budget_ns` of estimated GPU work per tick. They return the same
//!   tickets, readable once every dispatch has run. A job's ring slot stays
//!   reserved until its ticket is read or released.
//! * Dispatch cap (`zai_plan_create_capped`; `zai_plan_create_sliced` uses
//!   `ZAI_DEFAULT_DISPATCH_CAP_NS`): every dispatch of the plan is *estimated*
//!   (conservative cost model) to run at most `cap_ns` on the GPU. This is an
//!   estimate-based bound, not preemption: a dispatch that runs slower than
//!   estimated still runs to completion. With GPU timing, overruns are
//!   counted (`ZaiTickReport::cap_overruns`, `zai_engine_cap_stats`) and make
//!   the cost model more conservative for plans created afterwards
//!   (`zai_plan_within_cap` tells when to re-create a plan).
//! * Optional helper process (`zai_remote_*`, ABI 5): the engine runs in a
//!   separate `zai-host` process so a GPU driver crash or hang cannot take
//!   the game down; see the `remote` module. The in-process API above is
//!   unchanged and remains the default.
//! * Row ops (ABI 6): `zai_graph_unary` appends ReLU, softmax (last axis) and
//!   sum / max reductions (last axis or all elements). They run as bounded
//!   GPU passes, so they work with every plan kind (sliced, capped,
//!   budgeted) and in the helper process. `zai_graph_op` takes only the
//!   two-operand ops.
//! * Plug-and-play NPC brain files and batched execution (ABI 7): `zai_brain_*`
//!   loads a self-contained binary brain file (`ZaiBrain`), computes the exact
//!   `max_batch` from a `ZaiRingConfig`, builds the batched compute `ZaiGraph`,
//!   binds `ZaiTensorView` inputs without heap allocation, and selects actions
//!   under the action mask and confidence-threshold supervisor.

#![deny(unsafe_op_in_unsafe_fn)]
// A reduced build (no `gpu`, no `remote`) keeps every entry point and type
// so the header stays one; the helpers that serve only the compiled-out
// bodies then go unused, and the early `return` of each stub becomes the
// tail of its function.
#![cfg_attr(
    not(all(feature = "gpu", feature = "remote")),
    allow(unused_imports, dead_code, clippy::needless_return)
)]

mod remote;
pub use remote::*;

use std::cell::RefCell;
use std::ffi::{c_char, CStr};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;
use std::ptr;
use std::time::Duration;

#[cfg(feature = "gpu")]
use zephyr_ai_core::gpu::{AsyncTicket, ContextOptions, GpuContext, GpuEngine, GpuPlan};
use zephyr_ai_core::gpu::{
    EngineOptions, PlanOptions, RingConfig, SliceOptions, DEFAULT_DISPATCH_CAP,
    DEFAULT_TICK_BUDGET, MAX_DISPATCH_CAP,
};
use zephyr_ai_core::{
    Brain, BrainSlots, BudgetShares, CoreError, CpuThinker, CrowdCursor, Decision, Graph,
    LifeTable, NpcCandidates, ObservationAdapter, ReplayLog, Shape, Squads, StageReport, TrainLog,
    TrainOptions, ValueId, MAX_RANK,
};

/// Maximum number of inputs or outputs `zai_plan_run` accepts per call
/// (bindings are kept in fixed stack arrays so the call never allocates).
pub const ZAI_MAX_BINDINGS: usize = 16;

/// Maximum candidate targets nominated per NPC row (was 8 before ABI 11).
pub const ZAI_MAX_TARGETS: usize = 32;

/// Maximum candidate waypoints nominated per NPC row (ABI 7).
pub const ZAI_MAX_WAYPOINTS: usize = 8;

/// Maximum verbs in one NPC's legal list (`ZaiNpcCandidates::legal_verbs`;
/// was 16 before ABI 11).
pub const ZAI_MAX_LEGAL_VERBS: usize = 64;

/// Maximum per-target features a brain may declare (ABI 7).
pub const ZAI_MAX_TARGET_FEATURES: usize = 4;

/// Floats in `ZaiNpcCandidates::target_features`: `ZAI_MAX_TARGETS *
/// ZAI_MAX_TARGET_FEATURES`; feature `k` of target slot `t` is at
/// `t * ZAI_MAX_TARGET_FEATURES + k` (ABI 7; 128 since ABI 11).
pub const ZAI_TARGET_FEATURE_SLOTS: usize = 128;

/// ABI version; bumped on any breaking change.
pub const ZAI_ABI_VERSION: u32 = 12;

/// `verb_id`, `target_id` or `waypoint_id` when nothing legal was nominated for
/// that slot. Never one of the game's own ids. (ABI 7)
pub const ZAI_NO_ID: u32 = 0xFFFF_FFFFu32;

/// Plan storage of every goal and resident: the most steps a plan can have.
/// A brain sets its own `plan_len` (`1..=8`, default 4); `ZaiResidentInfo.plan`
/// is padded with `ZAI_NO_ID` past it. Was 4 before ABI 9 (ABI 7, ABI 9).
pub const ZAI_PLAN_LEN: usize = 8;

/// Fixed number of remembered events per resident (ABI 7).
pub const ZAI_MEMORY_LEN: usize = 8;

/// `ZaiResidentInfo::deadline_pulse` value meaning "no deadline" (ABI 7).
pub const ZAI_NO_DEADLINE: u64 = 0xFFFF_FFFF_FFFF_FFFF;

/// `timeout_ns` value for `zai_ticket_wait` meaning "no time limit".
pub const ZAI_WAIT_INFINITE: u64 = 0xFFFF_FFFF_FFFF_FFFF;

/// Suggested `budget_ns` for `zai_engine_tick`: 1 ms of GPU time per frame.
pub const ZAI_DEFAULT_TICK_BUDGET_NS: u64 = 1_000_000;

/// `ZaiTickReport::previous_slice_gpu_ns` value meaning "not measured".
pub const ZAI_NO_GPU_TIME: u64 = 0xFFFF_FFFF_FFFF_FFFF;

/// Per-dispatch GPU time cap of `zai_plan_create_sliced`: 2 ms.
pub const ZAI_DEFAULT_DISPATCH_CAP_NS: u64 = 2_000_000;

/// Largest `cap_ns` `zai_plan_create_capped` accepts: 100 ms, far below the
/// 2 s default GPU timeout (TDR) of Windows.
pub const ZAI_MAX_DISPATCH_CAP_NS: u64 = 100_000_000;

/// `ZaiRemoteOptions::gpu_mode`: the host needs a GPU (ABI 9).
pub const ZAI_REMOTE_GPU_REQUIRED: u32 = 0;
/// `ZaiRemoteOptions::gpu_mode`: the host uses a GPU if it finds one (ABI 9).
pub const ZAI_REMOTE_GPU_OPTIONAL: u32 = 1;
/// `ZaiRemoteOptions::gpu_mode`: the host never touches the GPU (ABI 9).
pub const ZAI_REMOTE_GPU_OFF: u32 = 2;

/// Result code of every C entry point.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZaiStatus {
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
    /// The `zai-host` helper process crashed, was killed or stopped
    /// answering (heartbeat timeout). Call `zai_remote_respawn`. (ABI 5)
    HostLost = 11,
    /// The `zai-host` executable could not be found or started. (ABI 5)
    HostSpawnFailed = 12,
    /// The helper process sent a malformed or unexpected message. (ABI 5)
    ProtocolError = 13,
    /// A result was computed for a `state_version` the game has moved past.
    /// It was not applied; every NPC keeps its last decision. (ABI 7)
    StaleState = 14,
    /// Never returned. It fixes the enum at 32 bits on every compiler (even
    /// with `-fshort-enums`), so codes added after the freeze fit; treat any
    /// code you do not know as an error. (ABI 12)
    ReservedMax = 0x7fff_ffff,
}

/// Graph operation codes.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZaiOp {
    /// Element-wise add.
    Add = 0,
    /// Element-wise multiply.
    Mul = 1,
    /// Row-major matmul `[m,k] x [k,n]`.
    Matmul = 2,
    /// `x < 0 ? 0 : x` element-wise (unary; ABI 6).
    Relu = 3,
    /// Softmax along the last axis, max-subtracted (unary; ABI 6). `-inf`
    /// entries give 0; an all `-inf` row gives NaN.
    Softmax = 4,
    /// Sum along the last axis, `[.., n] -> [.., 1]` (unary; ABI 6).
    SumLast = 5,
    /// Maximum along the last axis, `[.., n] -> [.., 1]` (unary; ABI 6).
    /// NaN handling is backend-defined.
    MaxLast = 6,
    /// Sum of all elements, `-> [1]` (unary; ABI 6).
    SumAll = 7,
    /// Maximum of all elements, `-> [1]` (unary; ABI 6).
    MaxAll = 8,
}

/// Map a C op code to a core op.
fn core_op(op: u32) -> Option<zephyr_ai_core::Op> {
    let core = zephyr_ai_core::Op::from_code(op)?;
    // ZaiOp and zephyr_ai_core::Op share their codes (checked in tests).
    Some(core)
}

/// Fixed ring sizes (bytes are per ring slot).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZaiRingConfig {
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

/// Engine options for `zai_engine_create_with_options`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ZaiEngineOptions {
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

/// How finely `zai_plan_create_sliced` cuts work into dispatches.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZaiSliceOptions {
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

/// What one `zai_engine_tick` call did.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiTickReport {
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
    /// Measured GPU time of the previous slice, or `ZAI_NO_GPU_TIME`.
    pub previous_slice_gpu_ns: u64,
    /// Longest single dispatch of the previous slice, attributed from its
    /// measured time in proportion to the estimates (exact for a one-dispatch
    /// slice, e.g. `budget_ns == 0`), or `ZAI_NO_GPU_TIME`. (ABI 4)
    pub previous_slice_max_dispatch_ns: u64,
    /// Engine total of dispatches of capped plans whose GPU time exceeded
    /// their plan's cap (needs GPU timing). (ABI 4)
    pub cap_overruns: u64,
    /// Engine-wide longest attributed dispatch of a capped plan so far, or
    /// `ZAI_NO_GPU_TIME`. (ABI 4)
    pub worst_dispatch_ns: u64,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// Read-only view of caller memory holding `len` floats.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZaiTensorView {
    /// Pointer to `len` contiguous floats (may be NULL only if `len == 0`).
    pub data: *const f32,
    /// Number of floats.
    pub len: usize,
}

/// Writable view of caller memory holding `len` floats.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZaiTensorViewMut {
    /// Pointer to `len` contiguous floats (may be NULL only if `len == 0`).
    pub data: *mut f32,
    /// Number of floats.
    pub len: usize,
}

/// Handle to an async frame from `zai_plan_submit`. Plain data: copy it
/// freely, but it is valid only for the engine that issued it and only until
/// it is read or released. An all-zero ticket is never valid.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiTicket {
    /// Issuing engine (never 0 for a real ticket).
    pub engine_id: u64,
    /// Ring slot generation at submit time.
    pub generation: u64,
    /// Ring slot index.
    pub slot: u32,
    /// Always 0 (a ticket with another value is `ZAI_STATUS_INVALID_TICKET`).
    pub reserved: u32,
}

/// A ticket the caller passed back: its reserved word must still be 0.
#[cfg(feature = "gpu")]
fn ticket_in(t: ZaiTicket) -> Result<AsyncTicket, ZaiStatus> {
    if t.reserved != 0 {
        return Err(fail(
            ZaiStatus::InvalidTicket,
            "ticket reserved word is not 0",
        ));
    }
    Ok(t.into())
}

#[cfg(feature = "gpu")]
impl From<ZaiTicket> for AsyncTicket {
    fn from(t: ZaiTicket) -> Self {
        AsyncTicket {
            engine_id: t.engine_id,
            generation: t.generation,
            slot: t.slot,
        }
    }
}

/// Opaque engine handle (device + fixed GPU ring + pipelines).
pub struct ZaiEngine {
    #[cfg(feature = "gpu")]
    inner: GpuEngine,
}

/// Opaque GPU side of a CPU thinker (ABI 8): the brain's layers as a prepared
/// plan for a batch size, for `zai_thinker_think_gpu`.
pub struct ZaiGpuThinker {
    #[cfg(feature = "gpu")]
    inner: zephyr_ai_core::gpu::GpuThinker,
}

/// Opaque graph-builder handle.
pub struct ZaiGraph {
    inner: Graph,
}

/// Opaque compiled-plan handle.
pub struct ZaiPlan {
    #[cfg(feature = "gpu")]
    inner: GpuPlan,
}

/// Opaque NPC role brain handle (ABI 7).
pub struct ZaiBrain {
    inner: Brain,
}

/// Opaque observation-adapter handle (ABI 7).
pub struct ZaiAdapter {
    inner: ObservationAdapter,
}

/// Opaque replay log: a fixed ring of recorded CPU decision calls for one
/// brain + adapter pair (ABI 8).
pub struct ZaiReplay {
    inner: ReplayLog,
}

/// Opaque share table: one tick budget split across brains by weight, the
/// split set as data at init (ABI 8).
pub struct ZaiShares {
    inner: BudgetShares,
}

/// Opaque squad table: who follows whom in one population (ABI 7).
pub struct ZaiSquads {
    inner: Squads,
}

/// Opaque training log: a fixed ring of decided rows with their rewards, for
/// the out-of-band training job (ABI 8).
pub struct ZaiTrain {
    inner: TrainLog,
}

/// Opaque deterministic CPU thinker handle (ABI 7).
pub struct ZaiThinker {
    inner: CpuThinker,
}

/// Opaque crowd cursor: round-robin position and adaptive row cap over one
/// population for `zai_thinker_think_budget` (ABI 7).
pub struct ZaiCrowd {
    inner: CrowdCursor,
}

/// Opaque resident table for long-term life (ABI 7).
pub struct ZaiLife {
    inner: LifeTable,
}

/// Snapshot of one resident's long-term life (ABI 7).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZaiResidentInfo {
    /// Active goal id (`zai_brain_goal_id`), or `ZAI_NO_ID`.
    pub goal_id: u32,
    /// Target the goal is aimed at (best nominated target when picked), or `ZAI_NO_ID`.
    pub goal_target_id: u32,
    /// Plan verb ids, `ZAI_NO_ID` past the plan's end.
    pub plan: [u32; ZAI_PLAN_LEN],
    /// Index of the next plan step.
    pub plan_step: u32,
    /// Non-zero while an interrupt holds the resident on `interrupt_goal`.
    pub interrupted: u32,
    /// Progress toward the goal's `complete_at`.
    pub progress: f32,
    /// Pulses spent on the active goal.
    pub pulses_on_goal: u32,
    /// Pulse at which the goal is dropped (`ZAI_NO_DEADLINE` = never).
    pub deadline_pulse: u64,
    /// The last events the game pushed, oldest first; `memory_len` are valid.
    pub memory: [u32; ZAI_MEMORY_LEN],
    /// Number of valid `memory` entries (`0..=ZAI_MEMORY_LEN`).
    pub memory_len: u32,
    /// Reserved, `0`.
    pub reserved: u32,
}

/// Opaque hot-swap slots: two brain + adapter pairs with a checked flip at a
/// pulse boundary (ABI 7).
pub struct ZaiSlots {
    inner: BrainSlots,
    /// C handles of each slot's pair, refreshed by a successful stage.
    brains: [ZaiBrain; 2],
    adapters: [ZaiAdapter; 2],
}

/// What a successful `zai_slots_stage_*` checked (ABI 7).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiStageReport {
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

/// What `zai_engine_warmup` ran (ABI 7). Index `g` of the time arrays is
/// warmup graph `g`: 0 add, 1 mul, 2 matmul (naive), 3 matmul (tiled), 4 relu,
/// 5 row sum, 6 softmax; 7 is unused (`0`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiWarmupReport {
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

/// What one `zai_thinker_think_budget` frame did (ABI 7).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiBudgetReport {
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
    /// The game's `state_version`, echoed for `zai_budget_apply`.
    pub state_version: u64,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// What `zai_engine_measure_cutoff` measured on this machine (ABI 7). Index
/// `i < sizes_measured` of the arrays is one batch size.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiCutoffReport {
    /// Batch sizes timed (`0..=8`).
    pub sizes_measured: u32,
    /// The smallest measured batch size from which the GPU path was faster at
    /// every larger measured size too; `UINT32_MAX` if the GPU never won.
    /// Also set on the thinker (`zai_thinker_gpu_cutoff_rows`).
    pub cutoff_rows: u32,
    /// Largest batch size the engine's ring fits for this brain.
    pub gpu_max_batch: u32,
    /// Timed runs per size per path (the median is kept).
    pub runs: u32,
    /// Wall-clock nanoseconds of the whole measurement.
    pub wall_ns: u64,
    /// The batch sizes timed, ascending (64, 128, ...).
    pub rows: [u32; 8],
    /// Median nanoseconds of one CPU `zai_thinker_think_cpu` of `rows[i]` rows.
    pub cpu_ns: [u64; 8],
    /// Median nanoseconds of one `zai_thinker_think_gpu` call of `rows[i]` rows
    /// (the layers on the GPU: upload, dispatches, readback; the CPU decision
    /// on the logits), one style present.
    pub gpu_ns: [u64; 8],
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// Where a share table's current frame stands (`zai_shares_report`, ABI 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiSharesReport {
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

/// What one `zai_squads_apply` did (ABI 7).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiFollowReport {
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

/// What `zai_replay_check_file` found (ABI 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiReplayReport {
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
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// What `zai_train_file` did (ABI 8).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZaiTrainReport {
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

/// Reason why a decision was selected or vetoed by the supervisor (ABI 7).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZaiTraceReason {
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
}

/// Three-ID decision output for one NPC row (ABI 7).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZaiDecision {
    /// Index into this row's legal list (`0..legal_count`): the verb is
    /// `legal_verbs[verb_id]` of the candidates sent with this batch. A fresh
    /// decision is always in that list. A kept decision (failed row, or no
    /// legal verb) keeps `action_id`, target, waypoint and score, and its
    /// `verb_id` is re-indexed into this batch's list: `ZAI_NO_ID` when the
    /// kept verb is no longer listed.
    pub verb_id: u32,
    /// The brain's action id of the chosen verb (`legal_verbs[verb_id]`), for
    /// names and logs.
    pub action_id: u32,
    /// Chosen target ID from the NPC's nominated `target_ids`, or `ZAI_NO_ID`.
    pub target_id: u32,
    /// Chosen next-step waypoint ID from the NPC's nominated `waypoint_ids`, or `ZAI_NO_ID`.
    pub waypoint_id: u32,
    /// Confidence of the chosen verb among the legal verbs (`0.0..=1.0`).
    pub score: f32,
}

/// One sampled decision trace record stored in the fixed trace buffer (ABI 7).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ZaiTraceEntry {
    /// Game-supplied NPC identifier.
    pub npc_id: u32,
    /// Active long-term goal ID: from the resident table on the life path when
    /// the brain has goals (`ZAI_NO_ID` when none), else copied from the candidates.
    pub goal_id: u32,
    /// Current step index (`0..ZAI_PLAN_LEN`) in the resident's plan.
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
    /// score, or `ZAI_NO_ID` when no feature pushed it ahead (its bias decided,
    /// or the scores were not finite). Target terms (`target_scores`,
    /// `target_features`) are not attributed: when a target decided the verb
    /// this names the largest NPC feature or is `ZAI_NO_ID`.
    pub top_feature_id: u32,
    /// `ZaiTraceReason` code (`0..=5`).
    pub reason: u32,
    /// Number of pulses the current goal has been active.
    pub goal_age_pulses: u32,
    /// The playstyle that scored this row: the row's `style_id`, or the
    /// brain's `interrupt_style` while the row's interrupt flag was up. (ABI 8)
    pub style_id: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 4],
}

/// Per-NPC candidate targets (up to 32), candidate waypoints (up to 8), and supervisor flags (ABI 7).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ZaiNpcCandidates {
    /// Game-side NPC identifier.
    pub npc_id: u32,
    /// Non-zero if an emergency interrupt forces `survive_action`.
    pub interrupt: u32,
    /// Non-zero if this NPC's decision should be recorded into the fixed trace buffer.
    pub trace_sample: u32,
    /// Active long-term goal ID (copied into trace).
    pub goal_id: u32,
    /// Active plan step `0..ZAI_PLAN_LEN` (copied into trace).
    pub plan_step: u32,
    /// Pulses spent on the active goal (copied into trace).
    pub goal_age_pulses: u32,
    /// Playstyle slice this row is scored with (`0..style_count`, from
    /// `zai_brain_style_id`; `0` is the default). While `interrupt` is up and
    /// the brain names an `interrupt_style`, that style is used instead, and
    /// this one returns when the flag clears. A style the brain lacks fails
    /// the row (it keeps its last decision). (ABI 8)
    pub style_id: u32,
    /// Verb the NPC is doing now, as a **brain action id** (the last decision's
    /// `action_id`, not its `verb_id` index), or `ZAI_NO_ID` if none. Every
    /// other verb pays the brain's `switch_cost`.
    pub last_verb_id: u32,
    /// Nominated target IDs (`0..ZAI_MAX_TARGETS`).
    pub target_ids: [u32; ZAI_MAX_TARGETS],
    /// Game-nominated utility/affinity for each target candidate (`0..ZAI_MAX_TARGETS`).
    pub target_scores: [f32; ZAI_MAX_TARGETS],
    /// Bitmask of legal target slots (bit `t` == 1 means `target_ids[t]` is legal).
    pub target_mask: u32,
    /// Nominated waypoint IDs (`0..ZAI_MAX_WAYPOINTS`).
    pub waypoint_ids: [u32; ZAI_MAX_WAYPOINTS],
    /// Game-computed movement cost for each waypoint (`0..ZAI_MAX_WAYPOINTS`; lower cost wins).
    pub waypoint_costs: [f32; ZAI_MAX_WAYPOINTS],
    /// Bitmask of legal waypoint slots (bit `w` == 1 means `waypoint_ids[w]` is legal).
    pub waypoint_mask: u32,
    /// Number of entries in `legal_verbs` (`0..=ZAI_MAX_LEGAL_VERBS`). `0` means
    /// no verb is legal this pulse: the row keeps its last decision.
    pub legal_count: u32,
    /// The verbs the game allows this pulse, as brain action ids (from
    /// `zai_brain_verb_id`). The decision's `verb_id` is an index into this list.
    pub legal_verbs: [u32; ZAI_MAX_LEGAL_VERBS],
    /// Per-target features: feature `k` (in the brain's `target_features`
    /// order) of target slot `t` is `target_features[t * ZAI_MAX_TARGET_FEATURES + k]`.
    /// The brain scores every legal verb against every legal target with them.
    pub target_features: [f32; ZAI_TARGET_FEATURE_SLOTS],
    /// Pulses the NPC has been doing `last_verb_id` (`0` = it started this
    /// pulse). Read by the brain's `min_commit` and `cooldown` lines; a brain
    /// without them ignores it. (ABI 10)
    pub verb_age_pulses: u32,
    /// The verb the NPC did before `last_verb_id`, as a brain action id, or
    /// `ZAI_NO_ID`. It ended `verb_age_pulses` pulses ago; the brain's
    /// `cooldown` lines read it. Set it to `ZAI_NO_ID` when unknown: `0` is a
    /// verb. (ABI 10)
    pub prev_verb_id: u32,
    /// Reserved for fields added after the ABI freeze. Must be 0: a row with
    /// a non-zero word fails (it keeps its last decision), so a game built
    /// for a later version is never silently misread.
    pub reserved: [u32; 4],
}

/// Summary of one `zai_thinker_think_cpu` call, including self-timed CPU nanoseconds (ABI 7).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ZaiThinkReport {
    /// Rows that received a new decision.
    pub rows_processed: u32,
    /// Rows skipped due to short/corrupt observation data, or a `legal_count`
    /// over `ZAI_MAX_LEGAL_VERBS` (kept previous decision).
    pub rows_failed: u32,
    /// Rows where no verb was legal (kept previous decision; a masked verb is never returned).
    pub rows_no_legal: u32,
    /// Number of sampled `ZaiTraceEntry` records written in this call.
    pub trace_count: u32,
    /// `0` when executed on the deterministic CPU thinker, `1` if routed to GPU.
    pub used_gpu: u32,
    /// Reserved, always `0`.
    pub reserved: u32,
    /// Measured wall-clock CPU execution time of this batch in nanoseconds.
    pub measured_cpu_ns: u64,
    /// The game's `state_version` this batch was computed for (echoed).
    pub state_version: u64,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_last_error(msg: &str) {
    LAST_ERROR.with(|e| {
        let mut e = e.borrow_mut();
        e.clear();
        e.push_str(msg);
    });
}

fn map_err(e: CoreError) -> ZaiStatus {
    set_last_error(&e.to_string());
    match e {
        CoreError::InvalidShape(_)
        | CoreError::ShapeMismatch(_)
        | CoreError::LengthMismatch { .. } => ZaiStatus::ShapeMismatch,
        CoreError::CapacityExceeded(_) => ZaiStatus::CapacityExceeded,
        CoreError::InvalidId(_)
        | CoreError::InvalidBrain(_)
        | CoreError::InvalidAdapter(_)
        | CoreError::FileSyntax { .. }
        | CoreError::Replay(_) => ZaiStatus::InvalidArgument,
        CoreError::StaleState { .. } => ZaiStatus::StaleState,
        CoreError::StaleTicket => ZaiStatus::InvalidTicket,
        CoreError::Busy => ZaiStatus::Busy,
        CoreError::NotReady => ZaiStatus::NotReady,
        CoreError::NoAdapter(_) => ZaiStatus::NoAdapter,
        CoreError::DeviceRequest(_) | CoreError::Device(_) | CoreError::Map(_) => {
            ZaiStatus::DeviceError
        }
    }
}

/// The status every GPU entry point returns in a build without the `gpu`
/// cargo feature: the header and the symbols are the same, only the device
/// is missing.
#[cfg(not(feature = "gpu"))]
fn not_built_gpu() -> ZaiStatus {
    fail(
        ZaiStatus::NoAdapter,
        "this zai was built without GPU support (cargo feature `gpu`)",
    )
}

fn fail(status: ZaiStatus, msg: &str) -> ZaiStatus {
    set_last_error(msg);
    status
}

/// Run `f`, converting `Err` into a status and any panic into `ZAI_STATUS_PANIC`.
fn guard(f: impl FnOnce() -> Result<(), ZaiStatus>) -> ZaiStatus {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            set_last_error("");
            ZaiStatus::Ok
        }
        Ok(Err(s)) => s,
        Err(payload) => {
            let msg = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
                .unwrap_or("panic");
            set_last_error(&format!("internal panic: {msg}"));
            ZaiStatus::Panic
        }
    }
}

/// Write `value` through `out`, failing on NULL.
///
/// # Safety
/// `out` must be NULL or valid for a write of `T`.
unsafe fn write_out<T>(out: *mut T, value: T) -> Result<(), ZaiStatus> {
    if out.is_null() {
        return Err(fail(ZaiStatus::NullPointer, "output pointer is NULL"));
    }
    // SAFETY: non-null checked above; validity for writes is the caller's
    // documented contract.
    unsafe { out.write(value) };
    Ok(())
}

/// Return `ZAI_ABI_VERSION`.
#[no_mangle]
pub extern "C" fn zai_abi_version() -> u32 {
    ZAI_ABI_VERSION
}

/// Static, NUL-terminated description of a status code. Never NULL.
/// Takes the code as an integer so unknown values from C are well-defined.
#[no_mangle]
pub extern "C" fn zai_status_str(status: i32) -> *const c_char {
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
        _ => b"unknown status\0",
    };
    s.as_ptr().cast()
}

/// Copy the calling thread's last error message into `buf` (NUL-terminated,
/// truncated to `buf_len - 1` bytes). Returns the full message length in bytes
/// excluding the NUL, so a caller can retry with a larger buffer. `buf` may be
/// NULL when `buf_len == 0`. The message is UTF-8. Every zai call that returns
/// a `ZaiStatus` replaces it (a successful call clears it to ""), so read it
/// right after the failing call, on the same thread. 0 means no message.
///
/// # Safety
/// `buf` must be NULL or valid for writes of `buf_len` bytes.
#[no_mangle]
pub unsafe extern "C" fn zai_last_error_message(buf: *mut c_char, buf_len: usize) -> usize {
    catch_unwind(|| {
        LAST_ERROR.with(|e| {
            let e = e.borrow();
            let bytes = e.as_bytes();
            if !buf.is_null() && buf_len > 0 {
                let n = bytes.len().min(buf_len - 1);
                // SAFETY: `buf` is non-null and valid for `buf_len` bytes by
                // contract; we write `n + 1 <= buf_len` bytes, and `bytes` is a
                // separate Rust allocation so the ranges cannot overlap.
                unsafe {
                    ptr::copy_nonoverlapping(bytes.as_ptr(), buf.cast::<u8>(), n);
                    buf.add(n).write(0);
                }
            }
            bytes.len()
        })
    })
    .unwrap_or(0)
}

/// Fill `out` with the default ring configuration.
///
/// # Safety
/// `out` must be NULL or valid for a write of `ZaiRingConfig`.
#[no_mangle]
pub unsafe extern "C" fn zai_ring_config_default(out: *mut ZaiRingConfig) -> ZaiStatus {
    guard(|| {
        let d = RingConfig::default();
        let c = ZaiRingConfig {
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

/// `ZaiRingConfig::reserved_tail` must be 0.
fn ring_tail_ok(c: &ZaiRingConfig) -> Result<(), ZaiStatus> {
    if c.reserved_tail != [0; 4] {
        return Err(fail(ZaiStatus::InvalidArgument, "reserved_tail must be 0"));
    }
    Ok(())
}

/// Write the default `ZaiEngineOptions` (no GPU timing, the device's binding
/// limit, reserved words 0) to `*out`. (ABI 12)
///
/// # Safety
/// `out` must be valid for a write (NULL rejected).
#[no_mangle]
pub unsafe extern "C" fn zai_engine_options_default(out: *mut ZaiEngineOptions) -> ZaiStatus {
    // SAFETY: forwarded caller contract.
    guard(|| unsafe { write_out(out, ZaiEngineOptions::default()) })
}

/// Create a headless GPU engine. All GPU memory (the fixed ring) is allocated
/// here. `config` may be NULL for defaults. On success `*out` receives the
/// handle; on failure `*out` is set to NULL.
///
/// # Safety
/// `config` must be NULL or point to a valid `ZaiRingConfig`; `out` must be
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_engine_create(
    config: *const ZaiRingConfig,
    out: *mut *mut ZaiEngine,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (config, out);
        if !out.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out.write(ptr::null_mut()) };
        }
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: `out` is non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let cfg = if config.is_null() {
            RingConfig::default()
        } else {
            // SAFETY: non-null and points to a valid, initialised config by contract.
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
        let engine = GpuEngine::new_headless(&ContextOptions::default(), cfg).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiEngine { inner: engine }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    });
}

/// `zai_engine_create` with options. `options` may be NULL for defaults
/// (no GPU timing). With `gpu_timing` set, the device is created with
/// timestamp queries when the adapter has them; otherwise timing is off.
///
/// # Safety
/// `config` and `options` must be NULL or point to valid structs; `out` must
/// be valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_engine_create_with_options(
    config: *const ZaiRingConfig,
    options: *const ZaiEngineOptions,
    out: *mut *mut ZaiEngine,
) -> ZaiStatus {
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
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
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
            ZaiEngineOptions::default()
        } else {
            // SAFETY: non-null and points to valid options by contract.
            unsafe { *options }
        };
        if o.reserved != 0 || o.reserved_tail != [0; 4] {
            return Err(fail(ZaiStatus::InvalidArgument, "reserved must be 0"));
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
        let handle = Box::into_raw(Box::new(ZaiEngine { inner: engine }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    });
}

/// Destroy an engine. NULL is a no-op.
///
/// # Safety
/// `engine` must be NULL or a live handle from `zai_engine_create` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn zai_engine_destroy(engine: *mut ZaiEngine) {
    if engine.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: the pointer came from `Box::into_raw` in `zai_engine_create`
        // and ownership is transferred back exactly once by contract.
        drop(unsafe { Box::from_raw(engine) });
    }));
}

/// Number of GPU buffers the engine has ever created. It is fixed after
/// `zai_engine_create`; it never grows while running plans.
///
/// # Safety
/// `engine` must be a live handle; `out` must be valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_engine_buffer_creations(
    engine: *const ZaiEngine,
    out: *mut u64,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, out);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL is rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out, e.inner.buffer_creations()) }
    });
}

/// Create an empty graph.
///
/// # Safety
/// `out` must be valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_graph_create(out: *mut *mut ZaiGraph) -> ZaiStatus {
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
        let h = Box::into_raw(Box::new(ZaiGraph {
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
/// `graph` must be NULL or a live handle from `zai_graph_create` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn zai_graph_destroy(graph: *mut ZaiGraph) {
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
pub unsafe extern "C" fn zai_graph_input(
    graph: *mut ZaiGraph,
    dims: *const u32,
    rank: usize,
    out_value: *mut u32,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (graph, dims, rank, out_value);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "graph is NULL"))?;
        if dims.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "dims is NULL"));
        }
        if rank == 0 || rank > MAX_RANK {
            return Err(fail(ZaiStatus::ShapeMismatch, "rank must be in 1..=4"));
        }
        // SAFETY: `dims` is non-null and valid for `rank` (<= 4) u32 reads by contract.
        let dims = unsafe { std::slice::from_raw_parts(dims, rank) };
        let shape = Shape::new(dims).map_err(map_err)?;
        let v = g.inner.input(shape).map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_value, v.0) }
    });
}

/// Append `op(a, b)` and write the result value id to `*out_value`.
/// `op` is a `ZaiOp` passed as an integer so that out-of-range values from C
/// are rejected instead of being undefined behaviour.
///
/// # Safety
/// `graph` must be a live handle and `out_value` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_graph_op(
    graph: *mut ZaiGraph,
    op: u32,
    a: u32,
    b: u32,
    out_value: *mut u32,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (graph, op, a, b, out_value);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "graph is NULL"))?;
        let (a, b) = (ValueId(a), ValueId(b));
        let v = match op {
            x if x == ZaiOp::Add as u32 => g.inner.add(a, b),
            x if x == ZaiOp::Mul as u32 => g.inner.mul(a, b),
            x if x == ZaiOp::Matmul as u32 => g.inner.matmul(a, b),
            x if core_op(x).is_some() => {
                return Err(fail(
                    ZaiStatus::InvalidArgument,
                    "op takes one operand: use zai_graph_unary",
                ))
            }
            _ => return Err(fail(ZaiStatus::InvalidArgument, "unknown op code")),
        }
        .map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_value, v.0) }
    });
}

/// Append the one-operand op `op(a)` (`ZAI_OP_RELU`, `ZAI_OP_SOFTMAX`,
/// `ZAI_OP_SUM_LAST`, `ZAI_OP_MAX_LAST`, `ZAI_OP_SUM_ALL`, `ZAI_OP_MAX_ALL`)
/// and write the result value id to `*out_value`. Two-operand codes and
/// unknown codes return `ZAI_STATUS_INVALID_ARGUMENT`. (ABI 6)
///
/// # Safety
/// `graph` must be a live handle and `out_value` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_graph_unary(
    graph: *mut ZaiGraph,
    op: u32,
    a: u32,
    out_value: *mut u32,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (graph, op, a, out_value);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "graph is NULL"))?;
        let op = core_op(op).ok_or_else(|| fail(ZaiStatus::InvalidArgument, "unknown op code"))?;
        if !op.is_unary() {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "op takes two operands: use zai_graph_op",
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
pub unsafe extern "C" fn zai_graph_mark_output(graph: *mut ZaiGraph, value: u32) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (graph, value);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let g = unsafe { graph.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "graph is NULL"))?;
        g.inner.mark_output(ValueId(value)).map_err(map_err)
    });
}

/// Compile `graph` for `engine`. The graph is copied; it may be destroyed or
/// modified afterwards. On failure `*out` is set to NULL.
///
/// # Safety
/// `engine` and `graph` must be live handles; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_plan_create(
    engine: *const ZaiEngine,
    graph: *const ZaiGraph,
    out: *mut *mut ZaiPlan,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, graph, out);
        if !out.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out.write(ptr::null_mut()) };
        }
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null, writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let g = unsafe { graph.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "graph is NULL"))?;
        let plan = e.inner.prepare(&g.inner).map_err(map_err)?;
        let h = Box::into_raw(Box::new(ZaiPlan { inner: plan }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    });
}

/// Fill `out` with the default slice options (65536 elements per
/// element-wise dispatch, 2^20 multiply-adds per matmul dispatch).
///
/// # Safety
/// `out` must be NULL or valid for a write of `ZaiSliceOptions`.
#[no_mangle]
pub unsafe extern "C" fn zai_slice_options_default(out: *mut ZaiSliceOptions) -> ZaiStatus {
    guard(|| {
        let d = SliceOptions::default();
        let s = ZaiSliceOptions {
            reserved_tail: Default::default(),
            max_elementwise_elems: d.max_elementwise_elems,
            reserved: 0,
            max_matmul_macs: d.max_matmul_macs,
        };
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out, s) }
    })
}

/// Compile `graph` like `zai_plan_create`, but cut every op into small
/// dispatches (see `ZaiSliceOptions`; NULL = defaults) so
/// `zai_engine_tick` can spread it over frames in budget-sized slices, under
/// the default per-dispatch cap `ZAI_DEFAULT_DISPATCH_CAP_NS` (same as
/// `zai_plan_create_capped(engine, graph, slice, ZAI_DEFAULT_DISPATCH_CAP_NS,
/// out)` with non-NULL `slice`). The plan also works with `zai_plan_run` /
/// `zai_plan_submit`. Results are bit-identical to the unsliced plan unless
/// a matmul is split along K (then equal to rounding).
///
/// # Safety
/// `engine` and `graph` must be live handles; `slice` NULL or valid; `out`
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_plan_create_sliced(
    engine: *const ZaiEngine,
    graph: *const ZaiGraph,
    slice: *const ZaiSliceOptions,
    out: *mut *mut ZaiPlan,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, graph, slice, out);
        if !out.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out.write(ptr::null_mut()) };
        }
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null, writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let g = unsafe { graph.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "graph is NULL"))?;
        // SAFETY: forwarded caller contract.
        let so = unsafe { slice_options(slice) }?.unwrap_or_default();
        let plan = e
            .inner
            .prepare_sliced(&g.inner, PlanOptions::default(), so)
            .map_err(map_err)?;
        let h = Box::into_raw(Box::new(ZaiPlan { inner: plan }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    });
}

/// `ZaiSliceOptions` -> `SliceOptions` (`None` for NULL).
///
/// # Safety
/// `slice` must be NULL or valid for a read.
unsafe fn slice_options(slice: *const ZaiSliceOptions) -> Result<Option<SliceOptions>, ZaiStatus> {
    if slice.is_null() {
        return Ok(None);
    }
    // SAFETY: non-null and valid by contract.
    let c = unsafe { *slice };
    if c.reserved != 0 || c.reserved_tail != [0; 4] {
        return Err(fail(ZaiStatus::InvalidArgument, "reserved must be 0"));
    }
    Ok(Some(SliceOptions {
        max_elementwise_elems: c.max_elementwise_elems,
        max_matmul_macs: c.max_matmul_macs,
    }))
}

/// Compile `graph` (tiled matmul) so that no single dispatch is *estimated*
/// to run longer than `cap_ns` of GPU time, optionally also applying the
/// work caps of `slice` (NULL = only the time cap). Element-wise ops are
/// chunked; matmuls are split by rows, then columns, then K (partial sums
/// accumulated in the output); a tiled matmul whose smallest block cannot
/// fit uses the naive kernel. The plan works with every execution path
/// (`zai_plan_run`, `zai_plan_submit`, `zai_plan_submit_budgeted`).
///
/// Estimates use the engine's conservative cost model at creation time.
/// This bounds estimates, it does not preempt the GPU (see the crate notes
/// on the dispatch cap). Errors: `ZAI_STATUS_INVALID_ARGUMENT` if `cap_ns`
/// is 0 or above `ZAI_MAX_DISPATCH_CAP_NS`; `ZAI_STATUS_CAPACITY_EXCEEDED`
/// if an op cannot be split under the cap (or would need more than
/// `max_dispatches` dispatches). (ABI 4)
///
/// # Safety
/// `engine` and `graph` must be live handles; `slice` NULL or valid; `out`
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_plan_create_capped(
    engine: *const ZaiEngine,
    graph: *const ZaiGraph,
    slice: *const ZaiSliceOptions,
    cap_ns: u64,
    out: *mut *mut ZaiPlan,
) -> ZaiStatus {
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
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null, writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let g = unsafe { graph.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "graph is NULL"))?;
        // SAFETY: forwarded caller contract.
        let so = unsafe { slice_options(slice) }?;
        let plan = e
            .inner
            .prepare_capped(
                &g.inner,
                PlanOptions::default(),
                so,
                Duration::from_nanos(cap_ns),
            )
            .map_err(map_err)?;
        let h = Box::into_raw(Box::new(ZaiPlan { inner: plan }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    });
}

/// Set `*out_within` to 1 if every dispatch of `plan` is still estimated to
/// fit the cap it was created under (always 1 for uncapped plans), else 0:
/// after the watchdog saw an overrun, re-create the plan outside the frame
/// loop to get finer dispatches. Does not allocate. (ABI 4)
///
/// # Safety
/// `engine` and `plan` must be live handles; `out_within` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_plan_within_cap(
    engine: *const ZaiEngine,
    plan: *const ZaiPlan,
    out_within: *mut u32,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, out_within);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(ZaiStatus::NullPointer, "plan is NULL"))?;
        let v = u32::from(e.inner.plan_within_cap(&p.inner));
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_within, v) }
    });
}

/// Dispatch-cap watchdog counters: dispatches of capped plans whose measured
/// (attributed) GPU time exceeded their plan's cap, and the longest such
/// dispatch time seen (`ZAI_NO_GPU_TIME` if none was measured). Covers tick
/// slices and timed frames of capped plans; needs GPU timing. Either output
/// may be NULL. Does not allocate. (ABI 4)
///
/// # Safety
/// `engine` must be a live handle; outputs NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_engine_cap_stats(
    engine: *const ZaiEngine,
    out_overruns: *mut u64,
    out_worst_dispatch_ns: *mut u64,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, out_overruns, out_worst_dispatch_ns);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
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
    ns.map_or(ZAI_NO_GPU_TIME, |ns| ns.max(0.0).round() as u64)
}

/// Destroy a plan. NULL is a no-op.
///
/// # Safety
/// `plan` must be NULL or a live handle from `zai_plan_create` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn zai_plan_destroy(plan: *mut ZaiPlan) {
    if plan.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(plan) });
    }));
}

fn byte_range(ptr: usize, len: usize) -> Result<(usize, usize), ZaiStatus> {
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .filter(|&b| b <= isize::MAX as usize)
        .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "tensor view too large"))?;
    let end = ptr.checked_add(bytes).ok_or_else(|| {
        fail(
            ZaiStatus::InvalidArgument,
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
/// must not overlap each other or any input view. At most `ZAI_MAX_BINDINGS`
/// of each. Performs no heap allocation and creates no GPU resources.
/// Returns `ZAI_STATUS_BUSY` (nothing run) if the ring slot it needs is owned
/// by an unread async ticket from `zai_plan_submit`.
///
/// # Safety
/// `engine`/`plan` must be live handles. `inputs` must be valid for
/// `n_inputs` reads and `outputs` for `n_outputs` reads (either may be NULL
/// when its count is 0). Every view's `data` must be valid for `len` floats
/// (reads for inputs, writes for outputs), suitably aligned, and not mutated
/// by other threads during the call.
#[no_mangle]
pub unsafe extern "C" fn zai_plan_run(
    engine: *mut ZaiEngine,
    plan: *const ZaiPlan,
    inputs: *const ZaiTensorView,
    n_inputs: usize,
    outputs: *const ZaiTensorViewMut,
    n_outputs: usize,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, inputs, n_inputs, outputs, n_outputs);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(ZaiStatus::NullPointer, "plan is NULL"))?;
        if n_inputs > ZAI_MAX_BINDINGS || n_outputs > ZAI_MAX_BINDINGS {
            return Err(fail(
                ZaiStatus::CapacityExceeded,
                "more than ZAI_MAX_BINDINGS views",
            ));
        }
        if (n_inputs > 0 && inputs.is_null()) || (n_outputs > 0 && outputs.is_null()) {
            return Err(fail(ZaiStatus::NullPointer, "view array is NULL"));
        }
        let in_views: &[ZaiTensorView] = if n_inputs == 0 {
            &[]
        } else {
            // SAFETY: non-null and valid for `n_inputs` (<= 16) reads by contract.
            unsafe { std::slice::from_raw_parts(inputs, n_inputs) }
        };
        let out_views: &[ZaiTensorViewMut] = if n_outputs == 0 {
            &[]
        } else {
            // SAFETY: non-null and valid for `n_outputs` (<= 16) reads by contract.
            unsafe { std::slice::from_raw_parts(outputs, n_outputs) }
        };

        // Validate pointers and aliasing before creating any Rust references.
        let mut in_ranges = [(0usize, 0usize); ZAI_MAX_BINDINGS];
        for (i, v) in in_views.iter().enumerate() {
            if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
                return Err(fail(
                    ZaiStatus::InvalidArgument,
                    "input view NULL or misaligned",
                ));
            }
            in_ranges[i] = byte_range(v.data as usize, v.len)?;
        }
        let mut out_ranges = [(0usize, 0usize); ZAI_MAX_BINDINGS];
        for (i, v) in out_views.iter().enumerate() {
            if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
                return Err(fail(
                    ZaiStatus::InvalidArgument,
                    "output view NULL or misaligned",
                ));
            }
            let r = byte_range(v.data as usize, v.len)?;
            let clash = in_ranges[..in_views.len()].iter().any(|&q| overlaps(r, q))
                || out_ranges[..i].iter().any(|&q| overlaps(r, q));
            if clash {
                return Err(fail(
                    ZaiStatus::InvalidArgument,
                    "output view overlaps another view",
                ));
            }
            out_ranges[i] = r;
        }

        let mut ins: [&[f32]; ZAI_MAX_BINDINGS] = [&[]; ZAI_MAX_BINDINGS];
        for (slot, v) in ins.iter_mut().zip(in_views) {
            if v.len > 0 {
                // SAFETY: non-null, aligned, valid for `len` reads and not
                // mutated during the call (caller contract); the byte length
                // was checked to be <= isize::MAX.
                *slot = unsafe { std::slice::from_raw_parts(v.data, v.len) };
            }
        }
        let mut outs: [&mut [f32]; ZAI_MAX_BINDINGS] = std::array::from_fn(|_| &mut [][..]);
        for (slot, v) in outs.iter_mut().zip(out_views) {
            if v.len > 0 {
                // SAFETY: non-null, aligned, valid for `len` writes (caller
                // contract); checked above not to overlap any input or other
                // output view, so this `&mut` is unique.
                *slot = unsafe { std::slice::from_raw_parts_mut(v.data, v.len) };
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
/// Same contract as the `inputs`/`n_inputs` arguments of `zai_plan_run`; the
/// returned slices must not outlive the call that received the views.
unsafe fn bind_inputs<'a>(
    inputs: *const ZaiTensorView,
    n_inputs: usize,
) -> Result<[&'a [f32]; ZAI_MAX_BINDINGS], ZaiStatus> {
    if n_inputs > ZAI_MAX_BINDINGS {
        return Err(fail(
            ZaiStatus::CapacityExceeded,
            "more than ZAI_MAX_BINDINGS views",
        ));
    }
    if n_inputs > 0 && inputs.is_null() {
        return Err(fail(ZaiStatus::NullPointer, "view array is NULL"));
    }
    let views: &[ZaiTensorView] = if n_inputs == 0 {
        &[]
    } else {
        // SAFETY: non-null and valid for `n_inputs` (<= 16) reads by contract.
        unsafe { std::slice::from_raw_parts(inputs, n_inputs) }
    };
    for v in views {
        if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "input view NULL or misaligned",
            ));
        }
        byte_range(v.data as usize, v.len)?;
    }
    let mut ins: [&[f32]; ZAI_MAX_BINDINGS] = [&[]; ZAI_MAX_BINDINGS];
    for (slot, v) in ins.iter_mut().zip(views) {
        if v.len > 0 {
            // SAFETY: non-null, aligned, valid for `len` reads and not mutated
            // during the call (caller contract); byte length <= isize::MAX.
            *slot = unsafe { std::slice::from_raw_parts(v.data, v.len) };
        }
    }
    Ok(ins)
}

/// Validate a C output view array (no overlaps) and borrow it mutably.
///
/// # Safety
/// Same contract as the `outputs`/`n_outputs` arguments of `zai_plan_run`.
unsafe fn bind_outputs<'a>(
    outputs: *const ZaiTensorViewMut,
    n_outputs: usize,
) -> Result<[&'a mut [f32]; ZAI_MAX_BINDINGS], ZaiStatus> {
    if n_outputs > ZAI_MAX_BINDINGS {
        return Err(fail(
            ZaiStatus::CapacityExceeded,
            "more than ZAI_MAX_BINDINGS views",
        ));
    }
    if n_outputs > 0 && outputs.is_null() {
        return Err(fail(ZaiStatus::NullPointer, "view array is NULL"));
    }
    let views: &[ZaiTensorViewMut] = if n_outputs == 0 {
        &[]
    } else {
        // SAFETY: non-null and valid for `n_outputs` (<= 16) reads by contract.
        unsafe { std::slice::from_raw_parts(outputs, n_outputs) }
    };
    let mut ranges = [(0usize, 0usize); ZAI_MAX_BINDINGS];
    for (i, v) in views.iter().enumerate() {
        if v.len > 0 && (v.data.is_null() || !v.data.is_aligned()) {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "output view NULL or misaligned",
            ));
        }
        let r = byte_range(v.data as usize, v.len)?;
        if ranges[..i].iter().any(|&q| overlaps(r, q)) {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "output view overlaps another view",
            ));
        }
        ranges[i] = r;
    }
    let mut outs: [&mut [f32]; ZAI_MAX_BINDINGS] = std::array::from_fn(|_| &mut [][..]);
    for (slot, v) in outs.iter_mut().zip(views) {
        if v.len > 0 {
            // SAFETY: non-null, aligned, valid for `len` writes (caller
            // contract) and checked not to overlap any other output view.
            *slot = unsafe { std::slice::from_raw_parts_mut(v.data, v.len) };
        }
    }
    Ok(outs)
}

/// Submit one frame without waiting for any earlier frame. Inputs are copied
/// into the GPU ring before this returns, so the caller may reuse them
/// immediately. On success `*out_ticket` identifies the frame; on any failure
/// it is zeroed (an all-zero ticket is never valid).
///
/// Returns `ZAI_STATUS_BUSY` without submitting when the next ring slot is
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
pub unsafe extern "C" fn zai_plan_submit(
    engine: *mut ZaiEngine,
    plan: *const ZaiPlan,
    inputs: *const ZaiTensorView,
    n_inputs: usize,
    out_ticket: *mut ZaiTicket,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, inputs, n_inputs, out_ticket);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out_ticket.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_ticket is NULL"));
        }
        // SAFETY: non-null, writable by contract.
        unsafe { out_ticket.write(ZaiTicket::default()) };
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(ZaiStatus::NullPointer, "plan is NULL"))?;
        // SAFETY: forwarded caller contract.
        let ins = unsafe { bind_inputs(inputs, n_inputs) }?;
        let t = e
            .inner
            .submit_async(&p.inner, &ins[..n_inputs])
            .map_err(map_err)?;
        let ticket = ZaiTicket {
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
pub unsafe extern "C" fn zai_ticket_poll(
    engine: *mut ZaiEngine,
    ticket: ZaiTicket,
    out_ready: *mut u32,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, ticket, out_ready);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out_ready.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_ready is NULL"));
        }
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        let ready = e.inner.poll_async(ticket_in(ticket)?).map_err(map_err)?;
        // SAFETY: forwarded caller contract.
        unsafe { write_out(out_ready, u32::from(ready)) }
    });
}

/// Block until the frame is readable or `timeout_ns` nanoseconds pass
/// (`ZAI_WAIT_INFINITE` = no limit). `*out_ready` is 1 if ready, 0 on
/// timeout (a timeout is not an error). `out_ready` may be NULL.
/// Not thread-safe: serialise all calls on one engine.
///
/// # Safety
/// `engine` must be a live handle; `out_ready` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_ticket_wait(
    engine: *mut ZaiEngine,
    ticket: ZaiTicket,
    timeout_ns: u64,
    out_ready: *mut u32,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, ticket, timeout_ns, out_ready);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        let timeout = (timeout_ns != ZAI_WAIT_INFINITE).then(|| Duration::from_nanos(timeout_ns));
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
/// Outputs are bound positionally like `zai_plan_run` and must not overlap
/// each other; `plan` must be the plan the frame was submitted with.
///
/// Returns `ZAI_STATUS_NOT_READY` if the GPU has not finished (ticket stays
/// valid), a shape/argument error if the views are wrong (ticket stays
/// valid), and `ZAI_STATUS_INVALID_TICKET` for a stale, foreign, released or
/// already-read ticket. On success the ticket is consumed.
/// Performs no heap allocation. Not thread-safe: serialise all calls on one
/// engine.
///
/// # Safety
/// `engine`/`plan` must be live handles; `outputs` valid for `n_outputs`
/// reads (NULL allowed when 0) and each view's `data` valid for `len` float
/// writes.
#[no_mangle]
pub unsafe extern "C" fn zai_ticket_read(
    engine: *mut ZaiEngine,
    plan: *const ZaiPlan,
    ticket: ZaiTicket,
    outputs: *const ZaiTensorViewMut,
    n_outputs: usize,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, ticket, outputs, n_outputs);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(ZaiStatus::NullPointer, "plan is NULL"))?;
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
pub unsafe extern "C" fn zai_ticket_release(
    engine: *mut ZaiEngine,
    ticket: ZaiTicket,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, ticket);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        e.inner.release_async(ticket_in(ticket)?).map_err(map_err)
    });
}

// --------------------------------------------------------------- budgeted

/// Start a budgeted job: inputs are copied into a ring slot now (the caller
/// may reuse them immediately), but no compute is submitted until
/// `zai_engine_tick`. `*out_ticket` is a normal async ticket: poll/wait
/// report 0 and read returns `ZAI_STATUS_NOT_READY` until the GPU has run
/// every dispatch; then read it with `zai_ticket_read` (or release it).
/// The job's ring slot stays reserved until then: other frames use the
/// remaining slots and get `ZAI_STATUS_BUSY` only if none is usable.
/// Returns `ZAI_STATUS_BUSY` (nothing submitted, ticket zeroed) if no slot
/// is free. Not thread-safe: serialise all calls on one engine.
///
/// # Safety
/// Same as `zai_plan_submit`.
#[no_mangle]
pub unsafe extern "C" fn zai_plan_submit_budgeted(
    engine: *mut ZaiEngine,
    plan: *const ZaiPlan,
    inputs: *const ZaiTensorView,
    n_inputs: usize,
    out_ticket: *mut ZaiTicket,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, plan, inputs, n_inputs, out_ticket);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if out_ticket.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_ticket is NULL"));
        }
        // SAFETY: non-null, writable by contract.
        unsafe { out_ticket.write(ZaiTicket::default()) };
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        // SAFETY: as above.
        let p =
            unsafe { plan.as_ref() }.ok_or_else(|| fail(ZaiStatus::NullPointer, "plan is NULL"))?;
        // SAFETY: forwarded caller contract.
        let ins = unsafe { bind_inputs(inputs, n_inputs) }?;
        let t = e
            .inner
            .submit_budgeted(&p.inner, &ins[..n_inputs])
            .map_err(map_err)?;
        let ticket = ZaiTicket {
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
pub unsafe extern "C" fn zai_engine_tick(
    engine: *mut ZaiEngine,
    budget_ns: u64,
    out_report: *mut ZaiTickReport,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, budget_ns, out_report);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if !out_report.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_report.write(ZaiTickReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        let r = e
            .inner
            .tick(Duration::from_nanos(budget_ns))
            .map_err(map_err)?;
        if !out_report.is_null() {
            let rep = ZaiTickReport {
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

const _: () = assert!(DEFAULT_TICK_BUDGET.as_nanos() == ZAI_DEFAULT_TICK_BUDGET_NS as u128);
const _: () = assert!(DEFAULT_DISPATCH_CAP.as_nanos() == ZAI_DEFAULT_DISPATCH_CAP_NS as u128);
const _: () = assert!(MAX_DISPATCH_CAP.as_nanos() == ZAI_MAX_DISPATCH_CAP_NS as u128);

// ------------------------------------------------------------------- brain

/// Load and validate a brain from memory (`len` bytes at `bytes`) and write the
/// opaque handle to `*out`. On failure `*out` is set to NULL. The bytes are a
/// readable utility text brain, or a binary `UAEBRN01` brain (for example from
/// an offline job). Files on disk go through `zai_brain_load_file`, which only
/// accepts the text form. (ABI 7)
///
/// # Safety
/// `bytes` must be valid for `len` byte reads (NULL rejected); `out` must be
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_load(
    bytes: *const u8,
    len: usize,
    out: *mut *mut ZaiBrain,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: `out` is non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if bytes.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "bytes is NULL"));
        }
        if len > isize::MAX as usize {
            return Err(fail(ZaiStatus::InvalidArgument, "brain buffer too large"));
        }
        // SAFETY: `bytes` is non-null and valid for `len` reads by contract.
        let slice = unsafe { std::slice::from_raw_parts(bytes, len) };
        let brain = if slice.len() >= 8
            && u64::from_le_bytes(slice[..8].try_into().unwrap())
                == zephyr_ai_core::brain::BRAIN_MAGIC
        {
            Brain::from_bytes(slice).map_err(map_err)?
        } else {
            let text = std::str::from_utf8(slice).map_err(|_| {
                fail(
                    ZaiStatus::InvalidArgument,
                    "brain buffer is neither UAEBRN01 binary nor valid UTF-8 text",
                )
            })?;
            Brain::from_text(text).map_err(map_err)?
        };
        let handle = Box::into_raw(Box::new(ZaiBrain { inner: brain }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Destroy a brain handle. NULL is a no-op. (ABI 7)
///
/// # Safety
/// `brain` must be NULL or a live handle from `zai_brain_load` that is not
/// used again afterwards.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_destroy(brain: *mut ZaiBrain) {
    if brain.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw in `zai_brain_load` and
        // ownership is transferred back once by contract.
        drop(unsafe { Box::from_raw(brain) });
    }));
}

/// Query a brain's dimensions and supervisor settings. Any output pointer may
/// be NULL if the caller does not need that field. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; any non-NULL output pointer must be valid
/// for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_info(
    brain: *const ZaiBrain,
    out_feature_count: *mut u32,
    out_action_count: *mut u32,
    out_style_count: *mut u32,
    out_safe_action_id: *mut u32,
    out_confidence_threshold: *mut f32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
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
/// (or the `zai_ring_config_default` ring when `ring` is NULL) without resizing the ring.
/// Writes the result to `*out_max_batch`. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `ring` NULL or valid for a read;
/// `out_max_batch` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_max_batch(
    brain: *const ZaiBrain,
    ring: *const ZaiRingConfig,
    out_max_batch: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if out_max_batch.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_max_batch is NULL"));
        }
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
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
/// the new `ZaiGraph` handle to `*out_graph` (destroy with `zai_graph_destroy`).
/// The resulting graph can be compiled with `zai_plan_create`,
/// `zai_plan_create_sliced`, `zai_plan_create_capped`, or
/// `zai_remote_plan_create`. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `out_graph` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_build_graph(
    brain: *const ZaiBrain,
    batch_rows: u32,
    out_graph: *mut *mut ZaiGraph,
) -> ZaiStatus {
    guard(|| {
        if out_graph.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_graph is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out_graph.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let g = b.inner.build_graph(batch_rows).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiGraph { inner: g }));
        // SAFETY: as above.
        unsafe { out_graph.write(handle) };
        Ok(())
    })
}

/// Populate `out_views` with `[features, mask, W_0, b_0, ..., W_{L-1}, b_{L-1}]`
/// for a batch of `batch_rows` NPC rows without heap allocation, and write the
/// number of populated views to `*out_n_views`. The weight views borrow
/// directly from `brain`, so `brain` must outlive the `zai_plan_run` /
/// `zai_plan_submit*` / `zai_remote_submit` call that consumes `out_views`. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `features.data` and `mask.data` valid for
/// their `len` float reads; `out_views` valid for `max_views` writes;
/// `out_n_views` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_bind_inputs(
    brain: *const ZaiBrain,
    batch_rows: u32,
    features: ZaiTensorView,
    mask: ZaiTensorView,
    out_views: *mut ZaiTensorView,
    max_views: usize,
    out_n_views: *mut usize,
) -> ZaiStatus {
    guard(|| {
        if out_n_views.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_n_views is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out_n_views.write(0) };
        if out_views.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_views is NULL"));
        }
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let pair = [features, mask];
        // SAFETY: `pair` is a valid 2-element stack array; caller guarantees `features` and `mask`.
        let bound_pair = unsafe { bind_inputs(pair.as_ptr(), 2) }?;
        let mut slices: [&[f32]; ZAI_MAX_BINDINGS] = [&[]; ZAI_MAX_BINDINGS];
        let n = b
            .inner
            .bind_inputs(bound_pair[0], bound_pair[1], batch_rows, &mut slices)
            .map_err(map_err)?;
        if max_views < n {
            return Err(fail(
                ZaiStatus::CapacityExceeded,
                "max_views is smaller than brain input count",
            ));
        }
        for (i, s) in slices[..n].iter().enumerate() {
            // SAFETY: `out_views` is valid for `max_views >= n` writes by contract.
            unsafe {
                out_views.add(i).write(ZaiTensorView {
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

/// `zai_brain_bind_inputs` with playstyle `style`'s weight slice (step 7):
/// the same graph scores a batch of rows that share one style with that
/// style's weights. Group the rows by style (the brain's `interrupt_style`
/// for rows whose interrupt flag is up) and run one pass per group.
/// `ZAI_STATUS_INVALID_ARGUMENT` for a style the brain lacks. (ABI 8)
///
/// # Safety
/// As `zai_brain_bind_inputs`.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_bind_inputs_styled(
    brain: *const ZaiBrain,
    style: u32,
    batch_rows: u32,
    features: ZaiTensorView,
    mask: ZaiTensorView,
    out_views: *mut ZaiTensorView,
    max_views: usize,
    out_n_views: *mut usize,
) -> ZaiStatus {
    guard(|| {
        if out_n_views.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_n_views is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out_n_views.write(0) };
        if out_views.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_views is NULL"));
        }
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let pair = [features, mask];
        // SAFETY: `pair` is a valid 2-element stack array; caller guarantees `features` and `mask`.
        let bound_pair = unsafe { bind_inputs(pair.as_ptr(), 2) }?;
        let mut slices: [&[f32]; ZAI_MAX_BINDINGS] = [&[]; ZAI_MAX_BINDINGS];
        let n = b
            .inner
            .bind_inputs_styled(style, bound_pair[0], bound_pair[1], batch_rows, &mut slices)
            .map_err(map_err)?;
        if max_views < n {
            return Err(fail(
                ZaiStatus::CapacityExceeded,
                "max_views is smaller than brain input count",
            ));
        }
        for (i, sl) in slices[..n].iter().enumerate() {
            // SAFETY: `out_views` is valid for `max_views >= n` writes by contract.
            unsafe {
                out_views.add(i).write(ZaiTensorView {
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
/// (`mask <= 0.0`) have their score zeroed in `scores` and never win. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `mask.data` valid for `mask.len` float reads;
/// `scores.data` valid for `scores.len` float reads and writes; `out_actions`
/// valid for `n_actions_out` `u32` writes and must not overlap `scores`.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_select_actions(
    brain: *const ZaiBrain,
    batch_rows: u32,
    mask: ZaiTensorView,
    scores: ZaiTensorViewMut,
    out_actions: *mut u32,
    n_actions_out: usize,
) -> ZaiStatus {
    guard(|| {
        if out_actions.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_actions is NULL"));
        }
        if !out_actions.is_aligned() {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "out_actions is misaligned",
            ));
        }
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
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
                ZaiStatus::InvalidArgument,
                "out_actions overlaps scores",
            ));
        }
        // SAFETY: non-null, aligned, non-overlapping, valid for `n_actions_out` writes.
        let actions_slice = unsafe { std::slice::from_raw_parts_mut(out_actions, n_actions_out) };
        b.inner
            .select_actions(mask_in[0], scores_out[0], actions_slice, batch_rows)
            .map_err(map_err)
    })
}

/// Load and check a readable utility text brain file from disk at `path`
/// (NUL-terminated UTF-8 path) and write the handle to `*out`. A binary
/// brain blob is refused here. (ABI 7)
///
/// # Safety
/// `path` must be a valid NUL-terminated string; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_load_file(
    path: *const c_char,
    out: *mut *mut ZaiBrain,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if path.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let cstr = unsafe { CStr::from_ptr(path) };
        let s = cstr
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "path is not valid UTF-8"))?;
        let brain = Brain::load_path(Path::new(s)).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiBrain { inner: brain }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Check a brain file on disk without replacing any live state. On failure,
/// `zai_last_error_message` holds the plain validation error. (ABI 7)
///
/// # Safety
/// `path` must be a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_check_file(path: *const c_char) -> ZaiStatus {
    guard(|| {
        if path.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let cstr = unsafe { CStr::from_ptr(path) };
        let s = cstr
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "path is not valid UTF-8"))?;
        Brain::check_path(Path::new(s)).map_err(map_err)
    })
}

/// Look up the action/verb ID (`0..action_count`) by its NUL-terminated `name`
/// from the loaded brain file. Returns `ZAI_STATUS_INVALID_ARGUMENT` if `name`
/// is not an action in `brain`. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_verb_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_verb_id(
    brain: *const ZaiBrain,
    name: *const c_char,
    out_verb_id: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if out_verb_id.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_verb_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .verb_id(s)
            .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "unknown verb name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_verb_id.write(id) };
        Ok(())
    })
}

/// Look up an event id (`0..event count`) by its NUL-terminated `name`
/// (`events = ...` in the brain file). Push that id with
/// `zai_life_push_event`; the brain's `remember` lines read it. Returns
/// `ZAI_STATUS_INVALID_ARGUMENT` if `brain` declares no such event. (ABI 10)
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_event_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_event_id(
    brain: *const ZaiBrain,
    name: *const c_char,
    out_event_id: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if out_event_id.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_event_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .event_id(s)
            .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "unknown event name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_event_id.write(id) };
        Ok(())
    })
}

/// Look up a playstyle id (`0..style_count`) by its NUL-terminated `name`
/// (`styles = ...` in the brain file; a brain without that line has one
/// style, `default`). Returns `ZAI_STATUS_INVALID_ARGUMENT` if `name` is not
/// a style in `brain`. Put the id in `ZaiNpcCandidates::style_id`. (ABI 8)
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_style_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_style_id(
    brain: *const ZaiBrain,
    name: *const c_char,
    out_style_id: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if out_style_id.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_style_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .style_id(s)
            .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "unknown style name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_style_id.write(id) };
        Ok(())
    })
}

/// Look up the feature ID (`0..feature_count`) by its NUL-terminated `name`
/// from the loaded brain file. Returns `ZAI_STATUS_INVALID_ARGUMENT` if `name`
/// is not a feature in `brain`. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_feature_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_feature_id(
    brain: *const ZaiBrain,
    name: *const c_char,
    out_feature_id: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if out_feature_id.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_feature_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .feature_id(s)
            .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "unknown feature name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_feature_id.write(id) };
        Ok(())
    })
}

/// Look up a per-target feature index (`0..target_feature_count`, the `k` in
/// `target_features[t * ZAI_MAX_TARGET_FEATURES + k]`) by its NUL-terminated
/// `name` from the brain's `target_features = ...` line.
/// `ZAI_STATUS_INVALID_ARGUMENT` if `name` is not one. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_index` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_target_feature_id(
    brain: *const ZaiBrain,
    name: *const c_char,
    out_index: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if out_index.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_index is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .target_feature_id(s)
            .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "unknown target feature name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_index.write(id) };
        Ok(())
    })
}

/// Copy the NUL-terminated name of `feature_id` (`0..feature_count`) into
/// `buf` (up to `buf_len` bytes, always NUL-terminated when `buf_len > 0`).
/// If `out_len` is non-NULL, writes the full name length in bytes (excluding NUL). (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `buf` valid for `buf_len` writes (NULL allowed
/// when `buf_len == 0`); `out_len` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_feature_name(
    brain: *const ZaiBrain,
    feature_id: u32,
    buf: *mut c_char,
    buf_len: usize,
    out_len: *mut usize,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let name = b
            .inner
            .feature_names()
            .get(feature_id as usize)
            .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "feature_id out of range"))?;
        let bytes = name.as_bytes();
        if !out_len.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_len.write(bytes.len()) };
        }
        if buf_len > 0 {
            if buf.is_null() {
                return Err(fail(ZaiStatus::NullPointer, "buf is NULL"));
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

/// Load and validate a plain-text observation adapter file at `path` against
/// `brain` and write the handle to `*out`. (ABI 7)
///
/// # Safety
/// `path` must be a valid NUL-terminated string; `brain` a live handle; `out`
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_adapter_load_file(
    path: *const c_char,
    brain: *const ZaiBrain,
    out: *mut *mut ZaiAdapter,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if path.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "path is not valid UTF-8"))?;
        let ad = ObservationAdapter::load_path(Path::new(s), &b.inner).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiAdapter { inner: ad }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Load and validate a plain-text observation adapter buffer (`len` UTF-8 bytes
/// at `text`) against `brain` and write the handle to `*out`. (ABI 7)
///
/// # Safety
/// `text` must be valid for `len` byte reads; `brain` a live handle; `out`
/// valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_adapter_load_text(
    text: *const u8,
    len: usize,
    brain: *const ZaiBrain,
    out: *mut *mut ZaiAdapter,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if text.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "text is NULL"));
        }
        if len > isize::MAX as usize {
            return Err(fail(ZaiStatus::InvalidArgument, "adapter buffer too large"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: non-null and valid for `len` reads by contract.
        let slice = unsafe { std::slice::from_raw_parts(text, len) };
        let s = std::str::from_utf8(slice).map_err(|_| {
            fail(
                ZaiStatus::InvalidArgument,
                "adapter text is not valid UTF-8",
            )
        })?;
        let ad = ObservationAdapter::from_text(s, &b.inner).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiAdapter { inner: ad }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Check an observation adapter file on disk against `brain` without replacing
/// any live state. (ABI 7)
///
/// # Safety
/// `path` must be a valid NUL-terminated string; `brain` a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_adapter_check_file(
    path: *const c_char,
    brain: *const ZaiBrain,
) -> ZaiStatus {
    guard(|| {
        if path.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "path is not valid UTF-8"))?;
        ObservationAdapter::check_path(Path::new(s), &b.inner).map_err(map_err)
    })
}

/// Destroy an observation adapter handle. NULL is a no-op. (ABI 7)
///
/// # Safety
/// `adapter` must be NULL or a live handle from `zai_adapter_load_*`.
#[no_mangle]
pub unsafe extern "C" fn zai_adapter_destroy(adapter: *mut ZaiAdapter) {
    if adapter.is_null() {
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
/// `ZAI_STATUS_CAPACITY_EXCEEDED` without allocating. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_thinker_create(
    brain: *const ZaiBrain,
    max_batch: u32,
    max_trace: u32,
    out: *mut *mut ZaiThinker,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let t = CpuThinker::new(&b.inner, max_batch, max_trace).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiThinker { inner: t }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// `zai_thinker_create` with `threads` threads deciding each
/// `zai_thinker_think_cpu` call: `0` = one per available core (at most 64),
/// `1` = the calling thread only, exactly like `zai_thinker_create`.
///
/// The `threads - 1` worker threads are started here, once, and park between
/// calls; a think call wakes them and waits for them, but never starts a
/// thread and never allocates. A batch below 512 rows stays on the calling
/// thread. Decisions, report and traces are bit-identical to one thread.
/// `zai_thinker_think_life` always runs on the calling thread. If the game
/// forbids a library's own threads, pass `1` (or use `zai_thinker_create`).
/// `zai_thinker_destroy` stops and joins the workers. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_thinker_create_threaded(
    brain: *const ZaiBrain,
    max_batch: u32,
    max_trace: u32,
    threads: u32,
    out: *mut *mut ZaiThinker,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let t =
            CpuThinker::with_threads(&b.inner, max_batch, max_trace, threads).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiThinker { inner: t }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Threads that decide each `zai_thinker_think_cpu` call: 1 plus the worker
/// threads (0 for a NULL handle). (ABI 7)
///
/// # Safety
/// `thinker` must be NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_thinker_threads(thinker: *const ZaiThinker) -> u32 {
    // SAFETY: NULL checked; liveness is caller contract.
    unsafe { thinker.as_ref() }.map_or(0, |t| t.inner.threads())
}

/// The batch size from which `zai_thinker_think_cpu` callers should send a
/// batch to the GPU instead: `batch_rows >= cutoff`. `UINT32_MAX` (the
/// default, and for a NULL handle) means never. Set by
/// `zai_engine_measure_cutoff`, or by `zai_thinker_set_gpu_cutoff_rows`.
/// The thinker itself never submits GPU work; this is the measured advice.
/// (ABI 7)
///
/// # Safety
/// `thinker` must be NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_thinker_gpu_cutoff_rows(thinker: *const ZaiThinker) -> u32 {
    // SAFETY: NULL checked; liveness is caller contract.
    unsafe { thinker.as_ref() }.map_or(u32::MAX, |t| t.inner.gpu_cutoff_rows())
}

/// Set the GPU cutoff by hand (for example from a value a previous run of
/// `zai_engine_measure_cutoff` saved to disk). `UINT32_MAX` = never. (ABI 7)
///
/// # Safety
/// `thinker` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_thinker_set_gpu_cutoff_rows(
    thinker: *mut ZaiThinker,
    cutoff: u32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "thinker is NULL"))?;
        t.inner.set_gpu_cutoff_rows(cutoff);
        Ok(())
    })
}

/// Every verb's score for `row` of the most recent `zai_thinker_think_cpu` /
/// `zai_thinker_think_budget` call on this thinker: the softmax probability of
/// each brain action, `action_count` floats by action id, written to `out`
/// (`max_out` must hold them all). The decision's `score` is the chosen
/// verb's value divided by the sum over the legal verbs: this is what a trace
/// viewer draws as score bars. `ZAI_STATUS_INVALID_ARGUMENT` for a row the
/// call did not score here: past the batch, a failed row (kept decision), or
/// any row of a thinker with more than one thread (inspect with a one-thread
/// thinker). Writes `*out_count` (may be NULL). (ABI 8)
///
/// # Safety
/// `thinker` must be a live handle; `out` valid for `max_out` writes;
/// `out_count` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_thinker_row_scores(
    thinker: *const ZaiThinker,
    row: u32,
    out: *mut f32,
    max_out: usize,
    out_count: *mut usize,
) -> ZaiStatus {
    guard(|| {
        if !out_count.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_count.write(0) };
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { thinker.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "thinker is NULL"))?;
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        let p = t.inner.row_scores(row).ok_or_else(|| {
            fail(
                ZaiStatus::InvalidArgument,
                "row was not scored by the last call on this thinker",
            )
        })?;
        if max_out < p.len() {
            return Err(fail(
                ZaiStatus::CapacityExceeded,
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

/// Destroy a CPU thinker handle. NULL is a no-op. (ABI 7)
///
/// # Safety
/// `thinker` must be NULL or a live handle from `zai_thinker_create*`.
#[no_mangle]
pub unsafe extern "C" fn zai_thinker_destroy(thinker: *mut ZaiThinker) {
    if thinker.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(thinker) });
    }));
}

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
/// `verb_id` re-indexed into this batch's list (`ZAI_NO_ID` if the kept verb is
/// no longer listed). `state_version`
/// is the game's world version for this batch; it is echoed in
/// `out_report->state_version` for `zai_decisions_apply`. (ABI 7)
///
/// # Safety
/// `thinker` and `brain` must be live handles; `adapter` NULL or a live handle;
/// `raw_or_features` valid for its `len` float reads;
/// `candidates` valid for `batch_rows` reads; `out_decisions` valid for
/// `batch_rows` writes; `out_traces` NULL (when `max_traces_out == 0`) or valid
/// for `max_traces_out` writes; `out_report` NULL or valid for a write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zai_thinker_think_cpu(
    thinker: *mut ZaiThinker,
    brain: *const ZaiBrain,
    state_version: u64,
    adapter: *const ZaiAdapter,
    raw_or_features: ZaiTensorView,
    row_stride: usize,
    candidates: *const ZaiNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut ZaiDecision,
    out_traces: *mut ZaiTraceEntry,
    max_traces_out: usize,
    out_report: *mut ZaiThinkReport,
) -> ZaiStatus {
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

/// `zai_thinker_think_cpu` with long-term life (build-order step 3).
///
/// `residents[r]` (`batch_rows` entries) is row `r`'s index in `life`; each
/// resident at most once per batch (not checked). For every valid row with at
/// least one legal verb the due life-goal
/// clock runs (no goal, goal complete, deadline passed, or the row's
/// `interrupt` flag started or cleared), every verb gets the active goal's
/// `goal_weight * advance` (+ `plan_bonus` for the plan's next step), and the
/// chosen verb advances the goal. When an interrupt clears, the saved goal is
/// active again with its progress; that pulse's trace says
/// `ZAI_TRACE_REASON_RESUMED_GOAL` unless the reason is `INTERRUPT` or
/// `SUPERVISOR_VETO`. Rows with no legal verb do not touch their resident. The
/// trace's goal fields come from `life` when the brain has goals.
/// `pulse` is the game's sim pulse counter (drives deadlines). CPU only;
/// allocates nothing. (ABI 7)
///
/// # Safety
/// As `zai_thinker_think_cpu`; `life` a live handle used by one thread;
/// `residents` valid for `batch_rows` reads and not overlapping `out_decisions`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zai_thinker_think_life(
    thinker: *mut ZaiThinker,
    brain: *const ZaiBrain,
    life: *mut ZaiLife,
    residents: *const u32,
    pulse: u64,
    state_version: u64,
    adapter: *const ZaiAdapter,
    raw_or_features: ZaiTensorView,
    row_stride: usize,
    candidates: *const ZaiNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut ZaiDecision,
    out_traces: *mut ZaiTraceEntry,
    max_traces_out: usize,
    out_report: *mut ZaiThinkReport,
) -> ZaiStatus {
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

/// Which thinker runs a `think_common` call.
enum ThinkPath {
    Cpu,
    /// `zai_thinker_think_life`: the life table, the rows' residents, the pulse.
    Life(*mut ZaiLife, *const u32, u64),
    /// `zai_thinker_think_gpu`: the engine and the prepared GPU thinker.
    #[cfg(feature = "gpu")]
    Gpu(*mut ZaiEngine, *mut ZaiGpuThinker),
}

/// Shared body of the think entry points (checks, then the core call).
#[allow(clippy::too_many_arguments)]
unsafe fn think_common(
    thinker: *mut ZaiThinker,
    brain: *const ZaiBrain,
    state_version: u64,
    adapter: *const ZaiAdapter,
    raw_or_features: ZaiTensorView,
    row_stride: usize,
    candidates: *const ZaiNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut ZaiDecision,
    out_traces: *mut ZaiTraceEntry,
    max_traces_out: usize,
    out_report: *mut ZaiThinkReport,
    path: ThinkPath,
) -> Result<(), ZaiStatus> {
    {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(ZaiStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(ZaiThinkReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let th = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "thinker is NULL"))?;
        let br = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let ad = if adapter.is_null() {
            None
        } else {
            // SAFETY: non-null and live by contract.
            Some(&unsafe { &*adapter }.inner)
        };
        if candidates.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "candidates is NULL"));
        }
        if !candidates.is_aligned() {
            return Err(fail(ZaiStatus::InvalidArgument, "candidates is misaligned"));
        }
        if out_decisions.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_decisions is NULL"));
        }
        if !out_decisions.is_aligned() {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "out_decisions is misaligned",
            ));
        }
        if max_traces_out > 0 {
            if out_traces.is_null() {
                return Err(fail(ZaiStatus::NullPointer, "out_traces is NULL"));
            }
            if !out_traces.is_aligned() {
                return Err(fail(ZaiStatus::InvalidArgument, "out_traces is misaligned"));
            }
        }
        if batch_rows == 0 {
            return Err(fail(ZaiStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        if batch_rows > th.inner.max_batch() {
            return Err(fail(
                ZaiStatus::CapacityExceeded,
                "batch_rows exceeds CpuThinker::max_batch",
            ));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let b = batch_rows as usize;
        let cand_range = byte_range(
            candidates as usize,
            b * (std::mem::size_of::<ZaiNpcCandidates>() / 4),
        )?;
        let dec_range = byte_range(
            out_decisions as usize,
            b * (std::mem::size_of::<ZaiDecision>() / 4),
        )?;
        if overlaps(cand_range, dec_range) {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "out_decisions overlaps candidates",
            ));
        }
        let raw_range = byte_range(ins[0].as_ptr() as usize, ins[0].len())?;
        if overlaps(raw_range, dec_range) {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "out_decisions overlaps raw_or_features",
            ));
        }
        if max_traces_out > 0 {
            let trace_range = byte_range(
                out_traces as usize,
                max_traces_out
                    .checked_mul(std::mem::size_of::<ZaiTraceEntry>() / 4)
                    .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "max_traces_out overflow"))?,
            )?;
            if overlaps(dec_range, trace_range) || overlaps(cand_range, trace_range) {
                return Err(fail(
                    ZaiStatus::InvalidArgument,
                    "out_traces overlaps out_decisions or candidates",
                ));
            }
        }
        // `ZaiNpcCandidates` and `NpcCandidates`, `ZaiDecision` and `Decision`,
        // `ZaiTraceEntry` and `TraceEntry` have identical `#[repr(C)]` layout.
        // SAFETY: non-null, aligned, non-overlapping, and valid for `b` reads/writes by contract.
        let cands: &[NpcCandidates] =
            unsafe { std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), b) };
        let decs: &mut [Decision] =
            unsafe { std::slice::from_raw_parts_mut(out_decisions.cast::<Decision>(), b) };

        let rep = match path {
            ThinkPath::Cpu => th.inner.think_batch(
                &br.inner,
                state_version,
                ad,
                ins[0],
                row_stride,
                cands,
                decs,
                batch_rows,
            ),
            #[cfg(feature = "gpu")]
            ThinkPath::Gpu(engine, gpu) => {
                // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
                let e = unsafe { engine.as_mut() }
                    .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
                let g = unsafe { gpu.as_mut() }
                    .ok_or_else(|| fail(ZaiStatus::NullPointer, "gpu_thinker is NULL"))?;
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
                    .ok_or_else(|| fail(ZaiStatus::NullPointer, "life is NULL"))?;
                if residents.is_null() {
                    return Err(fail(ZaiStatus::NullPointer, "residents is NULL"));
                }
                if !residents.is_aligned() {
                    return Err(fail(ZaiStatus::InvalidArgument, "residents is misaligned"));
                }
                let res_range = byte_range(residents as usize, b)?;
                if overlaps(res_range, dec_range) {
                    return Err(fail(
                        ZaiStatus::InvalidArgument,
                        "out_decisions overlaps residents",
                    ));
                }
                // SAFETY: non-null, aligned, valid for `b` reads by contract.
                let res = unsafe { std::slice::from_raw_parts(residents, b) };
                th.inner.think_batch_life(
                    &br.inner,
                    &mut lt.inner,
                    res,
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
                    traces.as_ptr().cast::<ZaiTraceEntry>(),
                    out_traces,
                    n_copy,
                );
            }
        }
        if !out_report.is_null() {
            let r = ZaiThinkReport {
                reserved_tail: Default::default(),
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
/// Returns `ZAI_STATUS_STALE_STATE` and copies nothing when the versions
/// differ, so every NPC keeps its last decision. A report that does not
/// cover `rows` (for example the zeroed report of a failed call) is refused
/// with `ZAI_STATUS_SHAPE_MISMATCH`. Use it when a batch is
/// computed on another thread or in `zai-host` and the world may have moved
/// on before the result is read. (ABI 7)
///
/// # Safety
/// `report` valid for a read; `fresh` and `live` valid for `rows` reads /
/// writes and not overlapping.
#[no_mangle]
pub unsafe extern "C" fn zai_decisions_apply(
    report: *const ZaiThinkReport,
    current_state_version: u64,
    fresh: *const ZaiDecision,
    live: *mut ZaiDecision,
    rows: u32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; validity is caller contract.
        let rep = unsafe { report.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "report is NULL"))?;
        if fresh.is_null() || live.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "fresh or live is NULL"));
        }
        if !fresh.is_aligned() || !live.is_aligned() {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "decision buffer is misaligned",
            ));
        }
        let n = rows as usize;
        let words = n * (std::mem::size_of::<ZaiDecision>() / 4);
        if overlaps(
            byte_range(fresh as usize, words)?,
            byte_range(live as usize, words)?,
        ) {
            return Err(fail(ZaiStatus::InvalidArgument, "fresh overlaps live"));
        }
        let core_rep = zephyr_ai_core::ThinkReport {
            reserved_tail: Default::default(),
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
        // `ZaiDecision` and `Decision` have identical `#[repr(C)]` layout.
        let f = unsafe { std::slice::from_raw_parts(fresh.cast::<Decision>(), n) };
        let l = unsafe { std::slice::from_raw_parts_mut(live.cast::<Decision>(), n) };
        zephyr_ai_core::thinker::apply_decisions(&core_rep, current_state_version, f, l)
            .map_err(map_err)
    })
}

/// Steps a goal's plan may have in this brain: the file's `plan_len`
/// (`1..=ZAI_PLAN_LEN`, 4 when the file does not say). `ZaiResidentInfo.plan`
/// is `ZAI_NO_ID` past it. (ABI 9)
///
/// # Safety
/// `brain` must be a live handle; `out_plan_len` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_plan_len(
    brain: *const ZaiBrain,
    out_plan_len: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if out_plan_len.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_plan_len is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { write_out(out_plan_len, b.inner.plan_len()) }
    })
}

/// Look up a goal id (`0..goal_count`) by its NUL-terminated `name` from the
/// loaded brain file. Returns `ZAI_STATUS_INVALID_ARGUMENT` if `name` is not a
/// goal in `brain`. (ABI 7)
///
/// # Safety
/// `brain` must be a live handle; `name` a valid NUL-terminated string;
/// `out_goal_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_brain_goal_id(
    brain: *const ZaiBrain,
    name: *const c_char,
    out_goal_id: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if out_goal_id.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_goal_id is NULL"));
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        if name.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "name is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "name is not valid UTF-8"))?;
        let id = b
            .inner
            .goal_id(s)
            .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "unknown goal name"))?;
        // SAFETY: non-null and writable by contract.
        unsafe { out_goal_id.write(id) };
        Ok(())
    })
}

/// Create the fixed resident table for `max_residents` residents (sized from
/// the game's own RAM budget; nothing grows later). (ABI 7)
///
/// # Safety
/// `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_life_create(max_residents: u32, out: *mut *mut ZaiLife) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let t = LifeTable::new(max_residents).map_err(map_err)?;
        let h = Box::into_raw(Box::new(ZaiLife { inner: t }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// Destroy a resident table. NULL is a no-op. (ABI 7)
///
/// # Safety
/// `life` must be NULL or a live handle from `zai_life_create`.
#[no_mangle]
pub unsafe extern "C" fn zai_life_destroy(life: *mut ZaiLife) {
    if life.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(life) });
    }));
}

/// Record an event the game reported for `resident` (betrayed, helped, won,
/// lost ...). Keeps the last `ZAI_MEMORY_LEN`. The engine never invents
/// events. (ABI 7)
///
/// # Safety
/// `life` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_life_push_event(
    life: *mut ZaiLife,
    resident: u32,
    event_id: u32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let l =
            unsafe { life.as_mut() }.ok_or_else(|| fail(ZaiStatus::NullPointer, "life is NULL"))?;
        l.inner.push_event(resident, event_id).map_err(map_err)
    })
}

/// Forget `resident` (it left the game); its slot can be reused. (ABI 7)
///
/// # Safety
/// `life` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_life_clear(life: *mut ZaiLife, resident: u32) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let l =
            unsafe { life.as_mut() }.ok_or_else(|| fail(ZaiStatus::NullPointer, "life is NULL"))?;
        l.inner.clear(resident).map_err(map_err)
    })
}

/// Read one resident's goal, plan, progress and memory. (ABI 7)
///
/// # Safety
/// `life` must be a live handle; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_life_info(
    life: *const ZaiLife,
    resident: u32,
    out: *mut ZaiResidentInfo,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let l =
            unsafe { life.as_ref() }.ok_or_else(|| fail(ZaiStatus::NullPointer, "life is NULL"))?;
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        if !out.is_aligned() {
            return Err(fail(ZaiStatus::InvalidArgument, "out is misaligned"));
        }
        let i = l.inner.info(resident).map_err(map_err)?;
        let o = ZaiResidentInfo {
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

/// Create hot-swap slots from the live `brain` + `adapter` (both are copied;
/// the caller keeps and frees its handles) and the held-out replay rows:
/// `replay_raw` holds `replay_rows * row_stride` raw game fields and
/// `replay` the rows' candidates (`1..=16777216` rows). The live pair must
/// decide every row. A new pair is checked against these rows before it can
/// go live. (ABI 7)
///
/// # Safety
/// `brain` and `adapter` must be live handles; `replay_raw` valid for its
/// `len` float reads; `replay` valid for `replay_rows` reads; `out` valid
/// for a pointer write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zai_slots_create(
    brain: *const ZaiBrain,
    adapter: *const ZaiAdapter,
    replay_raw: ZaiTensorView,
    row_stride: usize,
    replay: *const ZaiNpcCandidates,
    replay_rows: u32,
    out: *mut *mut ZaiSlots,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is the caller's contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        // SAFETY: as above.
        let a = unsafe { adapter.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "adapter is NULL"))?;
        if replay.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "replay is NULL"));
        }
        if !replay.is_aligned() {
            return Err(fail(ZaiStatus::InvalidArgument, "replay is misaligned"));
        }
        if replay_rows == 0 || replay_rows > zephyr_ai_core::MAX_THINKER_BATCH {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "replay_rows must be 1..=16777216",
            ));
        }
        let one = [replay_raw];
        // SAFETY: valid 1-element stack array; caller contract on the view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        // `ZaiNpcCandidates` and `NpcCandidates` have identical `#[repr(C)]` layout.
        // SAFETY: non-null, aligned and valid for `replay_rows` reads by contract.
        let cands = unsafe {
            std::slice::from_raw_parts(replay.cast::<NpcCandidates>(), replay_rows as usize)
        };
        let inner = BrainSlots::new(b.inner.clone(), a.inner.clone(), ins[0], row_stride, cands)
            .map_err(map_err)?;
        let h = Box::into_raw(Box::new(ZaiSlots {
            inner,
            brains: [
                ZaiBrain {
                    inner: b.inner.clone(),
                },
                ZaiBrain {
                    inner: b.inner.clone(),
                },
            ],
            adapters: [
                ZaiAdapter {
                    inner: a.inner.clone(),
                },
                ZaiAdapter {
                    inner: a.inner.clone(),
                },
            ],
        }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// Destroy hot-swap slots. NULL is a no-op. Handles from `zai_slots_live`
/// become invalid. (ABI 7)
///
/// # Safety
/// `slots` must be NULL or a live handle from `zai_slots_create`.
#[no_mangle]
pub unsafe extern "C" fn zai_slots_destroy(slots: *mut ZaiSlots) {
    if slots.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(slots) });
    }));
}

/// Finish a stage: on success copy the staged pair into its slot's C handles
/// and write the report.
fn finish_stage(
    s: &mut ZaiSlots,
    r: zephyr_ai_core::Result<StageReport>,
    out_report: *mut ZaiStageReport,
) -> Result<(), ZaiStatus> {
    let rep = r.map_err(map_err)?;
    let idle = 1 - s.inner.live_slot();
    if let Some((b, a)) = s.inner.slot(idle) {
        s.brains[idle] = ZaiBrain { inner: b.clone() };
        s.adapters[idle] = ZaiAdapter { inner: a.clone() };
    }
    if !out_report.is_null() {
        // SAFETY: non-null and writable by contract (alignment checked by the caller).
        unsafe {
            out_report.write(ZaiStageReport {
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
fn reset_report(out_report: *mut ZaiStageReport) -> Result<(), ZaiStatus> {
    if out_report.is_null() {
        return Ok(());
    }
    if !out_report.is_aligned() {
        return Err(fail(ZaiStatus::InvalidArgument, "out_report is misaligned"));
    }
    // SAFETY: non-null, aligned and writable by contract.
    unsafe { out_report.write(ZaiStageReport::default()) };
    Ok(())
}

/// Stage a new brain file + adapter file (NUL-terminated UTF-8 paths) for the
/// next `zai_slots_flip`. Call it off the tick and off the daily pulse: it
/// parses both files, checks them against the live pair (same
/// `schema_version`, feature count, action and goal names, target features,
/// layer shapes and adapter fields) and replays the held-out rows. On any
/// error the live pair is untouched, nothing is staged, and
/// `zai_last_error_message` says why. Handles from `zai_slots_live` stay
/// valid until this call. `out_report` may be NULL. (ABI 7)
///
/// # Safety
/// `slots` must be a live handle used by one thread; the paths valid
/// NUL-terminated strings; `out_report` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_slots_stage_files(
    slots: *mut ZaiSlots,
    brain_path: *const c_char,
    adapter_path: *const c_char,
    out_report: *mut ZaiStageReport,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "slots is NULL"))?;
        // Any error from here on leaves nothing staged, as documented.
        s.inner.discard_staged();
        reset_report(out_report)?;
        if brain_path.is_null() || adapter_path.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "a path is NULL"));
        }
        // SAFETY: non-null NUL-terminated strings by contract.
        let bp = unsafe { CStr::from_ptr(brain_path) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "brain_path is not valid UTF-8"))?;
        // SAFETY: as above.
        let ap = unsafe { CStr::from_ptr(adapter_path) }
            .to_str()
            .map_err(|_| {
                fail(
                    ZaiStatus::InvalidArgument,
                    "adapter_path is not valid UTF-8",
                )
            })?;
        let r = s.inner.stage_files(Path::new(bp), Path::new(ap));
        finish_stage(s, r, out_report)
    })
}

/// `zai_slots_stage_files` from text buffers (`brain_len` and `adapter_len`
/// UTF-8 bytes). (ABI 7)
///
/// # Safety
/// `slots` must be a live handle used by one thread; each text valid for
/// its length in byte reads; `out_report` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_slots_stage_text(
    slots: *mut ZaiSlots,
    brain_text: *const u8,
    brain_len: usize,
    adapter_text: *const u8,
    adapter_len: usize,
    out_report: *mut ZaiStageReport,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "slots is NULL"))?;
        // Any error from here on leaves nothing staged, as documented.
        s.inner.discard_staged();
        reset_report(out_report)?;
        if brain_text.is_null() || adapter_text.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "a text is NULL"));
        }
        if brain_len > isize::MAX as usize || adapter_len > isize::MAX as usize {
            return Err(fail(ZaiStatus::InvalidArgument, "text buffer too large"));
        }
        // SAFETY: non-null and valid for the given lengths by contract.
        let bt = unsafe { std::slice::from_raw_parts(brain_text, brain_len) };
        // SAFETY: as above.
        let at = unsafe { std::slice::from_raw_parts(adapter_text, adapter_len) };
        let bs = std::str::from_utf8(bt)
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "brain text is not valid UTF-8"))?;
        let as_ = std::str::from_utf8(at).map_err(|_| {
            fail(
                ZaiStatus::InvalidArgument,
                "adapter text is not valid UTF-8",
            )
        })?;
        let r = s.inner.stage_text(bs, as_);
        finish_stage(s, r, out_report)
    })
}

/// At a pulse boundary: make the staged pair live. `*out_flipped` (may be
/// NULL) is 1 if it flipped, 0 if nothing was staged. Allocates nothing;
/// decisions, legal lists and `ZaiLife` tables stay valid. Fetch the new
/// handles with `zai_slots_live` afterwards. (ABI 7)
///
/// # Safety
/// `slots` must be a live handle used by one thread; `out_flipped` NULL or
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_slots_flip(slots: *mut ZaiSlots, out_flipped: *mut u32) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let s = unsafe { slots.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "slots is NULL"))?;
        let flipped = s.inner.flip();
        if !out_flipped.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_flipped.write(u32::from(flipped)) };
        }
        Ok(())
    })
}

/// The live brain and adapter handles (pass them to `zai_thinker_think_*`)
/// and, if `out_generation` is not NULL, the number of flips so far. The
/// handles stay valid until the next `zai_slots_stage_*` call or
/// `zai_slots_destroy`; do not free them. (ABI 7)
///
/// # Safety
/// `slots` must be a live handle; `out_brain` and `out_adapter` valid for a
/// pointer write; `out_generation` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_slots_live(
    slots: *const ZaiSlots,
    out_brain: *mut *const ZaiBrain,
    out_adapter: *mut *const ZaiAdapter,
    out_generation: *mut u64,
) -> ZaiStatus {
    guard(|| {
        if out_brain.is_null() || out_adapter.is_null() {
            return Err(fail(
                ZaiStatus::NullPointer,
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
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "slots is NULL"))?;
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
/// first `zai_engine_tick` or `zai_plan_run` of play is not the first
/// dispatch of any pipeline (a driver may compile a pipeline there: on
/// Windows WARP the tiled matmul's first dispatch has taken tens of seconds).
/// Call it at load, after `zai_engine_create*`, before play. Blocks until the
/// GPU is done; creates no GPU buffers; not for the hot path. `out_report`
/// may be NULL. (ABI 7)
///
/// # Safety
/// `engine` must be a live handle used by one thread; `out_report` NULL or
/// valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_engine_warmup(
    engine: *mut ZaiEngine,
    out_report: *mut ZaiWarmupReport,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, out_report);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(ZaiStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(ZaiWarmupReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        let r = e.inner.warmup().map_err(map_err)?;
        if !out_report.is_null() {
            // SAFETY: as above.
            unsafe {
                out_report.write(ZaiWarmupReport {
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

/// Measure, on this machine, the batch size from which `zai_thinker_think_gpu`
/// (the same three ids) beats `thinker`'s CPU `zai_thinker_think_cpu`, and set it
/// as the thinker's GPU cutoff (`zai_thinker_gpu_cutoff_rows`). Call it at
/// load, after `zai_engine_warmup`, before play; it blocks.
///
/// Batch sizes 64, 128, ... doubling up to `max_rows`, the thinker's
/// `max_batch` and what the ring fits, at most 8 sizes; each timed `runs`
/// times per path (at least 3, odd) on generated rows with every verb legal,
/// median kept. The GPU time is one `zai_thinker_think_gpu` call (the layers
/// on the GPU: upload, dispatches, readback; the CPU decision on its logits),
/// with one style present: what the game pays for a GPU decision of a batch
/// of one style; a batch mixing k styles pays k passes. The cutoff is the
/// smallest measured size
/// from which the GPU stays faster at every larger measured size; if it never
/// is, the cutoff is `UINT32_MAX` and every batch stays on the CPU (the right
/// answer on a software adapter). Allocates host memory: load time only.
/// `out_report` may be NULL. (ABI 7)
///
/// # Safety
/// `engine`, `brain` and `thinker` must be live handles used by one thread;
/// `out_report` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_engine_measure_cutoff(
    engine: *mut ZaiEngine,
    brain: *const ZaiBrain,
    thinker: *mut ZaiThinker,
    max_rows: u32,
    runs: u32,
    out_report: *mut ZaiCutoffReport,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (engine, brain, thinker, max_rows, runs, out_report);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(ZaiStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(ZaiCutoffReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is the caller's contract.
        let e = unsafe { engine.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let t = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "thinker is NULL"))?;
        let r = e
            .inner
            .measure_cutoff(&b.inner, &mut t.inner, max_rows, runs)
            .map_err(map_err)?;
        if !out_report.is_null() {
            // SAFETY: as above; same `#[repr(C)]` layout.
            unsafe {
                out_report
                    .cast::<zephyr_ai_core::gpu::CutoffReport>()
                    .write(r)
            };
        }
        Ok(())
    });
}

/// The GPU profile that returns the same three ids (ABI 8): prepare `brain`'s
/// layers as a GPU plan for batches of up to `rows` rows (`1..=` what the ring
/// fits, see `zai_brain_max_batch`), with the staging buffers. Load time.
/// Then `zai_thinker_think_gpu` runs the layers on the GPU and everything that
/// decides (adapter, masks, switch cost, target terms, softmax, supervisor,
/// the verb/target/waypoint pick, the trace) on the CPU with the CPU thinker's
/// own code, so the three ids are `zai_thinker_think_cpu`'s except where two
/// verbs tie within the GPU's floating-point noise. One GPU pass per style
/// present in the batch. Use it from `zai_thinker_gpu_cutoff_rows` up, after
/// `zai_engine_measure_cutoff` measured this very path.
///
/// # Safety
/// `engine` and `brain` live; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_gpu_thinker_create(
    engine: *const ZaiEngine,
    brain: *const ZaiBrain,
    rows: u32,
    out: *mut *mut ZaiGpuThinker,
) -> ZaiStatus {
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
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let e = unsafe { engine.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "engine is NULL"))?;
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let inner =
            zephyr_ai_core::gpu::GpuThinker::new(&e.inner, &b.inner, rows).map_err(map_err)?;
        let h = Box::into_raw(Box::new(ZaiGpuThinker { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    });
}

/// Destroy a GPU thinker. NULL is a no-op. (ABI 8)
///
/// # Safety
/// `gpu_thinker` must be NULL or a live handle from `zai_gpu_thinker_create`.
#[no_mangle]
pub unsafe extern "C" fn zai_gpu_thinker_destroy(gpu_thinker: *mut ZaiGpuThinker) {
    if gpu_thinker.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: from Box::into_raw; released once by contract.
        drop(unsafe { Box::from_raw(gpu_thinker) });
    }));
}

/// Rows a GPU thinker was prepared for, and the GPU passes its last call
/// made (one per style present). Either output may be NULL. (ABI 8)
///
/// # Safety
/// `gpu_thinker` live; non-NULL outputs valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_gpu_thinker_state(
    gpu_thinker: *const ZaiGpuThinker,
    out_rows: *mut u32,
    out_passes: *mut u32,
) -> ZaiStatus {
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (gpu_thinker, out_rows, out_passes);
        return not_built_gpu();
    }
    #[cfg(feature = "gpu")]
    return guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let g = unsafe { gpu_thinker.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "gpu_thinker is NULL"))?;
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

/// `zai_thinker_think_cpu` with the brain's layers on the GPU (ABI 8): same
/// arguments plus the engine and a `zai_gpu_thinker_create`d plan of at least
/// `batch_rows` rows; same report (`used_gpu = 1`, `measured_cpu_ns` the whole
/// call, GPU wait included), same traces, and the same three ids as the CPU
/// thinker except where two verbs tie within GPU floating-point noise. Blocks
/// for the GPU (one synchronous pass per style present); its own code
/// allocates nothing, wgpu's submission bookkeeping is what a plan run costs.
///
/// # Safety
/// As `zai_thinker_think_cpu`; `engine` and `gpu_thinker` live handles used
/// by one thread.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zai_thinker_think_gpu(
    thinker: *mut ZaiThinker,
    brain: *const ZaiBrain,
    engine: *mut ZaiEngine,
    gpu_thinker: *mut ZaiGpuThinker,
    state_version: u64,
    adapter: *const ZaiAdapter,
    raw_or_features: ZaiTensorView,
    row_stride: usize,
    candidates: *const ZaiNpcCandidates,
    batch_rows: u32,
    out_decisions: *mut ZaiDecision,
    out_traces: *mut ZaiTraceEntry,
    max_traces_out: usize,
    out_report: *mut ZaiThinkReport,
) -> ZaiStatus {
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
/// `zai_thinker_think_budget`: the round-robin position (starting at NPC 0)
/// and the adaptive row cap. There is no population cap: the population is
/// whatever the game sized its arrays for. (ABI 7)
///
/// # Safety
/// `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_create(population: u32, out: *mut *mut ZaiCrowd) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let c = CrowdCursor::new(population).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiCrowd { inner: c }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Create a crowd cursor in priority mode (ABI 8): each frame decides the
/// NPCs with the highest `priority + starvation_boost * frames_since_think`
/// instead of walking round-robin. At most `max_rows` NPCs per frame
/// (`1..`), gathered into a scratch of `max_rows` rows of `row_stride` raw
/// floats (the stride `zai_thinker_think_budget` will be given; the brain's
/// feature count when no adapter is used). Every priority starts at 0, the
/// boost at 1.0 per frame. The age term guarantees that the same near NPCs
/// cannot eat every frame: an NPC waiting is reached within a bounded number
/// of frames (about `(highest priority - its own) / boost`, while priorities
/// stay within ~2^24 boost units of each other). Same priorities, same ages,
/// same rows: fixed-rows mode stays repeatable. `zai_thinker_think_budget`
/// and `zai_remote_think_budget` take it unchanged; the report's `first_row`
/// is `UINT32_MAX`, and the frame is applied with `zai_budget_apply_rows` and
/// `zai_crowd_decided_rows`. Allocates here only.
///
/// # Safety
/// `out` must be valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_create_prioritized(
    population: u32,
    max_rows: u32,
    row_stride: usize,
    out: *mut *mut ZaiCrowd,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let c = CrowdCursor::with_priority(population, max_rows, row_stride).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiCrowd { inner: c }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Set one NPC's priority (any finite number, the game's units: camera,
/// combat, quest ...). Priority mode only. Allocates nothing. (ABI 8)
///
/// # Safety
/// `crowd` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_set_priority(
    crowd: *mut ZaiCrowd,
    row: u32,
    priority: f32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "crowd is NULL"))?;
        c.inner.set_priority(row, priority).map_err(map_err)
    })
}

/// Set every NPC's priority from `priorities` (`population` floats). A
/// non-finite value refuses the whole call. Allocates nothing. (ABI 8)
///
/// # Safety
/// `crowd` live; `priorities` valid for its `len` reads.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_set_priorities(
    crowd: *mut ZaiCrowd,
    priorities: ZaiTensorView,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "crowd is NULL"))?;
        let one = [priorities];
        // SAFETY: valid 1-element stack array; caller contract on the view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        c.inner.set_priorities(ins[0]).map_err(map_err)
    })
}

/// Priority units added per frame an NPC waits (finite, `>= 0`; default 1.0).
/// `0` turns starvation protection off: pure priority order. (ABI 8)
///
/// # Safety
/// `crowd` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_set_starvation_boost(
    crowd: *mut ZaiCrowd,
    boost_per_frame: f32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "crowd is NULL"))?;
        c.inner
            .set_starvation_boost(boost_per_frame)
            .map_err(map_err)
    })
}

/// One NPC's priority and frames since it was last decided (both 0 outside
/// priority mode or out of range). Either output may be NULL. (ABI 8)
///
/// # Safety
/// `crowd` live; non-NULL outputs valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_priority_state(
    crowd: *const ZaiCrowd,
    row: u32,
    out_priority: *mut f32,
    out_frames_since_think: *mut u32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "crowd is NULL"))?;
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
/// mode or before the first frame). Feed them to `zai_budget_apply_rows`.
/// (ABI 8)
///
/// # Safety
/// `crowd` live; `out_rows` and `out_count` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_decided_rows(
    crowd: *const ZaiCrowd,
    out_rows: *mut *const u32,
    out_count: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if out_rows.is_null() || out_count.is_null() {
            return Err(fail(
                ZaiStatus::NullPointer,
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
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "crowd is NULL"))?;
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

/// Destroy a crowd cursor. NULL is a no-op. (ABI 7)
///
/// # Safety
/// `crowd` must be NULL or a live handle from `zai_crowd_create`.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_destroy(crowd: *mut ZaiCrowd) {
    if crowd.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(crowd) });
    }));
}

/// `rows = 0` (the default): budgeted frames. `rows > 0`: every frame decides
/// exactly `min(rows, population)` NPCs round-robin and ignores time, so a
/// strategy game's daily pulse is repeatable. (ABI 7)
///
/// # Safety
/// `crowd` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_set_fixed_rows(crowd: *mut ZaiCrowd, rows: u32) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "crowd is NULL"))?;
        c.inner.set_fixed_rows(rows);
        Ok(())
    })
}

/// Start the next frame at NPC `row` (wraps), for example after the game
/// reordered its NPC arrays. (ABI 7)
///
/// # Safety
/// `crowd` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_seek(crowd: *mut ZaiCrowd, row: u32) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "crowd is NULL"))?;
        c.inner.seek(row);
        Ok(())
    })
}

/// The cursor's state: NPC the next frame starts at, the row cap the next
/// budgeted frame plans with, the smoothed measured nanoseconds per row
/// (`0` before the first frame), and budgeted frames that overran. Any output
/// may be NULL. (ABI 7)
///
/// # Safety
/// `crowd` must be a live handle; each non-NULL output valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_crowd_state(
    crowd: *const ZaiCrowd,
    out_next_row: *mut u32,
    out_row_cap: *mut u32,
    out_ns_per_row: *mut f64,
    out_overruns: *mut u64,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let c = unsafe { crowd.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "crowd is NULL"))?;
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

/// Decide as many of the crowd's NPCs as fit in `budget_ns`, starting where
/// the last frame stopped, and return (build-order step 6). `raw_or_features`,
/// `candidates` and `decisions` hold the whole population (`population` rows,
/// laid out as for `zai_thinker_think_cpu`); `decisions` is in/out, and NPCs
/// not reached this frame keep their entry. The walk wraps at the end of the
/// population. A frame always decides at least one NPC, splits its rows into
/// calls of at most the thinker's `max_batch` (so worker threads apply), and
/// stops before a call the measured rate says would not fit. A frame that
/// overruns shrinks the next frame's row cap; one that finishes its rows early
/// raises it. The traces of the frame's rows (first `max_trace`, row order from
/// `out_report->first_row`) go to `out_traces`; `out_report->trace_count` is
/// how many were written there (at most `max_traces_out`).
///
/// With `zai_crowd_set_fixed_rows` the frame ignores time (`budget_ns` may be
/// `0`) and decides exactly that many NPCs. A budgeted cursor needs
/// `budget_ns > 0` (`ZAI_STATUS_SHAPE_MISMATCH` otherwise). Several brains
/// share one frame budget by subtracting each report's `spent_ns` before the
/// next brain's call. Allocates nothing. (ABI 7)
///
/// # Safety
/// `thinker`, `brain` and `crowd` must be live handles; `adapter` NULL or a
/// live handle; `raw_or_features` valid for its `len` float reads;
/// `candidates` valid for `population` reads; `decisions` valid for
/// `population` reads and writes; `out_traces` NULL (when `max_traces_out ==
/// 0`) or valid for `max_traces_out` writes; `out_report` NULL or valid for a
/// write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zai_thinker_think_budget(
    thinker: *mut ZaiThinker,
    brain: *const ZaiBrain,
    crowd: *mut ZaiCrowd,
    budget_ns: u64,
    state_version: u64,
    adapter: *const ZaiAdapter,
    raw_or_features: ZaiTensorView,
    row_stride: usize,
    candidates: *const ZaiNpcCandidates,
    decisions: *mut ZaiDecision,
    out_traces: *mut ZaiTraceEntry,
    max_traces_out: usize,
    out_report: *mut ZaiBudgetReport,
) -> ZaiStatus {
    guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(ZaiStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(ZaiBudgetReport::default()) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let th = unsafe { thinker.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "thinker is NULL"))?;
        let br = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let cr = unsafe { crowd.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "crowd is NULL"))?;
        let ad = if adapter.is_null() {
            None
        } else {
            // SAFETY: non-null and live by contract.
            Some(&unsafe { &*adapter }.inner)
        };
        if candidates.is_null() || decisions.is_null() {
            return Err(fail(
                ZaiStatus::NullPointer,
                "candidates or decisions is NULL",
            ));
        }
        if !candidates.is_aligned() || !decisions.is_aligned() {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "candidates or decisions is misaligned",
            ));
        }
        if max_traces_out > 0 {
            if out_traces.is_null() {
                return Err(fail(ZaiStatus::NullPointer, "out_traces is NULL"));
            }
            if !out_traces.is_aligned() {
                return Err(fail(ZaiStatus::InvalidArgument, "out_traces is misaligned"));
            }
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = cr.inner.population() as usize;
        let cand_range = byte_range(
            candidates as usize,
            n * (std::mem::size_of::<ZaiNpcCandidates>() / 4),
        )?;
        let dec_range = byte_range(
            decisions as usize,
            n * (std::mem::size_of::<ZaiDecision>() / 4),
        )?;
        let raw_range = byte_range(ins[0].as_ptr() as usize, ins[0].len())?;
        if overlaps(cand_range, dec_range) || overlaps(raw_range, dec_range) {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "decisions overlaps candidates or raw_or_features",
            ));
        }
        if max_traces_out > 0 {
            let trace_range = byte_range(
                out_traces as usize,
                max_traces_out
                    .checked_mul(std::mem::size_of::<ZaiTraceEntry>() / 4)
                    .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "max_traces_out overflow"))?,
            )?;
            if overlaps(dec_range, trace_range) || overlaps(cand_range, trace_range) {
                return Err(fail(
                    ZaiStatus::InvalidArgument,
                    "out_traces overlaps decisions or candidates",
                ));
            }
        }
        // SAFETY: non-null, aligned, non-overlapping, valid for `n` elements by
        // contract; the C and core structs share their `#[repr(C)]` layout.
        let cands: &[NpcCandidates] =
            unsafe { std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), n) };
        let decs: &mut [Decision] =
            unsafe { std::slice::from_raw_parts_mut(decisions.cast::<Decision>(), n) };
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
                    traces.as_ptr().cast::<ZaiTraceEntry>(),
                    out_traces,
                    n_copy,
                );
            }
        }
        if !out_report.is_null() {
            // As `zai_thinker_think_cpu`: the count of traces written to `out_traces`.
            let rep = zephyr_ai_core::BudgetReport {
                trace_count: n_copy as u32,
                ..rep
            };
            // SAFETY: non-null, aligned and writable by contract; same `#[repr(C)]` layout.
            unsafe { out_report.cast::<zephyr_ai_core::BudgetReport>().write(rep) };
        }
        Ok(())
    })
}

/// Copy the NPCs a budgeted frame decided (`report->first_row`, wrapping, for
/// `report->rows_decided` rows) from `fresh` into `live` (both `rows` long,
/// the population), only while the game is still at `report->state_version`;
/// the other NPCs' entries in `live` are untouched. Returns
/// `ZAI_STATUS_STALE_STATE` and copies nothing when the versions differ, and
/// `ZAI_STATUS_SHAPE_MISMATCH` for a report that does not fit `rows`. (ABI 7)
///
/// # Safety
/// `report` valid for a read; `fresh` and `live` valid for `rows` reads /
/// writes and not overlapping.
#[no_mangle]
pub unsafe extern "C" fn zai_budget_apply(
    report: *const ZaiBudgetReport,
    current_state_version: u64,
    fresh: *const ZaiDecision,
    live: *mut ZaiDecision,
    rows: u32,
) -> ZaiStatus {
    guard(|| {
        if report.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "report is NULL"));
        }
        if !report.is_aligned() {
            return Err(fail(ZaiStatus::InvalidArgument, "report is misaligned"));
        }
        if fresh.is_null() || live.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "fresh or live is NULL"));
        }
        if !fresh.is_aligned() || !live.is_aligned() {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "decision buffer is misaligned",
            ));
        }
        let n = rows as usize;
        let words = n * (std::mem::size_of::<ZaiDecision>() / 4);
        if overlaps(
            byte_range(fresh as usize, words)?,
            byte_range(live as usize, words)?,
        ) {
            return Err(fail(ZaiStatus::InvalidArgument, "fresh overlaps live"));
        }
        // SAFETY: non-null, aligned and readable by contract; `ZaiBudgetReport`
        // and `BudgetReport` share their `#[repr(C)]` layout.
        let core_rep: zephyr_ai_core::BudgetReport =
            unsafe { ptr::read(report.cast::<zephyr_ai_core::BudgetReport>()) };
        // SAFETY: non-null, aligned, non-overlapping and valid for `n` elements by contract.
        let f = unsafe { std::slice::from_raw_parts(fresh.cast::<Decision>(), n) };
        let l = unsafe { std::slice::from_raw_parts_mut(live.cast::<Decision>(), n) };
        zephyr_ai_core::apply_budget(&core_rep, current_state_version, f, l).map_err(map_err)
    })
}

/// `zai_budget_apply` for a priority frame: copy the NPCs in `decided_rows`
/// (`row_count` of them, from `zai_crowd_decided_rows`; must equal
/// `report->rows_decided`) from `fresh` into `live` (both `rows` long, the
/// population), only while the game is still at `report->state_version`. A
/// row out of range refuses the whole call before anything is copied. (ABI 8)
///
/// # Safety
/// `report` valid for a read; `decided_rows` valid for `row_count` reads;
/// `fresh` and `live` valid for `rows` reads / writes and not overlapping.
#[no_mangle]
pub unsafe extern "C" fn zai_budget_apply_rows(
    report: *const ZaiBudgetReport,
    current_state_version: u64,
    decided_rows: *const u32,
    row_count: u32,
    fresh: *const ZaiDecision,
    live: *mut ZaiDecision,
    rows: u32,
) -> ZaiStatus {
    guard(|| {
        if report.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "report is NULL"));
        }
        if !report.is_aligned() {
            return Err(fail(ZaiStatus::InvalidArgument, "report is misaligned"));
        }
        if fresh.is_null() || live.is_null() || decided_rows.is_null() {
            return Err(fail(
                ZaiStatus::NullPointer,
                "fresh, live or decided_rows is NULL",
            ));
        }
        if !fresh.is_aligned() || !live.is_aligned() || !decided_rows.is_aligned() {
            return Err(fail(ZaiStatus::InvalidArgument, "a buffer is misaligned"));
        }
        let n = rows as usize;
        let words = n * (std::mem::size_of::<ZaiDecision>() / 4);
        let live_r = byte_range(live as usize, words)?;
        if overlaps(byte_range(fresh as usize, words)?, live_r)
            || overlaps(
                byte_range(decided_rows as usize, row_count as usize)?,
                live_r,
            )
        {
            return Err(fail(ZaiStatus::InvalidArgument, "an input overlaps live"));
        }
        // SAFETY: non-null, aligned and readable by contract; `ZaiBudgetReport`
        // and `BudgetReport` share their `#[repr(C)]` layout.
        let core_rep: zephyr_ai_core::BudgetReport =
            unsafe { ptr::read(report.cast::<zephyr_ai_core::BudgetReport>()) };
        // SAFETY: non-null, aligned, non-overlapping and valid by contract.
        let dr = unsafe { std::slice::from_raw_parts(decided_rows, row_count as usize) };
        let f = unsafe { std::slice::from_raw_parts(fresh.cast::<Decision>(), n) };
        let l = unsafe { std::slice::from_raw_parts_mut(live.cast::<Decision>(), n) };
        zephyr_ai_core::apply_budget_rows(&core_rep, current_state_version, dr, f, l)
            .map_err(map_err)
    })
}

/// Several brains share one tick budget; the split is data (ABI 8). One
/// weight per brain (`count` of them, `1..=64`, each finite and `> 0`);
/// combat brains get a larger weight than ambient ones. Each frame:
/// `zai_shares_begin(frame_ns)`, then for every brain in index order
/// `zai_shares_slice` (its nanoseconds: its share of what is left, so time an
/// early brain did not use flows to the later ones and an overrun shrinks
/// their slices, not the frame), the brain's `zai_thinker_think_budget` with
/// that slice, and `zai_shares_spent` with the report's `spent_ns`. A slice of
/// `0` means the frame is used up: skip that brain (or run it with fixed
/// rows). Allocates here only.
///
/// # Safety
/// `weights` valid for `count` reads; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_shares_create(
    weights: *const f32,
    count: u32,
    out: *mut *mut ZaiShares,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if weights.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "weights is NULL"));
        }
        if !weights.is_aligned() {
            return Err(fail(ZaiStatus::InvalidArgument, "weights is misaligned"));
        }
        if count as usize > zephyr_ai_core::MAX_SHARE_BRAINS {
            return Err(fail(ZaiStatus::ShapeMismatch, "count exceeds 64 brains"));
        }
        // SAFETY: non-null, aligned and valid for `count` reads by contract.
        let w = unsafe { std::slice::from_raw_parts(weights, count as usize) };
        let inner = BudgetShares::new(w).map_err(map_err)?;
        let h = Box::into_raw(Box::new(ZaiShares { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// `zai_shares_create` from a text table: one `name weight` per line (`#`
/// comments, blank lines), for example `"combat 3\nambient 1"`. Look a brain
/// up with `zai_shares_id`. A bad line is a plain, line-numbered error. (ABI 8)
///
/// # Safety
/// `text` valid for `text_len` bytes; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_shares_load_text(
    text: *const c_char,
    text_len: usize,
    out: *mut *mut ZaiShares,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        if text.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "text is NULL"));
        }
        if text_len > isize::MAX as usize {
            return Err(fail(ZaiStatus::InvalidArgument, "text_len too large"));
        }
        // SAFETY: valid for `text_len` bytes by contract.
        let bytes = unsafe { std::slice::from_raw_parts(text.cast::<u8>(), text_len) };
        let txt = std::str::from_utf8(bytes)
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "shares text is not UTF-8"))?;
        let inner = BudgetShares::from_text(txt).map_err(map_err)?;
        let h = Box::into_raw(Box::new(ZaiShares { inner }));
        // SAFETY: as above.
        unsafe { out.write(h) };
        Ok(())
    })
}

/// Destroy a share table. NULL is a no-op. (ABI 8)
///
/// # Safety
/// `shares` must be NULL or a live handle from `zai_shares_create` /
/// `zai_shares_load_text`.
#[no_mangle]
pub unsafe extern "C" fn zai_shares_destroy(shares: *mut ZaiShares) {
    if shares.is_null() {
        return;
    }
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: from Box::into_raw; released once by contract.
        drop(unsafe { Box::from_raw(shares) });
    }));
}

/// Index of the brain named `name` (NUL-terminated) in a table from
/// `zai_shares_load_text`; `ZAI_STATUS_INVALID_ARGUMENT` if absent. (ABI 8)
///
/// # Safety
/// `shares` live; `name` NUL-terminated; `out_id` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_shares_id(
    shares: *const ZaiShares,
    name: *const c_char,
    out_id: *mut u32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "shares is NULL"))?;
        if name.is_null() || out_id.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "name or out_id is NULL"));
        }
        // SAFETY: NUL-terminated by contract.
        let n = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "name is not UTF-8"))?;
        let id = s
            .inner
            .id(n)
            .ok_or_else(|| fail(ZaiStatus::InvalidArgument, "no brain of that name"))?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_id, id as u32) }
    })
}

/// Start a frame of `budget_ns` (`> 0`). (ABI 8)
///
/// # Safety
/// `shares` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_shares_begin(shares: *mut ZaiShares, budget_ns: u64) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "shares is NULL"))?;
        s.inner.begin(budget_ns).map_err(map_err)
    })
}

/// Nanoseconds for brain `brain` this frame (brains ask in index order, one
/// per frame); `0` = sit this frame out. (ABI 8)
///
/// # Safety
/// `shares` live; `out_ns` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_shares_slice(
    shares: *const ZaiShares,
    brain: u32,
    out_ns: *mut u64,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "shares is NULL"))?;
        if out_ns.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_ns is NULL"));
        }
        let ns = s.inner.slice(brain as usize).map_err(map_err)?;
        // SAFETY: non-null checked; valid by contract.
        unsafe { write_out(out_ns, ns) }
    })
}

/// Record what brain `brain` spent (the budget report's `spent_ns`); it must
/// be the brain whose slice was just taken. `*out_overrun` (may be NULL) is 1
/// if the frame is now over budget. (ABI 8)
///
/// # Safety
/// `shares` live; `out_overrun` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_shares_spent(
    shares: *mut ZaiShares,
    brain: u32,
    spent_ns: u64,
    out_overrun: *mut u32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "shares is NULL"))?;
        let over = s.inner.spent(brain as usize, spent_ns).map_err(map_err)?;
        if !out_overrun.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { write_out(out_overrun, u32::from(over))? };
        }
        Ok(())
    })
}

/// Where the current frame stands. (ABI 8)
///
/// # Safety
/// `shares` live; `out` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_shares_report(
    shares: *const ZaiShares,
    out: *mut ZaiSharesReport,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { shares.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "shares is NULL"))?;
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        if !out.is_aligned() {
            return Err(fail(ZaiStatus::InvalidArgument, "out is misaligned"));
        }
        let r = s.inner.report();
        // SAFETY: non-null, aligned and writable by contract; same `#[repr(C)]`
        // layout (const-asserted above).
        unsafe { out.cast::<zephyr_ai_core::SharesReport>().write(r) };
        Ok(())
    })
}

/// Create a squad table for `population` NPCs (at least 1), nobody following
/// anyone. A follower copies its leader's decision and takes no row of
/// thinking, on the CPU or the GPU: the visible crowd can be larger than the
/// think list. Sized here; never grows. (ABI 7)
///
/// # Safety
/// `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_squads_create(population: u32, out: *mut *mut ZaiSquads) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        let s = Squads::new(population).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiSquads { inner: s }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Destroy a squad table. NULL is a no-op. (ABI 7)
///
/// # Safety
/// `squads` must be NULL or a live handle from `zai_squads_create`.
#[no_mangle]
pub unsafe extern "C" fn zai_squads_destroy(squads: *mut ZaiSquads) {
    if squads.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(squads) });
    }));
}

/// Make NPC `follower` copy NPC `leader` from the next `zai_squads_apply` on.
/// `ZAI_STATUS_INVALID_ARGUMENT` when an index is out of range, the two are the
/// same NPC, `leader` is itself a follower, or `follower` leads someone (no
/// chains: a follower copies a thought decision, never another copy). (ABI 7)
///
/// # Safety
/// `squads` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_squads_set_leader(
    squads: *mut ZaiSquads,
    follower: u32,
    leader: u32,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { squads.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "squads is NULL"))?;
        s.inner.set_leader(follower, leader).map_err(map_err)
    })
}

/// NPC `npc` thinks for itself again (a no-op for a non-follower). (ABI 7)
///
/// # Safety
/// `squads` must be a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_squads_clear(squads: *mut ZaiSquads, npc: u32) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { squads.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "squads is NULL"))?;
        s.inner.clear(npc).map_err(map_err)
    })
}

/// The leader `npc` follows, or `ZAI_NO_ID` (also for a NULL handle or an
/// index out of range). A follower is a row the think list can skip. (ABI 7)
///
/// # Safety
/// `squads` must be NULL or a live handle.
#[no_mangle]
pub unsafe extern "C" fn zai_squads_leader_of(squads: *const ZaiSquads, npc: u32) -> u32 {
    // SAFETY: NULL checked; liveness is caller contract.
    unsafe { squads.as_ref() }.map_or(ZAI_NO_ID, |s| s.inner.leader_of(npc))
}

/// Copy each leader's decision onto its followers. `candidates` and
/// `decisions` hold the whole population (`population` rows). Call it after
/// the leaders' decisions for this pulse are in `decisions` (after
/// `zai_thinker_think_cpu`, `zai_thinker_think_budget` or the GPU readback).
/// A follower whose legal list lacks the leader's action keeps its last
/// decision, with `verb_id` re-indexed into its own list: a verb the game did
/// not send a follower never comes back from it. Allocates nothing.
/// `out_report` may be NULL. (ABI 7)
///
/// # Safety
/// `squads` must be a live handle; `candidates` valid for `population` reads;
/// `decisions` valid for `population` reads and writes, not overlapping
/// `candidates`; `out_report` NULL or valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_squads_apply(
    squads: *const ZaiSquads,
    candidates: *const ZaiNpcCandidates,
    decisions: *mut ZaiDecision,
    out_report: *mut ZaiFollowReport,
) -> ZaiStatus {
    guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(ZaiStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(ZaiFollowReport::default()) };
        }
        // SAFETY: NULL rejected; liveness is caller contract.
        let s = unsafe { squads.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "squads is NULL"))?;
        if candidates.is_null() || decisions.is_null() {
            return Err(fail(
                ZaiStatus::NullPointer,
                "candidates or decisions is NULL",
            ));
        }
        if !candidates.is_aligned() || !decisions.is_aligned() {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "candidates or decisions is misaligned",
            ));
        }
        let n = s.inner.population() as usize;
        let cand_range = byte_range(
            candidates as usize,
            n * (std::mem::size_of::<ZaiNpcCandidates>() / 4),
        )?;
        let dec_range = byte_range(
            decisions as usize,
            n * (std::mem::size_of::<ZaiDecision>() / 4),
        )?;
        if overlaps(cand_range, dec_range) {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "decisions overlaps candidates",
            ));
        }
        // SAFETY: non-null, aligned, non-overlapping, valid for `n` elements by
        // contract; the C and core structs share their `#[repr(C)]` layout.
        let cands: &[NpcCandidates] =
            unsafe { std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), n) };
        let decs: &mut [Decision] =
            unsafe { std::slice::from_raw_parts_mut(decisions.cast::<Decision>(), n) };
        let rep = s.inner.apply(cands, decs).map_err(map_err)?;
        if !out_report.is_null() {
            // SAFETY: as above; same `#[repr(C)]` layout.
            unsafe { out_report.cast::<zephyr_ai_core::FollowReport>().write(rep) };
        }
        Ok(())
    })
}

/// Create a replay log for `brain` + `adapter` (build-order step 8): a ring
/// of `capacity_bytes` (at most 1 GiB) that must fit one record of
/// `max_rows` rows. Recording copies plain data and allocates nothing; when
/// the ring is full the oldest records go, so the log holds the latest calls.
/// The log is bound to this pair: after a hot-swap, write it and create a
/// new one. (ABI 8)
///
/// # Safety
/// `brain` and `adapter` must be live handles; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_replay_create(
    brain: *const ZaiBrain,
    adapter: *const ZaiAdapter,
    capacity_bytes: usize,
    max_rows: u32,
    out: *mut *mut ZaiReplay,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let a = unsafe { adapter.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "adapter is NULL"))?;
        let log = ReplayLog::new(&b.inner, &a.inner, capacity_bytes, max_rows).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiReplay { inner: log }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Destroy a replay log. NULL is a no-op. (ABI 8)
///
/// # Safety
/// `replay` must be NULL or a live handle from `zai_replay_create`.
#[no_mangle]
pub unsafe extern "C" fn zai_replay_destroy(replay: *mut ZaiReplay) {
    if replay.is_null() {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        // SAFETY: pointer came from Box::into_raw; ownership returned once.
        drop(unsafe { Box::from_raw(replay) });
    }));
}

/// Record one `zai_thinker_think_cpu` call: the arguments it was given
/// (`state_version`, `raw_or_features` with `row_stride` floats per row,
/// `candidates`, and `before`, the decisions it started from) and what it
/// returned (`after`, `report`); all row arrays are `batch_rows` long. Drops
/// the oldest records to make room; a call larger than the whole ring is
/// refused with `ZAI_STATUS_CAPACITY_EXCEEDED`. Allocates nothing. (ABI 8)
///
/// # Safety
/// `replay` must be a live handle; `raw_or_features` valid for its `len`
/// reads; `candidates`, `before` and `after` valid for `batch_rows` reads;
/// `report` valid for a read.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zai_replay_record(
    replay: *mut ZaiReplay,
    state_version: u64,
    raw_or_features: ZaiTensorView,
    row_stride: usize,
    candidates: *const ZaiNpcCandidates,
    batch_rows: u32,
    before: *const ZaiDecision,
    after: *const ZaiDecision,
    report: *const ZaiThinkReport,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let r = unsafe { replay.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "replay is NULL"))?;
        if candidates.is_null() || before.is_null() || after.is_null() || report.is_null() {
            return Err(fail(
                ZaiStatus::NullPointer,
                "candidates, before, after or report is NULL",
            ));
        }
        if !candidates.is_aligned()
            || !before.is_aligned()
            || !after.is_aligned()
            || !report.is_aligned()
        {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "a row array is misaligned",
            ));
        }
        if batch_rows == 0 {
            return Err(fail(ZaiStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = batch_rows as usize;
        // SAFETY: non-null, aligned, valid for `n` reads by contract; the C and
        // core structs share their `#[repr(C)]` layout.
        let (cands, bef, aft, rep) = unsafe {
            (
                std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), n),
                std::slice::from_raw_parts(before.cast::<Decision>(), n),
                std::slice::from_raw_parts(after.cast::<Decision>(), n),
                ptr::read(report.cast::<zephyr_ai_core::ThinkReport>()),
            )
        };
        r.inner
            .record(state_version, ins[0], row_stride, cands, bef, aft, &rep)
            .map_err(map_err)
    })
}

/// Records held, and records dropped because the ring was full. Either
/// output may be NULL. (ABI 8)
///
/// # Safety
/// `replay` must be a live handle; each non-NULL output valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_replay_state(
    replay: *const ZaiReplay,
    out_records: *mut u64,
    out_dropped: *mut u64,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let r = unsafe { replay.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "replay is NULL"))?;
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
/// adapter and the recorded calls, oldest first. Call it off the pulse (it
/// allocates the file image). This file is the bug report: `zai_replay_check_file`
/// re-decides it anywhere. (ABI 8)
///
/// # Safety
/// `replay` must be a live handle; `path` a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn zai_replay_write(
    replay: *const ZaiReplay,
    path: *const c_char,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let r = unsafe { replay.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "replay is NULL"))?;
        if path.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "path is not valid UTF-8"))?;
        r.inner.write(Path::new(s)).map_err(map_err)
    })
}

/// Open a replay file, re-decide every record with the brain and adapter it
/// carries on the deterministic CPU thinker, and compare bit for bit
/// (decisions; the report's counts and `state_version`). The first mismatch
/// is named in `*out_report`. A file that cannot be read or decoded returns
/// `ZAI_STATUS_INVALID_ARGUMENT` with a plain message. (ABI 8)
///
/// # Safety
/// `path` a valid NUL-terminated string; `out_report` valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_replay_check_file(
    path: *const c_char,
    out_report: *mut ZaiReplayReport,
) -> ZaiStatus {
    guard(|| {
        if out_report.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out_report is NULL"));
        }
        if !out_report.is_aligned() {
            return Err(fail(ZaiStatus::InvalidArgument, "out_report is misaligned"));
        }
        // SAFETY: non-null, aligned and writable by contract.
        unsafe { out_report.write(ZaiReplayReport::default()) };
        if path.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "path is not valid UTF-8"))?;
        let rep = zephyr_ai_core::replay_file(Path::new(s)).map_err(map_err)?;
        // SAFETY: as above; same `#[repr(C)]` layout.
        unsafe { out_report.cast::<zephyr_ai_core::ReplayReport>().write(rep) };
        Ok(())
    })
}

/// Create a training log for `brain` (build-order step 8, on request): a ring
/// of `capacity_bytes` (at most 1 GiB) of decided rows with their rewards.
/// Recording allocates nothing; when the ring is full the oldest rows go.
/// Learning never happens here: `zai_train_write` saves the log, the offline
/// `zai_train_file` turns it into a new brain file, and that file goes in
/// only through `zai_slots_stage_*`, which replays a held-out batch first.
/// (ABI 8)
///
/// # Safety
/// `brain` must be a live handle; `out` valid for a pointer write.
#[no_mangle]
pub unsafe extern "C" fn zai_train_create(
    brain: *const ZaiBrain,
    capacity_bytes: usize,
    out: *mut *mut ZaiTrain,
) -> ZaiStatus {
    guard(|| {
        if out.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "out is NULL"));
        }
        // SAFETY: non-null and writable by contract.
        unsafe { out.write(ptr::null_mut()) };
        // SAFETY: NULL rejected; liveness is caller contract.
        let b = unsafe { brain.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "brain is NULL"))?;
        let log = TrainLog::new(&b.inner, capacity_bytes).map_err(map_err)?;
        let handle = Box::into_raw(Box::new(ZaiTrain { inner: log }));
        // SAFETY: as above.
        unsafe { out.write(handle) };
        Ok(())
    })
}

/// Destroy a training log. NULL is a no-op. (ABI 8)
///
/// # Safety
/// `train` must be NULL or a live handle from `zai_train_create`.
#[no_mangle]
pub unsafe extern "C" fn zai_train_destroy(train: *mut ZaiTrain) {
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
/// nothing. (ABI 8)
///
/// # Safety
/// `train` must be a live handle; `adapter` NULL or live; `raw_or_features`
/// valid for its `len` reads; the row arrays valid for `batch_rows` reads;
/// `out_recorded` NULL or valid for a write.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn zai_train_record(
    train: *mut ZaiTrain,
    state_version: u64,
    adapter: *const ZaiAdapter,
    raw_or_features: ZaiTensorView,
    row_stride: usize,
    candidates: *const ZaiNpcCandidates,
    batch_rows: u32,
    decisions: *const ZaiDecision,
    rewards: *const f32,
    out_recorded: *mut u32,
) -> ZaiStatus {
    guard(|| {
        if !out_recorded.is_null() {
            // SAFETY: non-null and writable by contract.
            unsafe { out_recorded.write(0) };
        }
        // SAFETY: NULL rejected; liveness/exclusivity is caller contract.
        let t = unsafe { train.as_mut() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "train is NULL"))?;
        let ad = if adapter.is_null() {
            None
        } else {
            // SAFETY: non-null and live by contract.
            Some(&unsafe { &*adapter }.inner)
        };
        if candidates.is_null() || decisions.is_null() || rewards.is_null() {
            return Err(fail(
                ZaiStatus::NullPointer,
                "candidates, decisions or rewards is NULL",
            ));
        }
        if !candidates.is_aligned() || !decisions.is_aligned() || !rewards.is_aligned() {
            return Err(fail(
                ZaiStatus::InvalidArgument,
                "a row array is misaligned",
            ));
        }
        if batch_rows == 0 {
            return Err(fail(ZaiStatus::ShapeMismatch, "batch_rows must be >= 1"));
        }
        let one = [raw_or_features];
        // SAFETY: valid 1-element stack array; caller contract on the input view.
        let ins = unsafe { bind_inputs(one.as_ptr(), 1) }?;
        let n = batch_rows as usize;
        // SAFETY: non-null, aligned, valid for `n` reads by contract; the C and
        // core structs share their `#[repr(C)]` layout.
        let (cands, decs, rew) = unsafe {
            (
                std::slice::from_raw_parts(candidates.cast::<NpcCandidates>(), n),
                std::slice::from_raw_parts(decisions.cast::<Decision>(), n),
                std::slice::from_raw_parts(rewards, n),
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
/// be NULL. (ABI 8)
///
/// # Safety
/// `train` must be a live handle; each non-NULL output valid for a write.
#[no_mangle]
pub unsafe extern "C" fn zai_train_state(
    train: *const ZaiTrain,
    out_rows: *mut u64,
    out_dropped: *mut u64,
) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { train.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "train is NULL"))?;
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
/// first. Call it off the pulse (it allocates the file image). (ABI 8)
///
/// # Safety
/// `train` must be a live handle; `path` a valid NUL-terminated string.
#[no_mangle]
pub unsafe extern "C" fn zai_train_write(train: *const ZaiTrain, path: *const c_char) -> ZaiStatus {
    guard(|| {
        // SAFETY: NULL rejected; liveness is caller contract.
        let t = unsafe { train.as_ref() }
            .ok_or_else(|| fail(ZaiStatus::NullPointer, "train is NULL"))?;
        if path.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "path is NULL"));
        }
        // SAFETY: non-null NUL-terminated string by contract.
        let s = unsafe { CStr::from_ptr(path) }
            .to_str()
            .map_err(|_| fail(ZaiStatus::InvalidArgument, "path is not valid UTF-8"))?;
        t.inner.write(Path::new(s)).map_err(map_err)
    })
}

/// The offline training job: read the training log at `log_path` and the
/// readable one-layer brain at `brain_path`, move each verb's score toward
/// the reward the rows paid for it (least squares, `learning_rate` in
/// `(0, 1]`, `passes` in `1..=1000`, no weight moving more than `max_change`
/// in total), and write the new brain as text to `out_path`. Run it outside
/// the game; install the result only through `zai_slots_stage_files`. The
/// same log and settings give the same file. `out_report` may be NULL.
/// (ABI 8)
///
/// # Safety
/// The paths are valid NUL-terminated strings; `out_report` NULL or valid for
/// a write.
#[no_mangle]
pub unsafe extern "C" fn zai_train_file(
    log_path: *const c_char,
    brain_path: *const c_char,
    out_path: *const c_char,
    learning_rate: f32,
    passes: u32,
    max_change: f32,
    out_report: *mut ZaiTrainReport,
) -> ZaiStatus {
    guard(|| {
        if !out_report.is_null() {
            if !out_report.is_aligned() {
                return Err(fail(ZaiStatus::InvalidArgument, "out_report is misaligned"));
            }
            // SAFETY: non-null, aligned and writable by contract.
            unsafe { out_report.write(ZaiTrainReport::default()) };
        }
        if log_path.is_null() || brain_path.is_null() || out_path.is_null() {
            return Err(fail(ZaiStatus::NullPointer, "a path is NULL"));
        }
        // SAFETY: non-null NUL-terminated strings by contract.
        let path = |p: *const c_char| {
            unsafe { CStr::from_ptr(p) }
                .to_str()
                .map_err(|_| fail(ZaiStatus::InvalidArgument, "path is not valid UTF-8"))
        };
        let (lp, bp, op) = (path(log_path)?, path(brain_path)?, path(out_path)?);
        let rep = zephyr_ai_core::train_file(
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
            unsafe { out_report.cast::<zephyr_ai_core::TrainReport>().write(rep) };
        }
        Ok(())
    })
}

const _: () = assert!(std::mem::size_of::<ZaiDecision>() == std::mem::size_of::<Decision>());
const _: () = assert!(
    std::mem::size_of::<ZaiTrainReport>() == std::mem::size_of::<zephyr_ai_core::TrainReport>()
);
const _: () = assert!(
    std::mem::size_of::<ZaiReplayReport>() == std::mem::size_of::<zephyr_ai_core::ReplayReport>()
);
const _: () = assert!(
    std::mem::size_of::<ZaiThinkReport>() == std::mem::size_of::<zephyr_ai_core::ThinkReport>()
);
const _: () = assert!(
    std::mem::size_of::<ZaiFollowReport>() == std::mem::size_of::<zephyr_ai_core::FollowReport>()
);
const _: () = assert!(
    std::mem::size_of::<ZaiCutoffReport>()
        == std::mem::size_of::<zephyr_ai_core::gpu::CutoffReport>()
);
const _: () = assert!(
    std::mem::size_of::<ZaiBudgetReport>() == std::mem::size_of::<zephyr_ai_core::BudgetReport>()
);
const _: () = assert!(
    std::mem::size_of::<ZaiResidentInfo>() == std::mem::size_of::<zephyr_ai_core::ResidentInfo>()
);
const _: () = assert!(
    std::mem::size_of::<ZaiSharesReport>() == std::mem::size_of::<zephyr_ai_core::SharesReport>()
);
const _: () = assert!(
    ZAI_PLAN_LEN == zephyr_ai_core::PLAN_LEN && ZAI_MEMORY_LEN == zephyr_ai_core::MEMORY_LEN
);
const _: () =
    assert!(std::mem::size_of::<ZaiNpcCandidates>() == std::mem::size_of::<NpcCandidates>());
const _: () = assert!(
    std::mem::size_of::<ZaiTraceEntry>() == std::mem::size_of::<zephyr_ai_core::TraceEntry>()
);
const _: () = assert!(
    ZAI_MAX_LEGAL_VERBS == zephyr_ai_core::MAX_LEGAL_VERBS
        && ZAI_MAX_TARGET_FEATURES == zephyr_ai_core::MAX_TARGET_FEATURES
        && ZAI_TARGET_FEATURE_SLOTS == zephyr_ai_core::TARGET_FEATURE_SLOTS
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panics_are_caught_at_the_boundary() {
        let s = guard(|| panic!("boom"));
        assert_eq!(s, ZaiStatus::Panic);
        LAST_ERROR.with(|e| assert!(e.borrow().contains("boom")));
    }
}
