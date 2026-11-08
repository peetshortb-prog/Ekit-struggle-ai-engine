//! # ekit-core
//!
//! The Ekit decision engine: deterministic NPC decisions, bit-identical on
//! every machine.
//!
//! * [`brain`] – one readable text brain per role (verbs, features, styles,
//!   goals, modes); [`thinker::ObservationAdapter`] maps game fields onto it.
//! * [`thinker`] – the CPU thinker: a batch of NPC rows in, one decision
//!   (verb, target, waypoint, score) per row out, with no allocation per call.
//! * [`crowd`], [`shares`], [`squad`], [`life`], [`perception`] – time-budgeted
//!   crowds, budget splits, followers, long-term goals and perception memory.
//! * [`replay`], [`train`](mod@train), [`swap`] – bug-report replays, the offline
//!   training log and hot-swap of brains.
//! * [`gpu`] (cargo feature `gpu`) – an optional wgpu profile: the GPU
//!   thinker and a small compute graph over a fixed ring buffer.

#![deny(unsafe_op_in_unsafe_fn)]
// Library code reports errors instead of panicking; tests may unwrap.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
#![warn(missing_docs)]

pub mod brain;
mod clock;
pub mod compact;
pub mod compose;
pub mod cpu;
pub mod crowd;
pub mod curve;
pub mod dmath;
pub mod error;
pub mod explain;
pub mod fpenv;
pub mod gpu;
pub mod graph;
pub mod life;
pub mod lint;
pub mod modes;
pub mod perception;
mod pool;
pub mod replay;
pub mod shares;
pub mod squad;
pub mod statehash;
pub mod swap;
pub mod tensor;
pub mod thinker;
pub mod train;

pub use brain::{
    Brain, Consider, GoalDef, Remember, Scoring, TargetCurve, DEFAULT_PLAN_LEN, MAX_CONSIDERS,
    MAX_EVENTS, MAX_LEGAL_VERBS, MAX_REMEMBERS, MAX_TARGETS, MAX_TARGET_FEATURES,
    MAX_TIMING_PULSES, MAX_WAYPOINTS, NO_ID, PLAN_LEN,
};
pub use crowd::{
    apply_budget, apply_budget_rows, BudgetReport, CrowdCursor, DEFAULT_STARVATION_BOOST,
    FIRST_FRAME_ROWS,
};
pub use curve::{Curve, CurveKind, MAX_CURVES, MAX_CURVE_POINTS};
pub use error::{CoreError, Result};
pub use graph::{Graph, Op, ValueId};
pub use life::{LifeTable, ResidentInfo, MEMORY_LEN};
pub use modes::{
    CmpOp, Condition, ModeDef, ModeState, Modes, Transition, MAX_CONDITIONS, MAX_MODES,
    MAX_TRANSITIONS,
};
pub use perception::{
    KnownTarget, MemoryConfig, MemoryTable, MemoryView, NoiseEvent, PerceiveInput, PerceiveTarget,
    PerceptionBinding, SearchWaypoint, SearchedSpot, Stimulus, MAX_KNOWN_TARGETS,
    MAX_PERCEIVE_TARGETS, MAX_SEARCHED, MAX_STIMULI, PERCEPTION_OUTPUTS,
};
pub use replay::{
    decisions_digest, replay_file, replay_file_with_digest, PerceptionRecord, ReplayFile,
    ReplayLog, ReplayRecord, ReplayReport,
};
pub use shares::{BudgetShares, SharesReport, MAX_SHARE_BRAINS};
pub use squad::{FollowReport, Squads};
pub use statehash::decisions_hash;
pub use swap::{BrainSlots, StageReport};
pub use tensor::{Shape, TensorId, TensorStore, MAX_RANK};
pub use thinker::{
    apply_decisions, legal_slot, CpuThinker, Decision, FieldMapping, NpcCandidates,
    ObservationAdapter, RowStatus, ThinkReport, TraceEntry, TraceReason, MAX_THINKER_BATCH,
    MAX_THINKER_THREADS, MIN_ROWS_PER_THREAD, TARGET_FEATURE_SLOTS,
};
pub use train::{train, train_file, TrainFile, TrainLog, TrainOptions, TrainReport, TrainRow};
