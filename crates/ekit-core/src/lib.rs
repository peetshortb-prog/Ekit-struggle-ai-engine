//! # ekit-core
//!
//! The Ekit decision engine: deterministic NPC decisions, bit-identical on
//! every machine.
//!
//! * [`brain`] – one readable text brain per role (verbs, features, styles,
//!   goals, modes); [`thinker::ObservationAdapter`] maps game fields onto it.
//! * [`thinker`] – the CPU thinker: a batch of NPC rows in, one decision
//!   (verb, target, waypoint, score) per row out, with no allocation per call.
//! * [`crowd`], [`shares`], [`squad`], [`life`], [`perception`] – crowds
//!   decided a slice per frame, budget splits, followers, long-term goals and
//!   perception memory.
//! * [`replay`], [`train`](mod@train), [`swap`] – bug-report replays, the offline
//!   training log and hot-swap of brains.
//! * [`gpu`] (cargo feature `gpu`) – an optional wgpu profile: the GPU
//!   thinker and a small compute graph over a fixed ring buffer.
//!
//! A brain from text, then one batch of two NPCs (one row of features each,
//! no adapter):
//!
//! ```
//! use ekit_core::{Brain, CpuThinker, Decision, NpcCandidates};
//!
//! let brain = Brain::from_text(
//!     "brain_version = 1
//! schema_version = 1
//! confidence_threshold = 0.0
//! safe_action = rest
//! features = tired, task
//!
//! action rest
//!   feature tired 4.0
//!
//! action work
//!   feature task 4.0
//!   feature tired -4.0
//! ",
//! )?;
//! let (rest, work) = (brain.verb_id("rest").unwrap(), brain.verb_id("work").unwrap());
//!
//! // Allocated once; a call allocates nothing.
//! let mut thinker = CpuThinker::new(&brain, 64, 0)?;
//! // `tired, task` per NPC: the first is exhausted, the second fresh.
//! let features = [1.0, 0.2, 0.0, 1.0];
//! let candidates: Vec<NpcCandidates> = (0..2)
//!     .map(|npc_id| {
//!         let mut c = NpcCandidates { npc_id, ..NpcCandidates::default() };
//!         c.legal_count = 2;
//!         c.legal_verbs[..2].copy_from_slice(&[rest, work]);
//!         c
//!     })
//!     .collect();
//! let mut decisions = [Decision::default(); 2];
//! let state_version = 1;
//! let report = thinker.think_batch(
//!     &brain,
//!     state_version,
//!     None,
//!     &features,
//!     2, // floats per row: the brain's feature count
//!     &candidates,
//!     &mut decisions,
//!     2,
//! )?;
//! assert_eq!(report.rows_processed, 2);
//! assert_eq!(decisions[0].verb_id, rest);
//! assert_eq!(decisions[1].verb_id, work);
//! # Ok::<(), ekit_core::CoreError>(())
//! ```

#![deny(unsafe_op_in_unsafe_fn)]
// Library code reports errors instead of panicking; tests may unwrap.
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used))]
#![warn(missing_docs)]

pub mod brain;
pub mod census;
pub mod clock;
pub mod compact;
pub mod compose;
pub mod coord;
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
pub mod plan;
mod pool;
pub mod replay;
pub mod routine;
pub mod sha256;
pub mod shares;
pub mod snapshot;
pub mod squad;
pub mod statehash;
mod suggest;
pub mod swap;
pub mod system1;
pub mod tensor;
pub mod thinker;
pub mod train;

pub use brain::{
    Brain, Consider, GoalDef, Remember, Scoring, TargetCurve, DEFAULT_PLAN_LEN, MAX_CONSIDERS,
    MAX_EVENTS, MAX_LEGAL_VERBS, MAX_REMEMBERS, MAX_SIDE_TARGET_FEATURES, MAX_TARGETS,
    MAX_TARGET_FEATURES, MAX_TIMING_PULSES, MAX_TOTAL_TARGET_FEATURES, MAX_WAYPOINTS, NO_ID,
    PLAN_LEN, STYLE_SLOT_TARGET_EXT,
};
pub use coord::{
    Coordination, RoleBias, RoleDef, SharedTokenBoard, SquadRow, TokenPool, MAX_ROLES, MAX_SEATS,
    MAX_TOKEN_POOLS,
};
pub use crowd::{
    apply_budget, apply_budget_rows, BudgetReport, CrowdCursor, DEFAULT_STARVATION_BOOST,
    FIRST_FRAME_ROWS,
};
pub use curve::{Curve, CurveKind, MAX_CURVES, MAX_CURVE_POINTS};
pub use error::{CoreError, Result};
pub use explain::{
    explain_row_with_extra, explain_target, TargetExplanation, TargetFeatureExplanation,
};
pub use graph::{Graph, Op, ValueId};
pub use life::{LifeTable, ResidentInfo, LIFE_ROW_WORDS, LIFE_ROW_WORDS_V8, MEMORY_LEN};
pub use modes::{
    CmpOp, Condition, ModeDef, ModeState, Modes, Transition, MAX_CONDITIONS, MAX_MODES,
    MAX_TRANSITIONS,
};
pub use perception::{
    KnownTarget, MemoryConfig, MemoryTable, MemoryView, NoiseEvent, PerceiveInput, PerceiveTarget,
    PerceptionBinding, SearchWaypoint, SearchedSpot, Stimulus, MAX_KNOWN_TARGETS,
    MAX_PERCEIVE_TARGETS, MAX_SEARCHED, MAX_STIMULI, PERCEPTION_OUTPUTS,
};
pub use plan::{
    PlanAction, PlanDef, PlanGoal, PlanInfo, PlanReport, PlanStatus, PlanWhy, Planner,
    SearchResult, DEFAULT_PLAN_NODES, MAX_FACTS, MAX_PLAN_NODES,
};
pub use replay::{
    decisions_digest, expand_replay, replay_file, replay_file_with_digest, resident_info,
    trim_replay, upgrade_replay, FixedRows, LifeAfter, LifeCall, LifeOp, LifeRun, PerceptionRecord,
    ReplayFile, ReplayLog, ReplayRecord, ReplayReport, RoutineRecord, ThinkCall, ThinkCallLife,
    ThinkCallRoutine, ThinkCallSquad, ThinkRecord,
};
pub use routine::{
    order_code, OrderBoard, OrderSlot, Routine, RoutineRow, MAX_BLOCKS, MAX_NEEDS, NO_ORDER,
};
pub use shares::{BudgetShares, SharesReport, MAX_SHARE_BRAINS};
pub use squad::{FollowReport, Squads};
pub use statehash::decisions_hash;
pub use swap::{BrainSlots, StageReport};
pub use system1::{
    unit_with_legal_ops, System1Config, System1Decision, System1Engine, System1Report, System1Unit,
    System1Why,
};
pub use tensor::{Shape, TensorId, TensorStore, MAX_RANK};
pub use thinker::{
    apply_decisions, legal_slot, q16_16_to_f32, q48_16_to_f32, Candidate, CandidateRun,
    CandidateSet, CpuThinker, Decision, ExtraTargetFeatures, FieldMapping, Inputs, NpcCandidates,
    ObservationAdapter, RowStatus, SourceSpan, ThinkArgs, ThinkOut, ThinkReport, TraceEntry,
    TraceReason, Why, WhyTerm, WhyVerb, WhyVeto, MAX_POPULATION, MAX_RUN_CANDIDATES,
    MAX_THINKER_BATCH, MAX_THINKER_THREADS, MIN_ROWS_PER_THREAD, OUTCOME_FAILED, OUTCOME_NONE,
    OUTCOME_RUNNING, OUTCOME_SUCCEEDED, TARGET_FEATURE_SLOTS, THINK_OPTION_CANDIDATES,
    THINK_OPTION_FIXED_POINT, THINK_OPTION_OUTCOMES, THINK_OPTION_ROUTINE, THINK_OPTION_SQUAD,
    THINK_OPTION_TARGET_SIDE, WHY_VERSION,
};
pub use train::{train, train_file, TrainFile, TrainLog, TrainOptions, TrainReport, TrainRow};
