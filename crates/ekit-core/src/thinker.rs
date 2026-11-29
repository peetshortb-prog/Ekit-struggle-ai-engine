//! Deterministic CPU thinker, text observation adapter, supervisor veto,
//! 3-ID decision (`verb_id`, `target_id`, `waypoint_id`), and feature-attribution
//! decision trace (Build Order Step 2).

use crate::clock::Instant;

use crate::brain::{
    Brain, Scoring, MAX_LEGAL_VERBS, MAX_NAME_BYTES, MAX_STYLES, MAX_TARGETS, MAX_TARGET_FEATURES,
    MAX_TOTAL_TARGET_FEATURES, MAX_WAYPOINTS, NO_ID,
};
use crate::curve::MAX_CURVES;

/// Floats in `NpcCandidates::target_features` (`MAX_TARGETS * MAX_TARGET_FEATURES`).
pub const TARGET_FEATURE_SLOTS: usize = MAX_TARGETS * MAX_TARGET_FEATURES;
use crate::coord::SquadRow;
use crate::cpu;
use crate::crowd::{BudgetReport, CrowdCursor};
use crate::dmath;
use crate::error::{CoreError, Result};
use crate::life::LifeTable;
use crate::modes::ModeState;
use crate::routine::{OrderBoard, OrderSlot, RoutineRow, NO_ORDER};

mod args;
mod why;

use args::Extras;
pub use args::{
    q16_16_to_f32, q48_16_to_f32, Candidate, CandidateRun, CandidateSet, ExtraTargetFeatures,
    Inputs, ThinkArgs, ThinkOut, MAX_RUN_CANDIDATES, OUTCOME_FAILED, OUTCOME_NONE, OUTCOME_RUNNING,
    OUTCOME_SUCCEEDED, THINK_OPTION_CANDIDATES, THINK_OPTION_FIXED_POINT, THINK_OPTION_OUTCOMES,
    THINK_OPTION_ROUTINE, THINK_OPTION_SQUAD, THINK_OPTION_TARGET_SIDE,
};
pub use why::*;

/// The routine part of a call: the game's per-row state, its order board
/// and the pulse (see [`CpuThinker::think_batch_routine`]).
type RoutineIo<'a> = (&'a mut [RoutineRow], Option<&'a mut OrderBoard>, u64);

/// One game-field to brain-feature mapping inside an [`ObservationAdapter`].
#[derive(Clone, Debug, PartialEq)]
pub struct FieldMapping {
    /// Game-side field name.
    pub field_name: String,
    /// Pre-resolved index (`0..brain.feature_count()`) in the target [`Brain`].
    pub feature_id: usize,
    /// Multiplicative scale applied to the raw game field.
    pub scale: f32,
    /// Additive bias applied after scaling (`raw * scale + bias`).
    pub bias: f32,
    /// Default feature value used when the game field is missing (`NaN` or omitted).
    pub default_value: f32,
}

/// Dynamic observation adapter mapping raw game fields onto a [`Brain`]'s features.
#[derive(Clone, Debug, PartialEq)]
pub struct ObservationAdapter {
    schema_version: u32,
    feature_count: usize,
    /// Feature names of the brain this adapter was checked against.
    brain_features: Vec<String>,
    field_names: Vec<String>,
    mappings: Vec<FieldMapping>,
    feature_defaults: Vec<f32>,
}

impl ObservationAdapter {
    /// Parse and validate a plain-text observation adapter against `brain`.
    ///
    /// Format:
    /// ```text
    /// # Ekit Observation Adapter v1
    /// schema_version = 1
    /// map hp -> hp_ratio scale=0.01 bias=0.0 default=1.0
    /// ```
    pub fn from_text(text: &str, brain: &Brain) -> Result<Self> {
        fn err(line: usize, msg: impl Into<String>) -> CoreError {
            CoreError::FileSyntax {
                file: "adapter",
                line,
                msg: msg.into(),
            }
        }
        let mut schema_version: Option<u32> = None;
        let feature_count = brain.feature_count() as usize;
        let mut feature_defaults = vec![0.0f32; feature_count];
        let mut field_names: Vec<String> = Vec::new();
        let mut mappings: Vec<FieldMapping> = Vec::new();

        let text = text.strip_prefix('\u{feff}').unwrap_or(text);
        let mut schema_line: Option<usize> = None;
        for (idx, raw_line) in text.lines().enumerate() {
            let ln = idx + 1;
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("map ") {
                let (left, right) = rest
                    .split_once("->")
                    .ok_or_else(|| err(ln, "expected 'map <field> -> <feature> ...'"))?;
                let field_name = left.trim();
                if field_name.is_empty()
                    || field_name.len() > MAX_NAME_BYTES
                    || field_name.contains(char::is_whitespace)
                {
                    return Err(err(ln, format!("invalid field name '{field_name}'")));
                }
                if field_names.iter().any(|f| f == field_name) {
                    return Err(err(ln, format!("field '{field_name}' is mapped twice")));
                }
                if let Some(out) = field_name.strip_prefix(crate::perception::FIELD_PREFIX) {
                    if crate::perception::output_id(out).is_none() {
                        return Err(err(
                            ln,
                            format!(
                                "unknown perception output '{out}' (one of: {})",
                                crate::perception::OUTPUT_NAMES.join(", ")
                            ),
                        ));
                    }
                }
                let mut tokens = right.split_whitespace();
                let feat_name = tokens
                    .next()
                    .ok_or_else(|| err(ln, "missing feature name after '->'"))?;
                let feature_id = brain
                    .feature_id(feat_name)
                    .ok_or_else(|| err(ln, format!("unknown feature '{feat_name}'")))?
                    as usize;
                if mappings.iter().any(|m| m.feature_id == feature_id) {
                    return Err(err(
                        ln,
                        format!("feature '{feat_name}' is fed by two fields"),
                    ));
                }

                let mut scale = 1.0f32;
                let mut bias = 0.0f32;
                let mut default_value = 0.0f32;
                let mut seen: [bool; 3] = [false; 3];
                for tok in tokens {
                    let (k, v) = tok
                        .split_once('=')
                        .ok_or_else(|| err(ln, format!("expected key=value, got '{tok}'")))?;
                    let val = v
                        .parse::<f32>()
                        .map_err(|_| err(ln, format!("'{k}' needs a number, got '{v}'")))?;
                    if !val.is_finite() {
                        return Err(err(ln, format!("'{k}' must be a finite number")));
                    }
                    let slot = match k {
                        "scale" => 0,
                        "bias" => 1,
                        "default" => 2,
                        _ => return Err(err(ln, format!("unknown parameter '{k}'"))),
                    };
                    if seen[slot] {
                        return Err(err(ln, format!("'{k}' is given twice")));
                    }
                    seen[slot] = true;
                    match slot {
                        0 => scale = val,
                        1 => bias = val,
                        _ => default_value = val,
                    }
                }
                feature_defaults[feature_id] = default_value;
                field_names.push(field_name.to_owned());
                mappings.push(FieldMapping {
                    field_name: field_name.to_owned(),
                    feature_id,
                    scale,
                    bias,
                    default_value,
                });
                continue;
            }

            let Some((k, v)) = line.split_once('=') else {
                return Err(err(ln, "expected 'schema_version = N' or 'map ...' line"));
            };
            match k.trim() {
                "schema_version" => {
                    if schema_line.replace(ln).is_some() {
                        return Err(err(ln, "'schema_version' is set twice"));
                    }
                    let sv = v.trim().parse::<u32>().map_err(|_| {
                        err(
                            ln,
                            format!("'schema_version' needs a number, got '{}'", v.trim()),
                        )
                    })?;
                    schema_version = Some(sv);
                }
                other => return Err(err(ln, format!("unknown setting '{other}'"))),
            }
        }

        let last = text.lines().count().max(1);
        let sv = schema_version.ok_or_else(|| err(last, "missing 'schema_version = N'"))?;
        if sv != brain.schema_version() {
            // Kept as a plain InvalidAdapter: a mismatch is a whole-file property.
            return Err(CoreError::InvalidAdapter("schema mismatch"));
        }
        if mappings.is_empty() {
            return Err(err(last, "adapter has no 'map' lines"));
        }

        Ok(Self {
            schema_version: sv,
            feature_count,
            brain_features: brain.feature_names().to_vec(),
            field_names,
            mappings,
            feature_defaults,
        })
    }

    /// Plain-error checker for a text observation adapter against `brain`.
    pub fn check_text(text: &str, brain: &Brain) -> Result<()> {
        Self::from_text(text, brain).map(|_| ())
    }

    /// Load and validate a plain-text observation adapter from `path`.
    pub fn load_path(path: &std::path::Path, brain: &Brain) -> Result<Self> {
        // A regular file of at most MAX_BRAIN_TEXT_BYTES: not a device or pipe.
        let bytes = crate::compose::read_text_file(path)
            .map_err(|(kind, reason)| CoreError::file("adapter file", path, kind, reason))?;
        let text = String::from_utf8(bytes)
            .map_err(|_| CoreError::InvalidAdapter("adapter file is not valid UTF-8 text"))?;
        Self::from_text(&text, brain)
    }

    /// Check an observation adapter file on disk without replacing live state.
    pub fn check_path(path: &std::path::Path, brain: &Brain) -> Result<()> {
        Self::load_path(path, brain).map(|_| ())
    }

    /// Format this [`ObservationAdapter`] as a human-editable text file.
    pub fn to_text(&self, brain: &Brain) -> String {
        let mut s = String::new();
        s.push_str("# Ekit Observation Adapter v1\n");
        s.push_str(&format!("schema_version = {}\n", self.schema_version));
        for m in &self.mappings {
            let feat_name = &brain.feature_names()[m.feature_id];
            s.push_str(&format!(
                "map {} -> {} scale={:?} bias={:?} default={:?}\n",
                m.field_name, feat_name, m.scale, m.bias, m.default_value
            ));
        }
        s
    }

    /// Adapter schema version (`== brain.schema_version()`).
    pub fn schema_version(&self) -> u32 {
        self.schema_version
    }

    /// Number of game fields mapped by this adapter.
    pub fn num_fields(&self) -> u32 {
        self.mappings.len() as u32
    }

    /// Ordered game field names.
    pub fn field_names(&self) -> &[String] {
        &self.field_names
    }

    /// Look up the game field index (`0..num_fields()`) by name.
    pub fn field_id(&self, name: &str) -> Option<u32> {
        self.field_names
            .iter()
            .position(|f| f == name)
            .map(|i| i as u32)
    }

    /// Adapt one raw game observation row into `out_features` (`len == brain.feature_count()`).
    ///
    /// * A missing field is sent as `NaN` and receives its documented `default_value`.
    /// * A short or long row (`raw_fields.len() != num_fields()`) or a row containing
    ///   `+/-Inf` fails with [`CoreError::InvalidAdapter`] so the caller keeps the NPC's
    ///   last decision.
    pub fn adapt_row(&self, raw_fields: &[f32], out_features: &mut [f32]) -> Result<()> {
        if out_features.len() != self.feature_count {
            return Err(CoreError::InvalidAdapter(
                "output feature slice length mismatch",
            ));
        }
        if raw_fields.len() != self.mappings.len() {
            return Err(CoreError::InvalidAdapter(
                "observation row length does not match the adapter's field count",
            ));
        }
        out_features.copy_from_slice(&self.feature_defaults);
        for (i, m) in self.mappings.iter().enumerate() {
            if let Some(&raw) = raw_fields.get(i) {
                if raw.is_infinite() {
                    return Err(CoreError::InvalidAdapter(
                        "infinite value in observation row",
                    ));
                }
                if !raw.is_nan() {
                    let scaled = raw * m.scale + m.bias;
                    if !scaled.is_finite() {
                        return Err(CoreError::InvalidAdapter(
                            "scaled observation value overflowed",
                        ));
                    }
                    out_features[m.feature_id] = scaled;
                }
            }
        }
        Ok(())
    }
}

/// Three-ID decision output for one NPC row (`verb_id`, `target_id`, `waypoint_id`, `score`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Decision {
    /// Index into this row's legal list (`0..legal_count`): the verb is
    /// `legal_verbs[verb_id]` of the candidates sent with this batch. A fresh
    /// decision is always in that list. A kept decision (failed row, or no legal
    /// verb) keeps its `action_id`, target, waypoint and score, and its
    /// `verb_id` is re-indexed into this batch's list: [`NO_ID`] when the kept
    /// verb is no longer listed (see [`legal_slot`]).
    pub verb_id: u32,
    /// The brain's own action id of the chosen verb (`legal_verbs[verb_id]`),
    /// for names (`Brain::action_names`) and logs.
    pub action_id: u32,
    /// Chosen target ID from the NPC's nominated `target_ids`, or [`NO_ID`] when
    /// no target slot was legal.
    pub target_id: u32,
    /// Chosen next-step waypoint ID from the NPC's nominated `waypoint_ids`, or
    /// [`NO_ID`] when no waypoint slot was legal.
    pub waypoint_id: u32,
    /// Confidence of the chosen verb among the legal verbs (`0.0..=1.0`).
    pub score: f32,
}

/// Reason why a decision was selected or vetoed by the supervisor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TraceReason {
    /// The brain's top verb was legal and confident; it won.
    #[default]
    Chosen = 0,
    /// The brain's top verb was masked (`mask <= 0.0`); the best legal verb won.
    Masked = 1,
    /// The best legal verb was under `confidence_threshold` but already was
    /// `safe_action`, so the supervisor changed nothing.
    LowConfidence = 2,
    /// The game raised an interrupt: `survive_action` was forced if it was legal
    /// toward a legal target, otherwise the best legal verb was kept.
    Interrupt = 3,
    /// An interrupt cleared and the resident resumed its previous goal (Step 3).
    ResumedGoal = 4,
    /// The best legal verb was under `confidence_threshold`; the supervisor
    /// replaced it with `safe_action`.
    SupervisorVeto = 5,
    /// `variety` picked another of the most likely legal verbs than the best.
    Varied = 6,
}

/// One sampled decision trace record stored in the fixed trace buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TraceEntry {
    /// Game-supplied NPC identifier.
    pub npc_id: u32,
    /// Active long-term goal ID: from the resident table on the life path when
    /// the brain has goals (`EKT_NO_ID` when none), else copied from the candidates.
    pub goal_id: u32,
    /// Current step index (`0..4`) in the resident's 4-step plan.
    pub plan_step: u32,
    /// The brain's action id of the chosen verb (`0..brain.action_count()`).
    pub action_id: u32,
    /// Chosen target ID.
    pub target_id: u32,
    /// Chosen waypoint ID.
    pub waypoint_id: u32,
    /// Winning score (`0.0..=1.0`).
    pub score: f32,
    /// Index (`0..brain.feature_count()`) of the feature that most moved the winning
    /// score, or [`NO_ID`] when no feature pushed it ahead (its bias decided, or
    /// the scores were not finite). It looks at the NPC's own features only:
    /// target terms (`target_scores` and `target_features`) are not attributed,
    /// so when a target decided the verb this names the largest NPC feature or
    /// is [`NO_ID`].
    pub top_feature_id: u32,
    /// [`TraceReason`] code (`0..=5`).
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
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct NpcCandidates {
    /// Game-side NPC identifier.
    pub npc_id: u32,
    /// Non-zero if an emergency interrupt (e.g. under attack) forces `survive_action`.
    pub interrupt: u32,
    /// Non-zero if this NPC's decision should be recorded into the fixed trace buffer.
    pub trace_sample: u32,
    /// Active long-term goal ID (copied into trace).
    pub goal_id: u32,
    /// Active plan step `0..4` (copied into trace).
    pub plan_step: u32,
    /// Pulses spent on the active goal (copied into trace).
    pub goal_age_pulses: u32,
    /// Playstyle slice this row is scored with (`0..brain.style_count()`;
    /// `0` is the default). While `interrupt` is up and the brain names an
    /// `interrupt_style`, that style is used instead, and this one returns
    /// when the flag clears. A style the brain lacks fails the row (it keeps
    /// its last decision).
    pub style_id: u32,
    /// Verb the NPC is doing now, as a **brain action id** (the last decision's
    /// `action_id`, not its `verb_id` index), or [`NO_ID`] if none. Every other
    /// verb pays the brain's `switch_cost`, so a small score lead does not flip
    /// the decision.
    pub last_verb_id: u32,
    /// Nominated target IDs (`0..MAX_TARGETS`).
    pub target_ids: [u32; MAX_TARGETS],
    /// Game-nominated utility/affinity for each target candidate (`0..MAX_TARGETS`).
    pub target_scores: [f32; MAX_TARGETS],
    /// Bitmask of legal target slots (bit `t` == 1 means `target_ids[t]` is legal).
    pub target_mask: u32,
    /// Nominated waypoint IDs (`0..MAX_WAYPOINTS`).
    pub waypoint_ids: [u32; MAX_WAYPOINTS],
    /// Game-computed movement cost for each waypoint (`0..MAX_WAYPOINTS`; lower cost wins).
    pub waypoint_costs: [f32; MAX_WAYPOINTS],
    /// Bitmask of legal waypoint slots (bit `w` == 1 means `waypoint_ids[w]` is legal).
    pub waypoint_mask: u32,
    /// Number of entries in `legal_verbs` (`0..=MAX_LEGAL_VERBS`). `0` means no
    /// verb is legal this pulse: the row keeps its last decision.
    pub legal_count: u32,
    /// The verbs the game allows this pulse, as brain action ids (look them up
    /// by name with `Brain::verb_id`). The decision's `verb_id` is an index into
    /// this list.
    pub legal_verbs: [u32; MAX_LEGAL_VERBS],
    /// Per-target features, `target_features[t * MAX_TARGET_FEATURES + k]` is
    /// feature `k` (in the brain's `target_features` order) of target slot `t`.
    /// The brain scores every legal verb against every legal target with them.
    pub target_features: [f32; TARGET_FEATURE_SLOTS],
    /// Pulses the NPC has been doing `last_verb_id` (`0` = it started this
    /// pulse). Read by the brain's `min_commit` and `cooldown` lines; a brain
    /// without them ignores it.
    pub verb_age_pulses: u32,
    /// The verb the NPC did before `last_verb_id`, as a brain action id, or
    /// [`NO_ID`]. It ended `verb_age_pulses` pulses ago; the brain's
    /// `cooldown` lines read it.
    pub prev_verb_id: u32,
    /// Per-row seed for the brain's `variety = N`: 0 always picks the best
    /// verb; any other value picks among the N most likely legal verbs,
    /// weighted by probability, the same way on every machine. Send a value
    /// that changes per NPC and pulse (for example a hash of the match seed,
    /// the NPC and the pulse) to vary, or a constant to replay.
    pub variety_seed: u32,
    /// The NPC's mode (a brain with `modes = ...`): `0` is the initial
    /// mode. Send back the last call's [`crate::ModeState::mode_id`] for
    /// this NPC. Must be 0 for a brain without modes; a mode the brain
    /// lacks fails the row (it keeps its last decision).
    pub mode_id: u32,
    /// Pulses the NPC has been decided in `mode_id` (`0` for a fresh NPC).
    /// Send back the last call's [`crate::ModeState::mode_age_pulses`].
    /// Read by `min_stay` and `after`; must be 0 for a brain without modes.
    pub mode_age_pulses: u32,
    /// Reserved for fields added after the ABI freeze. Must be 0: a row with
    /// a non-zero word fails (it keeps its last decision), so a game built
    /// for a later version is never silently misread.
    pub reserved2: [u32; 1],
}

impl Default for NpcCandidates {
    fn default() -> Self {
        Self {
            npc_id: 0,
            interrupt: 0,
            trace_sample: 0,
            goal_id: 0,
            plan_step: 0,
            goal_age_pulses: 0,
            style_id: 0,
            last_verb_id: NO_ID,
            target_ids: [0; MAX_TARGETS],
            target_scores: [0.0; MAX_TARGETS],
            target_mask: 0, // nothing nominated
            waypoint_ids: [0; MAX_WAYPOINTS],
            waypoint_costs: [0.0; MAX_WAYPOINTS],
            waypoint_mask: 0, // nothing nominated
            legal_count: 0,
            legal_verbs: [NO_ID; MAX_LEGAL_VERBS],
            target_features: [0.0; TARGET_FEATURE_SLOTS],
            verb_age_pulses: 0,
            prev_verb_id: NO_ID,
            variety_seed: 0,
            mode_id: 0,
            mode_age_pulses: 0,
            reserved2: [0; 1],
        }
    }
}

/// Summary of one [`CpuThinker::think_batch`] call, including self-timed CPU nanoseconds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct ThinkReport {
    /// Rows that received a new decision.
    pub rows_processed: u32,
    /// Rows skipped due to short/corrupt observation data, or a `legal_count`
    /// over [`MAX_LEGAL_VERBS`] (kept previous decision).
    pub rows_failed: u32,
    /// Rows where no verb was legal (kept previous decision; a masked verb is never returned).
    pub rows_no_legal: u32,
    /// Number of sampled [`TraceEntry`] records written in this call.
    pub trace_count: u32,
    /// `0` when executed on the deterministic CPU thinker, `1` if routed to GPU.
    pub used_gpu: u32,
    /// Reserved, always `0`.
    pub reserved: u32,
    /// Measured wall-clock CPU execution time of this batch in nanoseconds.
    pub measured_cpu_ns: u64,
    /// The game's `state_version` this batch was computed for (echoed from the call).
    /// [`apply_decisions`] refuses to apply the result once the game has moved on.
    pub state_version: u64,
    /// `1` when the call was split across the thinker's worker threads,
    /// `0` when it ran on the calling thread alone. Only a call with no
    /// option of [`CpuThinker::think`] set is split; split any other with
    /// [`CpuThinker::think_range`].
    pub used_threads: u32,
    /// The options of [`CpuThinker::think`] that change decisions and were
    /// used (`THINK_OPTION_*` bits; 0 for every other call). Only a think
    /// record ([`crate::ReplayLog::record_think`]) holds them: the older
    /// record calls refuse a report with any set.
    pub think_options: u32,
    /// Decided rows whose logits or score were not finite: their row status
    /// is [`RowStatus::Nonfinite`] (or [`RowStatus::UnknownVerb`] when that
    /// came first). They are counted in `rows_processed`, not in
    /// `rows_failed`; `rows_failed + rows_nonfinite == batch_rows` says
    /// that no row of the call was decided normally. The same count as
    /// [`CpuThinker::nonfinite_rows`]. A reserved word before the freeze's
    /// round 4 (0 in older libraries, which did not count them).
    pub rows_nonfinite: u32,
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail3: [u32; 5],
}

/// Copy `fresh` decisions into `live` only if the game is still at the
/// `state_version` the batch was computed for.
///
/// On a mismatch nothing is copied, [`CoreError::StaleState`] is returned, and
/// every NPC keeps its last decision.
pub fn apply_decisions(
    report: &ThinkReport,
    current_state_version: u64,
    fresh: &[Decision],
    live: &mut [Decision],
) -> Result<()> {
    if fresh.len() != live.len() {
        return Err(CoreError::LengthMismatch {
            expected: live.len(),
            got: fresh.len(),
        });
    }
    let covered = u64::from(report.rows_processed)
        + u64::from(report.rows_failed)
        + u64::from(report.rows_no_legal);
    if covered != live.len() as u64 {
        return Err(CoreError::InvalidShape(
            "report does not cover these rows (failed or different batch)",
        ));
    }
    if report.state_version != current_state_version {
        return Err(CoreError::StaleState {
            result: report.state_version,
            current: current_state_version,
        });
    }
    live.copy_from_slice(fresh);
    Ok(())
}

/// Pre-allocated deterministic CPU thinker workspace.
///
/// All scratch buffers (`features`, ping-pong hidden activations, `logits`, `probs`,
/// and the fixed `TraceEntry` buffer) are allocated once in [`CpuThinker::new`].
/// [`CpuThinker::think_batch`] performs zero heap allocations.
#[derive(Debug)]
pub struct CpuThinker {
    max_batch: u32,
    max_trace: u32,
    /// Minimum batch size before GPU dispatch is allowed (`u32::MAX` until measured).
    gpu_cutoff_rows: u32,
    feat_buf: Vec<f32>,
    act_a: Vec<f32>,
    act_b: Vec<f32>,
    logits: Vec<f32>,
    probs: Vec<f32>,
    row_valid: Vec<bool>,
    /// Dense legal mask built from each row's legal list (`[max_batch * A]`).
    mask_buf: Vec<f32>,
    /// Best target slot per (row, verb), `u8::MAX` = no legal target.
    best_t: Vec<u8>,
    /// With candidate scoring: best candidate (index in the row's run) per
    /// (row, verb), `u16::MAX` = none.
    best_c: Vec<u16>,
    /// One fixed-point row converted to `f32` (`MAX_BRAIN_IO` wide at least).
    conv_row: Vec<f32>,
    /// Per verb, its non-zero target weights as `(feature k, weight)`, packed:
    /// verb `v` owns `tw_pairs[v * MAX_TOTAL_TARGET_FEATURES..][..tw_len[v]]`.
    /// Rebuilt at the start of every call (the brain may change between calls).
    tw_pairs: Vec<(u8, f32)>,
    /// Beside each `tw_pairs` entry: the index of its target-line curve in
    /// `Brain::target_curves`, or `u16::MAX` for a plain line.
    tw_curve: Vec<u16>,
    tw_len: Vec<u8>,
    /// Effective style of each row of the current call (`[max_batch]`).
    row_style: Vec<u8>,
    /// Rows the last call scored in this workspace (`0` after a call that
    /// went to the worker threads or failed), for [`Self::row_scores`].
    scored_rows: u32,
    /// Input columns per row of `feat_buf` in the last scored call.
    scored_width: u32,
    /// Per row: the verb the brain scored highest before the mask (for the trace).
    raw_top: Vec<u32>,
    /// `[max_batch * action_count]` `consider` factors of the last call.
    gate: Vec<f32>,
    /// Per action, `1 - 1/n` for its `n` considerations
    /// (`scoring = considerations`), rebuilt every call.
    cons_mod: Vec<f32>,
    /// Pre-allocated single-row hidden activations `[MAX_BRAIN_LAYERS * max_dim]` for trace attribution.
    attr_acts: Vec<f32>,
    /// Pre-allocated single-row backward sensitivity ping-pong `[2 * max_dim]` for trace attribution.
    attr_grad: Vec<f32>,
    max_dim: usize,
    /// Input columns per row `feat_buf` has room for.
    input_width: usize,
    /// `(in, out)` of every layer of the brain this workspace was sized for.
    layer_sig: [(u32, u32); crate::brain::MAX_BRAIN_LAYERS],
    num_layers: usize,
    traces: Vec<TraceEntry>,
    /// Second trace buffer (capacity `max_trace`): a budgeted frame gathers
    /// the traces of its chunks here, then swaps it with `traces`.
    trace_acc: Vec<TraceEntry>,
    /// Rows of the last call whose legal verbs had a non-finite score (see
    /// [`CpuThinker::nonfinite_rows`]).
    nonfinite_rows: u32,
    /// Per row of the last call: its mode after the call (`[max_batch]`).
    modes_out: Vec<ModeState>,
    /// Rows of `modes_out` the last call filled.
    mode_rows: u32,
    /// Per row of the last call: what happened to it (`[max_batch]`).
    row_status: Vec<RowStatus>,
    /// Rows of `row_status` the last call filled.
    status_rows: u32,
    /// Refuse a batch with a bad row instead of failing just that row (a
    /// strict thinker, or while a strict call runs).
    strict: bool,
    /// [`Self::set_strict`]'s setting, kept while a strict call turns
    /// `strict` on.
    thinker_strict: bool,
    /// Set while a strict call ([`ThinkArgs::strict`]) runs: its refusal
    /// is [`CoreError::BadRow`].
    call_strict: bool,
    /// The batch row of the running call's first row (a range call's), for
    /// [`CoreError::BadRow`].
    call_first_row: u32,
    /// The tick of the last checked think call ([`ThinkArgs::checked`]),
    /// `None` before the first. Part of [`crate::snapshot`].
    last_tick: Option<u64>,
    /// Set while a [`Self::think`] call runs: the report's
    /// `measured_cpu_ns` is 0 and no clock is read.
    no_clock: bool,
    /// Worker threads (none for a single-threaded thinker).
    pool: Option<crate::pool::ThinkPool>,
    /// Per row of the current call: the supervisor's pick before it is
    /// written (verb or `NO_ID`, its score and reason, whether a legal
    /// score was not finite, and 0 failed / 1 no legal verb / 2 decided).
    pick_verb: Vec<u32>,
    pick_score: Vec<f32>,
    pick_reason: Vec<TraceReason>,
    pick_nf: Vec<bool>,
    pick_state: Vec<u8>,
    /// Squad calls: each row's new role, its granted token pool, its last
    /// target's slot (`| 0x80` while `target_min_commit` holds it, `0xff`
    /// none) and a scratch list of row indices.
    co_role: Vec<u32>,
    co_tok: Vec<u32>,
    hyst: Vec<u8>,
    co_idx: Vec<u32>,
    co_tgt: Vec<u32>,
    /// Token resolver scratch: per run of equal targets in the sorted pool users,
    /// `(target_id, rows holding the pool on it)`; replaces an O(n) count per alternative.
    co_run: Vec<(u32, u32)>,
    /// Per row of the current call: schedule block, active order code, its
    /// issuer, the `when order` rule that applies (`NO_ID` none) and
    /// whether `ignore_orders` held.
    rt_block: Vec<u32>,
    rt_code: Vec<u32>,
    rt_issuer: Vec<u32>,
    rt_rule: Vec<u32>,
    rt_ignored: Vec<bool>,
    /// The planner's scratch (sized for the brain at create; empty for a
    /// brain without a planner).
    planner: crate::plan::Planner,
    /// Node budget per life call across rows (`0` = none).
    plan_budget: u32,
    /// What the planner did in the last life call.
    plan_report: crate::plan::PlanReport,
}

/// What happened to one row of the last decision call
/// ([`CpuThinker::row_status`]). Codes 1 to 5 fail the row: it keeps its
/// last decision and counts in `rows_failed`. Codes 8 to 15 are decided
/// rows carrying a note; codes 16 and above, when added, fail the row.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RowStatus {
    /// Decided.
    #[default]
    Ok = 0,
    /// The observation row was short, long or not finite (or the adapter
    /// refused it).
    BadObservation = 1,
    /// A reserved word was set.
    ReservedSet = 2,
    /// `legal_count` above [`MAX_LEGAL_VERBS`].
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
    /// (finite features whose weighted sum overflows to +inf or -inf), so
    /// the row got the supervisor's fallback with score `0.0`, or the best
    /// of the verbs that stayed finite (see [`CpuThinker::nonfinite_rows`]
    /// and [`ThinkReport::rows_nonfinite`]). Not a failure.
    Nonfinite = 8,
}

impl RowStatus {
    /// Whether the row failed (kept its decision, counted in `rows_failed`).
    pub fn fails_row(self) -> bool {
        matches!(self as u32, 1..=5)
    }

    /// Whether a strict thinker refuses a batch with this row.
    pub fn is_bad(self) -> bool {
        self.fails_row() || self == Self::UnknownVerb
    }

    /// A decided row's scores were not finite.
    fn mark_nonfinite(&mut self) {
        if *self == Self::Ok {
            *self = Self::Nonfinite;
        }
    }

    /// A decided row turned out to have no legal verb.
    fn mark_no_legal(&mut self) {
        if *self == Self::Ok {
            *self = Self::NoLegalVerb;
        }
    }

    /// A short plain description.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::BadObservation => "bad observation row",
            Self::ReservedSet => "reserved word set",
            Self::TooManyLegal => "legal_count above MAX_LEGAL_VERBS",
            Self::BadMode => "mode the brain lacks",
            Self::BadStyle => "style the brain lacks",
            Self::UnknownVerb => "legal verb id outside the brain",
            Self::NoLegalVerb => "no legal verb",
            Self::Nonfinite => "decided, scores not finite",
        }
    }
}

/// Most threads [`CpuThinker::with_threads`] uses.
pub const MAX_THINKER_THREADS: u32 = 64;

/// Fewest rows a thread decides in one call: a smaller batch stays on the
/// caller's thread, where waking a worker would cost more than it saves.
pub const MIN_ROWS_PER_THREAD: u32 = 256;

/// Rows a decision call scores at a time (see `think_impl`): a batch of
/// independent rows is walked in tiles of this many, so the dozen passes
/// over a row's data all find it in the cache. 256 rows of the game's
/// candidates (1,156 bytes each) and of the workspace are a few hundred
/// kilobytes. Measured on a 2019 laptop CPU: tiles of 128 and of 256 rows
/// are as fast as each other, batches up to 1,024 rows cost the same as
/// before, and without tiles a 100,000-row batch of the sample role cost
/// about 1.5 times more per row.
const THINK_TILE_ROWS: usize = 256;

/// Largest `max_batch` and `max_trace` a [`CpuThinker`] accepts (16 777 216).
///
/// Checked before anything is allocated. Without it an absurd size from C
/// (e.g. `u32::MAX`) is not refused on every OS: macOS overcommits, so the
/// reservation succeeds and filling the buffers gets the process killed
/// (SIGKILL) instead of returning `CapacityExceeded`.
pub const MAX_THINKER_BATCH: u32 = 1 << 24;

/// Largest per-NPC table (1 048 576 entries): `max_residents` of a
/// [`LifeTable`], `rows` of a
/// [`MemoryTable`](crate::perception::MemoryTable), `population` of
/// [`Squads`](crate::Squads) and of a priority [`CrowdCursor`], `max_groups`
/// of an [`OrderBoard`].
///
/// Checked before anything is allocated; a larger size is
/// [`CoreError::CapacityExceeded`]. For the reason [`MAX_THINKER_BATCH`]
/// gives: `u32::MAX` asked for up to 2.9 TiB in one fallible reservation,
/// which an overcommitting OS may grant and then kill the process filling,
/// and a sanitizer's allocator aborts on. At this bound the largest single
/// array is a priority crowd's candidates (1.13 GiB at one frame of every
/// NPC) and a memory table's rows (744 MiB). It is above the census's own
/// largest population (1 000 000).
pub const MAX_POPULATION: u32 = 1 << 20;

impl CpuThinker {
    /// Allocate a fixed [`CpuThinker`] workspace for `brain` supporting up to
    /// `max_batch` rows per call and up to `max_trace` sampled traces per call.
    /// Both must be at most [`MAX_THINKER_BATCH`]; larger values return
    /// [`CoreError::CapacityExceeded`] without allocating.
    pub fn new(brain: &Brain, max_batch: u32, max_trace: u32) -> Result<Self> {
        if max_batch == 0 {
            return Err(CoreError::InvalidShape("max_batch must be >= 1"));
        }
        if max_batch > MAX_THINKER_BATCH || max_trace > MAX_THINKER_BATCH {
            return Err(CoreError::CapacityExceeded(
                "max_batch or max_trace above MAX_THINKER_BATCH",
            ));
        }
        let b = max_batch as usize;
        // Rows are as wide as this brain's inputs (its features and its own
        // curve columns). A hot-swapped brain with more curves has wider
        // rows; its first call grows the buffers (`ensure_input_width`).
        let f = brain.input_count() as usize;
        let a = brain.action_count() as usize;
        let mut max_dim = f.max(a);
        for l in 0..brain.num_layers() {
            if let Some((in_d, out_d)) = brain.layer_shape(l) {
                max_dim = max_dim.max(in_d as usize).max(out_d as usize);
            }
        }
        let layer_sig = shape_sig(brain);
        // Sizes come from the caller (C ABI). A failed allocation must return
        // CapacityExceeded, not abort the game process.
        let mul = |x: usize, y: usize| {
            x.checked_mul(y)
                .ok_or(CoreError::CapacityExceeded("CpuThinker size overflow"))
        };
        let scratch_len = mul(b, max_dim)?;
        let mut traces = Vec::new();
        traces
            .try_reserve_exact(max_trace as usize)
            .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_trace"))?;
        let mut trace_acc = Vec::new();
        trace_acc
            .try_reserve_exact(max_trace as usize)
            .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_trace"))?;
        Ok(Self {
            max_batch,
            max_trace,
            gpu_cutoff_rows: u32::MAX,
            feat_buf: try_filled(mul(b, f)?, 0.0f32)?,
            act_a: try_filled(scratch_len, 0.0f32)?,
            act_b: try_filled(scratch_len, 0.0f32)?,
            logits: try_filled(mul(b, a)?, 0.0f32)?,
            probs: try_filled(mul(b, a)?, 0.0f32)?,
            row_valid: try_filled(b, true)?,
            mask_buf: try_filled(mul(b, a)?, 0.0f32)?,
            best_t: try_filled(mul(b, a)?, u8::MAX)?,
            best_c: try_filled(mul(b, a)?, u16::MAX)?,
            conv_row: try_filled(
                (brain.feature_count() as usize + MAX_CURVES).max(crate::brain::MAX_BRAIN_IO),
                0.0f32,
            )?,
            tw_pairs: try_filled(
                mul(mul(MAX_STYLES, a)?, MAX_TOTAL_TARGET_FEATURES)?,
                (0u8, 0.0f32),
            )?,
            tw_curve: try_filled(
                mul(mul(MAX_STYLES, a)?, MAX_TOTAL_TARGET_FEATURES)?,
                u16::MAX,
            )?,
            tw_len: try_filled(mul(MAX_STYLES, a)?, 0u8)?,
            row_style: try_filled(b, 0u8)?,
            scored_rows: 0,
            scored_width: 0,
            raw_top: try_filled(b, 0u32)?,
            gate: try_filled(mul(b, a)?, 1.0f32)?,
            cons_mod: try_filled(a, 0.0f32)?,
            attr_acts: try_filled(mul(crate::brain::MAX_BRAIN_LAYERS, max_dim)?, 0.0f32)?,
            attr_grad: try_filled(mul(2, max_dim)?, 0.0f32)?,
            max_dim,
            input_width: f,
            layer_sig,
            num_layers: brain.num_layers(),
            traces,
            trace_acc,
            nonfinite_rows: 0,
            modes_out: try_filled(b, ModeState::default())?,
            mode_rows: 0,
            row_status: try_filled(b, RowStatus::Ok)?,
            status_rows: 0,
            strict: false,
            thinker_strict: false,
            call_strict: false,
            call_first_row: 0,
            last_tick: None,
            no_clock: false,
            pool: None,
            pick_verb: try_filled(b, NO_ID)?,
            pick_score: try_filled(b, 0.0f32)?,
            pick_reason: try_filled(b, TraceReason::Chosen)?,
            pick_nf: try_filled(b, false)?,
            pick_state: try_filled(b, 0u8)?,
            co_role: try_filled(b, NO_ID)?,
            co_tok: try_filled(b, NO_ID)?,
            hyst: try_filled(b, u8::MAX)?,
            co_idx: try_filled(b, 0u32)?,
            co_tgt: try_filled(b, 0u32)?,
            co_run: try_filled(b, (0u32, 0u32))?,
            rt_block: try_filled(b, NO_ID)?,
            rt_code: try_filled(b, NO_ORDER)?,
            rt_issuer: try_filled(b, NO_ID)?,
            rt_rule: try_filled(b, NO_ID)?,
            rt_ignored: try_filled(b, false)?,
            planner: crate::plan::Planner::for_brain(brain)?,
            plan_budget: 0,
            plan_report: crate::plan::PlanReport::default(),
        })
    }

    /// Make room for rows of `f` input columns. The workspace is sized for
    /// the brain it was created with; a hot-swapped brain of the same shape
    /// with more response curves has wider rows, and the first call with it
    /// grows the row buffers here, once (as the planner's scratch grows for
    /// a swapped brain). Every other call finds the room there and
    /// allocates nothing.
    fn ensure_input_width(&mut self, f: usize) -> Result<()> {
        if f <= self.input_width {
            return Ok(());
        }
        let b = self.max_batch as usize;
        let max_dim = self.max_dim.max(f);
        let len = |x: usize, y: usize| {
            x.checked_mul(y)
                .ok_or(CoreError::CapacityExceeded("CpuThinker size overflow"))
        };
        // Reserve everything before anything is resized: a failed
        // reservation leaves the workspace as it was.
        let mut grown = [
            (&mut self.feat_buf, len(b, f)?),
            (&mut self.act_a, len(b, max_dim)?),
            (&mut self.act_b, len(b, max_dim)?),
            (
                &mut self.attr_acts,
                len(crate::brain::MAX_BRAIN_LAYERS, max_dim)?,
            ),
            (&mut self.attr_grad, len(2, max_dim)?),
        ];
        for (buf, n) in &mut grown {
            buf.try_reserve_exact(n.saturating_sub(buf.len()))
                .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_batch"))?;
        }
        for (buf, n) in grown {
            if buf.len() < n {
                buf.resize(n, 0.0);
            }
        }
        self.max_dim = max_dim;
        self.input_width = f;
        Ok(())
    }

    /// Cap the planner's node expansions per life call across all rows
    /// (`0`, the default, = no cap). Rows are planned in batch order; a row
    /// that needs a plan when less than its brain's `plan_nodes` is left is
    /// deferred: it keeps its previous plan and plans in a later call. A row
    /// that does plan gets exactly the plan it would get without a budget.
    pub fn set_plan_budget(&mut self, nodes: u32) {
        self.plan_budget = nodes;
    }

    /// The planner's node budget per life call (`0` = none).
    pub fn plan_budget(&self) -> u32 {
        self.plan_budget
    }

    /// What the planner did in the last life call (all zero after any other
    /// call).
    pub fn plan_report(&self) -> crate::plan::PlanReport {
        self.plan_report
    }

    /// [`Self::new`] with `threads` threads deciding each batch (`0` = one
    /// per available core, at most [`MAX_THINKER_THREADS`]; `1` = the
    /// caller's thread only, exactly like [`Self::new`]).
    ///
    /// The extra `threads - 1` worker threads are created here, once, and
    /// park between calls: a decision call wakes them but never creates a
    /// thread. Each has its own workspace. A batch is split into contiguous
    /// chunks of at least [`MIN_ROWS_PER_THREAD`] rows (smaller batches stay
    /// on the caller's thread); rows are independent, so decisions, reports
    /// and traces are bit-identical to one thread. [`Self::think_batch_life`]
    /// always runs on the caller's thread (residents share one table). Use
    /// `threads = 1` when the game forbids a library's own threads.
    pub fn with_threads(
        brain: &Brain,
        max_batch: u32,
        max_trace: u32,
        threads: u32,
    ) -> Result<Self> {
        let mut th = Self::new(brain, max_batch, max_trace)?;
        let n = match threads {
            0 => std::thread::available_parallelism().map_or(1, |n| n.get() as u32),
            n => n,
        }
        .min(MAX_THINKER_THREADS);
        // A thinker that can never get a batch big enough to split starts no thread.
        if n > 1 && max_batch >= 2 * MIN_ROWS_PER_THREAD {
            let chunk = max_batch
                .div_ceil(n)
                .max(2 * MIN_ROWS_PER_THREAD)
                .min(max_batch);
            th.pool = Some(crate::pool::ThinkPool::new(
                brain,
                n as usize - 1,
                chunk,
                max_trace,
            )?);
        }
        Ok(th)
    }

    /// Threads deciding each batch: `1` + the worker threads.
    pub fn threads(&self) -> u32 {
        1 + self.pool.as_ref().map_or(0, |p| p.workers() as u32)
    }

    /// Maximum batch rows this thinker was sized for at creation.
    pub fn max_batch(&self) -> u32 {
        self.max_batch
    }

    /// Maximum sampled trace entries this thinker records per call.
    pub fn max_trace(&self) -> u32 {
        self.max_trace
    }

    /// Batch-size cutoff below which batches must stay on the deterministic CPU thinker.
    pub fn gpu_cutoff_rows(&self) -> u32 {
        self.gpu_cutoff_rows
    }

    /// Set the measured batch-size cutoff (`batch_rows < cutoff` stays on the CPU thinker).
    pub fn set_gpu_cutoff_rows(&mut self, cutoff: u32) {
        self.gpu_cutoff_rows = cutoff;
    }

    /// Returns `true` only if `batch_rows >= gpu_cutoff_rows()`.
    pub fn should_use_gpu(&self, batch_rows: u32) -> bool {
        batch_rows >= self.gpu_cutoff_rows
    }

    /// Rows of the most recent call where a legal verb's logit or score was
    /// not finite (for example features that are each finite but whose
    /// weighted sum overflows: to +inf, so the softmax is NaN, or to -inf).
    /// Such a row still gets a decision, the supervisor's fallback with
    /// score `0.0` or the best verb that stayed finite, so callers that must
    /// know, like the hot-swap replay, check this count. The report of the
    /// call carries it too ([`ThinkReport::rows_nonfinite`]).
    pub fn nonfinite_rows(&self) -> u32 {
        self.nonfinite_rows
    }

    /// Sampled trace entries recorded during the most recent [`Self::think_batch`] call.
    pub fn traces(&self) -> &[TraceEntry] {
        &self.traces
    }

    /// Every row's mode after the most recent [`Self::think_batch`],
    /// [`Self::think_batch_life`] or [`Self::think_batch_with_logits`] call
    /// (threads included), one [`ModeState`] per row in batch order: store
    /// each and send its `mode_id` and `mode_age_pulses` back in the NPC's
    /// next candidates row. A failed row keeps what it sent. All zero for a
    /// brain without modes. Empty after a [`Self::think_budget`] frame
    /// (its rows span several calls: decide a mode brain's rows with plain
    /// calls) or a call that returned an error.
    pub fn row_modes(&self) -> &[ModeState] {
        &self.modes_out[..self.mode_rows as usize]
    }

    /// Every row's [`RowStatus`] after the most recent decision call, in
    /// batch order (threads included). After a strict refusal it holds the
    /// whole batch's checks. Empty after a [`Self::think_budget`] frame or a
    /// call that failed before looking at rows.
    pub fn row_status(&self) -> &[RowStatus] {
        &self.row_status[..self.status_rows as usize]
    }

    /// The first row of the most recent call whose status
    /// [`RowStatus::is_bad`], with that status.
    pub fn first_bad_row(&self) -> Option<(u32, RowStatus)> {
        self.row_status()
            .iter()
            .position(|s| s.is_bad())
            .map(|r| (r as u32, self.row_status[r]))
    }

    /// Strict mode: a call with a bad row ([`RowStatus::is_bad`], unknown
    /// verb ids included) returns [`CoreError::InvalidRow`] for the first
    /// one and decides nothing, instead of failing just that row. Off by
    /// default. A [`Self::think_budget`] frame stops at the chunk with the
    /// bad row; the chunks before it are decided.
    pub fn set_strict(&mut self, strict: bool) {
        self.strict = strict;
    }

    /// Whether strict mode is on.
    pub fn strict(&self) -> bool {
        self.strict
    }

    /// Every verb's score for `row` of the most recent call: the softmax
    /// probability of each brain action (`action_count()` values, by action
    /// id); a verb outside the legal list scores 0. The decision's `score` is
    /// the chosen verb's value divided by the sum over the legal verbs. This
    /// is what a trace viewer draws as score bars. `None` for a row the call
    /// did not score in this workspace: a row past the batch, a failed row or
    /// a row with no legal verb (both keep their decision), or any row of a
    /// call that ran on worker threads (use a one-thread thinker to inspect).
    pub fn row_scores(&self, row: u32) -> Option<&[f32]> {
        if row >= self.scored_rows || !self.row_valid[row as usize] {
            return None;
        }
        let a = self.layer_sig[self.num_layers - 1].1 as usize;
        self.probs.get(row as usize * a..(row as usize + 1) * a)
    }

    /// The input columns `row` of the most recent call was scored on: the
    /// brain's features after the adapter, then each curve or `times`
    /// column (`input_count()` values, as `EKT_NAME_INPUT` names them).
    /// Two machines whose decisions for a row differ compare these first:
    /// a column that differs is the input that diverged
    /// ([`crate::statehash::inputs_hash`] compares a row in one number).
    /// `None` exactly where [`Self::row_scores`] is.
    pub fn row_inputs(&self, row: u32) -> Option<&[f32]> {
        if row >= self.scored_rows || !self.row_valid[row as usize] {
            return None;
        }
        let f = self.scored_width as usize;
        self.feat_buf.get(row as usize * f..(row as usize + 1) * f)
    }

    /// Run a deterministic, zero-allocation CPU batch decision pass over `batch_rows` NPCs.
    ///
    /// * If `adapter` is `Some(ad)`, each row of `raw_or_features` has `row_stride` floats
    ///   and is adapted via [`ObservationAdapter::adapt_row`]. A row with `row_stride == 0`
    ///   or containing `+/-Inf` fails adaptation, increments `rows_failed`, and keeps the
    ///   NPC's existing entry in `out_decisions[r]`.
    /// * If `adapter` is `None`, `raw_or_features` is `[batch_rows * feature_count]` direct
    ///   features (any row containing non-finite floats fails and keeps its previous decision).
    /// * `out_decisions` is in/out: it holds each NPC's last decision on entry, and a
    ///   row that fails (bad observation or no legal verb) keeps it unchanged.
    /// * `state_version` is the game's world version for this batch; it is echoed in
    ///   [`ThinkReport::state_version`] for [`apply_decisions`].
    /// * Returns a [`ThinkReport`] with `measured_cpu_ns` measured via
    ///   [`std::time::Instant::now`] (0 on `wasm32-unknown-unknown`, which has no clock).
    #[allow(clippy::too_many_arguments)]
    pub fn think_batch(
        &mut self,
        brain: &Brain,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        out_decisions: &mut [Decision],
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        // IEEE-default float modes for the whole call (see fpenv).
        let _fp = crate::fpenv::FpGuard::new();
        self.think_plain(
            brain,
            state_version,
            adapter,
            raw_or_features,
            row_stride,
            candidates,
            out_decisions,
            batch_rows,
        )
    }

    /// [`Self::think_batch`] without the float-mode guard (the caller holds it).
    #[allow(clippy::too_many_arguments)]
    fn think_plain(
        &mut self,
        brain: &Brain,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        out_decisions: &mut [Decision],
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        let parallel = self.pool.is_some()
            && batch_rows as usize >= 2 * MIN_ROWS_PER_THREAD as usize
            && self.inputs_ok(
                brain,
                adapter,
                row_stride,
                candidates,
                out_decisions,
                batch_rows,
            );
        if parallel && self.strict {
            // Workers decide their chunks independently: check every row
            // here first, so a refused batch decides nothing.
            self.check_rows(brain, adapter, raw_or_features, row_stride, candidates)?;
        }
        if parallel {
            return self.think_parallel(
                brain,
                state_version,
                adapter,
                raw_or_features,
                row_stride,
                candidates,
                out_decisions,
                batch_rows,
            );
        }
        self.think_impl(
            brain,
            state_version,
            adapter,
            Inputs::F32(raw_or_features),
            row_stride,
            candidates,
            out_decisions,
            batch_rows,
            None,
            None,
            None,
            None,
            Extras::default(),
        )
    }

    /// [`Self::think_batch`] with the MLP logits computed elsewhere (the GPU
    /// profile, `GpuThinker`): `logits` is `[batch_rows,
    /// action_count]`, the pre-softmax scores of every verb for every row, as
    /// the brain's layers (style slices included) would produce from the
    /// adapted features of this call. Everything else, the adapter, the
    /// masks, the life clocks, the switch cost, the target terms, the softmax,
    /// the supervisor and the three ids, runs here with the same code as the
    /// CPU path, so the ids are the CPU thinker's whenever the logits are.
    /// The report says `used_gpu = 1`. Allocates nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn think_batch_with_logits(
        &mut self,
        brain: &Brain,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        out_decisions: &mut [Decision],
        batch_rows: u32,
        logits: &[f32],
    ) -> Result<ThinkReport> {
        // IEEE-default float modes for the whole call (see fpenv).
        let _fp = crate::fpenv::FpGuard::new();
        self.think_impl(
            brain,
            state_version,
            adapter,
            Inputs::F32(raw_or_features),
            row_stride,
            candidates,
            out_decisions,
            batch_rows,
            None,
            Some(logits),
            None,
            None,
            Extras::default(),
        )
    }

    /// Decide the next frame of a population's NPCs, starting where
    /// `cursor`'s last frame stopped, and return: the cursor's fixed row
    /// count (the default), or with a wall-clock cursor
    /// ([`CrowdCursor::with_wall_clock_budget`]) as many as fit in
    /// `budget_ns`.
    ///
    /// `raw_or_features`, `candidates` and `decisions` hold the whole
    /// population (`cursor.population()` rows, laid out as for
    /// [`Self::think_batch`]); `decisions` is in/out, and NPCs not reached
    /// this frame keep their entry. The walk wraps at the end of the
    /// population. A frame splits its rows into calls of at most
    /// `max_batch` (each one a [`Self::think_batch`], so worker threads
    /// apply). [`Self::traces`] holds the frame's sampled traces (first
    /// `max_trace`). Allocates nothing.
    ///
    /// A fixed-rows cursor ignores time (`budget_ns` may be `0`) and decides
    /// exactly its row count: repeatable. A wall-clock cursor needs
    /// `budget_ns > 0`; its frame always decides at least one NPC and before
    /// each call stops if the measured rate says the next rows would not
    /// fit, a frame that overruns shrinks the cursor's next row cap and one
    /// that finishes early raises it, and the report's `wall_clock` is `1`
    /// (not repeatable).
    ///
    /// Several brains share one frame budget by subtracting each report's
    /// `spent_ns` before the next brain's call.
    ///
    /// A cursor in priority mode ([`CrowdCursor::with_priority`]) replaces the
    /// walk: the frame's rows are the ones with the highest `priority +
    /// starvation_boost * frames_since_think`, gathered into the cursor's
    /// scratch (its `row_stride` must be this call's `row_stride` with an
    /// adapter, the brain's feature count without), decided most
    /// important first, and scattered back. The report's `first_row` is
    /// `u32::MAX`; apply with [`crate::apply_budget_rows`] and
    /// [`CrowdCursor::decided_rows`]. Traces are in decided order.
    #[allow(clippy::too_many_arguments)]
    pub fn think_budget(
        &mut self,
        brain: &Brain,
        cursor: &mut CrowdCursor,
        budget_ns: u64,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        decisions: &mut [Decision],
    ) -> Result<BudgetReport> {
        // IEEE-default float modes for the whole call (see fpenv).
        let _fp = crate::fpenv::FpGuard::new();
        let t0 = Instant::now();
        let pop = cursor.population() as usize;
        if candidates.len() != pop {
            return Err(CoreError::LengthMismatch {
                expected: pop,
                got: candidates.len(),
            });
        }
        if decisions.len() != pop {
            return Err(CoreError::LengthMismatch {
                expected: pop,
                got: decisions.len(),
            });
        }
        if let Some(ad) = adapter {
            // Checked here too, before the row offsets below use it.
            if row_stride != ad.num_fields() as usize {
                return Err(CoreError::LengthMismatch {
                    expected: ad.num_fields() as usize,
                    got: row_stride,
                });
            }
        }
        let fixed = cursor.fixed_rows() > 0;
        if !fixed && budget_ns == 0 {
            return Err(CoreError::InvalidShape(
                "budget_ns must be > 0 (or give the cursor fixed rows)",
            ));
        }
        let per_row = match adapter {
            Some(_) => row_stride,
            None => brain.feature_count() as usize,
        };
        let prioritized = cursor.is_prioritized();
        if prioritized && cursor.row_stride() != per_row {
            return Err(CoreError::LengthMismatch {
                expected: cursor.row_stride(),
                got: per_row,
            });
        }
        let planned = cursor.plan_rows() as usize;
        let mut rep = BudgetReport {
            first_row: if prioritized {
                u32::MAX
            } else {
                cursor.next_row()
            },
            budget_ns: if fixed { 0 } else { budget_ns },
            wall_clock: u32::from(!fixed),
            state_version,
            ..BudgetReport::default()
        };
        self.trace_acc.clear();
        let mut nonfinite = 0u32;
        let mut done = 0usize;
        let mut pos = cursor.next_row() as usize;
        if prioritized {
            cursor.select(planned);
            cursor.gather(raw_or_features, candidates, decisions)?;
        }
        // In priority mode `pos` walks the gathered scratch instead.
        let total = if prioritized {
            cursor.selected()
        } else {
            planned
        };
        if prioritized {
            pos = 0;
        }
        while done < total {
            let mut n = (total - done).min(self.max_batch as usize);
            if !prioritized {
                n = n.min(pop - pos);
            }
            if !fixed {
                let left = budget_ns as f64 - t0.elapsed().as_nanos() as f64;
                n = n.min(cursor.rows_fitting(left) as usize);
                if done == 0 {
                    // Every frame moves the crowd by at least one NPC.
                    n = n.max(1);
                }
                if n == 0 {
                    break;
                }
            }
            let tc = Instant::now();
            let r = if prioritized {
                let (sraw, scands, sdecs) = cursor.scratch();
                self.think_batch(
                    brain,
                    state_version,
                    adapter,
                    &sraw[pos * per_row..(pos + n) * per_row],
                    row_stride,
                    &scands[pos..pos + n],
                    &mut sdecs[pos..pos + n],
                    n as u32,
                )?
            } else {
                let lo = pos.saturating_mul(per_row).min(raw_or_features.len());
                let hi = (pos + n).saturating_mul(per_row).min(raw_or_features.len());
                self.think_batch(
                    brain,
                    state_version,
                    adapter,
                    &raw_or_features[lo..hi],
                    row_stride,
                    &candidates[pos..pos + n],
                    &mut decisions[pos..pos + n],
                    n as u32,
                )?
            };
            cursor.measure(
                n as u32,
                tc.elapsed().as_nanos().min(u64::MAX as u128) as u64,
            );
            rep.rows_processed += r.rows_processed;
            rep.rows_failed += r.rows_failed;
            rep.rows_no_legal += r.rows_no_legal;
            rep.chunks += 1;
            nonfinite += self.nonfinite_rows;
            let room = self.max_trace as usize - self.trace_acc.len();
            let take = self.traces.len().min(room);
            self.trace_acc.extend_from_slice(&self.traces[..take]);
            done += n;
            pos = if prioritized {
                pos + n
            } else {
                (pos + n) % pop
            };
        }
        if prioritized {
            cursor.scatter(done, decisions)?;
        }
        std::mem::swap(&mut self.traces, &mut self.trace_acc);
        self.nonfinite_rows = nonfinite;
        // A frame's rows span several calls: no per-row modes to read.
        self.mode_rows = 0;
        self.status_rows = 0;
        let spent = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        rep.overrun = u32::from(cursor.finish(done as u32, planned as u32, budget_ns, spent));
        rep.rows_decided = done as u32;
        rep.trace_count = self.traces.len() as u32;
        rep.next_row = cursor.next_row();
        rep.next_row_cap = cursor.row_cap();
        rep.spent_ns = spent;
        Ok(rep)
    }

    /// Step 2 under `scoring = considerations`: each valid row's verb
    /// scores into `self.logits`, their best targets into `self.best_t`, and
    /// the same scores into `self.gate` (a score of 0 is a veto).
    ///
    /// A verb's score is `weight * product`, the product taken in a fixed
    /// order: start at 1, multiply by each of its `consider` lines in file
    /// order, then (for each legal target, lowest slot first) by each of its
    /// target lines in target-feature order; the target with the highest
    /// product wins (the first on ties). Every factor is
    /// [`crate::brain::consideration_factor`] of its curve output. A verb
    /// without target lines aims at the best game-scored target and its
    /// score is not changed by it; a verb with target lines but no legal
    /// target keeps the product of its other considerations.
    // `r` is the batch row in every buffer here (see `think_impl`).
    #[allow(clippy::needless_range_loop)]
    fn consideration_scores(
        &mut self,
        brain: &Brain,
        candidates: &[NpcCandidates],
        lo: usize,
        hi: usize,
        cset: Option<&args::CandidateSet<'_>>,
        extra: Option<ExtraTargetFeatures<'_>>,
    ) {
        let a = brain.action_count() as usize;
        let f = brain.input_count() as usize;
        for (v, m) in self.cons_mod.iter_mut().enumerate().take(a) {
            *m = crate::brain::consideration_mod_factor(brain.consideration_count(v));
        }
        let considers = brain.considers();
        let tcurves = brain.target_curves();
        for r in lo..hi {
            let cand = &candidates[r];
            let row = &mut self.logits[r * a..(r + 1) * a];
            let bt = &mut self.best_t[r * a..(r + 1) * a];
            if !self.row_valid[r] {
                row.fill(0.0);
                bt.fill(u8::MAX);
                self.best_c[r * a..(r + 1) * a].fill(u16::MAX);
                self.gate[r * a..(r + 1) * a].fill(0.0);
                continue;
            }
            row.fill(1.0);
            let feats = &self.feat_buf[r * f..(r + 1) * f];
            for c in considers {
                let v = c.action as usize;
                row[v] *= crate::brain::consideration_factor(
                    c.kind.apply(feats[c.feature as usize]),
                    self.cons_mod[v],
                );
            }
            let st = u32::from(self.row_style[r]);
            let sbase = st as usize * a;
            let weight = brain.layer_bias_styled(st, 0).unwrap_or(&[]);
            if let Some(cs) = cset {
                // Candidate scoring: the row's run replaces its target slots.
                let first = cs.runs[r].first as usize;
                let list = cs.row(r);
                #[allow(clippy::needless_range_loop)] // `v` also indexes the style's tables
                for v in 0..a {
                    let n = self.tw_len[sbase + v] as usize;
                    let pairs = &self.tw_pairs[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..n];
                    let pcurves = &self.tw_curve[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..n];
                    let base = row[v];
                    let mut slot = u16::MAX;
                    let mut best = 0.0f32;
                    for (i, c) in list.iter().enumerate() {
                        if c.action_id != NO_ID && c.action_id as usize != v {
                            continue;
                        }
                        let p = if n == 0 {
                            // Without target lines: best game score.
                            if c.score.is_finite() {
                                c.score
                            } else {
                                f32::NEG_INFINITY
                            }
                        } else {
                            let mut p = base;
                            for (&(k, _), &ci) in pairs.iter().zip(pcurves) {
                                let k = k as usize;
                                let x = if k < MAX_TARGET_FEATURES {
                                    c.features[k]
                                } else {
                                    extra.map_or(0.0, |ex| ex.cand_val(first + i, k))
                                };
                                let y = tcurves.get(ci as usize).map_or(x, |cv| cv.kind.apply(x));
                                p *= crate::brain::consideration_factor(y, self.cons_mod[v]);
                            }
                            p
                        };
                        if slot == u16::MAX || p > best {
                            best = p;
                            slot = i as u16;
                        }
                    }
                    self.best_c[r * a + v] = slot;
                    if n > 0 && slot != u16::MAX {
                        row[v] = best;
                    }
                    row[v] *= weight.get(v).copied().unwrap_or(1.0);
                }
                self.gate[r * a..(r + 1) * a].copy_from_slice(row);
                continue;
            }
            let (legal_slots, hs) = hyst_slots(cand, self.hyst[r]);
            let co = brain.coordination();
            let keep_t = co.target_keep_bonus + co.target_switch_cost;
            // Verbs without target lines: best game score, first slot on
            // ties, a non-finite score ranking last (as under utility).
            let mut plain_slot = u8::MAX;
            let mut plain_best = f32::NEG_INFINITY;
            let mut bits = legal_slots;
            while bits != 0 {
                let t = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let term = cand.target_scores[t];
                let term = if term.is_finite() {
                    term
                } else {
                    f32::NEG_INFINITY
                };
                let term = if t == hs { term + keep_t } else { term };
                if plain_slot == u8::MAX || term > plain_best {
                    plain_best = term;
                    plain_slot = t as u8;
                }
            }
            for v in 0..a {
                let n = self.tw_len[sbase + v] as usize;
                if n == 0 {
                    bt[v] = plain_slot;
                } else {
                    let pairs = &self.tw_pairs[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..n];
                    let pcurves = &self.tw_curve[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..n];
                    let base = row[v];
                    let mut slot = u8::MAX;
                    let mut best = 0.0f32;
                    let mut best_rank = 0.0f32;
                    let mut bits = legal_slots;
                    while bits != 0 {
                        let t = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let tfs =
                            &cand.target_features[t * MAX_TARGET_FEATURES..][..MAX_TARGET_FEATURES];
                        let mut p = base;
                        for (&(k, _), &ci) in pairs.iter().zip(pcurves) {
                            let k = k as usize;
                            let x = if k < MAX_TARGET_FEATURES {
                                tfs[k]
                            } else {
                                extra.map_or(0.0, |ex| ex.row_val(r, t, k))
                            };
                            let y = tcurves.get(ci as usize).map_or(x, |c| c.kind.apply(x));
                            p *= crate::brain::consideration_factor(y, self.cons_mod[v]);
                        }
                        let rank = if t == hs { p + keep_t } else { p };
                        if slot == u8::MAX || rank > best_rank {
                            best_rank = rank;
                            best = p;
                            slot = t as u8;
                        }
                    }
                    bt[v] = slot;
                    if slot != u8::MAX {
                        row[v] = best;
                    }
                }
                row[v] *= weight.get(v).copied().unwrap_or(1.0);
            }
            self.gate[r * a..(r + 1) * a].copy_from_slice(row);
        }
    }

    /// The probabilities under `scoring = considerations`, from the masked
    /// scores in `self.logits` (masked verbs are `-inf`): with `temperature
    /// > 0` a softmax of `score / temperature` (through the engine's own
    /// `exp`); with `temperature = 0` all of it on the best legal score (the
    /// lowest action id on ties). `self.gate` is the scratch row.
    fn consideration_probs(&mut self, brain: &Brain, lo: usize, hi: usize) -> Result<()> {
        let a = brain.action_count() as usize;
        let t = brain.temperature();
        let n = lo * a..hi * a;
        if t > 0.0 {
            for (g, &l) in self.gate[n.clone()].iter_mut().zip(&self.logits[n.clone()]) {
                *g = l / t;
            }
            return cpu::softmax_rows(&self.gate[n.clone()], &mut self.probs[n], a);
        }
        for r in lo..hi {
            let row = &self.logits[r * a..(r + 1) * a];
            let p = &mut self.probs[r * a..(r + 1) * a];
            p.fill(0.0);
            let mut best: Option<usize> = None;
            for (v, &x) in row.iter().enumerate() {
                if x > f32::NEG_INFINITY && best.is_none_or(|i| x > row[i]) {
                    best = Some(v);
                }
            }
            if let Some(i) = best {
                p[i] = 1.0;
            }
        }
        Ok(())
    }

    /// Step 2 of a call, for rows `lo..hi`: the forward MLP pass over their
    /// rows of `self.feat_buf` into `self.logits`, in pre-allocated ping-pong buffers (zero
    /// heap allocation). Rows are processed in runs of equal style, each run
    /// with that style's weight slice.
    fn mlp_logits(&mut self, brain: &Brain, lo: usize, hi: usize) -> Result<()> {
        let f = brain.input_count() as usize;
        let num_layers = brain.num_layers();
        self.act_a[lo * f..hi * f].copy_from_slice(&self.feat_buf[lo * f..hi * f]);
        let mut cur_in_a = true;
        for l in 0..num_layers - 1 {
            let (in_d, out_d) = brain
                .layer_shape(l)
                .ok_or(CoreError::ShapeMismatch("brain layer missing"))?;
            let (in_d, out_d) = (in_d as usize, out_d as usize);
            let (src, dst) = if cur_in_a {
                (&self.act_a, &mut self.act_b)
            } else {
                (&self.act_b, &mut self.act_a)
            };
            let mut start = lo;
            while start < hi {
                let st = self.row_style[start];
                let mut end = start + 1;
                while end < hi && self.row_style[end] == st {
                    end += 1;
                }
                let w = brain
                    .layer_weights_styled(u32::from(st), l)
                    .ok_or(CoreError::ShapeMismatch("brain layer missing"))?;
                let bias = brain
                    .layer_bias_styled(u32::from(st), l)
                    .ok_or(CoreError::ShapeMismatch("brain layer missing"))?;
                cpu::matmul_bias_relu(
                    &src[start * in_d..end * in_d],
                    w,
                    bias,
                    &mut dst[start * out_d..end * out_d],
                    end - start,
                    in_d,
                    out_d,
                )?;
                start = end;
            }
            cur_in_a = !cur_in_a;
        }
        let (in_last, out_last) = brain
            .layer_shape(num_layers - 1)
            .ok_or(CoreError::ShapeMismatch("brain layer missing"))?;
        let (in_last, out_last) = (in_last as usize, out_last as usize);
        let out = lo * out_last..hi * out_last;
        let last_hidden = if cur_in_a {
            &self.act_a[..hi * in_last]
        } else {
            &self.act_b[..hi * in_last]
        };
        let mut start = lo;
        while start < hi {
            let st = self.row_style[start];
            let mut end = start + 1;
            while end < hi && self.row_style[end] == st {
                end += 1;
            }
            let w_last = brain
                .layer_weights_styled(u32::from(st), num_layers - 1)
                .ok_or(CoreError::ShapeMismatch("brain layer missing"))?;
            let b_last = brain
                .layer_bias_styled(u32::from(st), num_layers - 1)
                .ok_or(CoreError::ShapeMismatch("brain layer missing"))?;
            cpu::matmul(
                &last_hidden[start * in_last..end * in_last],
                w_last,
                &mut self.logits[start * out_last..end * out_last],
                end - start,
                in_last,
                out_last,
            )?;
            cpu::add_bias(
                &self.logits[start * out_last..end * out_last],
                b_last,
                &mut self.probs[start * out_last..end * out_last],
            )?;
            start = end;
        }
        // The bias went through `probs` as a temporary before `softmax_rows`.
        self.logits[out.clone()].copy_from_slice(&self.probs[out]);
        Ok(())
    }

    /// The strict pre-check of a threaded call: every row's status into
    /// `row_status` (the features go to scratch), and the first bad row as
    /// an error.
    fn check_rows(
        &mut self,
        brain: &Brain,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
    ) -> Result<()> {
        let fc = brain.feature_count() as usize;
        let a = brain.action_count() as usize;
        let dst = &mut self.feat_buf[..fc];
        for (r, cand) in candidates.iter().enumerate() {
            let raw = row_slice(raw_or_features, adapter, row_stride, fc, r);
            let style_ok = start_style(brain, cand).is_some();
            self.row_status[r] = check_row(brain, adapter, raw, cand, style_ok, a, dst);
        }
        self.status_rows = candidates.len() as u32;
        match self.first_bad_row() {
            Some((row, status)) => Err(self.bad_row(row, status, candidates)),
            None => Ok(()),
        }
    }

    /// The refusal at `row` of `candidates`: [`CoreError::BadRow`] for a
    /// strict call (with the batch row and its `npc_id`), else
    /// [`CoreError::InvalidRow`] (a strict thinker).
    #[inline(never)]
    fn bad_row(&self, row: u32, status: RowStatus, candidates: &[NpcCandidates]) -> CoreError {
        match self.call_strict {
            true => CoreError::BadRow {
                row: self.call_first_row + row,
                npc_id: candidates.get(row as usize).map_or(NO_ID, |c| c.npc_id),
                status,
            },
            false => CoreError::InvalidRow { row, status },
        }
    }

    /// The call-level checks of [`Self::think_impl`]. A batch that fails one
    /// takes the single-threaded path, which returns the error.
    fn inputs_ok(
        &self,
        brain: &Brain,
        adapter: Option<&ObservationAdapter>,
        row_stride: usize,
        candidates: &[NpcCandidates],
        out_decisions: &[Decision],
        batch_rows: u32,
    ) -> bool {
        let b = batch_rows as usize;
        batch_rows >= 1
            && batch_rows <= self.max_batch
            && brain.num_layers() == self.num_layers
            && shape_sig(brain) == self.layer_sig
            && brain.target_feature_names().len() <= MAX_TARGET_FEATURES
            && candidates.len() == b
            && out_decisions.len() == b
            && adapter.is_none_or(|ad| {
                row_stride == ad.num_fields() as usize
                    && ad.feature_count == brain.feature_count() as usize
                    && ad.schema_version == brain.schema_version()
                    && ad.brain_features.as_slice() == brain.feature_names()
            })
    }

    /// [`Self::think_batch`] split across the worker threads: this thread
    /// decides the first chunk, worker `i` the chunk after it. Sums the
    /// reports and concatenates the traces in row order (first `max_trace`),
    /// which is exactly what one thread would have recorded.
    // Out of line, as `think_impl` (see fpenv).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn think_parallel(
        &mut self,
        brain: &Brain,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        out_decisions: &mut [Decision],
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        let t0 = (!self.no_clock).then(Instant::now);
        let b = batch_rows as usize;
        // think_batch only comes here with a pool.
        let Some(pool) = self.pool.take() else {
            debug_assert!(false, "think_parallel without a pool");
            return self.think_impl(
                brain,
                state_version,
                adapter,
                Inputs::F32(raw_or_features),
                row_stride,
                candidates,
                out_decisions,
                batch_rows,
                None,
                None,
                None,
                None,
                Extras::default(),
            );
        };
        // Rows past the first chunk are scored in the workers' workspaces.
        self.scored_rows = 0;
        // At least MIN rows per chunk, so a chunk is never more than
        // ceil(max_batch / threads) rows or 1.5 * MIN: within the workers'
        // workspaces (sized at creation).
        let chunks = (pool.workers() + 1)
            .min(b / MIN_ROWS_PER_THREAD as usize)
            .max(1);
        let chunk = b.div_ceil(chunks);
        let per_row = match adapter {
            Some(_) => row_stride,
            None => brain.feature_count() as usize,
        };
        let (head, tail) = out_decisions.split_at_mut(chunk);
        let job = pool.dispatch(
            brain,
            adapter,
            raw_or_features,
            per_row,
            row_stride,
            candidates,
            tail,
            chunk,
            chunk,
            state_version,
        );
        let raw_head = &raw_or_features[..(chunk * per_row).min(raw_or_features.len())];
        let mine = self.think_impl(
            brain,
            state_version,
            adapter,
            Inputs::F32(raw_head),
            row_stride,
            &candidates[..chunk],
            head,
            chunk as u32,
            None,
            None,
            None,
            None,
            Extras::default(),
        );
        let mut first_err: Option<CoreError> = None;
        let mut rep = match mine {
            Ok(r) => r,
            Err(e) => {
                first_err = Some(e);
                ThinkReport::default()
            }
        };
        let max_trace = self.max_trace as usize;
        let traces = &mut self.traces;
        let nonfinite = &mut self.nonfinite_rows;
        let modes_out = &mut self.modes_out;
        let status_out = &mut self.row_status;
        job.wait(|i, w| {
            match w.result.take() {
                Some(Ok(r)) => {
                    // Worker `i` decided the rows after the head chunk.
                    let start = chunk * (i + 1);
                    if let Some(dst) = modes_out.get_mut(start..start + w.modes.len()) {
                        dst.copy_from_slice(w.modes);
                    }
                    if let Some(dst) = status_out.get_mut(start..start + w.status.len()) {
                        dst.copy_from_slice(w.status);
                    }
                    *nonfinite += w.nonfinite_rows;
                    rep.rows_processed += r.rows_processed;
                    rep.rows_nonfinite += r.rows_nonfinite;
                    rep.rows_failed += r.rows_failed;
                    rep.rows_no_legal += r.rows_no_legal;
                    let room = max_trace - traces.len();
                    traces.extend_from_slice(&w.traces[..w.traces.len().min(room)]);
                }
                // The first error in row order, as one thread would return.
                Some(Err(e)) if first_err.is_none() => first_err = Some(e),
                Some(Err(_)) | None => {}
            }
        });
        self.pool = Some(pool);
        // Scores of a threaded call are spread over the workspaces: not inspectable.
        self.scored_rows = 0;
        if let Some(e) = first_err {
            self.status_rows = 0;
            return Err(e);
        }
        self.status_rows = batch_rows;
        rep.trace_count = self.traces.len() as u32;
        rep.measured_cpu_ns = t0.map_or(0, |t| t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        rep.state_version = state_version;
        rep.used_threads = 1;
        self.mode_rows = batch_rows;
        Ok(rep)
    }

    /// [`Self::think_batch`] with long-term life.
    ///
    /// `residents[r]` is row `r`'s index in `life`; each resident may appear
    /// at most once per batch (not checked: a repeated resident is not UB, but
    /// its second row sees the first row's goal pass). For every valid row that
    /// has at least one legal verb, in this order:
    /// 1. the life-goal clock runs if it is due ([`LifeTable`]): no goal,
    ///    goal complete, deadline passed, or the row's interrupt flag started
    ///    or cleared;
    /// 2. every verb's score gets `goal_weight * advance[goal][verb]`, plus
    ///    `plan_bonus` for the plan's next step, before the switch cost and
    ///    the supervisor;
    /// 3. the chosen verb advances the goal's progress and plan step.
    ///
    /// The trace takes `goal_id`, `plan_step` and the goal's age from `life`,
    /// not from the candidates (when the brain has goals), and says
    /// `ResumedGoal` on the pulse a paused goal comes back, unless the
    /// supervisor's `Interrupt` or `SupervisorVeto` applies that pulse. `pulse`
    /// is the game's sim pulse counter (it drives deadlines). Allocates
    /// nothing. Failed rows and rows with no legal verb do not touch their
    /// resident.
    #[allow(clippy::too_many_arguments)]
    pub fn think_batch_life(
        &mut self,
        brain: &Brain,
        life: &mut LifeTable,
        residents: &[u32],
        pulse: u64,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        out_decisions: &mut [Decision],
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        // IEEE-default float modes for the whole call (see fpenv).
        let _fp = crate::fpenv::FpGuard::new();
        if residents.len() != batch_rows as usize {
            return Err(CoreError::LengthMismatch {
                expected: batch_rows as usize,
                got: residents.len(),
            });
        }
        if residents.iter().any(|&r| r >= life.max_residents()) {
            return Err(CoreError::InvalidId("resident index out of range"));
        }
        self.think_impl(
            brain,
            state_version,
            adapter,
            Inputs::F32(raw_or_features),
            row_stride,
            candidates,
            out_decisions,
            batch_rows,
            Some((life, residents, pulse)),
            None,
            None,
            None,
            Extras::default(),
        )
    }

    /// [`Self::think_batch`] for a squad (brain format 16, see
    /// [`crate::coord`]): the brain's `token`, `role` and target hysteresis
    /// lines coordinate the rows of this batch.
    ///
    /// `squad` holds one [`SquadRow`] per row, kept by the game beside the
    /// decision and passed back every pulse (start with
    /// [`SquadRow::default`] and set `squad_id`). In this order:
    /// 1. every valid row of a squad gets a role (by `squad_id`, role lines
    ///    in order, `prefer` feature, `role_switch_cost` for last pulse's
    ///    holder, then `npc_id`); `role_bias` and `only_role` apply to it;
    /// 2. each verb aims at its best target, last pulse's target ranking
    ///    `target_keep_bonus + target_switch_cost` higher and held while
    ///    its age is under `target_min_commit` (not under interrupt);
    /// 3. every row picks its verb as in [`Self::think_batch`];
    /// 4. each token pool, in declaration order, grants at most `max`
    ///    tokens (per target with `per_target`): last pulse's holders that
    ///    still want the pool first, then by score, the verb's
    ///    `token_priority` feature and `npc_id`. A row left without a token
    ///    loses that verb and picks again (repeated until every pool
    ///    holds). A row that keeps its last decision (failed, or no legal
    ///    verb) keeps its token if that decision still needs it, and it
    ///    counts against `max`.
    ///
    /// `squad` is updated in place (role, token, target and their ages); a
    /// failed row's entry is left as it was. Nothing depends on row order:
    /// the same rows in any order give the same bits per NPC, as long as
    /// each `npc_id` appears once. Runs on the caller's thread; allocates
    /// nothing. A brain without squad lines decides exactly as with
    /// [`Self::think_batch`].
    #[allow(clippy::too_many_arguments)]
    pub fn think_squad(
        &mut self,
        brain: &Brain,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        squad: &mut [SquadRow],
        out_decisions: &mut [Decision],
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        // IEEE-default float modes for the whole call (see fpenv).
        let _fp = crate::fpenv::FpGuard::new();
        if squad.len() != batch_rows as usize {
            return Err(CoreError::LengthMismatch {
                expected: batch_rows as usize,
                got: squad.len(),
            });
        }
        self.think_impl(
            brain,
            state_version,
            adapter,
            Inputs::F32(raw_or_features),
            row_stride,
            candidates,
            out_decisions,
            batch_rows,
            None,
            None,
            Some(squad),
            None,
            Extras::default(),
        )
    }

    /// As [`Self::think_squad`], but shares token pool claims across multiple
    /// role brains in the same simulation pulse via `board`.
    #[allow(clippy::too_many_arguments)]
    pub fn think_squad_shared(
        &mut self,
        brain: &Brain,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        squad: &mut [SquadRow],
        board: &mut crate::coord::SharedTokenBoard,
        out_decisions: &mut [Decision],
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        let _fp = crate::fpenv::FpGuard::new();
        if squad.len() != batch_rows as usize {
            return Err(CoreError::LengthMismatch {
                expected: batch_rows as usize,
                got: squad.len(),
            });
        }
        self.think_impl(
            brain,
            state_version,
            adapter,
            Inputs::F32(raw_or_features),
            row_stride,
            candidates,
            out_decisions,
            batch_rows,
            None,
            None,
            Some(squad),
            None,
            Extras {
                shared_board: Some(board),
                ..Extras::default()
            },
        )
    }

    /// [`Self::think_batch`] with routines (brain format 17, see
    /// [`crate::routine`]): needs and orders.
    ///
    /// `rows` holds one [`RoutineRow`] per row, kept by the game beside the
    /// decision and passed back every pulse (start from
    /// [`RoutineRow::default`] and set the groups). `board` is the order
    /// channel shared by the groups (`None`: no orders are read or posted)
    /// and `pulse` the game's pulse counter (order expiry). In this order,
    /// for every row whose features and routine row are valid:
    /// 1. the mode step, then the schedule block (from the features, as on
    ///    every call) and the active order of the row's `group_id` (read from
    ///    `board` as it was when the call started) narrow the legal verbs,
    ///    unless `ignore_orders` holds, in which case the verbs the order
    ///    leaves out pay its `cost`;
    /// 2. the row is scored with the block's and the order's `bias` terms
    ///    and each need term `weight * curve(need value)` (the values sent);
    /// 3. a decided row's needs take one step with the chosen verb, and an
    ///    `issue` line of the chosen verb posts its order to the row's
    ///    `lead_group_id`;
    /// 4. after every row, the posts are committed to `board`: visible from
    ///    `pulse + 1` on, resolved by priority then issuer `npc_id`
    ///    ([`OrderBoard`]), never by row order.
    ///
    /// A row fails (keeps its decision and its routine row, out fields
    /// cleared) when its routine row has a non-zero reserved word, a need
    /// value of the brain's that is not in `[0, 1]`, or a group past the
    /// board. A row with nothing legal keeps its decision and needs and
    /// posts nothing. `rows` is updated in place. Runs on the caller's
    /// thread; allocates nothing. Plain calls ([`Self::think_batch`]) read
    /// every need as 0 and no order.
    #[allow(clippy::too_many_arguments)]
    pub fn think_batch_routine(
        &mut self,
        brain: &Brain,
        rows: &mut [RoutineRow],
        board: Option<&mut OrderBoard>,
        pulse: u64,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        out_decisions: &mut [Decision],
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        let _fp = crate::fpenv::FpGuard::new();
        if rows.len() != batch_rows as usize {
            return Err(CoreError::LengthMismatch {
                expected: batch_rows as usize,
                got: rows.len(),
            });
        }
        self.think_impl(
            brain,
            state_version,
            adapter,
            Inputs::F32(raw_or_features),
            row_stride,
            candidates,
            out_decisions,
            batch_rows,
            None,
            None,
            None,
            Some((rows, board, pulse)),
            Extras::default(),
        )
    }

    // Out of line: the decision maths must stay inside the caller's
    // FpGuard (see fpenv).
    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    // `r` is the batch row in a dozen row-major buffers, not an index into
    // `candidates` alone, so every pass reads `for r in lo..hi`.
    #[allow(clippy::needless_range_loop)]
    fn think_impl(
        &mut self,
        brain: &Brain,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        inputs: Inputs<'_>,
        row_stride: usize,
        candidates: &[NpcCandidates],
        out_decisions: &mut [Decision],
        batch_rows: u32,
        mut life: Option<(&mut LifeTable, &[u32], u64)>,
        given_logits: Option<&[f32]>,
        squad: Option<&mut [SquadRow]>,
        mut routine: Option<RoutineIo<'_>>,
        mut ext: Extras<'_>,
    ) -> Result<ThinkReport> {
        let t0 = (!self.no_clock).then(Instant::now);
        self.scored_rows = 0;
        self.mode_rows = 0;
        self.status_rows = 0;
        self.plan_report = crate::plan::PlanReport {
            node_budget: self.plan_budget,
            ..Default::default()
        };
        if batch_rows == 0 {
            return Err(CoreError::InvalidShape("batch_rows must be >= 1"));
        }
        if batch_rows > self.max_batch {
            return Err(CoreError::CapacityExceeded(
                "batch_rows exceeds the thinker's max_batch",
            ));
        }
        let b = batch_rows as usize;
        // Rows in `feat_buf` are `input_count` wide: the game's features, then
        // the response-curve columns the thinker fills itself.
        let f = brain.input_count() as usize;
        let fc = brain.feature_count() as usize;
        let a = brain.action_count() as usize;
        // The workspace was sized for one brain shape; a different brain would overrun it.
        let same_shape =
            brain.num_layers() == self.num_layers && shape_sig(brain) == self.layer_sig;
        if !same_shape {
            return Err(CoreError::ShapeMismatch(
                "brain shape differs from the brain this thinker was created for",
            ));
        }
        self.ensure_input_width(f)?;

        if candidates.len() != b {
            return Err(CoreError::LengthMismatch {
                expected: b,
                got: candidates.len(),
            });
        }
        if out_decisions.len() != b {
            return Err(CoreError::LengthMismatch {
                expected: b,
                got: out_decisions.len(),
            });
        }
        if let Some(l) = given_logits {
            if l.len() != b * a {
                return Err(CoreError::LengthMismatch {
                    expected: b * a,
                    got: l.len(),
                });
            }
        }

        if let Some(ad) = adapter {
            if row_stride != ad.num_fields() as usize {
                return Err(CoreError::LengthMismatch {
                    expected: ad.num_fields() as usize,
                    got: row_stride,
                });
            }
            if ad.feature_count != fc
                || ad.schema_version != brain.schema_version()
                || ad.brain_features.as_slice() != brain.feature_names()
            {
                return Err(CoreError::InvalidAdapter(
                    "adapter was checked against a different brain",
                ));
            }
        }

        let mut rows_processed = 0u32;
        let mut rows_failed = 0u32;
        let mut rows_no_legal = 0u32;
        self.nonfinite_rows = 0;
        // Step 7: the style each row is scored with. Under interrupt the
        // brain's `interrupt_style` applies; the row's own style returns when
        // the flag clears. A style the brain lacks fails the row.
        let style_count = brain.style_count();
        let has_modes = brain.has_modes();
        let rt = brain.routine();
        let need_count = rt.needs.len();
        if let Some((rows, _, _)) = routine.as_ref() {
            if rows.len() != b {
                return Err(CoreError::LengthMismatch {
                    expected: b,
                    got: rows.len(),
                });
            }
        }
        let row_w = if adapter.is_some() { row_stride } else { fc };
        let extra = ext.target_features_extra;
        ExtraTargetFeatures::validate(extra, brain, b, ext.candidates.as_ref())?;
        let extra = extra.filter(|e| e.count > 0);
        let outcomes = ext.outcomes;
        let outcome = |r: usize| outcomes.map_or(OUTCOME_NONE, |o| o[r]);
        let cset = ext.candidates;
        // Whether the routine pass has anything to do this call.
        let has_routine = !rt.is_empty() || routine.is_some();
        // The rest of what the passes share, computed once per call.
        let num_layers = brain.num_layers();
        let cons = brain.scoring() == Scoring::Considerations;
        // Each verb's non-zero target weights, per style, listed once per call.
        let tf = brain
            .target_feature_names()
            .len()
            .min(MAX_TOTAL_TARGET_FEATURES);
        for st in 0..style_count as usize {
            let all_tw = brain.target_weights_styled(st as u32).unwrap_or(&[]);
            for v in 0..a {
                let sv = st * a + v;
                let mut n = 0u8;
                for (k, &wk) in all_tw
                    .get(v * tf..(v + 1) * tf)
                    .unwrap_or(&[])
                    .iter()
                    .enumerate()
                {
                    if wk != 0.0 {
                        let i = sv * MAX_TOTAL_TARGET_FEATURES + n as usize;
                        self.tw_pairs[i] = (k as u8, wk);
                        self.tw_curve[i] = brain
                            .target_curves()
                            .iter()
                            .position(|c| c.action as usize == v && c.target_feature as usize == k)
                            .map_or(u16::MAX, |p| p as u16);
                        n += 1;
                    }
                }
                self.tw_len[sv] = n;
            }
        }
        // What the supervisor step (3) of every tile needs.
        let safe_id = brain.safe_action_id() as usize;
        let survive_id = brain.survive_action_id() as usize;
        let wp_slots = (brain.waypoint_slots() as usize).min(MAX_WAYPOINTS);
        let thresh = brain.confidence_threshold();
        let variety = brain.variety() as usize;
        let sel = Select {
            cons,
            safe_id,
            survive_id,
            thresh,
            variety,
        };

        // Rows are independent on this path, so the passes below run over one
        // tile of rows at a time: each pass then finds the tile's rows (the
        // game's and the workspace's) still in the cache, instead of walking
        // a large batch once per pass. Which rows share a tile changes no
        // bit of any row. A call whose rows are not independent keeps one
        // tile: residents of a life call share a table and a node budget,
        // squad rows share roles and tokens, routine rows an order board,
        // and a strict thinker checks every row before it decides any.
        let tile = if life.is_some() || squad.is_some() || routine.is_some() || self.strict {
            b
        } else {
            THINK_TILE_ROWS
        };
        let mut lo = 0;
        while lo < b {
            let hi = (lo + tile).min(b);
            for r in lo..hi {
                let cand = &candidates[r];
                self.row_style[r] = start_style(brain, cand).unwrap_or(u8::MAX);
            }

            // 1. Adapt or validate input feature rows into `self.feat_buf[..b * f]`,
            //    then fill the curve columns from the feature columns.
            for r in lo..hi {
                let cand = &candidates[r];
                let raw = inputs.row(r, row_w, &mut self.conv_row);
                let style_ok = self.row_style[r] != u8::MAX;
                let dst = &mut self.feat_buf[r * f..(r + 1) * f];
                let mut status = check_row(brain, adapter, raw, cand, style_ok, a, &mut dst[..fc]);
                // The routine and squad rows of this call fail the row too.
                if !status.fails_row() {
                    let reserved_ok = routine
                        .as_ref()
                        .is_none_or(|(rows, _, _)| rows[r].reserved == [0; 5])
                        && squad.as_ref().is_none_or(|sq| sq[r].reserved == [0; 2])
                        && outcome(r) <= OUTCOME_FAILED;
                    let rt_ok = match routine.as_ref() {
                        None => true,
                        Some((rows, board, _)) => {
                            let rr = &rows[r];
                            let groups = board.as_ref().map_or(u32::MAX, |b| b.max_groups());
                            let group_ok = |g: u32| g == NO_ID || board.is_none() || g < groups;
                            rr.needs[..need_count]
                                .iter()
                                .all(|v| (0.0..=1.0).contains(v))
                                && group_ok(rr.group_id)
                                && group_ok(rr.lead_group_id)
                        }
                    };
                    if !reserved_ok {
                        status = RowStatus::ReservedSet;
                    } else if !rt_ok {
                        status = RowStatus::BadObservation;
                    }
                }
                let ok = !status.fails_row();
                // Build the dense mask from the legal list (ids outside the brain are ignored).
                let mrow = &mut self.mask_buf[r * a..(r + 1) * a];
                mrow.fill(0.0);
                if ok {
                    brain.expand_inputs(dst);
                    for &v in &cand.legal_verbs[..cand.legal_count as usize] {
                        if let Some(m) = mrow.get_mut(v as usize) {
                            *m = 1.0;
                        }
                    }
                }
                self.row_status[r] = status;
                self.row_valid[r] = ok;
                if !ok {
                    rows_failed += 1;
                    dst.fill(0.0);
                    self.row_style[r] = 0;
                }
            }
            self.status_rows = hi as u32;
            if self.strict {
                if let Some((row, status)) = self.first_bad_row() {
                    return Err(self.bad_row(row, status, candidates));
                }
            }
            // Modes: one step of each valid row's mode machine, before scoring
            // (see `crate::modes`). The new mode narrows the legal verbs and
            // may choose the row's style; failed rows keep the state they sent.
            for r in lo..hi {
                let cand = &candidates[r];
                if !self.row_valid[r] {
                    self.modes_out[r] = ModeState::kept(cand.mode_id, cand.mode_age_pulses);
                    continue;
                }
                if !has_modes {
                    self.modes_out[r] = ModeState::default();
                    continue;
                }
                let st = brain.modes().step(
                    &self.feat_buf[r * f..r * f + fc],
                    cand.interrupt != 0,
                    cand.mode_id,
                    cand.mode_age_pulses,
                );
                self.modes_out[r] = st;
                let md = &brain.modes().modes[st.mode_id as usize];
                if md.legal.is_some() {
                    for (v, m) in self.mask_buf[r * a..(r + 1) * a].iter_mut().enumerate() {
                        if !md.allows(v) {
                            *m = 0.0;
                        }
                    }
                }
                self.row_style[r] =
                    brain.row_style(cand.style_id, cand.interrupt != 0, st.mode_id) as u8;
            }
            // Routines: the schedule block (every call) and the group's active
            // order (routine calls) narrow the legal verbs (see `crate::routine`).
            if has_routine {
                self.routine_masks(brain, candidates, routine.as_ref(), lo, hi, f, fc, a);
            }
            // Squad calls: roles, and each row's last target for the hysteresis.
            let co = brain.coordination();
            self.squad_pre(brain, candidates, squad.as_deref(), lo, hi, b, f);
            let keep_t = co.target_keep_bonus + co.target_switch_cost;

            if cons {
                // Bounded scoring: weight x product of considerations, targets
                // included; no matrix multiply (a considerations brain has no
                // feature weights), so logits computed elsewhere are not needed.
                self.consideration_scores(brain, candidates, lo, hi, cset.as_ref(), extra);
            } else if let Some(l) = given_logits {
                // The MLP ran elsewhere (GPU profile): take its logits.
                self.logits[lo * a..hi * a].copy_from_slice(&l[lo * a..hi * a]);
            } else {
                self.mlp_logits(brain, lo, hi)?;
            }
            // Life clocks (step 3): due goal passes, then the goal term on every verb.
            if let Some(lf) = life.as_mut() {
                self.life_terms(brain, candidates, lf, extra, lo, hi, f, a)?;
            }
            // The mode's `bias` lines.
            if has_modes {
                for r in lo..hi {
                    if !self.row_valid[r] {
                        continue;
                    }
                    let md = &brain.modes().modes[self.modes_out[r].mode_id as usize];
                    for &(v, bv) in &md.bias {
                        self.logits[r * a + v as usize] += bv;
                    }
                }
            }
            // Routine terms: the block's and the order's `bias` lines, the cost
            // of breaking an ignored order, and each need term on the need
            // values sent (0 on a plain call). In this order, per row.
            if !rt.is_empty() {
                self.routine_terms(brain, routine.as_ref(), lo, hi, a);
            }
            // Switch cost: every verb except the one the NPC is doing pays what
            // switching to it costs (its own `switch_cost` line, else the global
            // one); the current verb gets its `keep_bonus`.
            if brain.switch_cost() > 0.0 || brain.has_verb_switching() {
                for r in lo..hi {
                    let cand = &candidates[r];
                    let (last_id, _, _, _) = eff_clock(cand, outcome(r));
                    let last = last_id as usize;
                    if last_id == NO_ID || last >= a {
                        continue;
                    }
                    for (col, l) in self.logits[r * a..(r + 1) * a].iter_mut().enumerate() {
                        if col != last {
                            let c = brain.verb_switch_cost(col);
                            if c > 0.0 {
                                *l -= c;
                            }
                        } else {
                            let k = brain.keep_bonus(col);
                            if k > 0.0 {
                                *l += k;
                            }
                        }
                    }
                }
            }
            // `role_bias` lines (squad calls): the row's role adds to its verbs.
            if squad.is_some() && !co.role_biases.is_empty() {
                for r in lo..hi {
                    let role = self.co_role[r];
                    if !self.row_valid[r] || role == NO_ID {
                        continue;
                    }
                    for rb in co.role_biases.iter().filter(|rb| rb.role == role) {
                        self.logits[r * a + rb.action as usize] += rb.bias;
                    }
                }
            }
            // Verb x candidate: each verb is scored against every legal target
            // (game affinity + the brain's target-feature weights) and keeps its best.
            //
            // The terms are visited in the same order as the plain loops over every
            // verb, slot and feature would visit them, so the results are
            // bit-identical to that form; only the skipped work differs:
            // * each verb's non-zero target weights are listed once per call, so
            //   the inner loop touches real terms only (a zero weight ignores its
            //   feature, even a NaN one);
            // * a verb with no target weights ranks the targets by game score
            //   alone, which is the same for every such verb, so that choice is
            //   made once per row;
            // * only the legal slots (set bits of `target_mask`) are visited.
            // Under considerations the targets were scored with the verbs.
            if let (false, Some(cs)) = (cons, cset.as_ref()) {
                self.candidate_terms(brain, cs, extra, lo, hi, a);
            } else if !cons {
                for r in lo..hi {
                    let cand = &candidates[r];
                    let sbase = self.row_style[r] as usize * a;
                    let row = &mut self.logits[r * a..(r + 1) * a];
                    let bt = &mut self.best_t[r * a..(r + 1) * a];
                    let (legal_slots, hs) = hyst_slots(cand, self.hyst[r]);
                    // The choice of a verb without target weights: best game score,
                    // first slot on ties, a non-finite score ranking last. Last
                    // pulse's target (squad calls) ranks `keep_t` higher.
                    let mut plain_slot = u8::MAX;
                    let mut plain_best = f32::NEG_INFINITY;
                    let mut plain_rank = f32::NEG_INFINITY;
                    let mut bits = legal_slots;
                    while bits != 0 {
                        let t = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        let term = cand.target_scores[t];
                        let term = if term.is_finite() {
                            term
                        } else {
                            f32::NEG_INFINITY
                        };
                        let rank = if t == hs { term + keep_t } else { term };
                        if plain_slot == u8::MAX || rank > plain_rank {
                            plain_rank = rank;
                            plain_best = term;
                            plain_slot = t as u8;
                        }
                    }
                    for (v, (l, slot)) in row.iter_mut().zip(bt.iter_mut()).enumerate() {
                        let n = self.tw_len[sbase + v] as usize;
                        if n == 0 {
                            *slot = plain_slot;
                            if plain_best.is_finite() {
                                *l += plain_best;
                            }
                            continue;
                        }
                        let pairs = &self.tw_pairs[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..n];
                        let pcurves =
                            &self.tw_curve[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..n];
                        let tcurves = brain.target_curves();
                        *slot = u8::MAX;
                        let mut best = f32::NEG_INFINITY;
                        let mut best_rank = f32::NEG_INFINITY;
                        let mut bits = legal_slots;
                        while bits != 0 {
                            let t = bits.trailing_zeros() as usize;
                            bits &= bits - 1;
                            let mut term = cand.target_scores[t];
                            let tfs = &cand.target_features[t * MAX_TARGET_FEATURES..]
                                [..MAX_TARGET_FEATURES];
                            if tcurves.is_empty() {
                                for &(k, wk) in pairs {
                                    let k = k as usize;
                                    let x = if k < MAX_TARGET_FEATURES {
                                        tfs[k]
                                    } else {
                                        extra.map_or(0.0, |ex| ex.row_val(r, t, k))
                                    };
                                    term += wk * x;
                                }
                            } else {
                                for (&(k, wk), &ci) in pairs.iter().zip(pcurves) {
                                    let k = k as usize;
                                    let x = if k < MAX_TARGET_FEATURES {
                                        tfs[k]
                                    } else {
                                        extra.map_or(0.0, |ex| ex.row_val(r, t, k))
                                    };
                                    let x = match tcurves.get(ci as usize) {
                                        Some(c) => c.kind.apply(x),
                                        None => x,
                                    };
                                    term += wk * x;
                                }
                            }
                            // A non-finite term ranks last but the slot stays selectable.
                            let term = if term.is_finite() {
                                term
                            } else {
                                f32::NEG_INFINITY
                            };
                            let rank = if t == hs { term + keep_t } else { term };
                            if *slot == u8::MAX || rank > best_rank {
                                best_rank = rank;
                                best = term;
                                *slot = t as u8;
                            }
                        }
                        // Only a finite best term moves the verb's logit.
                        if best.is_finite() {
                            *l += best;
                        }
                    }
                }
            }
            // `consider` lines: each multiplies its verb's probability by its
            // curve of a feature, clamped to [0, 1]. A factor of 0 is a veto: the
            // verb is treated as not legal for that row, like a masked verb.
            let considers = brain.considers();
            let gated = !cons && !considers.is_empty();
            if cons {
                // Under considerations a verb scored exactly 0 (a factor of 0,
                // or weight 0) is vetoed the same way.
                for r in lo..hi {
                    if !self.row_valid[r] {
                        continue;
                    }
                    let g = &self.gate[r * a..(r + 1) * a];
                    for (m, &gv) in self.mask_buf[r * a..(r + 1) * a].iter_mut().zip(g) {
                        if gv <= 0.0 {
                            *m = 0.0;
                        }
                    }
                }
            }
            if gated {
                for r in lo..hi {
                    let g = &mut self.gate[r * a..(r + 1) * a];
                    g.fill(1.0);
                    if !self.row_valid[r] {
                        continue;
                    }
                    let row_feats = &self.feat_buf[r * f..(r + 1) * f];
                    for c in considers {
                        let x = row_feats[c.feature as usize];
                        let v = c.kind.apply(x);
                        let v = if v.is_finite() {
                            v.clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        g[c.action as usize] *= v;
                    }
                    for (m, &gv) in self.mask_buf[r * a..(r + 1) * a].iter_mut().zip(g.iter()) {
                        if gv <= 0.0 {
                            *m = 0.0;
                        }
                    }
                }
            }
            // `only_role` lines (squad calls): a verb limited to roles is not
            // legal for a row that holds none of them.
            if squad.is_some() && co.only_roles.iter().any(|&m| m != 0) {
                for r in lo..hi {
                    if !self.row_valid[r] {
                        continue;
                    }
                    let role = self.co_role[r];
                    let m = &mut self.mask_buf[r * a..(r + 1) * a];
                    for (mv, &only) in m.iter_mut().zip(&co.only_roles) {
                        if only != 0 && (role == NO_ID || (only >> role) & 1 == 0) {
                            *mv = 0.0;
                        }
                    }
                }
            }
            // `min_commit` / `cooldown` lines, read against the game's verb clock.
            // A verb held by `min_commit` makes every other verb illegal for the
            // row; a verb left fewer than `cooldown` pulses ago is illegal unless
            // it is the only legal verb. Neither applies while the interrupt flag
            // is up: survival comes first.
            if brain.has_verb_timing() {
                for r in lo..hi {
                    let cand = &candidates[r];
                    if !self.row_valid[r] || cand.interrupt != 0 {
                        continue;
                    }
                    let m = &mut self.mask_buf[r * a..(r + 1) * a];
                    let legal = |m: &[f32], v: usize| is_legal(m[v]);
                    let (last_id, prev_id, age, _) = eff_clock(cand, outcome(r));
                    let prev = prev_id as usize;
                    if prev_id != NO_ID
                        && prev < a
                        && prev_id != last_id
                        && age < brain.cooldown(prev)
                        && legal(m, prev)
                        && (0..a).any(|v| v != prev && legal(m, v))
                    {
                        m[prev] = 0.0;
                    }
                    let last = last_id as usize;
                    if last_id != NO_ID
                        && last < a
                        && age < brain.min_commit(last)
                        && legal(m, last)
                    {
                        for (v, mv) in m.iter_mut().enumerate() {
                            if v != last {
                                *mv = 0.0;
                            }
                        }
                    }
                }
            }
            // A failed action is not retried at once: its verb is not legal this
            // pulse unless it is the only one (never under interrupt).
            if let Some(o) = outcomes {
                self.mask_failed(candidates, o, lo, hi, a);
            }
            // Remember the brain's own favourite, then take masked verbs out of the
            // softmax entirely (logit -inf), so a masked verb far ahead cannot
            // underflow every legal probability to zero.
            for r in lo..hi {
                let row = &mut self.logits[r * a..(r + 1) * a];
                let mut top = 0usize;
                for (col, &l) in row.iter().enumerate() {
                    if l > row[top] || (row[top].is_nan() && !l.is_nan()) {
                        top = col;
                    }
                }
                self.raw_top[r] = top as u32;
                for (l, &m) in row.iter_mut().zip(&self.mask_buf[r * a..(r + 1) * a]) {
                    if !is_legal(m) {
                        *l = f32::NEG_INFINITY;
                    }
                }
            }
            if cons {
                self.consideration_probs(brain, lo, hi)?;
            } else {
                cpu::softmax_rows(
                    &self.logits[lo * a..hi * a],
                    &mut self.probs[lo * a..hi * a],
                    a,
                )?;
            }
            if gated {
                // Apply the factors and renormalise (sum in f64, as softmax does).
                for r in lo..hi {
                    let g = &self.gate[r * a..(r + 1) * a];
                    if g.iter().all(|&v| v == 1.0) {
                        continue;
                    }
                    let p = &mut self.probs[r * a..(r + 1) * a];
                    let mut sum = 0.0f64;
                    for (pv, &gv) in p.iter_mut().zip(g) {
                        *pv *= gv;
                        sum += f64::from(*pv);
                    }
                    if sum > 0.0 {
                        for pv in p.iter_mut() {
                            *pv = (f64::from(*pv) / sum) as f32;
                        }
                    }
                }
            }
            // A row whose scores overflowed (a weighted sum reached infinity) is
            // NaN throughout. Which NaN bits the hardware made is not fixed (x86,
            // ARM and WebAssembly differ), and `row_scores` hands these out, so
            // write the one canonical NaN: the same bits on every platform. No
            // finite value changes.
            for p in &mut self.probs[lo * a..hi * a] {
                *p = dmath::canonical_nan(*p);
            }
            self.scored_rows = hi as u32;
            self.scored_width = f as u32;

            // 3. Supervisor veto, target/waypoint selection, and sampled trace
            //    recording (the first tile starts the call's traces).
            if lo == 0 {
                self.traces.clear();
            }

            // 3a. Every row's pick (nothing written yet).
            for r in lo..hi {
                let cand = &candidates[r];
                if !self.row_valid[r] {
                    self.pick_state[r] = 0;
                    continue;
                }
                self.pick_row(&sel, r, a, cand);
                if let Some(ex) = extra {
                    if tf > MAX_TARGET_FEATURES && self.pick_state[r] == 2 {
                        let bad = match cset.as_ref() {
                            Some(cs) => {
                                let run = cs.runs[r];
                                (0..run.count as usize).any(|i| {
                                    let ci = run.first as usize + i;
                                    (MAX_TARGET_FEATURES..tf)
                                        .any(|k| !ex.cand_val(ci, k).is_finite())
                                })
                            }
                            None => {
                                let mut bits = cand.target_mask & (u32::MAX >> (32 - MAX_TARGETS));
                                let mut nf = false;
                                while bits != 0 {
                                    let t = bits.trailing_zeros() as usize;
                                    bits &= bits - 1;
                                    if (MAX_TARGET_FEATURES..tf)
                                        .any(|k| !ex.row_val(r, t, k).is_finite())
                                    {
                                        nf = true;
                                        break;
                                    }
                                }
                                nf
                            }
                        };
                        self.pick_nf[r] |= bad;
                    }
                }
            }
            // 3b. Squad calls: token pools take verbs back from rows over `max`.
            if let Some(sq) = squad.as_deref() {
                self.co_tok[..b].fill(NO_ID);
                if co.has_tokens() {
                    self.resolve_tokens(
                        brain,
                        &sel,
                        candidates,
                        cset.as_ref(),
                        extra,
                        sq,
                        out_decisions,
                        ext.shared_board.as_deref_mut(),
                        a,
                        f,
                    );
                }
            }

            // 3c. Write the decisions and traces.
            for r in lo..hi {
                if let Some(oc) = ext.out_candidate.as_deref_mut() {
                    oc[r] = NO_ID;
                }
                if self.pick_state[r] == 0 {
                    // Failed observation row: preserve the NPC's previous decision,
                    // with verb_id re-indexed into this pulse's legal list.
                    remap_kept(&mut out_decisions[r], &candidates[r]);
                    continue;
                }
                if self.pick_nf[r] {
                    self.nonfinite_rows += 1;
                }
                let row_mask = &self.mask_buf[r * a..(r + 1) * a];
                let cand = &candidates[r];
                let waypoint_id = select_waypoint(cand, wp_slots);
                // No legal verb: never return a masked one. The NPC keeps its last decision.
                if self.pick_state[r] == 1 {
                    rows_no_legal += 1;
                    self.row_status[r].mark_no_legal();
                    remap_kept(&mut out_decisions[r], cand);
                    // Every verb was masked, so the softmax had nothing to share
                    // out: the row was not scored (`row_scores` answers `None`).
                    self.row_valid[r] = false;
                    continue;
                }
                if self.pick_nf[r] {
                    self.row_status[r].mark_nonfinite();
                }
                let (chosen_verb, chosen_score, reason) =
                    (self.pick_verb[r], self.pick_score[r], self.pick_reason[r]);
                rows_processed += 1;
                // Never NaN by construction (a NaN row's confidence is 0); kept
                // canonical anyway, since replays compare the score's bits.
                let chosen_score = dmath::canonical_nan(chosen_score);
                // The chosen verb's own best target, and its index in the legal list.
                let (target_id, cand_index) = match cset.as_ref() {
                    Some(cs) => match self.best_c[r * a + chosen_verb as usize] {
                        u16::MAX => (NO_ID, NO_ID),
                        i => (cs.row(r)[i as usize].id, u32::from(i)),
                    },
                    None => match self.best_t[r * a + chosen_verb as usize] {
                        u8::MAX => (NO_ID, NO_ID),
                        t => (cand.target_ids[t as usize], NO_ID),
                    },
                };
                let lc = cand.legal_count as usize;
                // Always found: the mask was built from this list. Never panic anyway.
                let Some(verb_slot) = cand.legal_verbs[..lc]
                    .iter()
                    .position(|&v| v == chosen_verb)
                else {
                    rows_processed -= 1;
                    rows_no_legal += 1;
                    self.row_status[r].mark_no_legal();
                    remap_kept(&mut out_decisions[r], cand);
                    self.row_valid[r] = false;
                    self.pick_state[r] = 1;
                    continue;
                };
                let verb_slot = verb_slot as u32;
                let (goal_id, plan_step, goal_age, reason) = match life.as_mut() {
                    Some((table, residents, _)) if !brain.goals().is_empty() => {
                        let i = residents[r] as usize;
                        let resumed = table.change_of(i) == crate::life::GoalChange::Resumed;
                        let g = (table.goal_of(i), table.plan_step_of(i), table.pulses_of(i));
                        table.record_action(brain, i, chosen_verb as usize);
                        // The supervisor's own reasons (interrupt, veto) stay visible.
                        let why = if resumed
                            && !matches!(
                                reason,
                                TraceReason::Interrupt | TraceReason::SupervisorVeto
                            ) {
                            TraceReason::ResumedGoal
                        } else {
                            reason
                        };
                        (g.0, g.1, g.2, why)
                    }
                    _ => (cand.goal_id, cand.plan_step, cand.goal_age_pulses, reason),
                };

                self.pick_reason[r] = reason;
                if let Some(oc) = ext.out_candidate.as_deref_mut() {
                    oc[r] = cand_index;
                }
                out_decisions[r] = Decision {
                    verb_id: verb_slot,
                    action_id: chosen_verb,
                    target_id,
                    waypoint_id,
                    score: chosen_score,
                };

                if cand.trace_sample != 0 && (self.traces.len() as u32) < self.max_trace {
                    let row_feats = &self.feat_buf[r * f..(r + 1) * f];
                    let style = u32::from(self.row_style[r]);
                    let top_col = if cons {
                        top_consideration(brain, row_feats, chosen_verb as usize)
                    } else if num_layers == 1 {
                        top_feature_utility(brain, style, row_feats, row_mask, chosen_verb as usize)
                    } else {
                        compute_top_feature(
                            brain,
                            style,
                            row_feats,
                            chosen_verb as usize,
                            self.max_dim,
                            &mut self.attr_acts,
                            &mut self.attr_grad,
                        )
                    };
                    // A curve column names the feature it reads.
                    let top_feature_id = if top_col == NO_ID {
                        NO_ID
                    } else {
                        brain.input_feature(top_col)
                    };
                    let ms = self.modes_out[r];
                    self.traces.push(TraceEntry {
                        reserved_tail2: Default::default(),
                        mode_id: ms.mode_id,
                        mode_from_id: ms.from_mode_id,
                        mode_transition: ms.transition,
                        npc_id: cand.npc_id,
                        goal_id,
                        plan_step,
                        action_id: chosen_verb,
                        target_id,
                        waypoint_id,
                        score: chosen_score,
                        top_feature_id,
                        reason: reason as u32,
                        goal_age_pulses: goal_age,
                        style_id: style,
                    });
                }
            }

            lo = hi;
        }
        // The why snapshots, after every row is written.
        if let Some(why) = ext.why.as_deref_mut() {
            self.fill_whys(
                brain,
                candidates,
                out_decisions,
                cset.as_ref(),
                extra,
                outcomes,
                why,
            );
        }
        // Routines: out fields, need steps and order posts, then the board
        // takes this call's orders (visible from the next pulse).
        if let Some(io) = routine.as_mut() {
            self.routine_post(brain, candidates, out_decisions, io, b);
        }
        // 3d. Squad calls: each row's role, token and target for next pulse.
        if let Some(sq) = squad {
            self.squad_post(out_decisions, sq, b);
        }
        let measured_cpu_ns = t0.map_or(0, |t| t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
        self.mode_rows = batch_rows;
        Ok(ThinkReport {
            reserved_tail3: Default::default(),
            used_threads: 0,
            think_options: 0,
            rows_nonfinite: self.nonfinite_rows,
            rows_processed,
            rows_failed,
            rows_no_legal,
            trace_count: self.traces.len() as u32,
            used_gpu: u32::from(given_logits.is_some()),
            reserved: 0,
            measured_cpu_ns,
            state_version,
        })
    }

    /// Life clocks (step 3) of a life call: due goal passes, then the goal
    /// term on every verb.
    #[allow(clippy::too_many_arguments)]
    fn life_terms(
        &mut self,
        brain: &Brain,
        candidates: &[NpcCandidates],
        life: &mut (&mut LifeTable, &[u32], u64),
        extra: Option<ExtraTargetFeatures<'_>>,
        lo: usize,
        hi: usize,
        f: usize,
        a: usize,
    ) -> Result<()> {
        let (table, residents, pulse) = life;
        let has_goals = !brain.goals().is_empty();
        let has_plan = brain.has_planner();
        if has_plan {
            // A hot-swapped brain may need a larger scratch: allocate once.
            self.planner.ensure(brain.planner())?;
        }
        if has_goals || !brain.remembers().is_empty() {
            for r in lo..hi {
                if !self.row_valid[r] {
                    continue;
                }
                // A row with no legal verb returns no decision, so it must not
                // run its resident's goal clock or consume an interrupt edge.
                if !self.mask_buf[r * a..(r + 1) * a]
                    .iter()
                    .any(|&m| is_legal(m))
                {
                    continue;
                }
                let i = residents[r] as usize;
                let cand = &candidates[r];
                if has_goals {
                    table.goal_pass_one(
                        brain,
                        i,
                        &self.feat_buf[r * f..(r + 1) * f],
                        cand.interrupt != 0,
                        cand,
                        extra.map(|ex| (ex, r)),
                        *pulse,
                    );
                    if has_plan {
                        table.plan_pass_one(
                            brain,
                            i,
                            &self.feat_buf[r * f..(r + 1) * f],
                            &mut self.planner,
                            &mut self.plan_report,
                            *pulse,
                        );
                    }
                    table.skip_illegal_steps(brain, i, &self.mask_buf[r * a..(r + 1) * a]);
                    for (col, l) in self.logits[r * a..(r + 1) * a].iter_mut().enumerate() {
                        *l += table.goal_bonus(brain, i, col);
                    }
                }
                // What the resident remembers (`remember` lines).
                table.add_memory(brain, i, &mut self.logits[r * a..(r + 1) * a]);
            }
        }
        Ok(())
    }

    /// Routine terms: the block's and the order's `bias` lines, the cost
    /// of breaking an ignored order, and each need term on the need
    /// values sent (0 on a plain call). In this order, per row.
    fn routine_terms(
        &mut self,
        brain: &Brain,
        routine: Option<&RoutineIo<'_>>,
        lo: usize,
        hi: usize,
        a: usize,
    ) {
        let rt = brain.routine();
        for r in lo..hi {
            if !self.row_valid[r] {
                continue;
            }
            let row = &mut self.logits[r * a..(r + 1) * a];
            if let Some(blk) = rt
                .schedule
                .as_ref()
                .and_then(|sc| sc.blocks.get(self.rt_block[r] as usize))
            {
                for &(v, bv) in &blk.effect.bias {
                    row[v as usize] += bv;
                }
            }
            if let Some(rule) = rt.order_rules.get(self.rt_rule[r] as usize) {
                for &(v, bv) in &rule.effect.bias {
                    row[v as usize] += bv;
                }
                if let (Some(l), true, Some(o)) = (
                    rule.effect.legal.as_ref(),
                    self.rt_ignored[r],
                    rt.ignore.as_ref(),
                ) {
                    if o.cost > 0.0 {
                        for (x, &ok) in row.iter_mut().zip(l) {
                            if !ok {
                                *x -= o.cost;
                            }
                        }
                    }
                }
            }
            for t in &rt.need_terms {
                let v = routine.map_or(0.0, |(rows, _, _)| rows[r].needs[t.need as usize]);
                row[t.action as usize] += t.term(v);
            }
        }
    }

    /// Routines: the schedule block (every call) and the group's active
    /// order (routine calls) narrow the legal verbs (see `crate::routine`).
    #[allow(clippy::too_many_arguments)]
    fn routine_masks(
        &mut self,
        brain: &Brain,
        candidates: &[NpcCandidates],
        routine: Option<&RoutineIo<'_>>,
        lo: usize,
        hi: usize,
        f: usize,
        fc: usize,
        a: usize,
    ) {
        let rt = brain.routine();
        let reads_orders = !rt.order_rules.is_empty() || rt.ignore.is_some();
        for r in lo..hi {
            let cand = &candidates[r];
            self.rt_block[r] = NO_ID;
            self.rt_code[r] = NO_ORDER;
            self.rt_issuer[r] = NO_ID;
            self.rt_rule[r] = NO_ID;
            self.rt_ignored[r] = false;
            if !self.row_valid[r] {
                continue;
            }
            let feats = &self.feat_buf[r * f..r * f + fc];
            if let Some(sc) = &rt.schedule {
                let blk = sc.block_at(feats, u32::from(self.row_style[r]));
                self.rt_block[r] = blk;
                if let Some(l) = sc
                    .blocks
                    .get(blk as usize)
                    .and_then(|x| x.effect.legal.as_ref())
                {
                    for (m, &ok) in self.mask_buf[r * a..(r + 1) * a].iter_mut().zip(l) {
                        if !ok {
                            *m = 0.0;
                        }
                    }
                }
            }
            let Some((rows, board, pulse)) = routine else {
                continue;
            };
            if let Some(slot) = board
                .as_ref()
                .and_then(|bd| bd.active(rows[r].group_id, *pulse))
            {
                self.rt_code[r] = slot.order_code;
                self.rt_issuer[r] = slot.issuer;
            }
            if !reads_orders {
                continue;
            }
            let ignored = self.rt_code[r] != NO_ORDER
                && rt
                    .ignore
                    .as_ref()
                    .is_some_and(|o| o.when.iter().all(|c| c.holds(feats, cand.interrupt != 0)));
            self.rt_ignored[r] = ignored;
            if let Some(ri) = rt.rule_for(self.rt_code[r]) {
                self.rt_rule[r] = ri as u32;
                if let (Some(l), false) = (rt.order_rules[ri].effect.legal.as_ref(), ignored) {
                    for (m, &ok) in self.mask_buf[r * a..(r + 1) * a].iter_mut().zip(l) {
                        if !ok {
                            *m = 0.0;
                        }
                    }
                }
            }
        }
    }

    /// Squad calls: roles, and each row's last target for the hysteresis.
    #[allow(clippy::too_many_arguments)]
    fn squad_pre(
        &mut self,
        brain: &Brain,
        candidates: &[NpcCandidates],
        squad: Option<&[SquadRow]>,
        lo: usize,
        hi: usize,
        b: usize,
        f: usize,
    ) {
        let co = brain.coordination();
        self.hyst[lo..hi].fill(u8::MAX);
        if let Some(sq) = squad {
            if co.has_roles() {
                let feats = &self.feat_buf;
                crate::coord::assign_roles(
                    co,
                    sq,
                    |r| candidates[r].npc_id,
                    |r, k| feats[r * f + k as usize],
                    &self.row_valid[..b],
                    &mut self.co_idx[..b],
                    &mut self.co_role[..b],
                );
            } else {
                self.co_role[..b].fill(NO_ID);
            }
            if co.has_target_hysteresis() {
                for (r, (cand, s)) in candidates.iter().zip(sq.iter()).enumerate() {
                    if !self.row_valid[r] || s.target_id == NO_ID {
                        continue;
                    }
                    let mut bits = cand.target_mask & (u32::MAX >> (32 - MAX_TARGETS));
                    while bits != 0 {
                        let t = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if cand.target_ids[t] == s.target_id {
                            let hold =
                                cand.interrupt == 0 && s.target_age_pulses < co.target_min_commit;
                            self.hyst[r] = t as u8 | if hold { 0x80 } else { 0 };
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Routines: out fields, need steps and order posts, then the board
    /// takes this call's orders (visible from the next pulse).
    fn routine_post(
        &mut self,
        brain: &Brain,
        candidates: &[NpcCandidates],
        out_decisions: &[Decision],
        io: &mut RoutineIo<'_>,
        b: usize,
    ) {
        let rt = brain.routine();
        let (rows, board, pulse) = io;
        let pulse = *pulse;
        for r in 0..b {
            let rr = &mut rows[r];
            rr.block_id = self.rt_block[r];
            rr.order_code = self.rt_code[r];
            rr.order_issuer = self.rt_issuer[r];
            rr.order_ignored = u32::from(self.rt_ignored[r]);
            rr.issued_code = NO_ORDER;
            if !self.row_valid[r] {
                continue;
            }
            let v = out_decisions[r].action_id;
            for (n, val) in rt.needs.iter().zip(rr.needs.iter_mut()) {
                *val = n.step(*val, v);
            }
            if let (Some(is), Some(bd)) = (rt.issue_of(v), board.as_mut()) {
                if rr.lead_group_id != NO_ID {
                    bd.post(
                        rr.lead_group_id,
                        OrderSlot {
                            order_code: is.code,
                            priority: is.priority,
                            issuer: candidates[r].npc_id,
                            reserved: 0,
                            issued_pulse: pulse,
                            expires_pulse: pulse.saturating_add(u64::from(is.expires)),
                        },
                    );
                    rr.issued_code = is.code;
                }
            }
        }
        if let Some(bd) = board.as_mut() {
            bd.commit(pulse);
        }
    }

    /// 3d. Squad calls: each row's role, token and target for next pulse.
    fn squad_post(&self, out_decisions: &[Decision], sq: &mut [SquadRow], b: usize) {
        for r in 0..b {
            let st = self.pick_state[r];
            if st == 0 {
                continue;
            }
            let s = &mut sq[r];
            let role = self.co_role[r];
            s.role_age_pulses = if role != NO_ID && role == s.role_id {
                s.role_age_pulses.saturating_add(1)
            } else {
                0
            };
            s.role_id = role;
            s.token_id = self.co_tok[r];
            if st == 2 {
                let t = out_decisions[r].target_id;
                s.target_age_pulses = if t != NO_ID && t == s.target_id {
                    s.target_age_pulses.saturating_add(1)
                } else {
                    0
                };
                s.target_id = t;
            }
        }
    }

    // `think_impl`'s option steps live in their own functions: the frame of
    // `think_impl` is on the stack for the whole decision, and unoptimized
    // builds give every temporary its own slot there.

    /// Verb x candidate scoring of a candidate-set call: each verb's best
    /// candidate of rows `lo..hi` into `best_c`, its term added to the
    /// verb's logit.
    fn candidate_terms(
        &mut self,
        brain: &Brain,
        cs: &CandidateSet<'_>,
        extra: Option<ExtraTargetFeatures<'_>>,
        lo: usize,
        hi: usize,
        a: usize,
    ) {
        for r in lo..hi {
            let sbase = self.row_style[r] as usize * a;
            let first = cs.runs[r].first as usize;
            let list = cs.row(r);
            for v in 0..a {
                let n = self.tw_len[sbase + v] as usize;
                let pairs = &self.tw_pairs[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..n];
                let pcurves = &self.tw_curve[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..n];
                let (slot, best) = best_candidate(brain, list, first, extra, v, pairs, pcurves);
                self.best_c[r * a + v] = slot;
                if best.is_finite() {
                    self.logits[r * a + v] += best;
                }
            }
        }
    }

    /// A failed action is not retried at once: its verb is not legal this
    /// pulse unless it is the only one (never under interrupt).
    fn mask_failed(
        &mut self,
        candidates: &[NpcCandidates],
        outcomes: &[u32],
        lo: usize,
        hi: usize,
        a: usize,
    ) {
        for r in lo..hi {
            let cand = &candidates[r];
            let (_, _, _, failed) = eff_clock(cand, outcomes[r]);
            if !self.row_valid[r] || cand.interrupt != 0 || failed as usize >= a {
                continue;
            }
            let m = &mut self.mask_buf[r * a..(r + 1) * a];
            let legal = |m: &[f32], v: usize| is_legal(m[v]);
            let fv = failed as usize;
            if legal(m, fv) && (0..a).any(|v| v != fv && legal(m, v)) {
                m[fv] = 0.0;
            }
        }
    }

    /// The why snapshots, after every row is written.
    #[allow(clippy::too_many_arguments)]
    fn fill_whys(
        &self,
        brain: &Brain,
        candidates: &[NpcCandidates],
        out_decisions: &[Decision],
        cset: Option<&CandidateSet<'_>>,
        extra: Option<ExtraTargetFeatures<'_>>,
        outcomes: Option<&[u32]>,
        why: &mut [Why],
    ) {
        let a = brain.action_count() as usize;
        let outcome = |r: usize| outcomes.map_or(OUTCOME_NONE, |o| o[r]);
        for (r, (cand, out)) in candidates.iter().zip(why.iter_mut()).enumerate() {
            let decided = self.pick_state[r] == 2;
            let d = out_decisions[r];
            let ci = if decided && cset.is_some() {
                self.best_c[r * a + d.action_id as usize]
            } else {
                u16::MAX
            };
            let ctx = why::RowCtx {
                cand,
                outcome: outcome(r),
                cset,
                extra,
                decided,
                action_id: d.action_id,
                target_id: d.target_id,
                candidate_index: if ci == u16::MAX { NO_ID } else { u32::from(ci) },
                reason: self.pick_reason[r],
            };
            self.fill_why(brain, r, &ctx, out);
        }
    }
}

/// Whether a row's mask entry says the verb is legal. The thinker fills the
/// mask with `0.0` and `1.0` only; the test is written so that any other
/// value (a NaN, a negative, an infinity) reads as not legal.
#[inline]
pub(crate) fn is_legal(mask: f32) -> bool {
    mask.is_finite() && mask > 0.0
}

/// The verb clock a row decides with, `(last, prev, age, failed)`: an
/// outcome of succeeded or failed ends the current verb this pulse (it
/// becomes the previous verb, aged 0, and no verb is current); `failed` is
/// the failed verb or [`NO_ID`].
pub(crate) fn eff_clock(cand: &NpcCandidates, outcome: u32) -> (u32, u32, u32, u32) {
    let ended = outcome == OUTCOME_SUCCEEDED || outcome == OUTCOME_FAILED;
    if ended && cand.last_verb_id != NO_ID {
        let failed = if outcome == OUTCOME_FAILED {
            cand.last_verb_id
        } else {
            NO_ID
        };
        (NO_ID, cand.last_verb_id, 0, failed)
    } else {
        (
            cand.last_verb_id,
            cand.prev_verb_id,
            cand.verb_age_pulses,
            NO_ID,
        )
    }
}

/// Candidate `c`'s utility term for a verb with target weights `pairs` (and
/// their curves): game score, then each weight times its curved feature, in
/// order, as [`best_candidate`] scores it; a non-finite term is `-inf`.
fn candidate_term(
    brain: &Brain,
    c: &args::Candidate,
    cand_idx: usize,
    extra: Option<ExtraTargetFeatures<'_>>,
    pairs: &[(u8, f32)],
    pcurves: &[u16],
) -> f32 {
    let tcurves = brain.target_curves();
    let mut term = c.score;
    for (&(k, wk), &ci) in pairs.iter().zip(pcurves) {
        let k = k as usize;
        let x = if k < MAX_TARGET_FEATURES {
            c.features[k]
        } else {
            extra.map_or(0.0, |ex| ex.cand_val(cand_idx, k))
        };
        let x = match tcurves.get(ci as usize) {
            Some(cv) => cv.kind.apply(x),
            None => x,
        };
        term += wk * x;
    }
    if term.is_finite() {
        term
    } else {
        f32::NEG_INFINITY
    }
}

/// The `per_target` claim of a row that keeps its last decision `d`: the
/// token key of the candidate in its run with `d`'s target id (and a verb it
/// may serve), else `d.target_id` itself.
fn kept_claim(cset: Option<&args::CandidateSet<'_>>, r: usize, d: &Decision) -> u32 {
    cset.and_then(|cs| {
        cs.row(r)
            .iter()
            .find(|c| c.id == d.target_id && (c.action_id == NO_ID || c.action_id == d.action_id))
            .map(args::Candidate::token_key)
    })
    .unwrap_or(d.target_id)
}

/// Verb `v`'s best candidate of `list` under utility scoring: `(index or
/// u16::MAX, term)`, scored exactly as a target slot (game score, then each
/// of the verb's target weights times its curved feature, in order). Only
/// candidates for every verb or for `v` count; first on ties; a non-finite
/// term ranks last but stays selectable.
fn best_candidate(
    brain: &Brain,
    list: &[args::Candidate],
    first: usize,
    extra: Option<ExtraTargetFeatures<'_>>,
    v: usize,
    pairs: &[(u8, f32)],
    pcurves: &[u16],
) -> (u16, f32) {
    let tcurves = brain.target_curves();
    let mut slot = u16::MAX;
    let mut best = f32::NEG_INFINITY;
    for (i, c) in list.iter().enumerate() {
        if c.action_id != NO_ID && c.action_id as usize != v {
            continue;
        }
        let mut term = c.score;
        for (&(k, wk), &ci) in pairs.iter().zip(pcurves) {
            let k = k as usize;
            let x = if k < MAX_TARGET_FEATURES {
                c.features[k]
            } else {
                extra.map_or(0.0, |ex| ex.cand_val(first + i, k))
            };
            let x = match tcurves.get(ci as usize) {
                Some(cv) => cv.kind.apply(x),
                None => x,
            };
            term += wk * x;
        }
        let term = if term.is_finite() {
            term
        } else {
            f32::NEG_INFINITY
        };
        if slot == u16::MAX || term > best {
            best = term;
            slot = i as u16;
        }
    }
    (slot, best)
}

/// Row `r`'s observation: `row_stride` raw fields with an adapter, `fc`
/// features without; `None` when the buffer is short.
fn row_slice<'a>(
    raw_or_features: &'a [f32],
    adapter: Option<&ObservationAdapter>,
    row_stride: usize,
    fc: usize,
    r: usize,
) -> Option<&'a [f32]> {
    let w = if adapter.is_some() { row_stride } else { fc };
    raw_or_features.get(r * w..(r + 1) * w)
}

/// The style a row starts with (before its mode): the brain's
/// `interrupt_style` under interrupt, else its own; `None` if the brain
/// lacks it.
fn start_style(brain: &Brain, cand: &NpcCandidates) -> Option<u8> {
    let st = if cand.interrupt != 0 && brain.interrupt_style() != NO_ID {
        brain.interrupt_style()
    } else {
        cand.style_id
    };
    (st < brain.style_count()).then_some(st as u8)
}

/// Every check that fails a row, in a fixed order, then the unknown-verb
/// warning. Adapts the observation into `dst` (`feature_count` wide; only
/// meaningful when the row does not fail).
fn check_row(
    brain: &Brain,
    adapter: Option<&ObservationAdapter>,
    raw: Option<&[f32]>,
    cand: &NpcCandidates,
    style_ok: bool,
    action_count: usize,
    dst: &mut [f32],
) -> RowStatus {
    let lc = cand.legal_count as usize;
    if lc > MAX_LEGAL_VERBS {
        return RowStatus::TooManyLegal;
    }
    if cand.reserved2 != [0; 1] {
        return RowStatus::ReservedSet;
    }
    // A mode brain needs a mode it has; any other brain, zeros.
    let mode_ok = if brain.has_modes() {
        cand.mode_id < brain.modes().count()
    } else {
        cand.mode_id == 0 && cand.mode_age_pulses == 0
    };
    if !mode_ok {
        return RowStatus::BadMode;
    }
    if !style_ok {
        return RowStatus::BadStyle;
    }
    let obs_ok = match (adapter, raw) {
        (_, None) => false,
        (Some(ad), Some(row)) => ad.adapt_row(row, dst).is_ok(),
        (None, Some(src)) => {
            let ok = src.iter().all(|x| x.is_finite());
            if ok {
                dst.copy_from_slice(src);
            }
            ok
        }
    };
    if !obs_ok {
        return RowStatus::BadObservation;
    }
    if cand.legal_verbs[..lc]
        .iter()
        .any(|&v| v as usize >= action_count)
    {
        return RowStatus::UnknownVerb;
    }
    RowStatus::Ok
}

/// The supervisor's settings for one call (see [`CpuThinker::pick_row`]).
struct Select {
    cons: bool,
    safe_id: usize,
    survive_id: usize,
    thresh: f32,
    variety: usize,
}

/// A row's legal target slots and its last target's slot (`usize::MAX`
/// none) from its hysteresis byte: while `target_min_commit` holds
/// (`0x80`), only that slot is legal.
fn hyst_slots(cand: &NpcCandidates, h: u8) -> (u32, usize) {
    let legal = cand.target_mask & (u32::MAX >> (32 - MAX_TARGETS));
    if h == u8::MAX {
        return (legal, usize::MAX);
    }
    let t = (h & 0x1f) as usize;
    if h & 0x80 != 0 {
        (1u32 << t, t)
    } else {
        (legal, t)
    }
}

impl CpuThinker {
    /// The supervisor's pick for valid row `r` from its mask and scores:
    /// writes `pick_state` (1 no legal verb, 2 picked), `pick_verb`,
    /// `pick_score`, `pick_reason` and `pick_nf`.
    fn pick_row(&mut self, sel: &Select, r: usize, a: usize, cand: &NpcCandidates) {
        let row_mask = &self.mask_buf[r * a..(r + 1) * a];
        let row_probs = &self.probs[r * a..(r + 1) * a];
        // What the supervisor ranks and reports: the probability, or
        // under considerations the score itself (bounded, so
        // `confidence_threshold` reads as "no verb scores this well").
        let row_logits = &self.logits[r * a..(r + 1) * a];
        let row_rank = if sel.cons { row_logits } else { row_probs };
        let cons = sel.cons;
        let (safe_id, survive_id) = (sel.safe_id, sel.survive_id);

        // Raw highest verb (before mask) to detect when mask-0 vetoed the raw top verb.
        let raw_best_verb = self.raw_top[r] as usize;
        let mut legal_best_verb: Option<usize> = None;
        let mut legal_best_prob = f32::NEG_INFINITY;
        let mut legal_sum = 0.0f32;
        let mut nonfinite = false;

        for col in 0..a {
            let p = if row_rank[col].is_finite() {
                row_rank[col]
            } else {
                0.0
            };
            let m = row_mask[col];
            if is_legal(m) {
                // The note covers the logit too: a legal verb's sum that
                // overflowed to -inf leaves its probability a finite 0
                // (masked verbs are -inf on purpose, but they are not legal).
                nonfinite |= !row_rank[col].is_finite() || !row_logits[col].is_finite();
                legal_sum += p;
                if legal_best_verb.is_none() || p > legal_best_prob {
                    legal_best_prob = p;
                    legal_best_verb = Some(col);
                }
            }
        }
        // Confidence is measured among the legal verbs only, so masking the
        // brain's favourite does not make every legal choice look weak.
        let conf = |p: f32| {
            if cons {
                p
            } else if legal_sum > 0.0 {
                p / legal_sum
            } else {
                0.0
            }
        };
        let legal_best_prob = conf(legal_best_prob);

        // The supervisor's own verbs only need to be legal: a forced
        // survive or safe action with no target nominated gets no target.
        let safe_legal = is_legal(row_mask[safe_id]);
        let decided = if cand.interrupt != 0 {
            let surv_legal = is_legal(row_mask[survive_id]);
            if surv_legal {
                Some((
                    survive_id as u32,
                    conf(row_rank[survive_id]),
                    TraceReason::Interrupt,
                ))
            } else if safe_legal {
                // No survive verb allowed: the safe verb, never the
                // utility winner (which may be a charge).
                Some((
                    safe_id as u32,
                    conf(row_rank[safe_id]),
                    TraceReason::Interrupt,
                ))
            } else {
                legal_best_verb.map(|v| (v as u32, legal_best_prob, TraceReason::Interrupt))
            }
        } else {
            legal_best_verb.map(|v| {
                if legal_best_prob < sel.thresh && safe_legal {
                    // The supervisor replaced a weak pick with safe_action: a veto.
                    // If the weak pick already was safe_action nothing changed.
                    let why = if v != safe_id {
                        TraceReason::SupervisorVeto
                    } else {
                        TraceReason::LowConfidence
                    };
                    (safe_id as u32, conf(row_rank[safe_id]), why)
                } else if sel.variety > 1 && cand.variety_seed != 0 {
                    let pick = pick_varied(row_probs, row_mask, sel.variety, cand);
                    if pick < a && pick != v {
                        (pick as u32, conf(row_rank[pick]), TraceReason::Varied)
                    } else if v != raw_best_verb {
                        (v as u32, legal_best_prob, TraceReason::Masked)
                    } else {
                        (v as u32, legal_best_prob, TraceReason::Chosen)
                    }
                } else {
                    let why = if v != raw_best_verb {
                        TraceReason::Masked
                    } else {
                        TraceReason::Chosen
                    };
                    (v as u32, legal_best_prob, why)
                }
            })
        };
        self.pick_nf[r] = nonfinite;
        match decided {
            Some((v, sc, why)) => {
                self.pick_state[r] = 2;
                self.pick_verb[r] = v;
                self.pick_score[r] = sc;
                self.pick_reason[r] = why;
            }
            None => {
                self.pick_state[r] = 1;
                self.pick_verb[r] = NO_ID;
            }
        }
    }

    /// Step 3b of a squad call: hand out each token pool's tokens and make
    /// the rows left without one pick the next-best unclaimed target (for
    /// `per_target` pools) or pick again without that verb, until every pool
    /// holds (see [`Self::think_squad`] and [`Self::think_squad_shared`]).
    /// With candidates (`cset`), `per_target` claims are each chosen
    /// candidate's [`args::Candidate::token_key`] and the next-best target is
    /// the verb's next-best candidate whose claim has room. Allocates nothing.
    #[allow(clippy::too_many_arguments)]
    fn resolve_tokens(
        &mut self,
        brain: &Brain,
        sel: &Select,
        candidates: &[NpcCandidates],
        cset: Option<&args::CandidateSet<'_>>,
        extra: Option<ExtraTargetFeatures<'_>>,
        sq: &[SquadRow],
        kept: &[Decision],
        shared_board: Option<&mut crate::coord::SharedTokenBoard>,
        a: usize,
        f: usize,
    ) {
        let co = brain.coordination();
        let b = candidates.len();
        let pool_of = |v: u32| co.needs_token.get(v as usize).copied().unwrap_or(NO_ID);
        // A row that keeps its decision keeps its token while that decision
        // still needs the pool: it counts against `max`.
        for r in 0..b {
            if self.pick_state[r] != 2 {
                let t = sq[r].token_id;
                if t != NO_ID && pool_of(kept[r].action_id) == t {
                    self.co_tok[r] = t;
                }
            }
        }
        let tcurves = brain.target_curves();
        let keep_t = co.target_keep_bonus + co.target_switch_cost;
        // Every pass that changes something moves a row to another target slot or drops one of
        // its verbs, so a correct run settles long before this many passes. A run that does not
        // settle is a bug: test and debug builds stop with a panic instead of hanging; release
        // builds keep the decisions made so far.
        let pass_cap = 4 * b * (MAX_TARGETS + a) + 16;
        let mut passes = 0usize;
        loop {
            passes += 1;
            if passes > pass_cap {
                if cfg!(debug_assertions) {
                    panic!("token resolver did not settle within {pass_cap} passes");
                }
                break;
            }
            let mut changed = false;
            for (p, pool) in co.tokens.iter().enumerate() {
                let p_hash = crate::coord::pool_name_hash(&pool.name);
                let p = p as u32;
                // Everyone using the pool now: holders and requesters.
                let mut n = 0usize;
                for r in 0..b {
                    let wants = self.pick_state[r] == 2
                        && self.co_tok[r] == NO_ID
                        && pool_of(self.pick_verb[r]) == p;
                    if self.co_tok[r] == p || wants {
                        self.co_idx[n] = r as u32;
                        n += 1;
                    }
                }
                if n == 0 {
                    continue;
                }
                // Each user's target (per_target pools; 0 otherwise): with
                // candidates, the claim of the chosen candidate.
                for &r in &self.co_idx[..n] {
                    let r = r as usize;
                    self.co_tgt[r] = if !pool.per_target {
                        0
                    } else if self.pick_state[r] != 2 {
                        kept_claim(cset, r, &kept[r])
                    } else if let Some(cs) = cset {
                        match self.best_c[r * a + self.pick_verb[r] as usize] {
                            u16::MAX => NO_ID,
                            i => cs.row(r)[i as usize].token_key(),
                        }
                    } else {
                        match self.best_t[r * a + self.pick_verb[r] as usize] {
                            u8::MAX => NO_ID,
                            t => candidates[r].target_ids[t as usize],
                        }
                    };
                }
                {
                    let (tgt, tok, verb, state, sc, feats, bc) = (
                        &self.co_tgt,
                        &self.co_tok,
                        &self.pick_verb,
                        &self.pick_state,
                        &self.pick_score,
                        &self.feat_buf,
                        &self.best_c,
                    );
                    let held = |r: usize| tok[r] == p;
                    // The id of what the row aims at now (the chosen candidate's id
                    // with candidates; its claim otherwise), for last pulse's target.
                    let aim_id = |r: usize| -> u32 {
                        match cset {
                            Some(cs) if state[r] == 2 => match bc[r * a + verb[r] as usize] {
                                u16::MAX => NO_ID,
                                i => cs.row(r)[i as usize].id,
                            },
                            Some(_) => kept[r].target_id,
                            None => tgt[r],
                        }
                    };
                    let sticky = |r: usize| {
                        sq[r].token_id == p && (!pool.per_target || aim_id(r) == sq[r].target_id)
                    };
                    let nan_last = |v: f32| if v.is_nan() { f32::NEG_INFINITY } else { v };
                    let prio = |r: usize| -> f32 {
                        if state[r] != 2 {
                            return 0.0;
                        }
                        match co.token_priority[verb[r] as usize] {
                            NO_ID => 0.0,
                            fi => nan_last(feats[r * f + fi as usize]),
                        }
                    };
                    let score = |r: usize| nan_last(sc[r]);
                    // Per target, holders, then last pulse's holders, then by
                    // score, priority feature and npc_id: never by row position.
                    self.co_idx[..n].sort_unstable_by(|&x, &y| {
                        let (x, y) = (x as usize, y as usize);
                        tgt[x]
                            .cmp(&tgt[y])
                            .then_with(|| held(y).cmp(&held(x)))
                            .then_with(|| sticky(y).cmp(&sticky(x)))
                            .then_with(|| score(y).total_cmp(&score(x)))
                            .then_with(|| prio(y).total_cmp(&prio(x)))
                            .then_with(|| candidates[x].npc_id.cmp(&candidates[y].npc_id))
                            .then_with(|| x.cmp(&y))
                    });
                }
                // Holders per target, one entry per run of equal targets (sorted
                // ascending), kept up to date as this pass hands out tokens.
                let mut runs = 0usize;
                for k in 0..n {
                    let r = self.co_idx[k] as usize;
                    let t = self.co_tgt[r];
                    if runs == 0 || self.co_run[runs - 1].0 != t {
                        self.co_run[runs] = (t, 0);
                        runs += 1;
                    }
                    if self.co_tok[r] == p {
                        self.co_run[runs - 1].1 += 1;
                    }
                }
                let mut run = 0usize;
                let mut i = 0usize;
                while i < n {
                    let group = self.co_tgt[self.co_idx[i] as usize];
                    debug_assert_eq!(self.co_run[run].0, group);
                    let board_used = shared_board
                        .as_deref()
                        .map_or(0, |bd| bd.count_hash(p_hash, group));
                    let mut used = board_used;
                    while i < n && self.co_tgt[self.co_idx[i] as usize] == group {
                        let r = self.co_idx[i] as usize;
                        i += 1;
                        if self.co_tok[r] == p {
                            used += 1;
                        } else if used < pool.max {
                            self.co_tok[r] = p;
                            self.co_run[run].1 += 1;
                            used += 1;
                        } else if let (true, Some(cs)) = (pool.per_target, cset) {
                            // Candidates: the verb's next-best candidate whose claim
                            // (token slot, else id) still has room in this pool.
                            let v = self.pick_verb[r] as usize;
                            let sbase = self.row_style[r] as usize * a;
                            let tw_n = self.tw_len[sbase + v] as usize;
                            let pairs =
                                &self.tw_pairs[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..tw_n];
                            let pcurves =
                                &self.tw_curve[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..tw_n];
                            let first = cs.runs[r].first as usize;
                            let mut alt = u16::MAX;
                            let mut alt_rank = f32::NEG_INFINITY;
                            for (ci, c) in cs.row(r).iter().enumerate() {
                                if c.action_id != NO_ID && c.action_id as usize != v {
                                    continue;
                                }
                                let key = c.token_key();
                                if key == group {
                                    continue;
                                }
                                let ext_cnt = shared_board
                                    .as_deref()
                                    .map_or(0, |bd| bd.count_hash(p_hash, key));
                                let local_cnt = self.co_run[..runs]
                                    .binary_search_by_key(&key, |&(t, _)| t)
                                    .map_or(0, |k| self.co_run[k].1);
                                if ext_cnt + local_cnt >= pool.max {
                                    continue;
                                }
                                let term =
                                    candidate_term(brain, c, first + ci, extra, pairs, pcurves);
                                let rank = if c.id == sq[r].target_id {
                                    term + keep_t
                                } else {
                                    term
                                };
                                if alt == u16::MAX || rank > alt_rank {
                                    alt_rank = rank;
                                    alt = ci as u16;
                                }
                            }
                            if alt != u16::MAX {
                                self.best_c[r * a + v] = alt;
                            } else {
                                self.mask_buf[r * a + v] = 0.0;
                                self.pick_row(sel, r, a, &candidates[r]);
                            }
                            changed = true;
                        } else if pool.per_target {
                            // Try next-best legal target slot for the same verb whose
                            // target_id still has capacity in this pool.
                            let v = self.pick_verb[r] as usize;
                            let cand = &candidates[r];
                            let sbase = self.row_style[r] as usize * a;
                            let tw_n = self.tw_len[sbase + v] as usize;
                            let pairs =
                                &self.tw_pairs[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..tw_n];
                            let pcurves =
                                &self.tw_curve[(sbase + v) * MAX_TOTAL_TARGET_FEATURES..][..tw_n];
                            let (legal_slots, hs) = hyst_slots(cand, self.hyst[r]);
                            let mut alt_slot = u8::MAX;
                            let mut alt_rank = f32::NEG_INFINITY;
                            let mut bits = legal_slots;
                            while bits != 0 {
                                let t = bits.trailing_zeros() as usize;
                                bits &= bits - 1;
                                let tid = cand.target_ids[t];
                                if tid == group {
                                    continue;
                                }
                                let ext_cnt = shared_board
                                    .as_deref()
                                    .map_or(0, |bd| bd.count_hash(p_hash, tid));
                                let local_cnt = self.co_run[..runs]
                                    .binary_search_by_key(&tid, |&(t, _)| t)
                                    .map_or(0, |k| self.co_run[k].1);
                                if ext_cnt + local_cnt >= pool.max {
                                    continue;
                                }
                                let mut term = cand.target_scores[t];
                                if tw_n > 0 {
                                    let tfs = &cand.target_features[t * MAX_TARGET_FEATURES..]
                                        [..MAX_TARGET_FEATURES];
                                    if tcurves.is_empty() {
                                        for &(k, wk) in pairs {
                                            let k = k as usize;
                                            let x = if k < MAX_TARGET_FEATURES {
                                                tfs[k]
                                            } else {
                                                extra.map_or(0.0, |ex| ex.row_val(r, t, k))
                                            };
                                            term += wk * x;
                                        }
                                    } else {
                                        for (&(k, wk), &ci) in pairs.iter().zip(pcurves) {
                                            let k = k as usize;
                                            let x = if k < MAX_TARGET_FEATURES {
                                                tfs[k]
                                            } else {
                                                extra.map_or(0.0, |ex| ex.row_val(r, t, k))
                                            };
                                            let x = match tcurves.get(ci as usize) {
                                                Some(c) => c.kind.apply(x),
                                                None => x,
                                            };
                                            term += wk * x;
                                        }
                                    }
                                }
                                let term = if term.is_finite() {
                                    term
                                } else {
                                    f32::NEG_INFINITY
                                };
                                let rank = if t == hs { term + keep_t } else { term };
                                if alt_slot == u8::MAX || rank > alt_rank {
                                    alt_rank = rank;
                                    alt_slot = t as u8;
                                }
                            }
                            if alt_slot != u8::MAX {
                                self.best_t[r * a + v] = alt_slot;
                                changed = true;
                            } else {
                                self.mask_buf[r * a + v] = 0.0;
                                self.pick_row(sel, r, a, cand);
                                changed = true;
                            }
                        } else {
                            // No token: this verb is out for the row this pulse.
                            self.mask_buf[r * a + self.pick_verb[r] as usize] = 0.0;
                            self.pick_row(sel, r, a, &candidates[r]);
                            changed = true;
                        }
                    }
                    run += 1;
                }
            }
            if !changed {
                break;
            }
        }
        if let Some(bd) = shared_board {
            for (p, pool) in co.tokens.iter().enumerate() {
                let p_hash = crate::coord::pool_name_hash(&pool.name);
                let p = p as u32;
                for r in 0..b {
                    if self.co_tok[r] == p {
                        let tid = if !pool.per_target {
                            0
                        } else if self.pick_state[r] != 2 {
                            kept_claim(cset, r, &kept[r])
                        } else if let Some(cs) = cset {
                            match self.best_c[r * a + self.pick_verb[r] as usize] {
                                u16::MAX => NO_ID,
                                i => cs.row(r)[i as usize].token_key(),
                            }
                        } else {
                            match self.best_t[r * a + self.pick_verb[r] as usize] {
                                u8::MAX => NO_ID,
                                t => candidates[r].target_ids[t as usize],
                            }
                        };
                        bd.record_hash(p_hash, tid);
                    }
                }
            }
        }
    }
}

/// A kept decision's `verb_id` must index *this* pulse's legal list: the
/// position of its `action_id` there, or [`NO_ID`] when it is not listed (or the
/// list is over-long). Everything else in the decision is left as it was.
fn remap_kept(d: &mut Decision, cand: &NpcCandidates) {
    d.verb_id = legal_slot(cand, d.action_id);
}

/// Position of brain action `action_id` in `cand`'s legal list, or [`NO_ID`]
/// when it is not listed, is [`NO_ID`] itself, or the list is over-long.
/// This is the `verb_id` a kept decision carries.
pub fn legal_slot(cand: &NpcCandidates, action_id: u32) -> u32 {
    let lc = cand.legal_count as usize;
    if action_id == NO_ID || lc > MAX_LEGAL_VERBS {
        return NO_ID;
    }
    cand.legal_verbs[..lc]
        .iter()
        .position(|&v| v == action_id)
        .map_or(NO_ID, |i| i as u32)
}

/// A `Vec` of `n` copies of `v`, or `CapacityExceeded` if the memory is not there.
fn try_filled<T: Clone>(n: usize, v: T) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_batch"))?;
    out.resize(n, v);
    Ok(out)
}

/// `variety = n`: one of the `n` most likely legal verbs (ties to the lower
/// id), drawn with probability proportional to its own, from a hash of the
/// row's seed and NPC id: exact integer and `f32` operations only, so every
/// machine draws the same verb.
fn pick_varied(probs: &[f32], mask: &[f32], n: usize, cand: &NpcCandidates) -> usize {
    let mut top = [(0.0f32, usize::MAX); crate::brain::MAX_VARIETY as usize];
    let n = n.min(top.len());
    for (v, (&p, &m)) in probs.iter().zip(mask).enumerate() {
        if !(is_legal(m) && p.is_finite() && p > 0.0) {
            continue;
        }
        // Insert into the sorted top list (higher first, lower id on ties).
        let mut i = n;
        while i > 0 && (top[i - 1].1 == usize::MAX || p > top[i - 1].0) {
            i -= 1;
        }
        if i < n {
            top.copy_within(i..n - 1, i + 1);
            top[i] = (p, v);
        }
    }
    let k = top[..n].iter().take_while(|t| t.1 != usize::MAX).count();
    if k == 0 {
        return probs.len(); // nothing drawable; the caller's pick stands
    }
    let total: f32 = top[..k].iter().map(|t| t.0).sum();
    // splitmix64 of (seed, npc): 24 random bits -> [0, 1).
    let mut z = (u64::from(cand.variety_seed) << 32 | u64::from(cand.npc_id))
        .wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^= z >> 31;
    let u = (z >> 40) as f32 / (1u32 << 24) as f32;
    let mut at = u * total;
    for t in &top[..k] {
        if at < t.0 {
            return t.1;
        }
        at -= t.0;
    }
    top[k - 1].1
}

fn select_waypoint(cand: &NpcCandidates, max_slots: usize) -> u32 {
    // Only the legal slots are visited (set bits, lowest first), so the result
    // is the same as walking every slot: the first legal slot wins ties and a
    // non-finite cost ranks last.
    let slots = max_slots.min(MAX_WAYPOINTS);
    let mut bits = cand.waypoint_mask & ((1u32 << slots) - 1);
    let mut best_slot: Option<usize> = None;
    let mut best_cost = f32::INFINITY;
    while bits != 0 {
        let w = bits.trailing_zeros() as usize;
        bits &= bits - 1;
        let c = if cand.waypoint_costs[w].is_finite() {
            cand.waypoint_costs[w]
        } else {
            f32::INFINITY
        };
        if best_slot.is_none() || c < best_cost {
            best_cost = c;
            best_slot = Some(w);
        }
    }
    best_slot.map_or(NO_ID, |w| cand.waypoint_ids[w])
}

/// For a utility (single-layer) brain: the feature whose `weight * value` most
/// separated the chosen verb from the best other legal verb. With no other
/// legal verb, the feature with the largest `|weight * value|` for the chosen verb.
/// [`NO_ID`] when no feature pushed the chosen verb ahead (its bias decided).
/// The layer shapes a thinker accepts. Layer 0 is keyed by the game's
/// feature count, not the input count, so a hot-swapped brain with
/// different response curves is the same shape (its rows may be wider:
/// `CpuThinker::ensure_input_width`).
fn shape_sig(brain: &Brain) -> [(u32, u32); crate::brain::MAX_BRAIN_LAYERS] {
    let mut sig = [(0u32, 0u32); crate::brain::MAX_BRAIN_LAYERS];
    for (l, s) in sig.iter_mut().enumerate().take(brain.num_layers()) {
        let (i, o) = brain.layer_shape(l).unwrap_or((0, 0));
        *s = if l == 0 {
            (brain.feature_count(), o)
        } else {
            (i, o)
        };
    }
    sig
}

/// Under `scoring = considerations`: the feature of the chosen verb's
/// `consider` line with the lowest response (what held its score down
/// most); [`NO_ID`] for a verb without `consider` lines.
fn top_consideration(brain: &Brain, row_feats: &[f32], verb: usize) -> u32 {
    let mut best: Option<(u32, f32)> = None;
    for c in brain
        .considers()
        .iter()
        .filter(|c| c.action as usize == verb)
    {
        let s =
            crate::brain::consideration_factor(c.kind.apply(row_feats[c.feature as usize]), 0.0);
        if best.is_none_or(|(_, b)| s < b) {
            best = Some((c.feature, s));
        }
    }
    best.map_or(NO_ID, |(f, _)| f)
}

fn top_feature_utility(
    brain: &Brain,
    style: u32,
    row_feats: &[f32],
    row_mask: &[f32],
    verb: usize,
) -> u32 {
    let a = brain.action_count() as usize;
    // The call checked the style and the brain's layers.
    let (Some(w), Some(b)) = (
        brain.layer_weights_styled(style, 0),
        brain.layer_bias_styled(style, 0),
    ) else {
        debug_assert!(false, "row style without weights");
        return NO_ID;
    };
    // Runner-up: best other legal verb by raw utility.
    let mut runner: Option<usize> = None;
    let mut runner_u = f32::NEG_INFINITY;
    for col in 0..a {
        if col == verb || !is_legal(row_mask[col]) {
            continue;
        }
        let u = b[col]
            + row_feats
                .iter()
                .enumerate()
                .map(|(k, &x)| x * w[k * a + col])
                .sum::<f32>();
        if runner.is_none() || u > runner_u {
            runner_u = u;
            runner = Some(col);
        }
    }
    let mut best_i = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (k, &x) in row_feats.iter().enumerate() {
        let contrib = match runner {
            Some(o) => x * (w[k * a + verb] - w[k * a + o]),
            None => (x * w[k * a + verb]).abs(),
        };
        if contrib > best_val {
            best_val = contrib;
            best_i = k;
        }
    }
    if best_val > 0.0 {
        best_i as u32
    } else {
        NO_ID
    }
}

/// Compute the input feature index (`0..F`) whose magnitude contribution
/// `|x_i * (d logit[verb] / d x_i)|` through the active ReLU path is largest
/// across all `1..=MAX_BRAIN_LAYERS` layers.
/// Runs only on sampled trace rows using pre-allocated scratch buffers (zero heap allocation).
fn compute_top_feature(
    brain: &Brain,
    style: u32,
    row_feats: &[f32],
    verb: usize,
    max_dim: usize,
    attr_acts: &mut [f32],
    attr_grad: &mut [f32],
) -> u32 {
    let f = row_feats.len();
    if f == 0 {
        return 0;
    }
    let num_layers = brain.num_layers();
    let v = verb.min(brain.action_count() as usize - 1);

    // 1. Forward single row through hidden layers `0..num_layers - 1` into `attr_acts`.
    for l in 0..num_layers - 1 {
        let (Some((in_d, out_d)), Some(w), Some(bias)) = (
            brain.layer_shape(l),
            brain.layer_weights_styled(style, l),
            brain.layer_bias_styled(style, l),
        ) else {
            // The call checked the style and the brain's layers.
            debug_assert!(false, "row style without weights");
            return 0;
        };
        let (in_u, out_u) = (in_d as usize, out_d as usize);
        for o in 0..out_u {
            let mut z = bias[o];
            for k in 0..in_u {
                let x_k = if l == 0 {
                    row_feats[k]
                } else {
                    attr_acts[(l - 1) * max_dim + k]
                };
                z += x_k * w[k * out_u + o];
            }
            attr_acts[l * max_dim + o] = if z > 0.0 { z } else { 0.0 };
        }
    }

    // 2. Seed backward sensitivity at the final linear layer `num_layers - 1` for output `v`.
    let (Some((in_last, out_last)), Some(w_last)) = (
        brain.layer_shape(num_layers - 1),
        brain.layer_weights_styled(style, num_layers - 1),
    ) else {
        debug_assert!(false, "row style without weights");
        return 0;
    };
    let (in_last_u, out_last_u) = (in_last as usize, out_last as usize);
    let (grad_a, grad_b) = attr_grad.split_at_mut(max_dim);
    for k in 0..in_last_u {
        grad_a[k] = w_last[k * out_last_u + v];
    }

    // 3. Propagate sensitivity backward through hidden layers `(num_layers - 2) ..= 0`.
    let mut cur_in_a = true;
    for l in (0..num_layers - 1).rev() {
        let (Some((in_d, out_d)), Some(w)) =
            (brain.layer_shape(l), brain.layer_weights_styled(style, l))
        else {
            debug_assert!(false, "row style without weights");
            return 0;
        };
        let (in_u, out_u) = (in_d as usize, out_d as usize);
        let act_row = &attr_acts[l * max_dim..l * max_dim + out_u];
        let (src_g, dst_g) = if cur_in_a {
            (&grad_a[..out_u], &mut grad_b[..in_u])
        } else {
            (&grad_b[..out_u], &mut grad_a[..in_u])
        };
        for (i, d) in dst_g.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for o in 0..out_u {
                if act_row[o] > 0.0 {
                    acc += w[i * out_u + o] * src_g[o];
                }
            }
            *d = acc;
        }
        cur_in_a = !cur_in_a;
    }

    let final_grad = if cur_in_a { &grad_a[..f] } else { &grad_b[..f] };
    let mut best_i = 0usize;
    let mut best_val = -1.0f32;
    for (i, (&x, &g)) in row_feats.iter().zip(final_grad).enumerate() {
        let contrib = (x * g).abs();
        if contrib > best_val {
            best_val = contrib;
            best_i = i;
        }
    }
    best_i as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
    const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");

    const HOLD: u32 = 0;
    const ADVANCE: u32 = 1;
    const FLANK: u32 = 2;
    const FLEE: u32 = 3;

    fn cand(npc_id: u32) -> NpcCandidates {
        let mut c = NpcCandidates {
            npc_id,
            trace_sample: 1,
            goal_id: 5,
            plan_step: 1,
            goal_age_pulses: 12,
            ..NpcCandidates::default()
        };
        c.target_ids[..3].copy_from_slice(&[10, 20, 30]);
        c.target_scores[..3].copy_from_slice(&[0.2, 0.9, 0.5]);
        c.target_mask = 0b111; // slot 1 (target 20) has the best score
        c.waypoint_ids = [500, 501, 502, 0, 0, 0, 0, 0];
        c.waypoint_costs = [9.0, 2.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        c.waypoint_mask = 0b111; // slot 1 (waypoint 501) is cheapest
        legal(&mut c, &[HOLD, ADVANCE, FLANK, FLEE]);
        c
    }

    /// Set a row's legal list.
    fn legal(c: &mut NpcCandidates, verbs: &[u32]) {
        c.legal_count = verbs.len() as u32;
        c.legal_verbs = [NO_ID; MAX_LEGAL_VERBS];
        c.legal_verbs[..verbs.len()].copy_from_slice(verbs);
    }

    /// The old per-row 0/1 mask, as each row's legal list.
    fn with_mask(cands: &[NpcCandidates], mask: &[f32], a: usize) -> Vec<NpcCandidates> {
        cands
            .iter()
            .enumerate()
            .map(|(r, c)| {
                let mut c = *c;
                let verbs: Vec<u32> = (0..a)
                    .filter(|&v| mask[r * a + v] > 0.0)
                    .map(|v| v as u32)
                    .collect();
                legal(&mut c, &verbs);
                c
            })
            .collect()
    }

    /// The sample brain with response curves on two of its lines: the same
    /// shape for a thinker, two more input columns per row.
    fn curved() -> Brain {
        let text = BRAIN
            .replacen(
                "  feature threat_level 1.5",
                "  feature threat_level 1.5 curve logistic mid=0.7 k=8",
                1,
            )
            .replacen(
                "  feature threat_level 0.5",
                "  feature threat_level 0.5 curve clamp lo=0.2 hi=0.8",
                1,
            );
        let brain = Brain::from_text(&text).unwrap();
        assert_eq!(brain.input_count(), brain.feature_count() + 2);
        brain
    }

    /// Review round 1: rows were padded for 64 curve columns the brain did
    /// not have, about 1 KB per row of `max_batch` for this 5-feature,
    /// 4-action brain. They are as wide as the brain's own inputs.
    #[test]
    fn the_workspace_rows_are_as_wide_as_the_brains_inputs() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let b = 1000;
        let th = CpuThinker::new(&brain, b as u32, 0).unwrap();
        let f = brain.input_count() as usize;
        assert_eq!((f, brain.action_count()), (5, 4));
        assert_eq!(th.feat_buf.len(), b * f);
        assert_eq!(th.act_a.len(), b * f);
        assert_eq!(th.act_b.len(), b * f);
        let curved = curved();
        let th = CpuThinker::new(&curved, b as u32, 0).unwrap();
        assert_eq!(th.feat_buf.len(), b * 7);
    }

    #[test]
    fn a_swapped_brain_with_more_curves_grows_the_rows_and_decides_as_a_fresh_thinker() {
        let plain = Brain::from_text(BRAIN).unwrap();
        let curved = curved();
        let rows = 40usize;
        let feats: Vec<f32> = (0..rows * 5).map(|i| (i % 13) as f32 / 12.0).collect();
        let cands: Vec<NpcCandidates> = (0..rows as u32).map(cand).collect();
        let decide = |th: &mut CpuThinker, brain: &Brain| {
            let mut d = vec![Decision::default(); rows];
            th.think_batch(brain, 1, None, &feats, 5, &cands, &mut d, rows as u32)
                .unwrap();
            let scores: Vec<u32> = (0..rows as u32)
                .flat_map(|r| th.row_scores(r).unwrap().to_vec())
                .map(f32::to_bits)
                .collect();
            let inputs: Vec<u32> = (0..rows as u32)
                .flat_map(|r| th.row_inputs(r).unwrap().to_vec())
                .map(f32::to_bits)
                .collect();
            (d, scores, inputs)
        };
        let mut fresh = CpuThinker::new(&curved, rows as u32, rows as u32).unwrap();
        let want = decide(&mut fresh, &curved);
        // Created for the brain without curves, then handed the one with.
        let mut th = CpuThinker::new(&plain, rows as u32, rows as u32).unwrap();
        let before = decide(&mut th, &plain);
        assert_eq!(th.input_width, 5);
        assert_eq!(decide(&mut th, &curved), want);
        assert_eq!((th.input_width, th.feat_buf.len()), (7, rows * 7));
        // And back: the narrower brain decides as it did, in the wider rows.
        assert_eq!(decide(&mut th, &plain), before);
        assert_eq!(th.input_width, 7);
    }

    struct Run {
        decisions: Vec<Decision>,
        report: ThinkReport,
        traces: Vec<TraceEntry>,
    }

    fn run(
        brain: &Brain,
        raw: &[f32],
        mask: &[f32],
        cands: &[NpcCandidates],
        prev: &[Decision],
        state_version: u64,
    ) -> Run {
        let adapter = ObservationAdapter::from_text(ADAPTER, brain).unwrap();
        let rows = cands.len() as u32;
        let mut thinker = CpuThinker::new(brain, rows, rows).unwrap();
        let mut decisions = prev.to_vec();
        let cands = with_mask(cands, mask, brain.action_count() as usize);
        let report = thinker
            .think_batch(
                brain,
                state_version,
                Some(&adapter),
                raw,
                adapter.num_fields() as usize,
                &cands,
                &mut decisions,
                rows,
            )
            .unwrap();
        Run {
            decisions,
            report,
            traces: thinker.traces().to_vec(),
        }
    }

    fn syntax_line(e: CoreError) -> (usize, String) {
        match e {
            CoreError::FileSyntax { line, msg, .. } => (line, msg),
            other => panic!("expected a line-numbered error, got {other:?}"),
        }
    }

    #[test]
    fn sample_brain_is_a_readable_utility_with_names() {
        let brain = Brain::from_text(BRAIN).unwrap();
        assert_eq!(
            brain.num_layers(),
            1,
            "a text brain is one readable utility layer"
        );
        assert_eq!(brain.verb_id("hold_cover"), Some(HOLD));
        assert_eq!(brain.verb_id("advance"), Some(ADVANCE));
        assert_eq!(brain.verb_id("flank"), Some(FLANK));
        assert_eq!(brain.verb_id("flee"), Some(FLEE));
        assert_eq!(brain.verb_id("teleport"), None);
        assert_eq!(brain.feature_id("goal_progress"), Some(4));
        assert_eq!(brain.safe_action_id(), HOLD);
        assert_eq!(brain.survive_action_id(), FLEE);
        assert_eq!(brain.switch_cost(), 1.5);
        // Round trip through the text form.
        let again = Brain::from_text(&brain.to_text().unwrap()).unwrap();
        assert_eq!(brain, again);
        // Reordering the action blocks changes ids, and lookup by name follows.
        let reordered = BRAIN.replace("hold_cover", "hold_cover_tmp");
        let b2 = Brain::from_text(&reordered).unwrap();
        assert_eq!(b2.verb_id("hold_cover_tmp"), Some(HOLD));
    }

    #[test]
    fn checker_gives_plain_line_numbered_errors_and_refuses_a_weight_blob() {
        let blob = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.3\n\
                    safe_action = a\nfeatures = x\nactions = a\nweights = [ 1.0 0.0 ]\n";
        let (line, msg) = syntax_line(Brain::check_text(blob).unwrap_err());
        assert_eq!(line, 6);
        assert!(msg.contains("action <name>"), "{msg}");

        let bad_feature = BRAIN.replace("feature ammo_ratio 2.0", "feature mana 2.0");
        let (line, msg) = syntax_line(Brain::check_text(&bad_feature).unwrap_err());
        assert_eq!(msg, "unknown feature 'mana'");
        assert_eq!(
            BRAIN.lines().nth(line - 1).unwrap().trim(),
            "feature ammo_ratio 2.0"
        );

        let bad_number = BRAIN.replace("switch_cost = 1.5", "switch_cost = lots");
        let (_, msg) = syntax_line(Brain::check_text(&bad_number).unwrap_err());
        assert!(msg.contains("'switch_cost' needs a number"), "{msg}");

        let bad_safe = BRAIN.replace("safe_action = hold_cover", "safe_action = dance");
        let (_, msg) = syntax_line(Brain::check_text(&bad_safe).unwrap_err());
        assert_eq!(msg, "safe_action 'dance' is not an action");

        let styles = BRAIN.replace("min_format = 8", "min_format = 8\nstyle_count = 3");
        let (_, msg) = syntax_line(Brain::check_text(&styles).unwrap_err());
        assert!(msg.contains("style"), "{msg}");

        // A binary blob is refused on the file path.
        let dir = std::env::temp_dir().join(format!("ekt_blob_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("role.brain");
        std::fs::write(&path, Brain::from_text(BRAIN).unwrap().to_bytes()).unwrap();
        assert!(matches!(
            Brain::check_path(&path),
            Err(CoreError::InvalidBrain(m)) if m.contains("binary")
        ));
        std::fs::remove_dir_all(&dir).unwrap();

        // Adapter errors are plain too.
        let brain = Brain::from_text(BRAIN).unwrap();
        let bad_map = ADAPTER.replace("-> threat_level", "-> mana_pool");
        let (_, msg) = syntax_line(ObservationAdapter::check_text(&bad_map, &brain).unwrap_err());
        assert_eq!(msg, "unknown feature 'mana_pool'");
        let bad_schema = ADAPTER.replace("schema_version = 1", "schema_version = 9");
        assert_eq!(
            ObservationAdapter::check_text(&bad_schema, &brain).unwrap_err(),
            CoreError::InvalidAdapter("schema mismatch")
        );
    }

    #[test]
    fn supervisor_mask_interrupt_bad_row_and_trace() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let nan = f32::NAN;
        // Fields: health, rounds, cover_m, danger, objective.
        let raw = [
            20.0,
            20.0,
            2.0,
            3.0,
            0.0, // 0: flee scores highest but is masked
            80.0,
            5.0,
            nan,
            0.1,
            0.0, // 1: interrupt; NaN cover_m takes its default
            f32::INFINITY,
            1.0,
            1.0,
            1.0,
            0.0, // 2: corrupt row
            100.0,
            10.0,
            5.0,
            0.0,
            0.5, // 3: every verb masked
        ];
        let mask = [
            1.0, 1.0, 1.0, 0.0, //
            1.0, 1.0, 1.0, 1.0, //
            1.0, 1.0, 1.0, 1.0, //
            0.0, 0.0, 0.0, 0.0, //
        ];
        let mut c1 = cand(102);
        c1.interrupt = 1;
        let cands = [cand(101), c1, cand(103), cand(104)];
        let prev = Decision {
            verb_id: 77,
            action_id: 77,
            target_id: 88,
            waypoint_id: 99,
            score: 0.42,
        };
        let r = run(
            &brain,
            &raw,
            &mask,
            &cands,
            &[Decision::default(), Decision::default(), prev, prev],
            41,
        );

        assert_eq!(r.report.rows_processed, 2);
        assert_eq!(r.report.rows_failed, 1);
        assert_eq!(r.report.rows_no_legal, 1);
        assert_eq!(r.report.used_gpu, 0);
        assert_eq!(r.report.state_version, 41);

        // 0: flee (raw top) is masked and never wins; flank wins with 0.643 among legal verbs.
        assert_eq!(r.decisions[0].action_id, FLANK);
        assert!(
            (r.decisions[0].score - 0.643).abs() < 1e-3,
            "{}",
            r.decisions[0].score
        );
        assert_eq!(
            (r.decisions[0].target_id, r.decisions[0].waypoint_id),
            (20, 501)
        );
        // 1: interrupt forces survive_action.
        assert_eq!(r.decisions[1].action_id, FLEE);
        // 2: corrupt row keeps its last decision (action 77 is not in this
        // pulse's list, so its verb_id becomes NO_ID).
        let kept = Decision {
            verb_id: NO_ID,
            ..prev
        };
        assert_eq!(r.decisions[2], kept);
        // 3: no legal verb: nothing masked is returned; last decision kept.
        assert_eq!(r.decisions[3], kept);

        assert_eq!(r.traces.len(), 2);
        assert_eq!(r.traces[0].npc_id, 101);
        assert_eq!(r.traces[0].goal_id, 5);
        assert_eq!(r.traces[0].reason, TraceReason::Masked as u32);
        // flank beat hold_cover mostly on ammo (2.0 * (1.0 - 0.0)).
        assert_eq!(
            brain.feature_names()[r.traces[0].top_feature_id as usize],
            "ammo_ratio"
        );
        assert_eq!(r.traces[1].reason, TraceReason::Interrupt as u32);
    }

    #[test]
    fn low_confidence_and_supervisor_veto() {
        let brain = Brain::from_text(
            &BRAIN.replace("confidence_threshold = 0.30", "confidence_threshold = 0.60"),
        )
        .unwrap();
        let nan = f32::NAN;
        let raw = [
            80.0, 5.0, nan, 0.1, 0.0, // advance leads at 0.515 < 0.60 -> vetoed to hold_cover
            0.0, 0.0, 0.0, 0.0, 0.0, // hold_cover leads at 0.355 < 0.60 -> low confidence
        ];
        let mask = [1.0; 8];
        let mut no_target = cand(3);
        no_target.target_mask = 0;
        let cands = [cand(1), cand(2)];
        let r = run(&brain, &raw, &mask, &cands, &[Decision::default(); 2], 0);
        assert_eq!(r.decisions[0].action_id, HOLD);
        assert_eq!(r.traces[0].reason, TraceReason::SupervisorVeto as u32);
        assert_eq!(r.decisions[1].action_id, HOLD);
        assert_eq!(r.traces[1].reason, TraceReason::LowConfidence as u32);
        // All features are zero: hold_cover won on its bias, so no feature is named.
        assert_eq!(r.traces[1].top_feature_id, NO_ID);

        // With no legal target the safe fallback still applies (decision
        // version 3: the supervisor's verbs only need to be legal), and no
        // target id is invented.
        let r = run(
            &brain,
            &raw[..5],
            &mask[..4],
            &[no_target],
            &[Decision::default()],
            0,
        );
        assert_eq!(r.decisions[0].action_id, HOLD);
        assert_eq!(r.traces[0].reason, TraceReason::SupervisorVeto as u32);
        assert_eq!(r.decisions[0].target_id, NO_ID);
        assert_eq!(r.decisions[0].waypoint_id, 501);
    }

    #[test]
    fn an_overflowing_row_hands_out_the_canonical_nan_and_a_plain_score() {
        // Finite features whose weighted sum overflows: advance's logit is
        // +inf and flee's -inf, so the softmax is NaN throughout. The NaN
        // the hardware makes differs (x86 0xffc00000, ARM 0x7fc00000,
        // WebAssembly either sign); what the thinker hands out must not.
        let brain = Brain::from_text(BRAIN).unwrap();
        let big = 3.0e38f32;
        let feats = [big, big, 0.0, 0.0, 0.0, big, big, 0.0, 0.0, 0.0];
        let mut interrupted = cand(2);
        interrupted.interrupt = 1;
        let mut th = CpuThinker::new(&brain, 2, 2).unwrap();
        let mut d = [Decision::default(); 2];
        let rep = th
            .think_batch(
                &brain,
                1,
                None,
                &feats,
                5,
                &[cand(1), interrupted],
                &mut d,
                2,
            )
            .unwrap();
        assert_eq!(rep.rows_processed, 2);
        assert_eq!(th.nonfinite_rows(), 2);
        for row in 0..2 {
            let p = th.row_scores(row).unwrap();
            assert!(
                p.iter().all(|x| x.to_bits() == dmath::CANONICAL_NAN_BITS),
                "{:x?}",
                p.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
            );
        }
        // The supervisor's fallback (safe action, then survive under the
        // interrupt), each with confidence 0.0: not a NaN at all.
        assert_eq!((d[0].action_id, d[0].score.to_bits()), (HOLD, 0));
        assert_eq!((d[1].action_id, d[1].score.to_bits()), (FLEE, 0));
        for t in th.traces() {
            assert_eq!(t.score.to_bits(), 0);
        }
    }

    #[test]
    fn a_row_with_no_legal_verb_has_no_scores() {
        // Found by fuzzing: with every verb masked the softmax had nothing to
        // share out and `row_scores` returned NaN for each verb.
        let brain = Brain::from_text(BRAIN).unwrap();
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5, 100.0, 10.0, 5.0, 0.0, 0.5];
        let mut none = cand(2);
        legal(&mut none, &[]);
        let mut out_of_range = cand(3);
        legal(&mut out_of_range, &[77]);
        for empty in [none, out_of_range] {
            let mut thinker = CpuThinker::new(&brain, 2, 2).unwrap();
            let mut d = [Decision::default(); 2];
            let rep = thinker
                .think_batch(
                    &brain,
                    1,
                    Some(&adapter),
                    &raw,
                    5,
                    &[cand(1), empty],
                    &mut d,
                    2,
                )
                .unwrap();
            assert_eq!(rep.rows_no_legal, 1);
            let p = thinker.row_scores(0).unwrap();
            assert!(p.iter().all(|x| x.is_finite()), "{p:?}");
            assert_eq!(thinker.row_scores(1), None);
        }
    }

    #[test]
    fn switch_cost_keeps_the_current_verb_and_one_weight_changes_the_decision() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mask = [1.0; 4];
        let fresh = run(&brain, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        assert_eq!(fresh.decisions[0].action_id, ADVANCE);

        // Already flanking: advance leads by 1.0 but switching costs 1.5, so it keeps flanking.
        let mut flanking = cand(1);
        flanking.last_verb_id = FLANK;
        let kept = run(&brain, &raw, &mask, &[flanking], &[Decision::default()], 0);
        assert_eq!(kept.decisions[0].action_id, FLANK);

        // A stranger edits one number in the text file and the decision changes.
        let edited =
            Brain::from_text(&BRAIN.replace("feature ammo_ratio 2.0", "feature ammo_ratio 0.5"))
                .unwrap();
        let after = run(&edited, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        assert_eq!(after.decisions[0].action_id, FLANK);
    }

    /// The sample brain with extra lines after `action advance`'s target line.
    fn advance_with(lines: &str) -> Brain {
        Brain::from_text(&BRAIN.replacen(
            "  target distance -0.5\n",
            &format!("  target distance -0.5\n{lines}"),
            1,
        ))
        .unwrap()
    }

    #[test]
    fn consider_vetoes_and_scales_a_verb() {
        // Advance wins this row on its own.
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mask = [1.0; 4];
        let base = run(
            &Brain::from_text(BRAIN).unwrap(),
            &raw,
            &mask,
            &[cand(1)],
            &[Decision::default()],
            0,
        );
        assert_eq!(base.decisions[0].action_id, ADVANCE);

        // cover_dist is 1.0 here; a step at 2 maps it to 0: a veto.
        let vetoed = advance_with("  consider cover_dist curve step at=2.0\n");
        let r = run(&vetoed, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        assert_ne!(
            r.decisions[0].action_id, ADVANCE,
            "a gate of 0 removes the verb"
        );

        // A flat 0.5 curve halves advance's chance before renormalising, so
        // its score drops.
        let halved = advance_with("  consider cover_dist curve points 0:0.5 5:0.5\n");
        let r = run(&halved, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        if r.decisions[0].action_id == ADVANCE {
            assert!(r.decisions[0].score < base.decisions[0].score);
        }

        // Two considers multiply; a gate of exactly 1 changes nothing.
        let one = advance_with("  consider hp_ratio curve clamp lo=0.0 hi=1.0\n");
        let r = run(&one, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].action_id, ADVANCE);
        assert_eq!(
            r.decisions[0].score.to_bits(),
            base.decisions[0].score.to_bits()
        );
    }

    #[test]
    fn per_verb_switch_cost_and_keep_bonus() {
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mask = [1.0; 4];
        let mut flanking = cand(1);
        flanking.last_verb_id = FLANK;

        // Global switch_cost 1.5 keeps a flanking NPC flanking; advance's own
        // switch_cost 0 overrides it, so advance wins again.
        let free = advance_with("  switch_cost 0\n");
        assert_eq!(free.verb_switch_cost(ADVANCE as usize), 0.0);
        assert_eq!(free.verb_switch_cost(FLANK as usize), 1.5);
        let r = run(&free, &raw, &mask, &[flanking], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].action_id, ADVANCE);

        // No global switch cost: a keep bonus alone holds the current verb.
        let no_cost = BRAIN.replace("switch_cost = 1.5", "switch_cost = 0.0");
        let sticky = Brain::from_text(&no_cost.replacen(
            "  target threat -1.0\n",
            "  target threat -1.0\n  keep_bonus 2.0\n",
            1,
        ))
        .unwrap();
        assert_eq!(sticky.keep_bonus(FLANK as usize), 2.0);
        let fresh = run(&sticky, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        assert_eq!(
            fresh.decisions[0].action_id, ADVANCE,
            "the bonus only helps the current verb"
        );
        let kept = run(&sticky, &raw, &mask, &[flanking], &[Decision::default()], 0);
        assert_eq!(kept.decisions[0].action_id, FLANK);
    }

    #[test]
    fn interrupt_falls_back_to_safe_when_survive_is_illegal() {
        let brain = Brain::from_text(BRAIN).unwrap();
        // Advance would win; the interrupt forces flee, which is not legal.
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mask = [1.0, 1.0, 1.0, 0.0];
        let mut c = cand(1);
        c.interrupt = 1;
        let r = run(&brain, &raw, &mask, &[c], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].action_id, HOLD);
        assert_eq!(r.traces[0].reason, TraceReason::Interrupt as u32);

        // Neither flee nor hold_cover legal: the best legal verb.
        let mask = [0.0, 1.0, 1.0, 0.0];
        let r = run(&brain, &raw, &mask, &[c], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].action_id, ADVANCE);

        // Survive with no target nominated still applies, with no target.
        let mut lone = c;
        lone.target_mask = 0;
        let r = run(&brain, &raw, &[1.0; 4], &[lone], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].action_id, FLEE);
        assert_eq!(r.decisions[0].target_id, NO_ID);
    }

    #[test]
    fn verb_rules_round_trip_through_text_and_binary() {
        let text = BRAIN
            .replacen(
                "  target distance -0.5\n",
                "  target distance -0.5\n  consider ammo_ratio curve clamp lo=0.0 hi=0.4\n  consider threat_level curve logistic mid=1.5 k=-4\n  switch_cost 0.25\n",
                1,
            )
            .replacen("action flee\n", "action flee\n  keep_bonus 0.5\n", 1);
        let brain = Brain::from_text(&text).unwrap();
        assert_eq!(brain.considers().len(), 2);
        assert_eq!(brain.considers()[1].action, ADVANCE);
        assert_eq!(
            brain.verb_switch_cost_override(ADVANCE as usize),
            Some(0.25)
        );
        assert_eq!(brain.verb_switch_cost_override(FLANK as usize), None);
        assert_eq!(brain.keep_bonus(FLEE as usize), 0.5);

        let again = Brain::from_text(&brain.to_text().unwrap()).unwrap();
        assert_eq!(again, brain);
        let back = Brain::from_bytes(&brain.to_bytes()).unwrap();
        assert_eq!(back, brain);
    }

    #[test]
    fn verb_rule_mistakes_name_their_line() {
        let cases: [(&str, &str, &str); 5] = [
            (
                "  target distance -0.5\n",
                "  target distance -0.5\n  consider nonsense curve clamp lo=0 hi=1\n",
                "unknown feature 'nonsense'",
            ),
            (
                "  target distance -0.5\n",
                "  target distance -0.5\n  switch_cost -1\n",
                "switch_cost must be 0 or more",
            ),
            (
                "  target distance -0.5\n",
                "  target distance -0.5\n  keep_bonus 1\n  keep_bonus 2\n",
                "two keep_bonus lines",
            ),
            (
                "  target distance -0.5\n",
                "  target distance -0.5\n  consider hp_ratio\n",
                "",
            ),
            (
                "goal take_hill\n  bias 1.0\n",
                "goal take_hill\n  bias 1.0\n  consider hp_ratio curve step at=0.5\n",
                "inside an 'action' block",
            ),
        ];
        for (from, to, want) in cases {
            let text = BRAIN.replacen(from, to, 1);
            // The mistake is always the last line of the edit.
            let bad_line = text[..text.find(to).unwrap()].lines().count() + to.lines().count();
            let (line, msg) = syntax_line(Brain::from_text(&text).unwrap_err());
            assert!(msg.contains(want), "{to:?}: {msg}");
            assert_eq!(line, bad_line, "{to:?}: {msg}");
        }
    }

    /// The sample brain with extra lines after `action flank`'s target line.
    fn flank_with(lines: &str) -> Brain {
        Brain::from_text(&BRAIN.replacen(
            "  target threat -1.0\n",
            &format!("  target threat -1.0\n{lines}"),
            1,
        ))
        .unwrap()
    }

    #[test]
    fn min_commit_holds_the_current_verb_until_it_has_run_long_enough() {
        // Advance wins this row; the NPC is flanking, and switching is free.
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mask = [1.0; 4];
        let free = BRAIN.replace("switch_cost = 1.5", "switch_cost = 0.0");
        let brain = Brain::from_text(&free.replacen(
            "  target threat -1.0\n",
            "  target threat -1.0\n  min_commit 3\n",
            1,
        ))
        .unwrap();
        assert_eq!(brain.min_commit(FLANK as usize), 3);
        let mut c = cand(1);
        c.last_verb_id = FLANK;
        for (age, want) in [(0, FLANK), (2, FLANK), (3, ADVANCE), (40, ADVANCE)] {
            c.verb_age_pulses = age;
            let r = run(&brain, &raw, &mask, &[c], &[Decision::default()], 0);
            assert_eq!(r.decisions[0].action_id, want, "age {age}");
        }
        // Not legal any more: the commitment ends.
        c.verb_age_pulses = 0;
        let r = run(
            &brain,
            &raw,
            &[1.0, 1.0, 0.0, 1.0],
            &[c],
            &[Decision::default()],
            0,
        );
        assert_eq!(r.decisions[0].action_id, ADVANCE);
        // The interrupt overrides it.
        c.interrupt = 1;
        let r = run(&brain, &raw, &mask, &[c], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].action_id, FLEE);
    }

    #[test]
    fn cooldown_keeps_a_verb_out_after_the_npc_left_it() {
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mask = [1.0; 4];
        let free = BRAIN.replace("switch_cost = 1.5", "switch_cost = 0.0");
        let brain = Brain::from_text(&free.replacen(
            "  target distance -0.5\n",
            "  target distance -0.5\n  cooldown 4\n",
            1,
        ))
        .unwrap();
        assert_eq!(brain.cooldown(ADVANCE as usize), 4);
        // Left advance for flank 1 pulse ago: advance is cooling down.
        let mut c = cand(1);
        c.last_verb_id = FLANK;
        c.prev_verb_id = ADVANCE;
        c.verb_age_pulses = 1;
        let r = run(&brain, &raw, &mask, &[c], &[Decision::default()], 0);
        assert_ne!(r.decisions[0].action_id, ADVANCE);
        // After 4 pulses it may win again.
        c.verb_age_pulses = 4;
        let r = run(&brain, &raw, &mask, &[c], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].action_id, ADVANCE);
        // The only legal verb is never cooled out.
        c.verb_age_pulses = 0;
        let r = run(
            &brain,
            &raw,
            &[0.0, 1.0, 0.0, 0.0],
            &[c],
            &[Decision::default()],
            0,
        );
        assert_eq!(r.decisions[0].action_id, ADVANCE);
        // A brain without timing lines ignores the clock entirely.
        let plain = Brain::from_text(&free).unwrap();
        c.verb_age_pulses = 1;
        let r = run(&plain, &raw, &mask, &[c], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].action_id, ADVANCE);
    }

    #[test]
    fn a_curve_on_a_target_line_changes_which_target_a_verb_aims_at() {
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let only_flank = [0.0, 0.0, 1.0, 0.0];
        let mut c = cand(1);
        // Game scores 0.2 / 0.9 / 0.5; threat 0.8 / 5.0 / 1.5.
        for (t, threat) in [0.8f32, 5.0, 1.5].into_iter().enumerate() {
            c.target_features[t * MAX_TARGET_FEATURES + 1] = threat;
        }
        let plain = Brain::from_text(BRAIN).unwrap();
        let r = run(&plain, &raw, &only_flank, &[c], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].target_id, 10, "0.2 - 0.8 beats 0.9 - 5.0");
        // Threat above 1 no longer counts: target 20 (0.9 - 1.0) wins.
        let capped = Brain::from_text(&BRAIN.replacen(
            "  target threat -1.0\n",
            "  target threat -1.0 curve clamp lo=0.0 hi=1.0\n",
            1,
        ))
        .unwrap();
        assert_eq!(capped.target_curves().len(), 1);
        let r = run(&capped, &raw, &only_flank, &[c], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].target_id, 20);
    }

    #[test]
    fn timing_and_target_curves_round_trip_and_name_their_mistakes() {
        let brain = flank_with("  min_commit 2\n  cooldown 5\n");
        let brain = Brain::from_text(&brain.to_text().unwrap().replacen(
            "  target threat -1.0\n",
            "  target threat -1.0 curve points 0:0 1:1 4:2\n",
            1,
        ))
        .unwrap();
        assert_eq!(
            (
                brain.min_commit(FLANK as usize),
                brain.cooldown(FLANK as usize)
            ),
            (2, 5)
        );
        assert!(brain.target_curve(FLANK, 1).is_some());
        assert_eq!(Brain::from_text(&brain.to_text().unwrap()).unwrap(), brain);
        assert_eq!(Brain::from_bytes(&brain.to_bytes()).unwrap(), brain);

        for (to, want) in [
            ("  min_commit -1\n", "whole number of pulses"),
            ("  cooldown 2.5\n", "whole number of pulses"),
            ("  min_commit 1\n  min_commit 2\n", "two min_commit lines"),
            ("  cooldown 2000000\n", "whole number of pulses"),
        ] {
            let text = BRAIN.replacen(
                "  target threat -1.0\n",
                &format!("  target threat -1.0\n{to}"),
                1,
            );
            let (_, msg) = syntax_line(Brain::from_text(&text).unwrap_err());
            assert!(msg.contains(want), "{to:?}: {msg}");
        }
        let goal_curve = BRAIN.replacen(
            "goal take_hill\n  bias 1.0\n",
            "goal take_hill\n  bias 1.0\n  target threat 1.0 curve step at=1\n",
            1,
        );
        assert!(Brain::from_text(&goal_curve).is_err());
        let goal_timing = BRAIN.replacen(
            "goal take_hill\n  bias 1.0\n",
            "goal take_hill\n  bias 1.0\n  cooldown 3\n",
            1,
        );
        let (_, msg) = syntax_line(Brain::from_text(&goal_timing).unwrap_err());
        assert!(msg.contains("belongs in an 'action' block"), "{msg}");
    }

    #[test]
    fn thirty_two_targets_and_sixty_four_legal_verbs() {
        // 32 nominated targets: the best is in the last slot.
        let brain = Brain::from_text(BRAIN).unwrap();
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mut c = cand(1);
        for t in 0..MAX_TARGETS {
            c.target_ids[t] = 1000 + t as u32;
            c.target_scores[t] = t as f32 * 0.01;
        }
        c.target_mask = u32::MAX;
        let only_flank = [0.0, 0.0, 1.0, 0.0];
        let r = run(&brain, &raw, &only_flank, &[c], &[Decision::default()], 0);
        assert_eq!(r.decisions[0].target_id, 1000 + MAX_TARGETS as u32 - 1);

        // A brain of 70 verbs; the game allows 64 of them, the last one best.
        let mut text = String::from(
            "brain_version = 1\nschema_version = 1\nmin_abi = 11\nconfidence_threshold = 0.0\nsafe_action = v0\nsurvive_action = v0\nfeatures = x\n",
        );
        for v in 0..70 {
            text.push_str(&format!("action v{v}\n  bias {}\n", v as f32 * 0.1));
        }
        let big = Brain::from_text(&text).unwrap();
        let mut c = NpcCandidates {
            legal_count: MAX_LEGAL_VERBS as u32,
            ..NpcCandidates::default()
        };
        for (i, v) in c.legal_verbs.iter_mut().enumerate() {
            *v = (i + 3) as u32; // v3 ..= v66
        }
        let mut th = CpuThinker::new(&big, 1, 0).unwrap();
        let mut d = [Decision::default()];
        th.think_batch(&big, 0, None, &[0.5], 1, &[c], &mut d, 1)
            .unwrap();
        assert_eq!(d[0].action_id, 66, "v67..v69 are not legal");
        assert_eq!(d[0].verb_id, MAX_LEGAL_VERBS as u32 - 1);
    }

    #[test]
    fn a_row_with_a_reserved_word_set_fails_instead_of_being_misread() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5, 100.0, 10.0, 5.0, 0.0, 0.5];
        let mut future = cand(2);
        future.reserved2[0] = 1;
        let kept = Decision {
            verb_id: 9,
            action_id: 9,
            target_id: 9,
            waypoint_id: 9,
            score: 0.5,
        };
        let r = run(
            &brain,
            &raw,
            &[1.0; 8],
            &[cand(1), future],
            &[Decision::default(), kept],
            0,
        );
        assert_eq!(r.report.rows_processed, 1);
        assert_eq!(r.report.rows_failed, 1);
        assert_eq!(r.decisions[0].action_id, ADVANCE);
        assert_eq!(
            r.decisions[1].action_id, 9,
            "the row keeps its last decision"
        );
        assert_eq!(r.report.reserved_tail3, [0; 5]);
    }

    /// Eight rows, one per [`RowStatus`], in code order.
    fn one_row_per_status(brain: &Brain) -> (Vec<f32>, Vec<NpcCandidates>) {
        let good = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mut raw = good.repeat(8);
        raw[good.len()] = f32::INFINITY;
        let mut rows: Vec<NpcCandidates> = (0..8).map(cand).collect();
        rows[2].reserved2[0] = 1;
        rows[3].legal_count = MAX_LEGAL_VERBS as u32 + 1;
        rows[4].mode_id = 1;
        rows[5].style_id = 7;
        legal(&mut rows[6], &[HOLD, brain.action_count() + 3]);
        legal(&mut rows[7], &[]);
        (raw, rows)
    }

    const EACH_STATUS: [RowStatus; 8] = [
        RowStatus::Ok,
        RowStatus::BadObservation,
        RowStatus::ReservedSet,
        RowStatus::TooManyLegal,
        RowStatus::BadMode,
        RowStatus::BadStyle,
        RowStatus::UnknownVerb,
        RowStatus::NoLegalVerb,
    ];

    #[test]
    fn row_status_names_each_reason_and_strict_refuses_the_batch() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        let stride = adapter.num_fields() as usize;
        let (mut raw, mut rows) = one_row_per_status(&brain);
        let mut th = CpuThinker::new(&brain, 8, 8).unwrap();
        let kept = Decision {
            action_id: 9,
            ..Decision::default()
        };
        let mut dec = vec![kept; 8];
        let think =
            |th: &mut CpuThinker, raw: &[f32], rows: &[NpcCandidates], dec: &mut [Decision]| {
                th.think_batch(&brain, 0, Some(&adapter), raw, stride, rows, dec, 8)
            };

        // Lenient: each bad row fails alone and says why.
        let rep = think(&mut th, &raw, &rows, &mut dec).unwrap();
        assert_eq!(th.row_status(), EACH_STATUS);
        assert_eq!(rep.rows_failed, 5);
        assert_eq!(rep.rows_no_legal, 1);
        assert_eq!(rep.rows_processed, 2, "the unknown-verb row is decided");
        assert_eq!(th.first_bad_row(), Some((1, RowStatus::BadObservation)));

        // Strict: the first bad row refuses the whole batch.
        th.set_strict(true);
        for (row, want) in EACH_STATUS.iter().enumerate().skip(1).take(6) {
            let before = dec.clone();
            match think(&mut th, &raw, &rows, &mut dec) {
                Err(CoreError::InvalidRow { row: r, status }) => {
                    assert_eq!((r as usize, status), (row, *want));
                }
                other => panic!("row {row}: expected InvalidRow, got {other:?}"),
            }
            assert_eq!(dec, before, "a refused batch decides nothing");
            // Fix this row; the next one is the first bad row.
            match row {
                1 => raw[stride] = 100.0,
                _ => rows[row] = cand(row as u32),
            }
        }
        // Only the no-legal row is left: valid, so strict decides.
        think(&mut th, &raw, &rows, &mut dec).unwrap();
        assert_eq!(th.row_status()[7], RowStatus::NoLegalVerb);
        assert_eq!(th.first_bad_row(), None);
    }

    #[test]
    fn strict_threads_refuse_before_any_worker_decides() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        let stride = adapter.num_fields() as usize;
        let n = 1024usize;
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5].repeat(n);
        let mut rows: Vec<NpcCandidates> = (0..n as u32).map(cand).collect();
        rows[900].reserved2[0] = 1;
        let mut th = CpuThinker::with_threads(&brain, n as u32, 8, 4).unwrap();
        assert!(th.threads() > 1);
        let mut dec = vec![Decision::default(); n];
        th.think_batch(
            &brain,
            0,
            Some(&adapter),
            &raw,
            stride,
            &rows,
            &mut dec,
            n as u32,
        )
        .unwrap();
        assert_eq!(th.row_status().len(), n);
        assert_eq!(th.first_bad_row(), Some((900, RowStatus::ReservedSet)));

        th.set_strict(true);
        let mut dec = vec![Decision::default(); n];
        let err = th
            .think_batch(
                &brain,
                0,
                Some(&adapter),
                &raw,
                stride,
                &rows,
                &mut dec,
                n as u32,
            )
            .unwrap_err();
        assert!(matches!(
            err,
            CoreError::InvalidRow {
                row: 900,
                status: RowStatus::ReservedSet
            }
        ));
        assert!(dec.iter().all(|d| *d == Decision::default()));
    }

    #[test]
    fn variety_picks_among_the_top_verbs_the_same_way_everywhere() {
        let text = BRAIN.replace("switch_cost = 1.5", "switch_cost = 1.5\nvariety = 3");
        let brain = Brain::from_text(&text).unwrap();
        assert_eq!(brain.variety(), 3);
        assert_eq!(Brain::from_text(&brain.to_text().unwrap()).unwrap(), brain);
        assert_eq!(Brain::from_bytes(&brain.to_bytes()).unwrap(), brain);
        // A mixed row: several verbs are plausible.
        let raw = [60.0, 5.0, 3.0, 1.0, 0.2];
        let mask = [1.0; 4];
        let base = run(&brain, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        let best = base.decisions[0].action_id;
        // Seed 0: always the best verb.
        let mut counts = [0u32; 4];
        let mut varied = 0;
        for npc in 0..400u32 {
            let mut c = cand(npc);
            c.variety_seed = 0x5eed;
            let r = run(&brain, &raw, &mask, &[c], &[Decision::default()], 0);
            let again = run(&brain, &raw, &mask, &[c], &[Decision::default()], 0);
            assert_eq!(r.decisions[0], again.decisions[0], "same seed, same pick");
            counts[r.decisions[0].action_id as usize] += 1;
            if r.traces[0].reason == TraceReason::Varied as u32 {
                varied += 1;
                assert_ne!(r.decisions[0].action_id, best);
            }
        }
        let scores = base.report.rows_processed;
        assert_eq!(scores, 1);
        // Only the 3 most likely verbs ever win, the best most often.
        assert_eq!(counts.iter().filter(|&&n| n > 0).count(), 3, "{counts:?}");
        assert!(counts[best as usize] > 400 / 3, "{counts:?}");
        assert!(varied > 0);
        // Without a seed the row is decided exactly as before.
        let plain = Brain::from_text(BRAIN).unwrap();
        let p = run(&plain, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        assert_eq!(p.decisions[0], base.decisions[0]);
        // Bad values name their line.
        let bad = BRAIN.replace("switch_cost = 1.5", "switch_cost = 1.5\nvariety = 9");
        let (_, msg) = syntax_line(Brain::from_text(&bad).unwrap_err());
        assert!(msg.contains("variety must be"), "{msg}");
    }

    #[test]
    fn deterministic_and_stale_state_version_is_not_applied() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let raw = [
            20.0, 20.0, 2.0, 3.0, 0.0, //
            100.0, 10.0, 5.0, 0.0, 0.5, //
        ];
        let mask = [1.0; 8];
        let cands = [cand(1), cand(2)];
        let a = run(&brain, &raw, &mask, &cands, &[Decision::default(); 2], 7);
        let b = run(&brain, &raw, &mask, &cands, &[Decision::default(); 2], 7);
        for (x, y) in a.decisions.iter().zip(&b.decisions) {
            assert_eq!(x.verb_id, y.verb_id);
            assert_eq!(x.action_id, y.action_id);
            assert_eq!(x.target_id, y.target_id);
            assert_eq!(x.waypoint_id, y.waypoint_id);
            assert_eq!(x.score.to_bits(), y.score.to_bits());
        }

        let mut live = [Decision {
            verb_id: 9,
            action_id: 9,
            target_id: 9,
            waypoint_id: 9,
            score: 0.0,
        }; 2];
        let before = live;
        assert_eq!(
            apply_decisions(&a.report, 8, &a.decisions, &mut live),
            Err(CoreError::StaleState {
                result: 7,
                current: 8
            })
        );
        assert_eq!(live, before, "a stale result must not be applied");
        apply_decisions(&a.report, 7, &a.decisions, &mut live).unwrap();
        assert_eq!(live.to_vec(), a.decisions);
    }

    #[test]
    fn thinker_refuses_a_brain_of_another_shape() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let mut th = CpuThinker::new(&brain, 4, 0).unwrap();
        let wider =
            Brain::from_text(&BRAIN.replace("goal_progress\n", "goal_progress, extra\n")).unwrap();
        let mut dec = [Decision::default()];
        assert!(matches!(
            th.think_batch(&wider, 0, None, &[0.0; 6], 6, &[cand(1)], &mut dec, 1),
            Err(CoreError::ShapeMismatch(_))
        ));
        // An adapter checked against one brain is refused with a brain that renamed a feature.
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        let renamed = Brain::from_text(&BRAIN.replace("goal_progress", "objective_done")).unwrap();
        assert!(matches!(
            th.think_batch(
                &renamed,
                0,
                Some(&adapter),
                &[0.0; 5],
                5,
                &[cand(1)],
                &mut dec,
                1
            ),
            Err(CoreError::InvalidAdapter(_))
        ));
    }

    #[test]
    fn validator_round_two_regressions() {
        let brain = Brain::from_text(BRAIN).unwrap();
        // A masked verb far ahead must not underflow the legal verbs to a tie.
        // danger = 200: flee and hold_cover masked; flank (2.75) beats advance (-197.5).
        let r = run(
            &brain,
            &[50.0, 10.0, 5.0, 200.0, 0.0],
            &[0.0, 1.0, 1.0, 0.0],
            &[cand(1)],
            &[Decision::default()],
            0,
        );
        assert_eq!(r.decisions[0].action_id, FLANK);
        assert!(r.decisions[0].score > 0.99, "{}", r.decisions[0].score);

        // Absurd sizes from C return CapacityExceeded instead of aborting the
        // process, and without allocating (macOS overcommits).
        assert!(matches!(
            CpuThinker::new(&brain, MAX_THINKER_BATCH + 1, 1),
            Err(CoreError::CapacityExceeded(_))
        ));
        assert!(matches!(
            CpuThinker::new(&brain, u32::MAX, 1),
            Err(CoreError::CapacityExceeded(_))
        ));
        assert!(matches!(
            CpuThinker::new(&brain, 1, u32::MAX),
            Err(CoreError::CapacityExceeded(_))
        ));

        // A byte-order mark from a Windows editor is accepted.
        let bom = format!("\u{feff}{BRAIN}");
        assert_eq!(Brain::from_text(&bom).unwrap(), brain);
        let bom_ad = format!("\u{feff}{ADAPTER}");
        ObservationAdapter::check_text(&bom_ad, &brain).unwrap();

        // Range errors and repeats carry line numbers too.
        for (from, to, needle) in [
            (
                "confidence_threshold = 0.30",
                "confidence_threshold = 1.5",
                "between 0.0 and 1.0",
            ),
            (
                "waypoint_slots = 8",
                "waypoint_slots = 9",
                "between 1 and 8",
            ),
            ("min_format = 8", "min_format = 99", "min_format"),
            ("brain_version = 1", "brain_version = 0", "1 or more"),
            ("action flank", "action fl=ank", "may only use"),
            (
                "goal_progress\n",
                "goal_progress, hp_ratio\n",
                "listed twice",
            ),
            (
                "switch_cost = 1.5",
                "switch_cost = 1.5\nswitch_cost = 2.0",
                "set twice",
            ),
            (
                "feature ammo_ratio 2.0",
                "feature ammo_ratio 3e38",
                "between -1000000",
            ),
        ] {
            let bad = BRAIN.replacen(from, to, 1);
            let (line, msg) = syntax_line(Brain::check_text(&bad).unwrap_err());
            assert!(msg.contains(needle), "{to}: {msg}");
            assert!(
                line >= 1 && line <= bad.lines().count(),
                "{to}: line {line}"
            );
        }
        let twice = ADAPTER.replace("scale=0.01", "scale=0.01 scale=5");
        let (_, msg) = syntax_line(ObservationAdapter::check_text(&twice, &brain).unwrap_err());
        assert!(msg.contains("given twice"), "{msg}");

        // The zeroed report of a failed call cannot be applied, even at state 0.
        let mut live = [Decision::default(); 1];
        assert!(apply_decisions(
            &ThinkReport::default(),
            0,
            &[Decision::default()],
            &mut live
        )
        .is_err());
    }

    #[test]
    fn verb_id_indexes_the_legal_list_and_each_verb_scores_every_target() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let dist = brain.target_feature_id("distance").unwrap() as usize;
        let threat = brain.target_feature_id("threat").unwrap() as usize;
        // Two targets: slot 0 is near but dangerous, slot 1 far but safe.
        let mut c = cand(1);
        c.target_ids[..2].copy_from_slice(&[100, 200]);
        c.target_scores = [0.0; MAX_TARGETS];
        c.target_mask = 0b11;
        c.target_features[dist] = 1.0;
        c.target_features[threat] = 3.0;
        c.target_features[MAX_TARGET_FEATURES + dist] = 8.0;
        c.target_features[MAX_TARGET_FEATURES + threat] = 0.0;
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        let mut th = CpuThinker::new(&brain, 1, 1).unwrap();
        let mut go = |c: NpcCandidates| {
            let mut d = [Decision::default()];
            th.think_batch(&brain, 0, Some(&adapter), &raw, 5, &[c], &mut d, 1)
                .unwrap();
            d[0]
        };

        // advance wins and aims at the near target (distance weight -0.5).
        let d = go(c);
        assert_eq!((d.action_id, d.target_id), (ADVANCE, 100));
        assert_eq!(
            d.verb_id, 1,
            "index of ADVANCE in [HOLD, ADVANCE, FLANK, FLEE]"
        );

        // Only flank and hold_cover legal, in that order: flank wins, aims at the
        // safe target (threat weight -1.0), and verb_id is 0 = first in the list.
        let mut c2 = c;
        legal(&mut c2, &[FLANK, HOLD]);
        let d = go(c2);
        assert_eq!((d.verb_id, d.action_id, d.target_id), (0, FLANK, 200));
        // Same list, other order: the index follows the list.
        legal(&mut c2, &[HOLD, FLANK]);
        let d = go(c2);
        assert_eq!((d.verb_id, d.action_id), (1, FLANK));

        // A list with only unknown ids, an empty list, or one too long: no verb is
        // returned and the last decision stays.
        let prev = Decision {
            verb_id: 5,
            action_id: 6,
            target_id: 7,
            waypoint_id: 8,
            score: 0.5,
        };
        for bad in [
            {
                let mut x = c;
                legal(&mut x, &[42, 99]);
                x
            },
            {
                let mut x = c;
                legal(&mut x, &[]);
                x
            },
            {
                let mut x = c;
                x.legal_count = MAX_LEGAL_VERBS as u32 + 1;
                x
            },
        ] {
            let mut d = [prev];
            th.think_batch(&brain, 0, Some(&adapter), &raw, 5, &[bad], &mut d, 1)
                .unwrap();
            // Kept, but verb_id no longer indexes anything: action 6 is not listed.
            assert_eq!(
                d[0],
                Decision {
                    verb_id: NO_ID,
                    ..prev
                }
            );
        }
    }

    #[test]
    fn kept_rows_reindex_verb_id_into_the_current_list() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        let mut th = CpuThinker::new(&brain, 1, 1).unwrap();
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        // Last pulse: FLANK at index 0 of [FLANK, HOLD].
        let prev = Decision {
            verb_id: 0,
            action_id: FLANK,
            target_id: 7,
            waypoint_id: 8,
            score: 0.5,
        };
        let think = |th: &mut CpuThinker, c: NpcCandidates, raw: &[f32]| {
            let mut d = [prev];
            th.think_batch(&brain, 0, Some(&adapter), raw, 5, &[c], &mut d, 1)
                .unwrap();
            d[0]
        };
        // A short (failed) row keeps FLANK, now at index 2 of [HOLD, FLEE, FLANK].
        let mut c = cand(1);
        legal(&mut c, &[HOLD, FLEE, FLANK]);
        let d = think(&mut th, c, &raw[..3]);
        assert_eq!(d, Decision { verb_id: 2, ..prev }, "failed row, re-indexed");
        // The same list with a good row decides afresh, so its verb_id is the new choice's.
        let d = think(&mut th, c, &raw);
        assert_eq!(
            c.legal_verbs[d.verb_id as usize], d.action_id,
            "fresh decision indexes its own list"
        );
        assert_eq!(legal_slot(&c, FLANK), 2);
        assert_eq!(legal_slot(&c, ADVANCE), NO_ID);
        assert_eq!(legal_slot(&c, NO_ID), NO_ID);
    }

    #[test]
    fn a_bad_target_feature_only_touches_verbs_that_weigh_it() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let dist = brain.target_feature_id("distance").unwrap() as usize;
        let threat = brain.target_feature_id("threat").unwrap() as usize;
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        let mut th = CpuThinker::new(&brain, 1, 1).unwrap();
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mut go = |c: NpcCandidates| {
            let mut d = [Decision::default()];
            th.think_batch(&brain, 0, Some(&adapter), &raw, 5, &[c], &mut d, 1)
                .unwrap();
            d[0]
        };
        let mut c = cand(1);
        c.target_ids[..2].copy_from_slice(&[100, 200]);
        c.target_scores = [0.0; MAX_TARGETS];
        c.target_mask = 0b11;
        // Equal distances: the first slot wins the tie.
        c.target_features[dist] = 1.0;
        c.target_features[MAX_TARGET_FEATURES + dist] = 1.0;
        let clean = go(c);
        assert_eq!((clean.action_id, clean.target_id), (ADVANCE, 100));
        // advance does not weigh threat: a NaN threat on every target changes nothing.
        let mut bad = c;
        bad.target_features[threat] = f32::NAN;
        bad.target_features[MAX_TARGET_FEATURES + threat] = f32::NAN;
        assert_eq!(go(bad), clean);
        // A NaN distance on slot 0: advance aims at slot 1 instead, with the same score.
        let mut bad = c;
        bad.target_features[dist] = f32::NAN;
        let d = go(bad);
        assert_eq!((d.action_id, d.target_id), (ADVANCE, 200));
        assert_eq!(d.score.to_bits(), clean.score.to_bits());
        // NaN distance on both: advance keeps a legal target (the first) and
        // its logit is not moved by the bad terms.
        bad.target_features[MAX_TARGET_FEATURES + dist] = f32::NAN;
        let d = go(bad);
        assert_ne!(d.target_id, NO_ID);
    }

    #[test]
    fn short_rows_fail_without_touching_other_rows() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        let mut out = [0.0f32; 5];
        assert!(adapter.adapt_row(&[1.0, 2.0], &mut out).is_err());
        assert!(adapter.adapt_row(&[f32::NAN; 5], &mut out).is_ok());
        assert_eq!(
            out,
            [1.0, 0.5, 0.25, 0.0, 0.0],
            "all-missing row takes every default"
        );

        // Buffer one field short: row 1 fails, row 0 decides.
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5, 100.0, 10.0, 5.0, 0.0];
        let mut th = CpuThinker::new(&brain, 2, 0).unwrap();
        let prev = Decision {
            verb_id: 3,
            action_id: 3,
            target_id: 4,
            waypoint_id: 5,
            score: 0.0,
        };
        let mut dec = [Decision::default(), prev];
        let rep = th
            .think_batch(
                &brain,
                0,
                Some(&adapter),
                &raw,
                5,
                &[cand(1), cand(2)],
                &mut dec,
                2,
            )
            .unwrap();
        assert_eq!((rep.rows_processed, rep.rows_failed), (1, 1));
        assert_eq!(dec[1], prev);
        // A stride that does not match the adapter is a caller bug, reported up front.
        assert!(matches!(
            th.think_batch(
                &brain,
                0,
                Some(&adapter),
                &raw,
                4,
                &[cand(1), cand(2)],
                &mut dec,
                2
            ),
            Err(CoreError::LengthMismatch {
                expected: 5,
                got: 4
            })
        ));
    }
}
