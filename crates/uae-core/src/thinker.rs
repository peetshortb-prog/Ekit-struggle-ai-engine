//! Deterministic CPU thinker, text observation adapter, supervisor veto,
//! 3-ID decision (`verb_id`, `target_id`, `waypoint_id`), and feature-attribution
//! decision trace (Build Order Step 2).

use std::time::Instant;

use crate::brain::{Brain, MAX_NAME_BYTES, MAX_TARGETS, MAX_WAYPOINTS, NO_ID};
use crate::cpu;
use crate::error::{CoreError, Result};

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
    /// # UAE Observation Adapter v1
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
        let text = std::fs::read_to_string(path)
            .map_err(|_| CoreError::InvalidAdapter("failed to read adapter file from path"))?;
        Self::from_text(&text, brain)
    }

    /// Check an observation adapter file on disk without replacing live state.
    pub fn check_path(path: &std::path::Path, brain: &Brain) -> Result<()> {
        Self::load_path(path, brain).map(|_| ())
    }

    /// Format this [`ObservationAdapter`] as a human-editable text file.
    pub fn to_text(&self, brain: &Brain) -> String {
        let mut s = String::new();
        s.push_str("# UAE Observation Adapter v1\n");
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
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Decision {
    /// Index into this pulse's short legal list: verbs with `mask > 0`,
    /// ascending stable action id, at most 8. The trace stores the stable id.
    /// `last_verb_id` stays the stable id, not this index.
    pub verb_id: u32,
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
}

/// One sampled decision trace record stored in the fixed trace buffer.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TraceEntry {
    /// Game-supplied NPC identifier.
    pub npc_id: u32,
    /// Active long-term goal ID (`0` when unset).
    pub goal_id: u32,
    /// Current step index (`0..4`) in the resident's 4-step plan.
    pub plan_step: u32,
    /// Stable action id (`0..brain.action_count()`), not the legal-list index.
    pub verb_id: u32,
    /// Chosen target ID.
    pub target_id: u32,
    /// Chosen waypoint ID.
    pub waypoint_id: u32,
    /// Winning score (`0.0..=1.0`).
    pub score: f32,
    /// Index (`0..brain.feature_count()`) of the feature that most moved the winning
    /// score, or [`NO_ID`] when no feature pushed it ahead (its bias decided, or
    /// the scores were not finite).
    pub top_feature_id: u32,
    /// [`TraceReason`] code (`0..=5`).
    pub reason: u32,
    /// Number of pulses the current goal has been active.
    pub goal_age_pulses: u32,
}

/// Per-NPC candidate targets (up to 8), candidate waypoints (up to 8), and supervisor flags.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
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
    /// Verb the NPC is doing now ([`NO_ID`] if none). Every other verb pays the
    /// brain's `switch_cost`, so a small score lead does not flip the decision.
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
            last_verb_id: NO_ID,
            target_ids: [0; MAX_TARGETS],
            target_scores: [0.0; MAX_TARGETS],
            target_mask: 0, // nothing nominated
            waypoint_ids: [0; MAX_WAYPOINTS],
            waypoint_costs: [0.0; MAX_WAYPOINTS],
            waypoint_mask: 0, // nothing nominated
        }
    }
}

/// Summary of one [`CpuThinker::think_batch`] call, including self-timed CPU nanoseconds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThinkReport {
    /// Rows that received a new decision.
    pub rows_processed: u32,
    /// Rows skipped due to short/corrupt observation data (kept previous decision).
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
    /// Per row: the verb the brain scored highest before the mask (for the trace).
    raw_top: Vec<u32>,
    /// Pre-allocated single-row hidden activations `[MAX_BRAIN_LAYERS * max_dim]` for trace attribution.
    attr_acts: Vec<f32>,
    /// Pre-allocated single-row backward sensitivity ping-pong `[2 * max_dim]` for trace attribution.
    attr_grad: Vec<f32>,
    max_dim: usize,
    /// `(in, out)` of every layer of the brain this workspace was sized for.
    layer_sig: [(u32, u32); crate::brain::MAX_BRAIN_LAYERS],
    num_layers: usize,
    traces: Vec<TraceEntry>,
}

impl CpuThinker {
    /// Allocate a fixed [`CpuThinker`] workspace for `brain` supporting up to
    /// `max_batch` rows per call and up to `max_trace` sampled traces per call.
    pub fn new(brain: &Brain, max_batch: u32, max_trace: u32) -> Result<Self> {
        if max_batch == 0 {
            return Err(CoreError::InvalidShape("max_batch must be >= 1"));
        }
        let b = max_batch as usize;
        let f = brain.feature_count() as usize;
        let a = brain.action_count() as usize;
        let mut max_dim = f.max(a);
        for l in 0..brain.num_layers() {
            if let Some((in_d, out_d)) = brain.layer_shape(l) {
                max_dim = max_dim.max(in_d as usize).max(out_d as usize);
            }
        }
        let mut layer_sig = [(0u32, 0u32); crate::brain::MAX_BRAIN_LAYERS];
        for (l, sig) in layer_sig.iter_mut().enumerate().take(brain.num_layers()) {
            *sig = brain.layer_shape(l).unwrap_or((0, 0));
        }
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
            raw_top: try_filled(b, 0u32)?,
            attr_acts: try_filled(mul(crate::brain::MAX_BRAIN_LAYERS, max_dim)?, 0.0f32)?,
            attr_grad: try_filled(mul(2, max_dim)?, 0.0f32)?,
            max_dim,
            layer_sig,
            num_layers: brain.num_layers(),
            traces,
        })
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

    /// Sampled trace entries recorded during the most recent [`Self::think_batch`] call.
    pub fn traces(&self) -> &[TraceEntry] {
        &self.traces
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
    /// * Returns a [`ThinkReport`] with `measured_cpu_ns` measured via [`Instant::now`].
    #[allow(clippy::too_many_arguments)]
    pub fn think_batch(
        &mut self,
        brain: &Brain,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw_or_features: &[f32],
        row_stride: usize,
        action_mask: &[f32],
        candidates: &[NpcCandidates],
        out_decisions: &mut [Decision],
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        let t0 = Instant::now();
        if batch_rows == 0 {
            return Err(CoreError::InvalidShape("batch_rows must be >= 1"));
        }
        if batch_rows > self.max_batch {
            return Err(CoreError::CapacityExceeded(
                "batch_rows exceeds CpuThinker::max_batch",
            ));
        }
        let b = batch_rows as usize;
        let f = brain.feature_count() as usize;
        let a = brain.action_count() as usize;
        // The workspace was sized for one brain shape; a different brain would overrun it.
        let same_shape = brain.num_layers() == self.num_layers
            && (0..self.num_layers).all(|l| brain.layer_shape(l) == Some(self.layer_sig[l]));
        if !same_shape {
            return Err(CoreError::ShapeMismatch(
                "brain shape differs from the brain this thinker was created for",
            ));
        }

        if action_mask.len() != b * a {
            return Err(CoreError::LengthMismatch {
                expected: b * a,
                got: action_mask.len(),
            });
        }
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

        if let Some(ad) = adapter {
            if row_stride != ad.num_fields() as usize {
                return Err(CoreError::LengthMismatch {
                    expected: ad.num_fields() as usize,
                    got: row_stride,
                });
            }
            if ad.feature_count != f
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

        // 1. Adapt or validate input feature rows into `self.feat_buf[..b * f]`.
        for r in 0..b {
            let dst = &mut self.feat_buf[r * f..(r + 1) * f];
            let ok = match adapter {
                Some(ad) => {
                    if let Some(raw_row) = raw_or_features.get(r * row_stride..(r + 1) * row_stride)
                    {
                        ad.adapt_row(raw_row, dst).is_ok()
                    } else {
                        false
                    }
                }
                None => {
                    if let Some(src) = raw_or_features.get(r * f..(r + 1) * f) {
                        if src.iter().all(|x| x.is_finite()) {
                            dst.copy_from_slice(src);
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    }
                }
            };
            self.row_valid[r] = ok;
            if !ok {
                rows_failed += 1;
                dst.fill(0.0);
            }
        }

        // 2. Forward MLP pass in pre-allocated ping-pong buffers (zero heap allocation).
        let num_layers = brain.num_layers();
        self.act_a[..b * f].copy_from_slice(&self.feat_buf[..b * f]);
        let mut cur_in_a = true;
        for l in 0..num_layers - 1 {
            let (in_d, out_d) = brain.layer_shape(l).unwrap();
            let (in_len, out_len) = (b * in_d as usize, b * out_d as usize);
            let w = brain.layer_weights(l).unwrap();
            let bias = brain.layer_bias(l).unwrap();
            if cur_in_a {
                cpu::matmul_bias_relu(
                    &self.act_a[..in_len],
                    w,
                    bias,
                    &mut self.act_b[..out_len],
                    b,
                    in_d as usize,
                    out_d as usize,
                )?;
            } else {
                cpu::matmul_bias_relu(
                    &self.act_b[..in_len],
                    w,
                    bias,
                    &mut self.act_a[..out_len],
                    b,
                    in_d as usize,
                    out_d as usize,
                )?;
            }
            cur_in_a = !cur_in_a;
        }
        let (in_last, out_last) = brain.layer_shape(num_layers - 1).unwrap();
        let (in_len, out_len) = (b * in_last as usize, b * out_last as usize);
        let w_last = brain.layer_weights(num_layers - 1).unwrap();
        let b_last = brain.layer_bias(num_layers - 1).unwrap();
        let last_hidden = if cur_in_a {
            &self.act_a[..in_len]
        } else {
            &self.act_b[..in_len]
        };
        cpu::matmul(
            last_hidden,
            w_last,
            &mut self.logits[..out_len],
            b,
            in_last as usize,
            out_last as usize,
        )?;
        // Add bias in-place via `probs` as temporary before `softmax_rows`.
        cpu::add_bias(&self.logits[..out_len], b_last, &mut self.probs[..out_len])?;
        self.logits[..out_len].copy_from_slice(&self.probs[..out_len]);
        // Verb × candidate: each verb adds its own weight times the candidate
        // it would pick. A weight of 0 leaves the logit alone and the target
        // tie-break stays the game's highest score.
        for (r, cand) in candidates.iter().enumerate() {
            for col in 0..a {
                let w = brain.target_weight(col);
                if w != 0.0 {
                    self.logits[r * a + col] += target_term(cand, w);
                }
            }
        }
        // Switch cost: every verb except the one the NPC is doing pays it.
        let switch_cost = brain.switch_cost();
        if switch_cost > 0.0 {
            for (r, cand) in candidates.iter().enumerate() {
                let last = cand.last_verb_id as usize;
                if cand.last_verb_id == NO_ID || last >= a {
                    continue;
                }
                for (col, l) in self.logits[r * a..(r + 1) * a].iter_mut().enumerate() {
                    if col != last {
                        *l -= switch_cost;
                    }
                }
            }
        }
        // Remember the brain's own favourite, then take masked verbs out of the
        // softmax entirely (logit -inf), so a masked verb far ahead cannot
        // underflow every legal probability to zero.
        for r in 0..b {
            let row = &mut self.logits[r * a..(r + 1) * a];
            let mut top = 0usize;
            for (col, &l) in row.iter().enumerate() {
                if l > row[top] || (row[top].is_nan() && !l.is_nan()) {
                    top = col;
                }
            }
            self.raw_top[r] = top as u32;
            for (l, &m) in row.iter_mut().zip(&action_mask[r * a..(r + 1) * a]) {
                if !(m.is_finite() && m > 0.0) {
                    *l = f32::NEG_INFINITY;
                }
            }
        }
        cpu::softmax_rows(&self.logits[..out_len], &mut self.probs[..out_len], a)?;

        // 3. Supervisor veto, target/waypoint selection, and sampled trace recording.
        self.traces.clear();
        let safe_id = brain.safe_action_id() as usize;
        let survive_id = brain.survive_action_id() as usize;
        let wp_slots = (brain.waypoint_slots() as usize).min(MAX_WAYPOINTS);
        let thresh = brain.confidence_threshold();

        for r in 0..b {
            if !self.row_valid[r] {
                // Failed observation row: preserve the NPC's previous decision!
                continue;
            }
            let row_mask = &action_mask[r * a..(r + 1) * a];
            let row_probs = &self.probs[r * a..(r + 1) * a];
            let cand = &candidates[r];
            let mut legal = [0u32; MAX_LEGAL];
            let n_legal = legal_list(row_mask, &mut legal);

            // Raw highest verb (before mask) to detect when mask-0 vetoed the raw top verb.
            let raw_best_verb = self.raw_top[r] as usize;
            let mut legal_best_verb: Option<usize> = None;
            let mut legal_best_prob = f32::NEG_INFINITY;
            let mut legal_sum = 0.0f32;

            for &col_u in &legal[..n_legal] {
                let col = col_u as usize;
                let p = if row_probs[col].is_finite() {
                    row_probs[col]
                } else {
                    0.0
                };
                legal_sum += p;
                if legal_best_verb.is_none() || p > legal_best_prob {
                    legal_best_prob = p;
                    legal_best_verb = Some(col);
                }
            }
            // Confidence is measured among the legal verbs only, so masking the
            // brain's favourite does not make every legal choice look weak.
            let conf = |p: f32| if legal_sum > 0.0 { p / legal_sum } else { 0.0 };
            let legal_best_prob = conf(legal_best_prob);

            let waypoint_id = select_waypoint(cand, wp_slots);
            let has_legal_target = (cand.target_mask & 0xFF) != 0;
            let listed = |verb: usize| legal[..n_legal].iter().any(|&v| v as usize == verb);

            let safe_legal = listed(safe_id) && has_legal_target;
            let decided = if cand.interrupt != 0 {
                let surv_legal = listed(survive_id) && has_legal_target;
                if surv_legal {
                    Some((
                        survive_id as u32,
                        conf(row_probs[survive_id]),
                        TraceReason::Interrupt,
                    ))
                } else {
                    legal_best_verb.map(|v| (v as u32, legal_best_prob, TraceReason::Interrupt))
                }
            } else {
                legal_best_verb.map(|v| {
                    if legal_best_prob < thresh && safe_legal {
                        // The supervisor replaced a weak pick with safe_action: a veto.
                        // If the weak pick already was safe_action nothing changed.
                        let why = if v != safe_id {
                            TraceReason::SupervisorVeto
                        } else {
                            TraceReason::LowConfidence
                        };
                        (safe_id as u32, conf(row_probs[safe_id]), why)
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
            // No legal verb: never return a masked one. The NPC keeps its last decision.
            let Some((chosen_verb, chosen_score, reason)) = decided else {
                rows_no_legal += 1;
                continue;
            };
            let Some(list_index) = legal[..n_legal]
                .iter()
                .position(|&v| v == chosen_verb)
                .map(|i| i as u32)
            else {
                rows_no_legal += 1;
                continue;
            };
            let target_id = target_for_verb(cand, brain.target_weight(chosen_verb as usize));
            rows_processed += 1;

            out_decisions[r] = Decision {
                verb_id: list_index,
                target_id,
                waypoint_id,
                score: chosen_score,
            };

            if cand.trace_sample != 0 && (self.traces.len() as u32) < self.max_trace {
                let row_feats = &self.feat_buf[r * f..(r + 1) * f];
                let top_feature_id = if num_layers == 1 {
                    top_feature_utility(brain, row_feats, row_mask, chosen_verb as usize)
                } else {
                    compute_top_feature(
                        brain,
                        row_feats,
                        chosen_verb as usize,
                        self.max_dim,
                        &mut self.attr_acts,
                        &mut self.attr_grad,
                    )
                };
                self.traces.push(TraceEntry {
                    npc_id: cand.npc_id,
                    goal_id: cand.goal_id,
                    plan_step: cand.plan_step,
                    verb_id: chosen_verb,
                    target_id,
                    waypoint_id,
                    score: chosen_score,
                    top_feature_id,
                    reason: reason as u32,
                    goal_age_pulses: cand.goal_age_pulses,
                });
            }
        }

        let measured_cpu_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok(ThinkReport {
            rows_processed,
            rows_failed,
            rows_no_legal,
            trace_count: self.traces.len() as u32,
            used_gpu: 0,
            reserved: 0,
            measured_cpu_ns,
            state_version,
        })
    }
}

/// A `Vec` of `n` copies of `v`, or `CapacityExceeded` if the memory is not there.
fn try_filled<T: Clone>(n: usize, v: T) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_batch"))?;
    out.resize(n, v);
    Ok(out)
}

const MAX_LEGAL: usize = 8;

/// Verbs with `mask > 0`, ascending stable id, at most [`MAX_LEGAL`].
fn legal_list(row_mask: &[f32], out: &mut [u32; MAX_LEGAL]) -> usize {
    let mut n = 0;
    for (i, &m) in row_mask.iter().enumerate() {
        if m.is_finite() && m > 0.0 {
            if n == MAX_LEGAL {
                break;
            }
            out[n] = i as u32;
            n += 1;
        }
    }
    n
}

/// Target this verb picks, and the raw `target_scores` value behind it.
/// A zero weight ties every candidate, so the highest game score wins.
fn target_choice(cand: &NpcCandidates, weight: f32) -> Option<(u32, f32)> {
    let mut best_slot: Option<usize> = None;
    let mut best = f32::NEG_INFINITY;
    for t in 0..MAX_TARGETS {
        if (cand.target_mask & (1 << t)) == 0 {
            continue;
        }
        let raw = if cand.target_scores[t].is_finite() {
            cand.target_scores[t]
        } else {
            continue;
        };
        let s = if weight == 0.0 { raw } else { weight * raw };
        if best_slot.is_none() || s > best {
            best = s;
            best_slot = Some(t);
        }
    }
    best_slot.map(|t| (cand.target_ids[t], cand.target_scores[t]))
}

fn target_for_verb(cand: &NpcCandidates, weight: f32) -> u32 {
    target_choice(cand, weight).map_or(NO_ID, |(id, _)| id)
}

fn target_term(cand: &NpcCandidates, weight: f32) -> f32 {
    target_choice(cand, weight).map_or(0.0, |(_, raw)| weight * raw)
}

fn select_waypoint(cand: &NpcCandidates, max_slots: usize) -> u32 {
    let mut best_slot: Option<usize> = None;
    let mut best_cost = f32::INFINITY;
    for w in 0..max_slots.min(MAX_WAYPOINTS) {
        if (cand.waypoint_mask & (1 << w)) != 0 {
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
    }
    best_slot.map_or(NO_ID, |w| cand.waypoint_ids[w])
}

/// For a utility (single-layer) brain: the feature whose `weight * value` most
/// separated the chosen verb from the best other legal verb. With no other
/// legal verb, the feature with the largest `|weight * value|` for the chosen verb.
/// [`NO_ID`] when no feature pushed the chosen verb ahead (its bias decided).
fn top_feature_utility(brain: &Brain, row_feats: &[f32], row_mask: &[f32], verb: usize) -> u32 {
    let a = brain.action_count() as usize;
    let w = brain.layer_weights(0).unwrap();
    let b = brain.layer_bias(0).unwrap();
    // Runner-up: best other legal verb by raw utility.
    let mut runner: Option<usize> = None;
    let mut runner_u = f32::NEG_INFINITY;
    for col in 0..a {
        if col == verb || !(row_mask[col].is_finite() && row_mask[col] > 0.0) {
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
        let (in_d, out_d) = brain.layer_shape(l).unwrap();
        let (in_u, out_u) = (in_d as usize, out_d as usize);
        let w = brain.layer_weights(l).unwrap();
        let bias = brain.layer_bias(l).unwrap();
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
    let (in_last, out_last) = brain.layer_shape(num_layers - 1).unwrap();
    let (in_last_u, out_last_u) = (in_last as usize, out_last as usize);
    let w_last = brain.layer_weights(num_layers - 1).unwrap();
    let (grad_a, grad_b) = attr_grad.split_at_mut(max_dim);
    for k in 0..in_last_u {
        grad_a[k] = w_last[k * out_last_u + v];
    }

    // 3. Propagate sensitivity backward through hidden layers `(num_layers - 2) ..= 0`.
    let mut cur_in_a = true;
    for l in (0..num_layers - 1).rev() {
        let (in_d, out_d) = brain.layer_shape(l).unwrap();
        let (in_u, out_u) = (in_d as usize, out_d as usize);
        let w = brain.layer_weights(l).unwrap();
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
        c.target_ids = [10, 20, 30, 0, 0, 0, 0, 0];
        c.target_scores = [0.2, 0.9, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
        c.target_mask = 0b111; // slot 1 (target 20) has the best score
        c.waypoint_ids = [500, 501, 502, 0, 0, 0, 0, 0];
        c.waypoint_costs = [9.0, 2.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        c.waypoint_mask = 0b111; // slot 1 (waypoint 501) is cheapest
        c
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
        let report = thinker
            .think_batch(
                brain,
                state_version,
                Some(&adapter),
                raw,
                adapter.num_fields() as usize,
                mask,
                cands,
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
        let reordered = BRAIN.replace("action hold_cover", "action hold_cover_tmp");
        let reordered =
            reordered.replace("safe_action = hold_cover", "safe_action = hold_cover_tmp");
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

        let styles = BRAIN.replace("min_abi = 7", "min_abi = 7\nstyle_count = 3");
        let (_, msg) = syntax_line(Brain::check_text(&styles).unwrap_err());
        assert!(msg.contains("style"), "{msg}");

        // A binary blob is refused on the file path.
        let dir = std::env::temp_dir().join(format!("uae_blob_{}", std::process::id()));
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
        assert_eq!(r.decisions[0].verb_id, FLANK);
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
        assert_eq!(r.decisions[1].verb_id, FLEE);
        // 2: corrupt row keeps its last decision.
        assert_eq!(r.decisions[2], prev);
        // 3: no legal verb: nothing masked is returned; last decision kept.
        assert_eq!(r.decisions[3], prev);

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
        assert_eq!(r.decisions[0].verb_id, HOLD);
        assert_eq!(r.traces[0].reason, TraceReason::SupervisorVeto as u32);
        assert_eq!(r.decisions[1].verb_id, HOLD);
        assert_eq!(r.traces[1].reason, TraceReason::LowConfidence as u32);
        // All features are zero: hold_cover won on its bias, so no feature is named.
        assert_eq!(r.traces[1].top_feature_id, NO_ID);

        // With no legal target the safe fallback is not allowed and no target id is invented.
        let r = run(
            &brain,
            &raw[..5],
            &mask[..4],
            &[no_target],
            &[Decision::default()],
            0,
        );
        assert_eq!(r.decisions[0].verb_id, ADVANCE);
        assert_eq!(r.decisions[0].target_id, NO_ID);
        assert_eq!(r.decisions[0].waypoint_id, 501);
    }

    #[test]
    fn switch_cost_keeps_the_current_verb_and_one_weight_changes_the_decision() {
        let brain = Brain::from_text(BRAIN).unwrap();
        let raw = [100.0, 10.0, 5.0, 0.0, 0.5];
        let mask = [1.0; 4];
        let fresh = run(&brain, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        assert_eq!(fresh.decisions[0].verb_id, ADVANCE);

        // Already flanking: advance leads by 1.0 but switching costs 1.5, so it keeps flanking.
        let mut flanking = cand(1);
        flanking.last_verb_id = FLANK;
        let kept = run(&brain, &raw, &mask, &[flanking], &[Decision::default()], 0);
        assert_eq!(kept.decisions[0].verb_id, FLANK);

        // A stranger edits one number in the text file and the decision changes.
        let edited =
            Brain::from_text(&BRAIN.replace("feature ammo_ratio 2.0", "feature ammo_ratio 0.5"))
                .unwrap();
        let after = run(&edited, &raw, &mask, &[cand(1)], &[Decision::default()], 0);
        assert_eq!(after.decisions[0].verb_id, FLANK);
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
            assert_eq!(x.target_id, y.target_id);
            assert_eq!(x.waypoint_id, y.waypoint_id);
            assert_eq!(x.score.to_bits(), y.score.to_bits());
        }

        let mut live = [Decision {
            verb_id: 9,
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
            th.think_batch(
                &wider,
                0,
                None,
                &[0.0; 6],
                6,
                &[1.0; 4],
                &[cand(1)],
                &mut dec,
                1
            ),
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
                &[1.0; 4],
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
        // hold_cover is masked, so the legal list is [advance, flank].
        // flank wins, and the id the game applies is its index in that list.
        assert_eq!(r.decisions[0].verb_id, 1);
        assert_eq!(r.traces[0].verb_id, FLANK);
        assert!(r.decisions[0].score > 0.99, "{}", r.decisions[0].score);

        // Absurd sizes from C return CapacityExceeded instead of aborting the process.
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
            ("min_abi = 7", "min_abi = 99", "min_abi"),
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
                &[1.0; 8],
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
                &[1.0; 8],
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

    #[test]
    fn verb_index_is_not_the_stable_id_and_targets_differ_per_verb() {
        let text = r#"
brain_version = 1
schema_version = 1
min_abi = 7
waypoint_slots = 8
confidence_threshold = 0.0
switch_cost = 0
safe_action = charge
survive_action = heal
features = hp_ratio, ammo_ratio, cover_dist, threat_level, goal_progress

action charge
  bias 0
  target 10

action heal
  bias 0
  target -10
"#;
        let brain = Brain::from_text(text).unwrap();
        assert_eq!(brain.target_weight(0), 10.0);
        assert_eq!(brain.target_weight(1), -10.0);
        let again = Brain::from_text(&brain.to_text().unwrap()).unwrap();
        assert_eq!(again, brain);

        let mut low = cand(1);
        low.target_ids = [7, 90, 0, 0, 0, 0, 0, 0];
        low.target_scores = [0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        low.target_mask = 0b11;
        let mut high = low;
        high.npc_id = 2;

        // Only heal is legal. Its index is 0, not the stable id 1, and it
        // wants the low-scored candidate.
        let heal_only = run(
            &brain,
            &[0.0; 5],
            &[0.0, 1.0],
            &[low],
            &[Decision::default()],
            1,
        );
        assert_eq!(heal_only.decisions[0].verb_id, 0);
        assert_eq!(heal_only.traces[0].verb_id, 1);
        assert_eq!(heal_only.decisions[0].target_id, 7);

        // Only charge is legal. Same features, opposite target.
        let charge_only = run(
            &brain,
            &[0.0; 5],
            &[1.0, 0.0],
            &[high],
            &[Decision::default()],
            1,
        );
        assert_eq!(charge_only.decisions[0].verb_id, 0);
        assert_eq!(charge_only.traces[0].verb_id, 0);
        assert_eq!(charge_only.decisions[0].target_id, 90);

        // Both legal: charge's bonus on 0.9 beats heal's bonus on 0.1,
        // and the winning pair keeps charge's target.
        let both = run(
            &brain,
            &[0.0; 5],
            &[1.0, 1.0],
            &[high],
            &[Decision::default()],
            1,
        );
        assert_eq!(both.decisions[0].verb_id, 0);
        assert_eq!(both.traces[0].verb_id, 0);
        assert_eq!(both.decisions[0].target_id, 90);
    }
}
