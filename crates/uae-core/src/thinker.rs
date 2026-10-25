//! Deterministic CPU thinker, text observation adapter, supervisor veto,
//! 3-ID decision (`verb_id`, `target_id`, `waypoint_id`), and feature-attribution
//! decision trace (Build Order Step 2).

use std::time::Instant;

use crate::brain::{Brain, MAX_NAME_BYTES, MAX_TARGETS, MAX_WAYPOINTS};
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
        let mut schema_version: Option<u32> = None;
        let feature_count = brain.feature_count() as usize;
        let mut feature_defaults = vec![0.0f32; feature_count];
        let mut field_names: Vec<String> = Vec::new();
        let mut mappings: Vec<FieldMapping> = Vec::new();

        for raw_line in text.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            if let Some(rest) = line.strip_prefix("map ") {
                let (left, right) = rest.split_once("->").ok_or(CoreError::InvalidAdapter(
                    "expected 'map <field> -> <feature> ...'",
                ))?;
                let field_name = left.trim();
                if field_name.is_empty() || field_name.len() > MAX_NAME_BYTES {
                    return Err(CoreError::InvalidAdapter("invalid field name"));
                }
                if field_names.iter().any(|f| f == field_name) {
                    return Err(CoreError::InvalidAdapter("duplicate field name in adapter"));
                }
                let mut tokens = right.split_whitespace();
                let feat_name = tokens
                    .next()
                    .ok_or(CoreError::InvalidAdapter("missing feature name after '->'"))?;
                let feature_id = brain
                    .feature_id(feat_name)
                    .ok_or(CoreError::InvalidAdapter("unknown feature"))?
                    as usize;

                let mut scale = 1.0f32;
                let mut bias = 0.0f32;
                let mut default_value = 0.0f32;
                for tok in tokens {
                    let (k, v) = tok.split_once('=').ok_or(CoreError::InvalidAdapter(
                        "expected key=value parameter on map line",
                    ))?;
                    let val = v.parse::<f32>().map_err(|_| {
                        CoreError::InvalidAdapter("invalid float parameter on map line")
                    })?;
                    if !val.is_finite() {
                        return Err(CoreError::InvalidAdapter(
                            "non-finite float parameter on map line",
                        ));
                    }
                    match k {
                        "scale" => scale = val,
                        "bias" => bias = val,
                        "default" => default_value = val,
                        _ => {
                            return Err(CoreError::InvalidAdapter("unknown parameter on map line"))
                        }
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
                return Err(CoreError::InvalidAdapter(
                    "expected 'schema_version = N' or 'map ...' line",
                ));
            };
            match k.trim() {
                "schema_version" => {
                    let sv = v
                        .trim()
                        .parse::<u32>()
                        .map_err(|_| CoreError::InvalidAdapter("invalid schema_version"))?;
                    schema_version = Some(sv);
                }
                _ => {
                    return Err(CoreError::InvalidAdapter(
                        "unknown key in observation adapter",
                    ));
                }
            }
        }

        let sv = schema_version.ok_or(CoreError::InvalidAdapter("missing schema_version"))?;
        if sv != brain.schema_version() {
            return Err(CoreError::InvalidAdapter("schema mismatch"));
        }
        if mappings.is_empty() {
            return Err(CoreError::InvalidAdapter("adapter has no field mappings"));
        }

        Ok(Self {
            schema_version: sv,
            feature_count,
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
    /// * Missing fields (`raw_fields.len() < num_fields()` or `NaN` value) receive
    ///   their documented `default_value`.
    /// * An empty row (`raw_fields.is_empty()`) or a row containing `+/-Inf` fails with
    ///   [`CoreError::InvalidAdapter`] so the caller keeps the NPC's last decision.
    pub fn adapt_row(&self, raw_fields: &[f32], out_features: &mut [f32]) -> Result<()> {
        if out_features.len() != self.feature_count {
            return Err(CoreError::InvalidAdapter(
                "output feature slice length mismatch",
            ));
        }
        if raw_fields.is_empty() {
            return Err(CoreError::InvalidAdapter("short or empty observation row"));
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
    /// Chosen action/verb index (`0..brain.action_count()`).
    pub verb_id: u32,
    /// Chosen target ID from the NPC's nominated `target_ids`.
    pub target_id: u32,
    /// Chosen next-step waypoint ID from the NPC's nominated `waypoint_ids`.
    pub waypoint_id: u32,
    /// Winning post-mask probability score (`0.0..=1.0`).
    pub score: f32,
}

/// Reason why a decision was selected or vetoed by the supervisor.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TraceReason {
    /// Highest-scoring legal verb exceeded `confidence_threshold`.
    #[default]
    Chosen = 0,
    /// The raw top-scoring verb was masked out (`mask <= 0.0`).
    Masked = 1,
    /// The winning legal score was below `confidence_threshold` (fell back to `safe_action`).
    LowConfidence = 2,
    /// An external interrupt preempted normal scoring and forced `survive_action`.
    Interrupt = 3,
    /// An interrupt cleared and the resident resumed its previous goal (Step 3).
    ResumedGoal = 4,
    /// The supervisor vetoed the brain's top choice.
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
    /// Chosen action/verb index (`0..brain.action_count()`).
    pub verb_id: u32,
    /// Chosen target ID.
    pub target_id: u32,
    /// Chosen waypoint ID.
    pub waypoint_id: u32,
    /// Winning score (`0.0..=1.0`).
    pub score: f32,
    /// Index (`0..brain.feature_count()`) of the feature that most moved the winning score.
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
            target_ids: [0; MAX_TARGETS],
            target_scores: [0.0; MAX_TARGETS],
            target_mask: 1, // slot 0 legal by default
            waypoint_ids: [0; MAX_WAYPOINTS],
            waypoint_costs: [0.0; MAX_WAYPOINTS],
            waypoint_mask: 1, // slot 0 legal by default
        }
    }
}

/// Summary of one [`CpuThinker::think_batch`] call, including self-timed CPU nanoseconds.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ThinkReport {
    /// Number of valid NPC rows evaluated in this batch.
    pub rows_processed: u32,
    /// Number of rows skipped due to short/corrupt observation data (kept previous decision).
    pub rows_failed: u32,
    /// Number of sampled [`TraceEntry`] records written in this call.
    pub trace_count: u32,
    /// `0` when executed on the deterministic CPU thinker, `1` if routed to GPU.
    pub used_gpu: u32,
    /// Measured wall-clock CPU execution time of this batch in nanoseconds.
    pub measured_cpu_ns: u64,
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
    /// Pre-allocated single-row hidden activations `[MAX_BRAIN_LAYERS * max_dim]` for trace attribution.
    attr_acts: Vec<f32>,
    /// Pre-allocated single-row backward sensitivity ping-pong `[2 * max_dim]` for trace attribution.
    attr_grad: Vec<f32>,
    max_dim: usize,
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
        let scratch_len = b
            .checked_mul(max_dim)
            .ok_or(CoreError::CapacityExceeded("CpuThinker scratch overflow"))?;
        Ok(Self {
            max_batch,
            max_trace,
            gpu_cutoff_rows: u32::MAX,
            feat_buf: vec![0.0f32; b * f],
            act_a: vec![0.0f32; scratch_len],
            act_b: vec![0.0f32; scratch_len],
            logits: vec![0.0f32; b * a],
            probs: vec![0.0f32; b * a],
            row_valid: vec![true; b],
            attr_acts: vec![0.0f32; crate::brain::MAX_BRAIN_LAYERS * max_dim],
            attr_grad: vec![0.0f32; 2 * max_dim],
            max_dim,
            traces: Vec::with_capacity(max_trace as usize),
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
    /// * Returns a [`ThinkReport`] with `measured_cpu_ns` measured via [`Instant::now`].
    #[allow(clippy::too_many_arguments)]
    pub fn think_batch(
        &mut self,
        brain: &Brain,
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

        let mut rows_processed = 0u32;
        let mut rows_failed = 0u32;

        // 1. Adapt or validate input feature rows into `self.feat_buf[..b * f]`.
        for r in 0..b {
            let dst = &mut self.feat_buf[r * f..(r + 1) * f];
            let ok = match adapter {
                Some(ad) => {
                    if row_stride == 0 {
                        false
                    } else if let Some(raw_row) =
                        raw_or_features.get(r * row_stride..(r + 1) * row_stride)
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
            if ok {
                rows_processed += 1;
            } else {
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

            // Raw highest verb (before mask) to detect when mask-0 vetoed the raw top verb.
            let mut raw_best_verb = 0usize;
            let mut raw_best_prob = f32::NEG_INFINITY;
            let mut legal_best_verb: Option<usize> = None;
            let mut legal_best_prob = f32::NEG_INFINITY;

            for col in 0..a {
                let p = if row_probs[col].is_finite() {
                    row_probs[col]
                } else {
                    0.0
                };
                if p > raw_best_prob {
                    raw_best_prob = p;
                    raw_best_verb = col;
                }
                let m = row_mask[col];
                if m.is_finite() && m > 0.0 && (legal_best_verb.is_none() || p > legal_best_prob) {
                    legal_best_prob = p;
                    legal_best_verb = Some(col);
                }
            }

            let target_id = select_target(cand);
            let waypoint_id = select_waypoint(cand, wp_slots);
            let has_legal_target = (cand.target_mask & 0xFF) != 0;

            let (chosen_verb, chosen_score, reason) = if cand.interrupt != 0 {
                let surv_legal = row_mask[survive_id].is_finite()
                    && row_mask[survive_id] > 0.0
                    && has_legal_target;
                if surv_legal {
                    (
                        survive_id as u32,
                        row_probs[survive_id],
                        TraceReason::Interrupt,
                    )
                } else if let Some(v) = legal_best_verb {
                    (v as u32, legal_best_prob, TraceReason::Interrupt)
                } else {
                    (survive_id as u32, 0.0, TraceReason::Interrupt)
                }
            } else {
                match legal_best_verb {
                    Some(v) => {
                        let safe_legal = row_mask[safe_id].is_finite()
                            && row_mask[safe_id] > 0.0
                            && has_legal_target;
                        if legal_best_prob < thresh && safe_legal {
                            let why = if v != raw_best_verb {
                                TraceReason::Masked
                            } else if v != safe_id {
                                TraceReason::SupervisorVeto
                            } else {
                                TraceReason::LowConfidence
                            };
                            (safe_id as u32, row_probs[safe_id], why)
                        } else {
                            let why = if v != raw_best_verb {
                                TraceReason::Masked
                            } else {
                                TraceReason::Chosen
                            };
                            (v as u32, legal_best_prob, why)
                        }
                    }
                    None => (safe_id as u32, 0.0, TraceReason::Masked),
                }
            };

            out_decisions[r] = Decision {
                verb_id: chosen_verb,
                target_id,
                waypoint_id,
                score: chosen_score,
            };

            if cand.trace_sample != 0 && (self.traces.len() as u32) < self.max_trace {
                let row_feats = &self.feat_buf[r * f..(r + 1) * f];
                let top_feature_id = compute_top_feature(
                    brain,
                    row_feats,
                    chosen_verb as usize,
                    self.max_dim,
                    &mut self.attr_acts,
                    &mut self.attr_grad,
                );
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
            trace_count: self.traces.len() as u32,
            used_gpu: 0,
            measured_cpu_ns,
        })
    }
}

fn select_target(cand: &NpcCandidates) -> u32 {
    let mut best_slot: Option<usize> = None;
    let mut best_score = f32::NEG_INFINITY;
    for t in 0..MAX_TARGETS {
        if (cand.target_mask & (1 << t)) != 0 {
            let s = if cand.target_scores[t].is_finite() {
                cand.target_scores[t]
            } else {
                f32::NEG_INFINITY
            };
            if best_slot.is_none() || s > best_score {
                best_score = s;
                best_slot = Some(t);
            }
        }
    }
    cand.target_ids[best_slot.unwrap_or(0)]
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
    cand.waypoint_ids[best_slot.unwrap_or(0)]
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

    const SAMPLE_BRAIN_TXT: &str = r#"
# UAE Brain v1
brain_version = 1
schema_version = 1
min_abi = 7
style_count = 3
waypoint_slots = 8
confidence_threshold = 0.30
safe_action = hold_cover
survive_action = flee
features = hp_ratio, ammo_ratio, cover_dist, threat_level
actions = hold_cover, advance, flank, flee
hidden_dims = 4
weights = [
  # layer 0: W[4x4] + b[4]
  1.0 0.0 0.0 0.0
  0.0 1.0 0.0 0.0
  0.0 0.0 1.0 0.0
  0.0 0.0 0.0 1.0
  0.0 0.0 0.0 0.0
  # layer 1: W[4x4] + b[4]
  0.2 0.1 0.0 0.0
  0.0 2.0 0.1 0.0
  0.1 0.0 1.5 0.0
  0.0 0.0 0.0 1.5
  0.0 0.0 0.0 0.0
]
"#;

    const SAMPLE_ADAPTER_TXT: &str = r#"
# UAE Observation Adapter v1
schema_version = 1
map health -> hp_ratio scale=0.01 bias=0.0 default=1.0
map rounds -> ammo_ratio scale=0.1 bias=0.0 default=0.5
map cover_m -> cover_dist scale=0.2 bias=0.0 default=0.25
map danger -> threat_level scale=1.0 bias=0.0 default=0.0
"#;

    #[test]
    fn text_brain_and_adapter_roundtrip_and_plain_errors() {
        Brain::check_text(SAMPLE_BRAIN_TXT).unwrap();
        let brain = Brain::from_text(SAMPLE_BRAIN_TXT).unwrap();
        assert_eq!(brain.verb_id("hold_cover"), Some(0));
        assert_eq!(brain.verb_id("advance"), Some(1));
        assert_eq!(brain.verb_id("flank"), Some(2));
        assert_eq!(brain.verb_id("flee"), Some(3));
        assert_eq!(brain.verb_id("nonexistent"), None);
        assert_eq!(brain.feature_id("threat_level"), Some(3));
        assert_eq!(brain.safe_action_id(), 0);
        assert_eq!(brain.survive_action_id(), 3);

        // Text roundtrip preserves everything.
        let formatted = brain.to_text();
        let reparsed = Brain::from_text(&formatted).unwrap();
        assert_eq!(brain, reparsed);

        // Plain error checks on bad brain text:
        let bad_safe = SAMPLE_BRAIN_TXT.replace("safe_action = hold_cover", "safe_action = dance");
        assert_eq!(
            Brain::check_text(&bad_safe).unwrap_err(),
            CoreError::InvalidBrain("unknown safe_action")
        );

        // Adapter check + roundtrip + plain errors:
        ObservationAdapter::check_text(SAMPLE_ADAPTER_TXT, &brain).unwrap();
        let adapter = ObservationAdapter::from_text(SAMPLE_ADAPTER_TXT, &brain).unwrap();
        let ad_txt = adapter.to_text(&brain);
        let ad2 = ObservationAdapter::from_text(&ad_txt, &brain).unwrap();
        assert_eq!(adapter, ad2);

        let bad_schema = SAMPLE_ADAPTER_TXT.replace("schema_version = 1", "schema_version = 9");
        assert_eq!(
            ObservationAdapter::check_text(&bad_schema, &brain).unwrap_err(),
            CoreError::InvalidAdapter("schema mismatch")
        );
        let bad_feat = SAMPLE_ADAPTER_TXT.replace("-> threat_level", "-> mana_pool");
        assert_eq!(
            ObservationAdapter::check_text(&bad_feat, &brain).unwrap_err(),
            CoreError::InvalidAdapter("unknown feature")
        );
    }

    #[test]
    fn cpu_thinker_3id_supervisor_trace_and_bad_row_preservation() {
        let brain = Brain::from_text(SAMPLE_BRAIN_TXT).unwrap();
        let adapter = ObservationAdapter::from_text(SAMPLE_ADAPTER_TXT, &brain).unwrap();
        let mut thinker = CpuThinker::new(&brain, 8, 8).unwrap();
        assert!(!thinker.should_use_gpu(4));

        // 4 NPC rows:
        // Row 0: `danger = 3.0` (`flee` logit = 4.5, highest raw score) and `rounds = 20.0`
        //        (`advance` logit = 4.0, prob ~0.37 >= 0.30). `flee` (verb 3) is masked out (0.0)
        //        -> `advance` (verb 1) wins with `TraceReason::Masked` and `top_feature = ammo_ratio`!
        // Row 1: `interrupt = 1` -> forces `survive_action` (`flee` = 3) with `TraceReason::Interrupt`.
        // Row 2: corrupt row (`f32::INFINITY` in raw observation) -> row fails, preserves
        //        NPC's previous `Decision` (`verb_id: 77, target_id: 88, waypoint_id: 99`).
        // Row 3: all features 0.0 -> uniform probs 0.25 (< confidence_threshold = 0.30),
        //        falls back to `safe_action` (`hold_cover` = 0) with `LowConfidence`.
        let raw_obs = [
            100.0f32,
            20.0,
            2.0,
            3.0, // Row 0
            80.0f32,
            5.0,
            f32::NAN,
            0.1, // Row 1 (NaN cover_m fills default 0.25!)
            f32::INFINITY,
            1.0,
            1.0,
            1.0, // Row 2 (corrupt -> fails cleanly)
            0.0f32,
            0.0,
            0.0,
            0.0, // Row 3 (low confidence -> safe_action 0)
        ];
        let action_mask = [
            1.0f32, 1.0, 1.0, 0.0, // Row 0: verb 3 (`flee`) masked out!
            1.0f32, 1.0, 1.0, 1.0, // Row 1: all legal
            1.0f32, 1.0, 1.0, 1.0, // Row 2
            1.0f32, 1.0, 1.0, 1.0, // Row 3
        ];
        let mut c0 = NpcCandidates {
            npc_id: 101,
            trace_sample: 1,
            goal_id: 5,
            plan_step: 1,
            goal_age_pulses: 12,
            ..NpcCandidates::default()
        };
        c0.target_ids = [10, 20, 30, 0, 0, 0, 0, 0];
        c0.target_scores = [0.2, 0.9, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0];
        c0.target_mask = 0b111; // slots 0, 1, 2 legal -> slot 1 (target_id 20) wins
        c0.waypoint_ids = [500, 501, 502, 0, 0, 0, 0, 0];
        c0.waypoint_costs = [9.0, 2.5, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        c0.waypoint_mask = 0b111; // slot 1 (waypoint_id 501, lowest cost 2.5) wins

        let mut c1 = c0;
        c1.npc_id = 102;
        c1.interrupt = 1;

        let mut c2 = c0;
        c2.npc_id = 103;

        let mut c3 = c0;
        c3.npc_id = 104;

        let prev = Decision {
            verb_id: 77,
            target_id: 88,
            waypoint_id: 99,
            score: 0.42,
        };
        let mut decisions = [
            Decision::default(),
            Decision::default(),
            prev,
            Decision::default(),
        ];
        let rep = thinker
            .think_batch(
                &brain,
                Some(&adapter),
                &raw_obs,
                4,
                &action_mask,
                &[c0, c1, c2, c3],
                &mut decisions,
                4,
            )
            .unwrap();

        assert_eq!(rep.rows_processed, 3);
        assert_eq!(rep.rows_failed, 1);
        assert_eq!(rep.trace_count, 3);
        assert_eq!(rep.used_gpu, 0);

        // Row 0: `flee` (verb 3) was masked out so it must NEVER win; `advance` (verb 1,
        // driven by `ammo_ratio = 2.0`) wins, target_id = 20, waypoint_id = 501.
        assert_eq!(decisions[0].verb_id, 1);
        assert_eq!(decisions[0].target_id, 20);
        assert_eq!(decisions[0].waypoint_id, 501);

        // Row 1: `interrupt = 1` forced `survive_action` (`flee` = 3).
        assert_eq!(decisions[1].verb_id, 3);
        assert_eq!(decisions[1].target_id, 20);
        assert_eq!(decisions[1].waypoint_id, 501);

        // Row 2: corrupt row kept its previous decision untouched!
        assert_eq!(decisions[2], prev);

        // Row 3: low confidence (0.25 < 0.30) fell back to safe_action (0).
        assert_eq!(decisions[3].verb_id, 0);

        let traces = thinker.traces();
        assert_eq!(traces[0].npc_id, 101);
        assert_eq!(traces[0].goal_id, 5);
        assert_eq!(traces[0].reason, TraceReason::Masked as u32);
        assert_eq!(
            brain.feature_names()[traces[0].top_feature_id as usize],
            "ammo_ratio"
        );
        assert_eq!(traces[1].npc_id, 102);
        assert_eq!(traces[1].reason, TraceReason::Interrupt as u32);
        assert_eq!(traces[2].npc_id, 104);
        assert_eq!(traces[2].reason, TraceReason::LowConfidence as u32);
    }
}
