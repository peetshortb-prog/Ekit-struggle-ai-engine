//! Out-of-band training log (build-order step 8, built on the owner's
//! request). Learning never happens inside the tick or the daily pulse: the
//! game records what each NPC saw, what it was allowed to do, what it did and
//! what that earned, and an offline job turns the log into a new brain file.
//! The new file goes in only through hot-swap, which replays a held-out batch
//! and keeps the old brain if the new one fails.
//!
//! [`TrainLog`] is a fixed ring, sized at creation, that records rows and
//! allocates nothing; when full the oldest rows go. [`TrainLog::write`] saves
//! the ring with the brain into one file. [`train`] / [`train_file`] read
//! such a file and nudge a readable one-layer utility brain so that each
//! verb's score predicts the reward the game paid for it: for every row with
//! a finite reward, the chosen verb's `bias + sum(feature * weight)` is moved
//! a step toward that reward (least squares, one row at a time, in file
//! order). A verb's score then means "what this verb has earned in situations
//! like this", which is what a utility brain says it means, and the thinker's
//! softmax picks the verb that earned most. The result is still a text file a
//! stranger can read: `feature threat_level -1.0` becomes `-1.3`, nothing else
//! changes. Deterministic: the same log and settings give the same file.

use std::path::Path;

use crate::brain::{Brain, MAX_LEGAL_VERBS, MAX_UTILITY_WEIGHT, NO_ID};
use crate::error::{CoreError, Result};
use crate::thinker::{Decision, NpcCandidates, ObservationAdapter};

/// File magic: `UAETRN01`.
pub const TRAIN_MAGIC: u64 = 0x3130_4e52_5445_4155;
/// Format version of the training file. Version 2 (ABI 11) stores 64 legal
/// verbs per row; version 1 files (16) are still read.
pub const TRAIN_FORMAT_VERSION: u32 = 2;
/// Largest ring a log may be given (1 GiB).
pub const MAX_TRAIN_BYTES: usize = 1 << 30;

/// Header words of one row: npc_id, state_version (2), action_id, target_id,
/// waypoint_id, style_id, legal_count, reward, then the legal list
/// (`MAX_LEGAL_VERBS` words, unused slots `NO_ID`).
const ROW_HEAD_WORDS: usize = 9 + MAX_LEGAL_VERBS;

/// Fixed ring of training rows for one brain.
#[derive(Clone, Debug)]
pub struct TrainLog {
    brain: Vec<u8>,
    feature_count: usize,
    /// The brain's `interrupt_style`: a row under interrupt was scored with it.
    interrupt_style: u32,
    /// The brain's modes: a mode's `style` scores its rows.
    modes: crate::modes::Modes,
    ring: Vec<u32>,
    head: usize,
    len: usize,
    rows: u64,
    dropped: u64,
    /// Scratch for one adapted feature row.
    feat: Vec<f32>,
}

/// What [`train`] did.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TrainReport {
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

/// Settings for [`train`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainOptions {
    /// Step size (`0 < lr <= 1`): the share of each row's prediction error
    /// the chosen verb's score takes on. `0.01` is slow and steady; `0.1`
    /// learns a few thousand rows in one pass.
    pub learning_rate: f32,
    /// Passes over the log (`1..=1000`).
    pub passes: u32,
    /// Largest absolute change allowed to any one weight over the whole run
    /// (`> 0`). When a style's slice would move further, the whole slice's
    /// change is scaled down together, so a cap keeps one odd reward from
    /// rewriting the brain without upsetting the balance the rows taught.
    pub max_change: f32,
}

impl Default for TrainOptions {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            passes: 1,
            max_change: 1.0,
        }
    }
}

impl TrainLog {
    /// A log for `brain` with a ring of `capacity_bytes` (at most 1 GiB; at
    /// least one row must fit).
    pub fn new(brain: &Brain, capacity_bytes: usize) -> Result<Self> {
        if capacity_bytes > MAX_TRAIN_BYTES {
            return Err(CoreError::CapacityExceeded("training ring over 1 GiB"));
        }
        let f = brain.feature_count() as usize;
        let words = capacity_bytes / 4;
        if words < ROW_HEAD_WORDS + f {
            return Err(CoreError::CapacityExceeded(
                "training ring too small for one row",
            ));
        }
        let mut ring = Vec::new();
        ring.try_reserve_exact(words)
            .map_err(|_| CoreError::CapacityExceeded("not enough memory for the training ring"))?;
        ring.resize(words, 0);
        let mut feat = Vec::new();
        feat.try_reserve_exact(f)
            .map_err(|_| CoreError::CapacityExceeded("not enough memory for the training ring"))?;
        feat.resize(f, 0.0);
        Ok(Self {
            brain: brain.to_bytes(),
            feature_count: f,
            interrupt_style: brain.interrupt_style(),
            modes: brain.modes().clone(),
            ring,
            head: 0,
            len: 0,
            rows: 0,
            dropped: 0,
            feat,
        })
    }

    /// Rows held now.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Rows dropped because the ring was full.
    pub fn dropped(&self) -> u64 {
        self.dropped
    }

    /// Record one decided batch with the reward the game later assigned to
    /// each row (`rewards[r]`; NaN = unknown, the row is kept but skipped by
    /// training). `raw` holds `row_stride` floats per row and is adapted with
    /// `adapter`, or is `feature_count` features per row when `adapter` is
    /// `None`. A row whose data is short, or whose decision has no verb
    /// (`action_id == NO_ID`), is not recorded. Allocates nothing.
    #[allow(clippy::too_many_arguments)]
    pub fn record_batch(
        &mut self,
        state_version: u64,
        adapter: Option<&ObservationAdapter>,
        raw: &[f32],
        row_stride: usize,
        candidates: &[NpcCandidates],
        decisions: &[Decision],
        rewards: &[f32],
    ) -> Result<u32> {
        let n = candidates.len();
        if decisions.len() != n || rewards.len() != n {
            return Err(CoreError::LengthMismatch {
                expected: n,
                got: decisions.len().min(rewards.len()),
            });
        }
        if let Some(ad) = adapter {
            if row_stride != ad.num_fields() as usize {
                return Err(CoreError::LengthMismatch {
                    expected: ad.num_fields() as usize,
                    got: row_stride,
                });
            }
        }
        let f = self.feature_count;
        let per_row = adapter.map_or(f, |_| row_stride);
        let mut recorded = 0u32;
        for (r, (c, d)) in candidates.iter().zip(decisions).enumerate() {
            if d.action_id == NO_ID {
                continue;
            }
            let Some(row) = raw.get(r * per_row..(r + 1) * per_row) else {
                continue;
            };
            let ok = match adapter {
                Some(ad) => ad.adapt_row(row, &mut self.feat).is_ok(),
                None => {
                    self.feat.copy_from_slice(row);
                    true
                }
            };
            if !ok || self.feat.iter().any(|v| !v.is_finite()) {
                continue;
            }
            if c.legal_count as usize > MAX_LEGAL_VERBS {
                // The thinker fails such a row; it decided nothing to learn from.
                continue;
            }
            // The style that scored the row: under interrupt the brain's
            // interrupt style, else the mode's (after this pulse's step),
            // exactly as the thinker resolves it.
            let style = if c.interrupt != 0 && self.interrupt_style != NO_ID {
                self.interrupt_style
            } else if self.modes.is_empty() {
                c.style_id
            } else {
                if c.mode_id >= self.modes.count() {
                    // The thinker fails such a row.
                    continue;
                }
                let m = self
                    .modes
                    .step(&self.feat, c.interrupt != 0, c.mode_id, c.mode_age_pulses)
                    .mode_id;
                match self.modes.modes[m as usize].style {
                    NO_ID => c.style_id,
                    st => st,
                }
            };
            self.push_row(c.npc_id, state_version, d, style, c, rewards[r]);
            recorded += 1;
        }
        Ok(recorded)
    }

    fn push_row(
        &mut self,
        npc_id: u32,
        state_version: u64,
        d: &Decision,
        style_id: u32,
        c: &NpcCandidates,
        reward: f32,
    ) {
        let need = ROW_HEAD_WORDS + self.feature_count;
        let cap = self.ring.len();
        while cap - self.len < need {
            self.head = (self.head + need) % cap;
            self.len -= need;
            self.rows -= 1;
            self.dropped += 1;
        }
        let mut pos = (self.head + self.len) % cap;
        let mut put = |v: u32| {
            self.ring[pos] = v;
            pos = (pos + 1) % cap;
        };
        put(npc_id);
        put(state_version as u32);
        put((state_version >> 32) as u32);
        put(d.action_id);
        put(d.target_id);
        put(d.waypoint_id);
        put(style_id);
        put(c.legal_count);
        put(reward.to_bits());
        let lc = c.legal_count as usize;
        for i in 0..MAX_LEGAL_VERBS {
            put(if i < lc { c.legal_verbs[i] } else { NO_ID });
        }
        for &x in &self.feat {
            put(x.to_bits());
        }
        self.len += need;
        self.rows += 1;
    }

    /// The whole log as one file: the brain, then the rows oldest first.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32 + self.brain.len() + self.len * 4);
        out.extend_from_slice(&TRAIN_MAGIC.to_le_bytes());
        out.extend_from_slice(&TRAIN_FORMAT_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.brain.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.rows as u32).to_le_bytes());
        out.extend_from_slice(&(self.dropped.min(u64::from(u32::MAX)) as u32).to_le_bytes());
        out.extend_from_slice(&(self.len as u32).to_le_bytes());
        out.extend_from_slice(&self.brain);
        let cap = self.ring.len();
        for i in 0..self.len {
            out.extend_from_slice(&self.ring[(self.head + i) % cap].to_le_bytes());
        }
        out
    }

    /// Write [`Self::to_bytes`] to `path` (off the pulse).
    pub fn write(&self, path: &Path) -> Result<()> {
        std::fs::write(path, self.to_bytes())
            .map_err(|e| CoreError::Replay(format!("training write {}: {e}", path.display())))
    }
}

/// One training row, decoded.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainRow {
    /// Game-side NPC id.
    pub npc_id: u32,
    /// The game's `state_version` of the decision.
    pub state_version: u64,
    /// Brain action id chosen.
    pub action_id: u32,
    /// Target chosen.
    pub target_id: u32,
    /// Waypoint chosen.
    pub waypoint_id: u32,
    /// Style the row was scored with (the brain's interrupt style when the
    /// row was under interrupt).
    pub style_id: u32,
    /// The verbs the game allowed that pulse, as brain action ids.
    pub legal: Vec<u32>,
    /// The reward the game assigned (NaN = unknown).
    pub reward: f32,
    /// The adapted features the NPC saw.
    pub features: Vec<f32>,
}

/// A training file, decoded.
#[derive(Clone, Debug)]
pub struct TrainFile {
    /// The brain the rows were decided with.
    pub brain: Brain,
    /// The rows, oldest first.
    pub rows: Vec<TrainRow>,
    /// Rows the log dropped before the file was written.
    pub dropped_before: u32,
}

impl TrainFile {
    /// Decode a training file; malformed bytes give a plain error.
    pub fn from_bytes(buf: &[u8]) -> Result<Self> {
        let bad = |m: &'static str| CoreError::Replay(format!("training file: {m}"));
        if buf.len() < 28 {
            return Err(bad("too short"));
        }
        let u32_at = |o: usize| {
            let w = &buf[o..o + 4];
            u32::from_le_bytes([w[0], w[1], w[2], w[3]])
        };
        if buf[..8] != TRAIN_MAGIC.to_le_bytes() {
            return Err(bad("bad magic"));
        }
        // Legal-list words per row: 16 in format 1, MAX_LEGAL_VERBS since.
        let legal_words = match u32_at(8) {
            1 => 16,
            TRAIN_FORMAT_VERSION => MAX_LEGAL_VERBS,
            _ => return Err(bad("unsupported format version")),
        };
        let head_words = 9 + legal_words;
        let brain_len = u32_at(12) as usize;
        let n_rows = u32_at(16) as usize;
        let dropped_before = u32_at(20);
        let words = u32_at(24) as usize;
        let off = 28usize;
        let brain_bytes = off
            .checked_add(brain_len)
            .and_then(|e| buf.get(off..e))
            .ok_or_else(|| bad("brain bytes cut short"))?;
        let brain = Brain::from_bytes(brain_bytes)?;
        let f = brain.feature_count() as usize;
        let body = &buf[off + brain_len..];
        if body.len() != words * 4 {
            return Err(bad("row bytes do not match the header"));
        }
        let row_words = head_words + f;
        if !words.is_multiple_of(row_words) || words / row_words != n_rows {
            return Err(bad("row count does not match the header"));
        }
        let w: Vec<u32> = body
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        let rows = w
            .chunks_exact(row_words)
            .map(|r| TrainRow {
                npc_id: r[0],
                state_version: u64::from(r[1]) | (u64::from(r[2]) << 32),
                action_id: r[3],
                target_id: r[4],
                waypoint_id: r[5],
                style_id: r[6],
                legal: r[9..9 + (r[7] as usize).min(legal_words)].to_vec(),
                reward: f32::from_bits(r[8]),
                features: r[head_words..].iter().map(|&b| f32::from_bits(b)).collect(),
            })
            .collect();
        Ok(Self {
            brain,
            rows,
            dropped_before,
        })
    }
}

/// Nudge `brain` (a readable one-layer utility brain, the one the log was
/// recorded with or a compatible successor) by the rows of `file`, and return
/// the new brain plus a report. See the module notes for the rule. The
/// result is hot-swap compatible with `brain`; install it only through
/// `BrainSlots`, which replays a held-out batch first.
pub fn train(brain: &Brain, file: &TrainFile, opts: TrainOptions) -> Result<(Brain, TrainReport)> {
    if brain.num_layers() != 1 {
        return Err(CoreError::InvalidBrain(
            "training targets a readable one-layer utility brain",
        ));
    }
    if !(opts.learning_rate > 0.0 && opts.learning_rate <= 1.0)
        || !(1..=1000).contains(&opts.passes)
        || !(opts.max_change > 0.0 && opts.max_change.is_finite())
    {
        return Err(CoreError::InvalidBrain(
            "learning_rate in (0, 1], passes in 1..=1000, max_change > 0",
        ));
    }
    let f = brain.feature_count() as usize;
    let a = brain.action_count() as usize;
    if file.brain.feature_names() != brain.feature_names()
        || file.brain.action_names() != brain.action_names()
    {
        return Err(CoreError::ShapeMismatch(
            "the log was recorded with a brain of another shape",
        ));
    }
    let styles = brain.style_count() as usize;
    let base_len = brain.weights().len();
    // Working copies: slice s of W/b lives at s * base_len.
    let mut all: Vec<f32> = Vec::with_capacity(styles * base_len);
    for s in 0..styles as u32 {
        // Every style below style_count has a slice.
        all.extend_from_slice(brain.style_weights(s).unwrap_or(&[]));
    }
    let orig = all.clone();
    let mut rep = TrainReport {
        rows: file.rows.len() as u32,
        passes: opts.passes,
        dropped_before: file.dropped_before,
        ..TrainReport::default()
    };
    let usable: Vec<&TrainRow> = file
        .rows
        .iter()
        .filter(|r| {
            r.reward.is_finite()
                && (r.action_id as usize) < a
                && r.legal.contains(&r.action_id)
                && (r.style_id as usize) < styles
                && r.features.len() == f
                && r.features.iter().all(|x| x.is_finite())
        })
        .collect();
    rep.rows_used = usable.len() as u32;
    rep.rows_skipped = rep.rows - rep.rows_used;
    if usable.is_empty() {
        return Ok((brain.clone(), rep));
    }
    rep.mean_reward = usable.iter().map(|r| r.reward).sum::<f32>() / usable.len() as f32;
    // The log holds the game's features; the weights are over the brain's
    // inputs (features then response-curve columns), so each row is expanded
    // as the thinker expands it.
    let e = brain.input_count() as usize;
    let mut xrow = vec![0.0f32; e];
    for _ in 0..opts.passes {
        for row in &usable {
            xrow[..f].copy_from_slice(&row.features);
            brain.expand_inputs(&mut xrow);
            let s = row.style_id as usize * base_len;
            let (w, b) = all[s..s + base_len].split_at_mut(e * a);
            let o = row.action_id as usize;
            // The chosen verb's score, and how far it is from what the row earned.
            let mut u = b[o];
            for (k, &x) in xrow.iter().enumerate() {
                u += w[k * a + o] * x;
            }
            let err = row.reward - u;
            if !err.is_finite() {
                continue;
            }
            // Normalised step: the same error moves a score by `lr * err`
            // whatever the feature scale.
            let norm = 1.0 + xrow.iter().map(|x| x * x).sum::<f32>();
            let step = opts.learning_rate * err / norm;
            b[o] += step;
            for (k, &x) in xrow.iter().enumerate() {
                w[k * a + o] += step * x;
            }
        }
    }
    // Cap the change: if any weight of a slice moved more than `max_change`,
    // the whole slice's change is scaled down together, so the balance
    // between features and biases the rows taught is kept (clipping weights
    // one by one would let the biases win). Then keep every weight in range
    // and count what moved.
    for st in 0..styles {
        let (lo, hi) = (st * base_len, (st + 1) * base_len);
        let worst = all[lo..hi]
            .iter()
            .zip(&orig[lo..hi])
            .map(|(v, o)| (v - o).abs())
            .fold(0.0f32, f32::max);
        let scale = if worst > opts.max_change {
            opts.max_change / worst
        } else {
            1.0
        };
        for (v, &o) in all[lo..hi].iter_mut().zip(&orig[lo..hi]) {
            let d = (*v - o) * scale;
            *v = (o + d).clamp(-MAX_UTILITY_WEIGHT, MAX_UTILITY_WEIGHT);
            if !v.is_finite() {
                *v = o;
            }
            if *v != o {
                rep.weights_changed += 1;
                rep.max_abs_change = rep.max_abs_change.max((*v - o).abs());
            }
        }
    }
    let (base, rest) = all.split_at(base_len);
    let new = brain
        .clone()
        .with_new_weights(base.to_vec(), rest.to_vec())?;
    Ok((new, rep))
}

/// Read a training file and `brain_path` (text), train, and write the new
/// brain as text to `out_path`. Returns the report.
pub fn train_file(
    log_path: &Path,
    brain_path: &Path,
    out_path: &Path,
    opts: TrainOptions,
) -> Result<TrainReport> {
    let bytes = std::fs::read(log_path)
        .map_err(|e| CoreError::Replay(format!("training read {}: {e}", log_path.display())))?;
    let file = TrainFile::from_bytes(&bytes)?;
    let brain = Brain::load_path(brain_path)?;
    let (new, rep) = train(&brain, &file, opts)?;
    let text = new.to_text()?;
    std::fs::write(out_path, text)
        .map_err(|e| CoreError::Replay(format!("brain write {}: {e}", out_path.display())))?;
    Ok(rep)
}
