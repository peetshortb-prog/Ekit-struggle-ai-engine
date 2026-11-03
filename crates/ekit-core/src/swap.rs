//! Hot-swap of a role's brain and observation adapter (build-order step 4).
//!
//! [`BrainSlots`] owns two brain + adapter pairs from creation: the live pair
//! the game thinks with, and an inactive slot. A new pair is swapped in two
//! steps:
//!
//! 1. [`BrainSlots::stage`] (or `stage_text` / `stage_files`), called off the
//!    tick and off the daily pulse: parse and check the new files, check that
//!    they are compatible with the live pair, and replay the held-out rows
//!    given at creation through both pairs on the CPU. Only a pair that passes
//!    every check is kept in the inactive slot. Any failure returns an error,
//!    clears the inactive slot and leaves the live pair as it was.
//! 2. [`BrainSlots::flip`], called at the next pulse boundary: the staged pair
//!    becomes live. O(1), allocates nothing.
//!
//! **Compatible** means the game's own state stays valid across the flip:
//! the same `schema_version` and feature count (the spec), the same action
//! names in the same order (legal lists, last decisions and plans hold action
//! ids), the same goal names in the same order (a [`crate::LifeTable`] holds
//! goal ids, so goals, plans, progress and the last-8 memory carry over), the
//! same mode names in the same order (rows hold mode ids; transitions and
//! per-mode lines may change), the
//! same target-feature names (the game fills them by index), the same layer
//! shapes (a [`CpuThinker`] workspace is sized for them) and the same adapter
//! fields (the game's raw row layout). Weights, biases, goal definitions,
//! `switch_cost`, thresholds and the adapter's scale / bias / default may all
//! change.
//!
//! **The replay passes** when the new pair decides every held-out row (the
//! live pair must decide all of them at creation), no legal verb gets a
//! non-finite score ([`CpuThinker::nonfinite_rows`]: finite features whose
//! weighted sum overflows), and every decision is legal: `verb_id` indexes
//! the row's list, `legal_verbs[verb_id] == action_id`, and the score is
//! finite in `0..=1`. Changed decisions are
//! expected (that is the point of a new brain) and are counted in the report.

use crate::brain::{Brain, NO_ID};
use crate::error::{CoreError, Result};
use crate::thinker::{CpuThinker, Decision, NpcCandidates, ObservationAdapter, MAX_THINKER_BATCH};

/// What a successful [`BrainSlots::stage`] checked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StageReport {
    /// Held-out rows replayed through both pairs.
    pub replay_rows: u32,
    /// Rows whose verb or target differ between the live and the staged pair.
    pub changed_rows: u32,
    /// `brain_version` of the staged brain.
    pub brain_version: u32,
}

/// A replay row nobody decided keeps this (no real decision has
/// `action_id == NO_ID`).
const UNDECIDED: Decision = Decision {
    verb_id: NO_ID,
    action_id: NO_ID,
    target_id: NO_ID,
    waypoint_id: NO_ID,
    score: -1.0,
};

#[derive(Clone, Debug)]
struct Pair {
    brain: Brain,
    adapter: ObservationAdapter,
}

/// Two brain + adapter slots with a checked, boundary-only flip. See the
/// module docs.
#[derive(Debug)]
pub struct BrainSlots {
    pairs: [Pair; 2],
    live: usize,
    staged: bool,
    generation: u64,
    replay_raw: Vec<f32>,
    replay_stride: usize,
    replay_cands: Vec<NpcCandidates>,
    replay_thinker: CpuThinker,
    replay_live: Vec<Decision>,
    replay_new: Vec<Decision>,
}

impl BrainSlots {
    /// Create the two slots from the live pair and the held-out replay rows:
    /// `replay_raw` is `rows * row_stride` raw game fields (as the adapter
    /// reads them) and `replay` the rows' candidates (`rows = replay.len()`,
    /// `1..=MAX_THINKER_BATCH`). The live pair must decide every row (no
    /// failed row, no row without a legal verb, no non-finite score), or
    /// creation fails: a row the live pair does not decide checks nothing.
    pub fn new(
        brain: Brain,
        adapter: ObservationAdapter,
        replay_raw: &[f32],
        row_stride: usize,
        replay: &[NpcCandidates],
    ) -> Result<Self> {
        let rows = replay.len();
        if rows == 0 {
            return Err(CoreError::InvalidShape(
                "hot-swap needs at least one replay row",
            ));
        }
        if rows > MAX_THINKER_BATCH as usize {
            return Err(CoreError::CapacityExceeded(
                "more replay rows than MAX_THINKER_BATCH",
            ));
        }
        let want = rows
            .checked_mul(row_stride)
            .ok_or(CoreError::CapacityExceeded("replay size overflow"))?;
        if replay_raw.len() != want {
            return Err(CoreError::LengthMismatch {
                expected: want,
                got: replay_raw.len(),
            });
        }
        let replay_thinker = CpuThinker::new(&brain, rows as u32, 0)?;
        let mut slots = Self {
            pairs: [
                Pair {
                    brain: brain.clone(),
                    adapter: adapter.clone(),
                },
                Pair { brain, adapter },
            ],
            live: 0,
            staged: false,
            generation: 0,
            replay_raw: replay_raw.to_vec(),
            replay_stride: row_stride,
            replay_cands: replay.to_vec(),
            replay_thinker,
            replay_live: vec![UNDECIDED; rows],
            replay_new: vec![UNDECIDED; rows],
        };
        let rep = slots.replay(slots.live, true)?;
        if rep.rows_processed as usize != rows || slots.replay_thinker.nonfinite_rows() != 0 {
            return Err(CoreError::InvalidShape(
                "the live pair must decide every replay row (no failed or no-legal row, finite scores)",
            ));
        }
        Ok(slots)
    }

    /// The live brain. Valid until the next `stage*` call (a flip only
    /// changes which slot is live; staging overwrites the inactive one).
    pub fn live_brain(&self) -> &Brain {
        &self.pairs[self.live].brain
    }

    /// The live observation adapter (same lifetime as [`Self::live_brain`]).
    pub fn live_adapter(&self) -> &ObservationAdapter {
        &self.pairs[self.live].adapter
    }

    /// Index (`0` or `1`) of the live slot.
    pub fn live_slot(&self) -> usize {
        self.live
    }

    /// The brain and adapter in slot `i` (`0` or `1`): the live pair, or the
    /// inactive one (the staged pair after a successful stage).
    pub fn slot(&self, i: usize) -> Option<(&Brain, &ObservationAdapter)> {
        self.pairs.get(i).map(|p| (&p.brain, &p.adapter))
    }

    /// Whether a checked pair waits for the next [`Self::flip`].
    pub fn has_staged(&self) -> bool {
        self.staged
    }

    /// Number of flips so far.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Parse a brain and an adapter from text and [`Self::stage`] them.
    pub fn stage_text(&mut self, brain_text: &str, adapter_text: &str) -> Result<StageReport> {
        self.staged = false;
        let brain = Brain::from_text(brain_text)?;
        let adapter = ObservationAdapter::from_text(adapter_text, &brain)?;
        self.stage(brain, adapter)
    }

    /// Load a brain file and an adapter file and [`Self::stage`] them.
    pub fn stage_files(
        &mut self,
        brain_path: &std::path::Path,
        adapter_path: &std::path::Path,
    ) -> Result<StageReport> {
        self.staged = false;
        let brain = Brain::load_path(brain_path)?;
        let adapter = ObservationAdapter::load_path(adapter_path, &brain)?;
        self.stage(brain, adapter)
    }

    /// Check `brain` + `adapter` against the live pair, replay the held-out
    /// rows, and keep the pair in the inactive slot for the next
    /// [`Self::flip`]. Call it off the tick and off the pulse. On any error the
    /// inactive slot is cleared (a pair staged earlier is dropped too) and the
    /// live pair is untouched.
    pub fn stage(&mut self, brain: Brain, adapter: ObservationAdapter) -> Result<StageReport> {
        self.staged = false;
        compatible(&self.pairs[self.live], &brain, &adapter)?;
        let idle = 1 - self.live;
        self.pairs[idle] = Pair { brain, adapter };
        // Live first: its decisions are what the new pair is compared with.
        self.replay(self.live, true)?;
        self.replay(idle, false)?;
        if self.replay_thinker.nonfinite_rows() != 0 {
            return Err(CoreError::InvalidBrain(
                "replay: the new pair gives non-finite scores (a weighted sum overflows)",
            ));
        }
        let mut changed = 0u32;
        for (r, (new, old)) in self.replay_new.iter().zip(&self.replay_live).enumerate() {
            let c = &self.replay_cands[r];
            if new.action_id == NO_ID {
                if old.action_id != NO_ID {
                    return Err(CoreError::InvalidBrain(
                        "replay: the new pair leaves a row undecided that the live pair decides",
                    ));
                }
                continue;
            }
            let lc = c.legal_count as usize;
            let legal = (new.verb_id as usize) < lc.min(c.legal_verbs.len())
                && c.legal_verbs[new.verb_id as usize] == new.action_id
                && new.score.is_finite()
                && (0.0..=1.0).contains(&new.score);
            if !legal {
                return Err(CoreError::InvalidBrain(
                    "replay: the new pair returned an illegal verb or a non-finite score",
                ));
            }
            if new.action_id != old.action_id || new.target_id != old.target_id {
                changed += 1;
            }
        }
        self.staged = true;
        Ok(StageReport {
            replay_rows: self.replay_cands.len() as u32,
            changed_rows: changed,
            brain_version: self.pairs[idle].brain.brain_version(),
        })
    }

    /// Drop a staged pair without flipping.
    pub fn discard_staged(&mut self) {
        self.staged = false;
    }

    /// At a pulse boundary: make the staged pair live. Returns whether it
    /// flipped (`false` when nothing is staged). O(1); allocates nothing; a
    /// [`crate::LifeTable`] and every decision the game holds stay valid.
    pub fn flip(&mut self) -> bool {
        if !self.staged {
            return false;
        }
        self.live = 1 - self.live;
        self.staged = false;
        self.generation += 1;
        true
    }

    /// Run the replay rows through slot `slot` into `replay_live` or
    /// `replay_new`.
    fn replay(&mut self, slot: usize, into_live: bool) -> Result<crate::thinker::ThinkReport> {
        let out = if into_live {
            &mut self.replay_live
        } else {
            &mut self.replay_new
        };
        out.fill(UNDECIDED);
        let pair = &self.pairs[slot];
        self.replay_thinker.think_batch(
            &pair.brain,
            0,
            Some(&pair.adapter),
            &self.replay_raw,
            self.replay_stride,
            &self.replay_cands,
            out,
            self.replay_cands.len() as u32,
        )
    }
}

/// The checks that keep the game's state valid across a flip.
fn compatible(live: &Pair, brain: &Brain, adapter: &ObservationAdapter) -> Result<()> {
    let lb = &live.brain;
    if brain.schema_version() != lb.schema_version() {
        return Err(CoreError::ShapeMismatch(
            "schema_version differs from the live brain",
        ));
    }
    if brain.feature_count() != lb.feature_count() {
        return Err(CoreError::ShapeMismatch(
            "feature count differs from the live brain",
        ));
    }
    if brain.action_names() != lb.action_names() {
        return Err(CoreError::ShapeMismatch(
            "actions differ from the live brain (names and order must match: games hold action ids)",
        ));
    }
    if brain.style_names() != lb.style_names() {
        return Err(CoreError::ShapeMismatch(
            "styles differ from the live brain (names and order must match: rows hold style ids)",
        ));
    }
    if brain.mode_names() != lb.mode_names() {
        return Err(CoreError::ShapeMismatch(
            "modes differ from the live brain (names and order must match: rows hold mode ids)",
        ));
    }
    let goal_names = |b: &Brain| b.goals().iter().map(|g| g.name.clone()).collect::<Vec<_>>();
    if goal_names(brain) != goal_names(lb) {
        return Err(CoreError::ShapeMismatch(
            "goals differ from the live brain (names and order must match: residents hold goal ids)",
        ));
    }
    if brain.target_feature_names() != lb.target_feature_names() {
        return Err(CoreError::ShapeMismatch(
            "target_features differ from the live brain",
        ));
    }
    // Layer 0 is keyed by the game's feature count: a brain may gain or lose
    // response curves across a swap (the thinker's rows are sized for that).
    let shapes = |b: &Brain| {
        (0..b.num_layers())
            .map(|l| {
                let (i, o) = b.layer_shape(l).unwrap_or((0, 0));
                if l == 0 {
                    (b.feature_count(), o)
                } else {
                    (i, o)
                }
            })
            .collect::<Vec<_>>()
    };
    if shapes(brain) != shapes(lb) {
        return Err(CoreError::ShapeMismatch(
            "layer shapes differ from the live brain",
        ));
    }
    if adapter.schema_version() != live.adapter.schema_version()
        || adapter.field_names() != live.adapter.field_names()
    {
        return Err(CoreError::ShapeMismatch(
            "adapter fields or schema_version differ from the live adapter (the game's row layout)",
        ));
    }
    Ok(())
}
