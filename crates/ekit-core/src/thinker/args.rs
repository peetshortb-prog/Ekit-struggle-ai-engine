//! One think call taking an args struct ([`CpuThinker::think`]): the
//! inputs every decision call shares, plus the optional ones of the 1.0 API
//! (candidate scoring, action outcomes, fixed-point inputs, the per-row
//! "why" snapshot). Each optional input is off when not given, and off it
//! decides exactly as before, bit for bit.

use super::{CpuThinker, Decision, NpcCandidates, ObservationAdapter, ThinkReport};
use crate::brain::{Brain, MAX_SIDE_TARGET_FEATURES, MAX_TARGETS, MAX_TARGET_FEATURES};
use crate::coord::{SharedTokenBoard, SquadRow};
use crate::error::{CoreError, Result};
use crate::life::LifeTable;
use crate::routine::{OrderBoard, RoutineRow};

use super::why::Why;

/// No outcome reported (the default): the row decides as it always did.
pub const OUTCOME_NONE: u32 = 0;
/// The NPC's current action (`last_verb_id`) is still running. Decides as
/// [`OUTCOME_NONE`].
pub const OUTCOME_RUNNING: u32 = 1;
/// The current action finished and did what it was for. It has ended this
/// pulse: no `min_commit` holds it, no verb pays `switch_cost` for leaving
/// it and it gets no `keep_bonus`; its `cooldown` starts now.
pub const OUTCOME_SUCCEEDED: u32 = 2;
/// The current action failed. As [`OUTCOME_SUCCEEDED`], and the failed verb
/// is not legal for this one pulse unless it is the only legal verb (not
/// under interrupt). The next pulse it is legal again: give the verb a
/// `cooldown` so a failing action is not retried every other pulse.
pub const OUTCOME_FAILED: u32 = 3;

/// [`ThinkReport::think_options`]: the call scored candidate runs.
pub const THINK_OPTION_CANDIDATES: u32 = 1;
/// [`ThinkReport::think_options`]: the call was given action outcomes.
pub const THINK_OPTION_OUTCOMES: u32 = 2;
/// [`ThinkReport::think_options`]: the call read fixed-point rows.
pub const THINK_OPTION_FIXED_POINT: u32 = 4;
/// [`ThinkReport::think_options`]: the call coordinated a squad
/// ([`ThinkArgs::squad`]: roles, tokens, target hysteresis).
pub const THINK_OPTION_SQUAD: u32 = 8;
/// [`ThinkReport::think_options`]: the call ran routines
/// ([`ThinkArgs::routine`]: needs, schedule, orders).
pub const THINK_OPTION_ROUTINE: u32 = 16;
/// [`ThinkReport::think_options`]: the call provided side-array target
/// features `5..=16` ([`ThinkArgs::target_features_extra`]).
pub const THINK_OPTION_TARGET_SIDE: u32 = 32;

/// Side-array inputs for target features `5..=16` (`index = k - 4`, `0..count`;
/// max [`MAX_SIDE_TARGET_FEATURES`] = 12).
///
/// Features `0..4` stay in [`NpcCandidates::target_features`] and
/// [`Candidate::features`]. Passed via [`ThinkArgs::with_extra_target_features`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExtraTargetFeatures<'a> {
    /// Extra target features per target (`0..=MAX_SIDE_TARGET_FEATURES`).
    pub count: usize,
    /// Empty, or `batch_rows * MAX_TARGETS * count` floats:
    /// `row_features[(r * 32 + t) * count + j]`.
    pub row_features: &'a [f32],
    /// Empty, or `candidate_list.len() * count` floats:
    /// `cand_features[cand_idx * count + j]`.
    pub cand_features: &'a [f32],
}

impl<'a> ExtraTargetFeatures<'a> {
    /// Validate side-array counts and slice shapes against `brain`, `rows`,
    /// and `candidates`.
    pub(crate) fn validate(
        extra: Option<Self>,
        brain: &Brain,
        rows: usize,
        candidates: Option<&CandidateSet<'_>>,
    ) -> Result<()> {
        let need_extra = brain
            .target_feature_names()
            .len()
            .saturating_sub(MAX_TARGET_FEATURES);
        let Some(ex) = extra else {
            if need_extra > 0 {
                return Err(CoreError::InvalidShape(
                    "brain declares more than 4 target features: pass ExtraTargetFeatures",
                ));
            }
            return Ok(());
        };
        if ex.count > MAX_SIDE_TARGET_FEATURES {
            return Err(CoreError::InvalidShape(
                "extra target_features count exceeds MAX_SIDE_TARGET_FEATURES (12)",
            ));
        }
        if ex.count == 0 {
            if !ex.row_features.is_empty() || !ex.cand_features.is_empty() {
                return Err(CoreError::InvalidShape(
                    "extra target_features count is 0 with non-empty feature slices",
                ));
            }
            if need_extra > 0 {
                return Err(CoreError::InvalidShape(
                    "extra target_features count is smaller than the brain needs",
                ));
            }
            return Ok(());
        }
        if ex.count < need_extra {
            return Err(CoreError::InvalidShape(
                "extra target_features count is smaller than the brain needs",
            ));
        }
        if ex.row_features.is_empty() && ex.cand_features.is_empty() && rows > 0 {
            let need_cand = candidates.is_some_and(|c| !c.list.is_empty());
            if candidates.is_none() || need_cand {
                return Err(CoreError::InvalidShape(
                    "extra target_features has count > 0 but both row_features and cand_features are empty",
                ));
            }
        }
        if !ex.row_features.is_empty() {
            let expected = rows
                .checked_mul(MAX_TARGETS)
                .and_then(|n| n.checked_mul(ex.count))
                .ok_or(CoreError::CapacityExceeded(
                    "extra row_features length overflow",
                ))?;
            if ex.row_features.len() != expected {
                return Err(CoreError::LengthMismatch {
                    expected,
                    got: ex.row_features.len(),
                });
            }
        } else if candidates.is_none() && need_extra > 0 && rows > 0 {
            return Err(CoreError::InvalidShape(
                "extra row_features required when brain has > 4 target features without candidates",
            ));
        }
        if !ex.cand_features.is_empty() {
            let Some(cs) = candidates else {
                return Err(CoreError::InvalidShape(
                    "extra cand_features provided without CandidateSet",
                ));
            };
            let expected =
                cs.list
                    .len()
                    .checked_mul(ex.count)
                    .ok_or(CoreError::CapacityExceeded(
                        "extra cand_features length overflow",
                    ))?;
            if ex.cand_features.len() != expected {
                return Err(CoreError::LengthMismatch {
                    expected,
                    got: ex.cand_features.len(),
                });
            }
        } else if let Some(cs) = candidates {
            if need_extra > 0 && !cs.list.is_empty() {
                return Err(CoreError::InvalidShape(
                    "extra cand_features required when brain has > 4 target features with candidate_list",
                ));
            }
        }
        Ok(())
    }

    /// Slice `row_features` to rows `lo..hi` while keeping `cand_features` unsliced.
    pub(crate) fn slice_range(self, lo: usize, hi: usize) -> Self {
        if self.count == 0 {
            return self;
        }
        let stride = MAX_TARGETS * self.count;
        let row_features = if self.row_features.is_empty() {
            &[]
        } else {
            &self.row_features[lo * stride..hi * stride]
        };
        Self {
            count: self.count,
            row_features,
            cand_features: self.cand_features,
        }
    }

    #[inline]
    pub(crate) fn row_val(self, row: usize, slot: usize, k: usize) -> f32 {
        let j = k - MAX_TARGET_FEATURES;
        if j >= self.count || self.row_features.is_empty() {
            return 0.0;
        }
        self.row_features[(row * MAX_TARGETS + slot) * self.count + j]
    }

    #[inline]
    pub(crate) fn cand_val(self, cand_idx: usize, k: usize) -> f32 {
        let j = k - MAX_TARGET_FEATURES;
        if j >= self.count || self.cand_features.is_empty() {
            return 0.0;
        }
        self.cand_features[cand_idx * self.count + j]
    }
}

/// A squad call's state: one [`SquadRow`] per row and the cross-brain token
/// ledger, if shared.
type SquadIo<'a> = (&'a mut [SquadRow], Option<&'a mut SharedTokenBoard>);
/// A routine call's state: one [`RoutineRow`] per row, the order board (or
/// none) and the pulse.
type RoutineArgs<'a> = (&'a mut [RoutineRow], Option<&'a mut OrderBoard>, u64);

/// Most candidates one row's run may hold.
pub const MAX_RUN_CANDIDATES: u32 = 1024;

/// One game-supplied candidate (a point, a cover spot, an entity) a row's
/// verbs are scored against with the terms of a target slot of
/// [`NpcCandidates`], but in a list of any length and without the squad
/// target hysteresis. Ties go to the first candidate in run order: build
/// runs in a deterministic order (by a stable id).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Candidate {
    /// The game's id for it; a decision that picks it returns it as
    /// `target_id`.
    pub id: u32,
    /// The brain action id this candidate is for, or [`crate::NO_ID`]: every
    /// verb of the row may pick it.
    pub action_id: u32,
    /// The game's own affinity for it (as `target_scores`).
    pub score: f32,
    /// Its features, in the brain's `target_features` order: the brain's
    /// `target` lines (and their curves) score it.
    pub features: [f32; MAX_TARGET_FEATURES],
    /// The token slot it claims in a squad call's `per_target` token pools,
    /// or 0 (none: the candidate's `id` is the claim). Rows whose chosen
    /// candidates carry the same slot compete for one pool's `max` holders
    /// there, whatever their ids, so a cover spot, a breach point or a
    /// casualty reached through several candidates (an enemy seen from two
    /// angles, two doors of one room) goes to exactly one row with `max 1`.
    /// Read only by squad calls ([`ThinkArgs::squad`]); any other call refuses
    /// a non-zero slot, as it refused the reserved word this field replaces
    /// (same place in the struct, same `#[repr(C)]` layout).
    pub token_slot_id: u32,
}

impl Candidate {
    /// The key this candidate claims in a `per_target` token pool: its
    /// [`Self::token_slot_id`] when set, else its `id`.
    #[inline]
    pub fn token_key(&self) -> u32 {
        if self.token_slot_id != 0 {
            self.token_slot_id
        } else {
            self.id
        }
    }
}

/// One row's candidates: `list[first..first + count]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct CandidateRun {
    /// Index of the row's first candidate in the list.
    pub first: u32,
    /// Number of candidates (`0..=MAX_RUN_CANDIDATES`).
    pub count: u32,
}

/// The candidates of a call: one run per row into one flat list.
#[derive(Clone, Copy, Debug)]
pub struct CandidateSet<'a> {
    /// One per row.
    pub runs: &'a [CandidateRun],
    /// Every row's candidates.
    pub list: &'a [Candidate],
}

impl<'a> CandidateSet<'a> {
    /// Row `r`'s candidates (empty for a run that does not fit; [`Self::check`]
    /// refuses those before a call decides anything).
    pub(crate) fn row(&self, r: usize) -> &'a [Candidate] {
        let Some(run) = self.runs.get(r) else {
            return &[];
        };
        let lo = run.first as usize;
        self.list
            .get(lo..lo.saturating_add(run.count as usize))
            .unwrap_or(&[])
    }

    /// Every run inside the list and at most [`MAX_RUN_CANDIDATES`] long; a
    /// candidate's token slot set only when the call has a squad (`squad`).
    pub(crate) fn check(&self, rows: usize, squad: bool) -> Result<()> {
        if self.runs.len() != rows {
            return Err(CoreError::LengthMismatch {
                expected: rows,
                got: self.runs.len(),
            });
        }
        for run in self.runs {
            if run.count > MAX_RUN_CANDIDATES {
                return Err(CoreError::CapacityExceeded(
                    "a candidate run is longer than MAX_RUN_CANDIDATES",
                ));
            }
            let end = u64::from(run.first) + u64::from(run.count);
            if end > self.list.len() as u64 {
                return Err(CoreError::InvalidShape(
                    "a candidate run goes past the end of the candidate list",
                ));
            }
        }
        if !squad && self.list.iter().any(|c| c.token_slot_id != 0) {
            return Err(CoreError::InvalidShape(
                "a candidate's reserved word is set",
            ));
        }
        Ok(())
    }
}

/// The observation rows of a call, as floats (the default) or fixed point.
///
/// Fixed-point values are converted to the engine's `f32` the same way on
/// every machine: the integer is rounded to the nearest `f32` (ties to
/// even, IEEE 754 `convertFromInt`), then multiplied by `2^-16`, which is
/// exact. So a value converts exactly when its raw integer's magnitude is
/// at most `2^24` (|value| <= 256), and otherwise rounds to the nearest
/// `f32` (24 significant bits). A converted value is always finite.
#[derive(Clone, Copy, Debug)]
pub enum Inputs<'a> {
    /// `f32` rows.
    F32(&'a [f32]),
    /// Q16.16 rows: `value = raw / 65536`.
    Q16_16(&'a [i32]),
    /// Raw Q48.16 rows (Photon Quantum's `FP.RawValue`): `value = raw / 65536`.
    Q48_16(&'a [i64]),
}

impl<'a> From<&'a [f32]> for Inputs<'a> {
    fn from(x: &'a [f32]) -> Self {
        Inputs::F32(x)
    }
}

impl<'a> From<&'a Vec<f32>> for Inputs<'a> {
    fn from(x: &'a Vec<f32>) -> Self {
        Inputs::F32(x)
    }
}

impl<'a, const N: usize> From<&'a [f32; N]> for Inputs<'a> {
    fn from(x: &'a [f32; N]) -> Self {
        Inputs::F32(x)
    }
}

/// `2^-16`, exact in `f32`.
const Q16_SCALE: f32 = 1.0 / 65536.0;

/// A Q16.16 value as the engine's `f32` (see [`Inputs`]).
#[inline]
pub fn q16_16_to_f32(raw: i32) -> f32 {
    raw as f32 * Q16_SCALE
}

/// A raw Q48.16 value as the engine's `f32` (see [`Inputs`]).
#[inline]
pub fn q48_16_to_f32(raw: i64) -> f32 {
    raw as f32 * Q16_SCALE
}

impl<'a> Inputs<'a> {
    /// Number of values.
    pub fn len(&self) -> usize {
        match self {
            Inputs::F32(x) => x.len(),
            Inputs::Q16_16(x) => x.len(),
            Inputs::Q48_16(x) => x.len(),
        }
    }

    /// Whether there are no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Values `lo..hi`, clamped to the buffer.
    pub(crate) fn slice(self, lo: usize, hi: usize) -> Self {
        fn cut<T>(x: &[T], lo: usize, hi: usize) -> &[T] {
            let hi = hi.min(x.len());
            &x[lo.min(hi)..hi]
        }
        match self {
            Inputs::F32(x) => Inputs::F32(cut(x, lo, hi)),
            Inputs::Q16_16(x) => Inputs::Q16_16(cut(x, lo, hi)),
            Inputs::Q48_16(x) => Inputs::Q48_16(cut(x, lo, hi)),
        }
    }

    /// Row `r` (`w` values wide) as floats: borrowed for `f32` rows,
    /// converted into `scratch` for fixed point. `None` when the buffer is
    /// short (or `scratch` is: the call checked it is not).
    pub(crate) fn row<'s>(&self, r: usize, w: usize, scratch: &'s mut [f32]) -> Option<&'s [f32]>
    where
        'a: 's,
    {
        let range = r * w..(r + 1) * w;
        match *self {
            Inputs::F32(x) => x.get(range),
            Inputs::Q16_16(x) => {
                let src = x.get(range)?;
                let dst = scratch.get_mut(..w)?;
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = q16_16_to_f32(s);
                }
                Some(dst)
            }
            Inputs::Q48_16(x) => {
                let src = x.get(range)?;
                let dst = scratch.get_mut(..w)?;
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d = q48_16_to_f32(s);
                }
                Some(dst)
            }
        }
    }
}

/// Everything one [`CpuThinker::think`] call reads. Build it with
/// [`ThinkArgs::new`] and the setters; every optional input starts off.
#[derive(Debug)]
pub struct ThinkArgs<'a> {
    /// The game's world version, echoed in [`ThinkReport::state_version`].
    pub state_version: u64,
    /// The adapter the rows go through, or `None` for feature rows.
    pub adapter: Option<&'a ObservationAdapter>,
    /// The observation rows: `row_stride` raw fields per row with an
    /// adapter, `feature_count` features without.
    pub inputs: Inputs<'a>,
    /// Raw fields per row with an adapter (its field count); ignored
    /// without one.
    pub row_stride: usize,
    /// One row per NPC: legal verbs, targets, waypoints, clocks.
    pub npcs: &'a [NpcCandidates],
    /// The life table, each row's resident in it and the pulse (the
    /// `think_batch_life` path), or `None`.
    pub life: Option<(&'a mut LifeTable, &'a [u32], u64)>,
    /// Candidate scoring, or `None`. With it, each row's verbs are scored
    /// against its run of candidates instead of its target slots.
    pub candidates: Option<CandidateSet<'a>>,
    /// Per row, the outcome of its current action (`OUTCOME_*`), or `None`.
    pub outcomes: Option<&'a [u32]>,
    /// Squad coordination ([`Self::squad`]), or `None`.
    pub squad: Option<SquadIo<'a>>,
    /// Routines ([`Self::routine`]), or `None`.
    pub routine: Option<RoutineArgs<'a>>,
    /// The determinism checks ([`Self::checked`]); off unless set.
    pub checked: bool,
    /// Accept this call's tick whatever the last one was
    /// ([`Self::reset_tick`]); off unless set.
    pub reset_tick: bool,
    /// Measure the call's time ([`Self::timed`]); off unless set.
    pub timed: bool,
    /// Refuse the call on a bad row ([`Self::strict`]); off unless set.
    pub strict: bool,
    /// Side-array inputs for target features `5..=16`
    /// ([`Self::with_extra_target_features`]), or `None`.
    pub target_features_extra: Option<ExtraTargetFeatures<'a>>,
}

impl<'a> ThinkArgs<'a> {
    /// A plain call: these rows and inputs (`f32` or fixed point), no
    /// adapter, state version 0, every option off.
    pub fn new(npcs: &'a [NpcCandidates], inputs: impl Into<Inputs<'a>>) -> Self {
        Self {
            state_version: 0,
            adapter: None,
            inputs: inputs.into(),
            row_stride: 0,
            npcs,
            life: None,
            candidates: None,
            outcomes: None,
            squad: None,
            routine: None,
            checked: false,
            reset_tick: false,
            timed: false,
            strict: false,
            target_features_extra: None,
        }
    }

    /// Read the clock for the report's `measured_cpu_ns` (off by default:
    /// the decision path reads no clock; the deprecated C calls, which
    /// promised a self-timed report, turn it on). Decisions are the same
    /// either way.
    pub fn timed(mut self, on: bool) -> Self {
        self.timed = on;
        self
    }

    /// Turn the determinism checks on or off (off by default here; the C
    /// API's `ekt_think` turns them on). A checked call refuses, before it
    /// decides anything:
    ///
    /// * rows whose `npc_id`s are not strictly increasing (a repeated or
    ///   out-of-order NPC): [`CoreError::NpcOrder`]
    ///   ([`CpuThinker::think_range`]: its own rows and the row before
    ///   them);
    /// * a tick that does not advance on this thinker: the call's tick is
    ///   its life pulse with a life table, else its `state_version`, and
    ///   must be greater than the last checked call's
    ///   ([`CpuThinker::think_range`]: at least equal, so one tick's ranges
    ///   may share a thinker; a batch repeated through range calls is
    ///   therefore not detected): [`CoreError::TickNotAdvancing`].
    ///
    /// The first checked call on a thinker (or after
    /// [`CpuThinker::reset_tick`], or with [`Self::reset_tick`]) may have
    /// any tick.
    pub fn checked(mut self, on: bool) -> Self {
        self.checked = on;
        self
    }

    /// With [`Self::checked`]: accept this call's tick whatever the
    /// thinker's last tick was, and make it the last tick (when the call
    /// succeeds). For the first call after the game went back on purpose (a
    /// loaded save, a new match), never for every call: that would turn the
    /// tick check off. The `npc_id` order check still runs. Does nothing on
    /// an unchecked call, and changes no decision.
    pub fn reset_tick(mut self, on: bool) -> Self {
        self.reset_tick = on;
        self
    }

    /// Refuse the whole call (a range call: its range) before anything is
    /// decided when a row would fail or names a legal verb outside the
    /// brain ([`crate::thinker::RowStatus::is_bad`]: codes 1 to 6; a row with no legal verb
    /// is not bad): [`CoreError::BadRow`] names the first such row and its
    /// `npc_id`. Decisions, the life table and the thinker's last tick are
    /// left as they were; [`CpuThinker::row_status`] holds every row's
    /// status. Changes no decision of a call it lets through, and is not
    /// recorded. [`CpuThinker::set_strict`] does the same for every call
    /// of a thinker, with [`CoreError::InvalidRow`].
    pub fn strict(mut self, on: bool) -> Self {
        self.strict = on;
        self
    }

    /// The call's tick: the life pulse, else the state version.
    fn tick(&self) -> u64 {
        match &self.life {
            Some((_, _, pulse)) => *pulse,
            None => self.state_version,
        }
    }

    /// The game's world version for this call.
    pub fn state_version(mut self, v: u64) -> Self {
        self.state_version = v;
        self
    }

    /// Adapt every row (`row_stride` raw fields) through `adapter`.
    pub fn adapter(mut self, adapter: &'a ObservationAdapter, row_stride: usize) -> Self {
        self.adapter = Some(adapter);
        self.row_stride = row_stride;
        self
    }

    /// The adapter (or none) and row stride, as the older calls take them.
    pub fn maybe_adapter(
        mut self,
        adapter: Option<&'a ObservationAdapter>,
        row_stride: usize,
    ) -> Self {
        self.adapter = adapter;
        self.row_stride = row_stride;
        self
    }

    /// Long-term life: `residents[r]` is row `r`'s index in `table`.
    pub fn life(mut self, table: &'a mut LifeTable, residents: &'a [u32], pulse: u64) -> Self {
        self.life = Some((table, residents, pulse));
        self
    }

    /// Score each row's verbs against its run of `list`.
    pub fn candidates(mut self, runs: &'a [CandidateRun], list: &'a [Candidate]) -> Self {
        self.candidates = Some(CandidateSet { runs, list });
        self
    }

    /// Each row's action outcome (`OUTCOME_*`).
    pub fn outcomes(mut self, outcomes: &'a [u32]) -> Self {
        self.outcomes = Some(outcomes);
        self
    }

    /// Coordinate the rows as a squad (brain format 16, see [`crate::coord`]),
    /// as [`CpuThinker::think_squad`] does (and, with `board`,
    /// [`CpuThinker::think_squad_shared`]), in the same call as every other
    /// input: `rows` holds one [`SquadRow`] per row and is updated in place
    /// (roles, tokens, targets and their ages); `board` shares token claims
    /// with the other role brains of this pulse.
    ///
    /// With [`Self::candidates`], `per_target` token pools claim per
    /// candidate: a row's claim is its chosen candidate's
    /// [`Candidate::token_key`] (its `token_slot_id`, else its `id`); a row
    /// turned away from a full claim moves to its verb's next-best candidate
    /// whose claim has room (counting `board`'s claims), else loses that verb
    /// and picks again. A row keeping its last decision keeps its claim on
    /// that decision's `target_id`. Without candidates the pools claim per
    /// target slot, exactly as `think_squad`.
    pub fn squad(
        mut self,
        rows: &'a mut [SquadRow],
        board: Option<&'a mut SharedTokenBoard>,
    ) -> Self {
        self.squad = Some((rows, board));
        self
    }

    /// Run routines (brain format 17, see [`crate::routine`]) as
    /// [`CpuThinker::think_batch_routine`] does, in the same call as every
    /// other input: `rows` holds one [`RoutineRow`] per row (updated in
    /// place), `board` is the groups' order channel (`None`: no orders read
    /// or posted) and `pulse` the game's pulse (order expiry).
    pub fn routine(
        mut self,
        rows: &'a mut [RoutineRow],
        board: Option<&'a mut OrderBoard>,
        pulse: u64,
    ) -> Self {
        self.routine = Some((rows, board, pulse));
        self
    }

    /// Provide side-array inputs for target features `5..=16`
    /// (`index = k - 4`, `0..count`).
    pub fn with_extra_target_features(mut self, extra: ExtraTargetFeatures<'a>) -> Self {
        self.target_features_extra = Some(extra);
        self
    }

    /// The `THINK_OPTION_*` bits of the options set.
    fn options(&self) -> u32 {
        let mut o = 0;
        if self.candidates.is_some() {
            o |= THINK_OPTION_CANDIDATES;
        }
        if self.outcomes.is_some() {
            o |= THINK_OPTION_OUTCOMES;
        }
        if !matches!(self.inputs, Inputs::F32(_)) {
            o |= THINK_OPTION_FIXED_POINT;
        }
        if self.squad.is_some() {
            o |= THINK_OPTION_SQUAD;
        }
        if self.routine.is_some() {
            o |= THINK_OPTION_ROUTINE;
        }
        if self.target_features_extra.is_some_and(|e| e.count > 0) {
            o |= THINK_OPTION_TARGET_SIDE;
        }
        o
    }

    /// Whether only the inputs of the older calls are used (so the call
    /// may run on the thinker's worker threads).
    fn plain(&self) -> bool {
        matches!(self.inputs, Inputs::F32(_))
            && self.life.is_none()
            && self.candidates.is_none()
            && self.outcomes.is_none()
            && self.squad.is_none()
            && self.routine.is_none()
            && self.target_features_extra.is_none_or(|e| {
                e.count == 0 && e.row_features.is_empty() && e.cand_features.is_empty()
            })
    }
}

/// Where one [`CpuThinker::think`] call writes.
#[derive(Debug)]
pub struct ThinkOut<'a> {
    /// One per row, in/out: each NPC's last decision on entry; a row that
    /// fails (or has no legal verb) keeps it.
    pub decisions: &'a mut [Decision],
    /// Per row, the index of the chosen candidate in its run, or
    /// [`crate::NO_ID`] (no candidate, a kept decision, or no candidate
    /// scoring in the call). `None`: not wanted.
    pub candidate: Option<&'a mut [u32]>,
    /// Per row, why it decided what it did. `None`: not wanted.
    pub why: Option<&'a mut [Why]>,
}

impl<'a> ThinkOut<'a> {
    /// Decisions only.
    pub fn new(decisions: &'a mut [Decision]) -> Self {
        Self {
            decisions,
            candidate: None,
            why: None,
        }
    }

    /// Also write each row's chosen candidate index.
    pub fn candidate(mut self, out: &'a mut [u32]) -> Self {
        self.candidate = Some(out);
        self
    }

    /// Also write each row's why snapshot.
    pub fn why(mut self, out: &'a mut [Why]) -> Self {
        self.why = Some(out);
        self
    }
}

/// The optional parts of a call, as `think_impl` takes them.
#[derive(Default)]
pub(crate) struct Extras<'a> {
    pub candidates: Option<CandidateSet<'a>>,
    pub outcomes: Option<&'a [u32]>,
    pub out_candidate: Option<&'a mut [u32]>,
    pub why: Option<&'a mut [Why]>,
    pub shared_board: Option<&'a mut crate::coord::SharedTokenBoard>,
    pub target_features_extra: Option<ExtraTargetFeatures<'a>>,
}

/// `npcs` sorted by strictly increasing `npc_id`; `first` is the batch
/// row of `npcs[0]` (for the error's row).
fn check_order(npcs: &[NpcCandidates], first: usize) -> Result<()> {
    for (r, w) in npcs.windows(2).enumerate() {
        if w[1].npc_id <= w[0].npc_id {
            return Err(CoreError::NpcOrder {
                row: (first + r + 1) as u32,
                npc_id: w[1].npc_id,
            });
        }
    }
    Ok(())
}

impl CpuThinker {
    /// The tick of the last checked call ([`ThinkArgs::checked`]), `None`
    /// before the first.
    pub fn last_tick(&self) -> Option<u64> {
        self.last_tick
    }

    /// Forget the last checked tick (a new match, a load): the next checked
    /// call may have any tick.
    pub fn reset_tick(&mut self) {
        self.last_tick = None;
    }

    /// Set the last checked tick (a restored snapshot).
    pub(crate) fn set_last_tick(&mut self, t: Option<u64>) {
        self.last_tick = t;
    }

    /// The tick checks of a checked call; `equal_ok` for a range.
    fn check_tick(&self, tick: u64, equal_ok: bool) -> Result<()> {
        match self.last_tick {
            Some(last) if tick < last || (tick == last && !equal_ok) => {
                Err(CoreError::TickNotAdvancing { last, tick })
            }
            _ => Ok(()),
        }
    }

    /// Decide every row of `args` (one call for every decision path:
    /// plain, life, candidate scoring, outcomes, fixed-point rows, why).
    ///
    /// With only the plain inputs (`f32` rows, no life, no option) a thinker
    /// with worker threads splits the batch as [`Self::think_batch`] does
    /// (the report says `used_threads = 1`); any other call runs on the
    /// caller's thread (split it yourself with [`Self::think_range`]). The
    /// report's `think_options` lists the options used that change
    /// decisions (record such a call with
    /// [`crate::ReplayLog::record_think`]). Allocates
    /// nothing and reads no clock unless [`ThinkArgs::timed`] (else the
    /// report's `measured_cpu_ns` is 0). With [`ThinkArgs::checked`] it
    /// first runs the determinism checks.
    pub fn think(
        &mut self,
        brain: &Brain,
        args: ThinkArgs<'_>,
        out: ThinkOut<'_>,
    ) -> Result<ThinkReport> {
        let checked = self.check_call(&args)?;
        self.call_first_row = 0;
        self.think_body(brain, args, out, checked)
    }

    /// [`Self::think`]'s determinism checks: the checked call's tick, or
    /// `None` for an unchecked call. Its own function so that its locals
    /// are off the stack while the thinker decides.
    fn check_call(&self, args: &ThinkArgs<'_>) -> Result<Option<u64>> {
        let checked = args.checked.then(|| args.tick());
        if let Some(tick) = checked {
            check_order(args.npcs, 0)?;
            if !args.reset_tick {
                self.check_tick(tick, false)?;
            }
        }
        Ok(checked)
    }

    /// [`Self::think`] after its checks; `tick` is a checked call's, set
    /// as the thinker's last tick when the call succeeds. The caller sets
    /// `call_first_row` (a range call's first batch row, else 0).
    fn think_body(
        &mut self,
        brain: &Brain,
        args: ThinkArgs<'_>,
        out: ThinkOut<'_>,
        tick: Option<u64>,
    ) -> Result<ThinkReport> {
        self.no_clock = !args.timed;
        // A strict call turns the thinker's strict mode on for itself only.
        // Kept in fields: in an unoptimised build a local of this function
        // stays on the stack for the whole think call.
        self.call_strict = args.strict;
        self.thinker_strict = self.strict;
        self.strict |= args.strict;
        let r = self.think_unclocked(brain, args, out);
        self.strict = self.thinker_strict;
        self.call_strict = false;
        self.no_clock = false;
        if let (Ok(_), Some(t)) = (&r, tick) {
            self.last_tick = Some(t);
        }
        r
    }

    fn think_unclocked(
        &mut self,
        brain: &Brain,
        args: ThinkArgs<'_>,
        out: ThinkOut<'_>,
    ) -> Result<ThinkReport> {
        // IEEE-default float modes for the whole call (see fpenv).
        let _fp = crate::fpenv::FpGuard::new();
        let batch_rows = u32::try_from(args.npcs.len()).map_err(|_| {
            CoreError::CapacityExceeded("batch_rows exceeds the thinker's max_batch")
        })?;
        if args.plain()
            && out.candidate.is_none()
            && out.why.is_none()
            && brain.target_feature_names().len() <= MAX_TARGET_FEATURES
        {
            let Inputs::F32(raw) = args.inputs else {
                unreachable!("plain() checked the inputs are f32");
            };
            return self.think_plain(
                brain,
                args.state_version,
                args.adapter,
                raw,
                args.row_stride,
                args.npcs,
                out.decisions,
                batch_rows,
            );
        }
        self.think_options(brain, args, out, batch_rows)
    }

    /// [`Self::think_unclocked`] for a call with options (the caller holds
    /// the float-mode guard). Its own function so that the plain path's
    /// stack does not carry this one's locals (unoptimized builds give
    /// every temporary its own slot).
    fn think_options(
        &mut self,
        brain: &Brain,
        args: ThinkArgs<'_>,
        out: ThinkOut<'_>,
        batch_rows: u32,
    ) -> Result<ThinkReport> {
        let b = args.npcs.len();
        let lens = [
            out.candidate.as_ref().map(|x| x.len()),
            out.why.as_ref().map(|x| x.len()),
            args.outcomes.map(<[u32]>::len),
            args.squad.as_ref().map(|(rows, _)| rows.len()),
            args.routine.as_ref().map(|(rows, _, _)| rows.len()),
        ];
        for got in lens.into_iter().flatten() {
            if got != b {
                return Err(CoreError::LengthMismatch { expected: b, got });
            }
        }
        if let Some(cs) = &args.candidates {
            cs.check(b, args.squad.is_some())?;
        }
        if !matches!(args.inputs, Inputs::F32(_)) {
            let w = match args.adapter {
                Some(_) => args.row_stride,
                None => brain.feature_count() as usize,
            };
            if w > self.conv_row.len() {
                return Err(CoreError::CapacityExceeded(
                    "fixed-point rows wider than MAX_BRAIN_IO values",
                ));
            }
        }
        let options = args.options();
        let mut life = args.life;
        if let Some((table, residents, _)) = life.as_ref() {
            if residents.len() != b {
                return Err(CoreError::LengthMismatch {
                    expected: b,
                    got: residents.len(),
                });
            }
            if residents.iter().any(|&r| r >= table.max_residents()) {
                return Err(CoreError::InvalidId("resident index out of range"));
            }
        }
        let (squad_rows, shared_board) = match args.squad {
            Some((rows, board)) => (Some(rows), board),
            None => (None, None),
        };
        let ext = Extras {
            candidates: args.candidates,
            outcomes: args.outcomes,
            out_candidate: out.candidate,
            why: out.why,
            shared_board,
            target_features_extra: args.target_features_extra.filter(|e| e.count > 0),
        };
        let mut rep = self.think_impl(
            brain,
            args.state_version,
            args.adapter,
            args.inputs,
            args.row_stride,
            args.npcs,
            out.decisions,
            batch_rows,
            life.as_mut().map(|(t, r, p)| (&mut **t, *r, *p)),
            None,
            squad_rows,
            args.routine,
            ext,
        )?;
        rep.think_options = options;
        Ok(rep)
    }

    /// [`Self::think`] on rows `first_row..first_row + row_count` of `args`
    /// only. Every array of `args` covers the whole batch (only the range's
    /// entries are read); every array of `out` covers the range alone
    /// (`row_count` entries), so workers can each hold a disjoint
    /// `&mut` piece of the batch's outputs (`split_at_mut`, `chunks_mut`).
    /// Rows are independent, so any split of a batch into ranges, decided
    /// in any order on any thinkers created for the same brain, writes the
    /// same bits as one call. The report counts the range's rows; traces
    /// are the range's.
    ///
    /// Refuses `args.life` (`InvalidShape`): residents share one table, and
    /// a planner node budget is spent across a call's rows, so a life batch
    /// is decided by one call.
    pub fn think_range(
        &mut self,
        brain: &Brain,
        args: ThinkArgs<'_>,
        out: ThinkOut<'_>,
        first_row: u32,
        row_count: u32,
    ) -> Result<ThinkReport> {
        if args.life.is_some() {
            return Err(CoreError::InvalidShape(
                "think_range does not split life batches: decide them with one think call",
            ));
        }
        if args.squad.is_some() || args.routine.is_some() {
            return Err(CoreError::InvalidShape(
                "think_range does not split squad or routine batches: tokens, roles and \
                 orders are resolved across the whole batch, so decide them with one think call",
            ));
        }
        let b = args.npcs.len();
        let lo = first_row as usize;
        let hi = lo
            .checked_add(row_count as usize)
            .filter(|&hi| hi <= b)
            .ok_or(CoreError::InvalidShape("row range outside the batch"))?;
        let checked = args.checked.then(|| args.tick());
        if let Some(tick) = checked {
            // The range's rows and the boundary with the row before it:
            // over a split batch every adjacent pair is checked once.
            let from = lo.saturating_sub(1);
            check_order(&args.npcs[from..hi], from)?;
            if !args.reset_tick {
                self.check_tick(tick, true)?;
            }
        }
        let full = [
            args.outcomes.map(<[u32]>::len),
            args.candidates.map(|c| c.runs.len()),
        ];
        for got in full.into_iter().flatten() {
            if got != b {
                return Err(CoreError::LengthMismatch { expected: b, got });
            }
        }
        ExtraTargetFeatures::validate(
            args.target_features_extra,
            brain,
            b,
            args.candidates.as_ref(),
        )?;
        let n = hi - lo;
        let range_outs = [
            Some(out.decisions.len()),
            out.candidate.as_ref().map(|x| x.len()),
            out.why.as_ref().map(|x| x.len()),
        ];
        for got in range_outs.into_iter().flatten() {
            if got != n {
                return Err(CoreError::LengthMismatch { expected: n, got });
            }
        }
        let w = match args.adapter {
            Some(_) => args.row_stride,
            None => brain.feature_count() as usize,
        };
        let sub = ThinkArgs {
            state_version: args.state_version,
            adapter: args.adapter,
            inputs: args
                .inputs
                .slice(lo.saturating_mul(w), hi.saturating_mul(w)),
            row_stride: args.row_stride,
            npcs: &args.npcs[lo..hi],
            life: None,
            candidates: args.candidates.map(|c| CandidateSet {
                runs: &c.runs[lo..hi],
                list: c.list,
            }),
            outcomes: args.outcomes.map(|o| &o[lo..hi]),
            squad: None,
            routine: None,
            checked: false,
            reset_tick: false,
            timed: args.timed,
            strict: args.strict,
            target_features_extra: args.target_features_extra.map(|e| e.slice_range(lo, hi)),
        };
        self.call_first_row = first_row;
        self.think_body(brain, sub, out, checked)
    }
}
