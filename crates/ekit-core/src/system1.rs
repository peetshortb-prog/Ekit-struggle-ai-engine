//! Domain-agnostic "System 1" fast reflex, utility, and bounded-planner decision engine.
//!
//! [`System1Engine`] unifies Ekit's deterministic subsystems for autonomous
//! agents, robotics/control loops, LLM reflex wrappers, infrastructure
//! autoscalers, and simulations:
//! * **Telemetry normalization**: [`ObservationAdapter`] scales raw sensor/field
//!   rows and isolates corrupt (`+/-Inf`, short) rows without disturbing valid
//!   units.
//! * **Fast System 1 scoring & safety supervisor**: [`CpuThinker`] evaluates
//!   named utility policies, hysteresis (`switch_cost`, `min_commit`), closed
//!   legal action lists, confidence fallbacks (`safe_action`), and immediate
//!   safety interrupts (`survive_action`), with per-row [`Why`] attribution.
//! * **Bounded A\* planner & persistent life state**: [`LifeTable`] stores up
//!   to 64 boolean world facts, active goals, 8-step `plan auto` plans, and an
//!   8-event memory ring per unit, resuming interrupted goals when hazards clear.
//! * **Offline reward training & fail-closed hot-swap**: [`TrainLog`] +
//!   [`train`](crate::train::train) fit readable utility weights offline, and
//!   [`BrainSlots`] verifies held-out replay rows before flipping policies at a
//!   pulse boundary.
//! * **Deterministic rollback & lockstep hashing**: [`snapshot`](crate::snapshot)
//!   and [`decisions_hash`](crate::statehash::decisions_hash) support exact
//!   state rewind and cross-machine verification.

use crate::brain::{Brain, MAX_LEGAL_VERBS};
use crate::error::{CoreError, Result};
use crate::life::{LifeTable, ResidentInfo};
use crate::plan::PlanInfo;
use crate::snapshot::{restore, snapshot, snapshot_size};
use crate::statehash::decisions_hash;
use crate::swap::{BrainSlots, StageReport};
use crate::thinker::{
    apply_decisions, CpuThinker, Decision, NpcCandidates, ObservationAdapter, ThinkArgs, ThinkOut,
    ThinkReport, Why,
};
use crate::train::{train, TrainFile, TrainLog, TrainOptions, TrainReport};

/// Per-unit runtime inputs, legal action list, candidate targets/waypoints,
/// and interrupt flags for one System 1 decision pulse.
pub type System1Unit = NpcCandidates;

/// Three-ID decision output (`verb_id`, `action_id`, `target_id`, `waypoint_id`, `score`)
/// produced by [`System1Engine::pulse`].
pub type System1Decision = Decision;

/// Batch execution summary returned by [`System1Engine::pulse`].
pub type System1Report = ThinkReport;

/// Per-unit explanation snapshot (`top verbs`, terms, vetoes, supervisor reason).
pub type System1Why = Why;

/// Build a [`System1Unit`] for `unit_id` with an explicit closed legal operation list.
///
/// Leaves candidate slot 0 legal for both targets and waypoints (`target_mask = 1`,
/// `waypoint_mask = 1`) and returns [`CoreError::CapacityExceeded`] if `legal_ops`
/// exceeds [`MAX_LEGAL_VERBS`].
pub fn unit_with_legal_ops(unit_id: u32, legal_ops: &[u32]) -> Result<System1Unit> {
    if legal_ops.len() > MAX_LEGAL_VERBS {
        return Err(CoreError::CapacityExceeded("too many legal ops"));
    }
    let mut c = System1Unit {
        npc_id: unit_id,
        legal_count: legal_ops.len() as u32,
        target_mask: 1,
        waypoint_mask: 1,
        ..System1Unit::default()
    };
    c.legal_verbs[..legal_ops.len()].copy_from_slice(legal_ops);
    Ok(c)
}

/// Fixed-capacity sizing parameters for [`System1Engine::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct System1Config {
    /// Maximum persistent unit slots allocated in [`LifeTable`].
    pub max_units: u32,
    /// Maximum units evaluated in a single [`System1Engine::pulse`] call.
    pub max_batch: u32,
    /// Maximum sampled [`TraceEntry`](crate::TraceEntry) records per pulse.
    pub max_trace: u32,
    /// Fixed byte capacity of the offline reward ring (`0` disables reward logging).
    pub train_ring_bytes: usize,
}

impl Default for System1Config {
    fn default() -> Self {
        Self {
            max_units: 256,
            max_batch: 256,
            max_trace: 32,
            train_ring_bytes: 0,
        }
    }
}

/// Unified, zero-allocation-per-pulse System 1 + System 2 decision runtime.
#[derive(Debug)]
pub struct System1Engine {
    slots: BrainSlots,
    thinker: CpuThinker,
    life: LifeTable,
    train_log: Option<TrainLog>,
    row_stride: usize,
}

impl System1Engine {
    /// Allocate and initialize a [`System1Engine`] with a live policy pair and
    /// held-out replay rows for fail-closed hot-swap verification.
    pub fn new(
        brain: Brain,
        adapter: ObservationAdapter,
        config: System1Config,
        replay_telemetry: &[f32],
        replay_units: &[System1Unit],
    ) -> Result<Self> {
        let row_stride = adapter.num_fields() as usize;
        let thinker = CpuThinker::new(&brain, config.max_batch, config.max_trace)?;
        let life = LifeTable::new(config.max_units)?;
        let train_log = if config.train_ring_bytes > 0 {
            Some(TrainLog::new(&brain, config.train_ring_bytes)?)
        } else {
            None
        };
        let slots = BrainSlots::new(brain, adapter, replay_telemetry, row_stride, replay_units)?;
        Ok(Self {
            slots,
            thinker,
            life,
            train_log,
            row_stride,
        })
    }

    /// The currently active [`Brain`] policy.
    pub fn live_brain(&self) -> &Brain {
        self.slots.live_brain()
    }

    /// The currently active [`ObservationAdapter`] telemetry normalizer.
    pub fn live_adapter(&self) -> &ObservationAdapter {
        self.slots.live_adapter()
    }

    /// Shared reference to the underlying deterministic [`CpuThinker`].
    pub fn thinker(&self) -> &CpuThinker {
        &self.thinker
    }

    /// Mutable reference to the underlying [`CpuThinker`].
    pub fn thinker_mut(&mut self) -> &mut CpuThinker {
        &mut self.thinker
    }

    /// Shared reference to the persistent [`LifeTable`].
    pub fn life(&self) -> &LifeTable {
        &self.life
    }

    /// Mutable reference to the persistent [`LifeTable`].
    pub fn life_mut(&mut self) -> &mut LifeTable {
        &mut self.life
    }

    /// Monotonic generation counter incremented on each committed policy swap.
    pub fn policy_generation(&self) -> u64 {
        self.slots.generation()
    }

    /// Update the 64 boolean world facts for persistent `unit_slot` (System 2 directive).
    pub fn set_facts(&mut self, unit_slot: u32, facts: u64) -> Result<()> {
        self.life.set_facts(unit_slot, facts)
    }

    /// Append a domain event ID into `unit_slot`'s fixed 8-event memory ring.
    pub fn push_event(&mut self, unit_slot: u32, event_id: u32) -> Result<()> {
        self.life.push_event(unit_slot, event_id)
    }

    /// Reset all goal, plan, and event-memory state for `unit_slot`.
    pub fn clear_unit(&mut self, unit_slot: u32) -> Result<()> {
        self.life.clear(unit_slot)
    }

    /// Inspect `unit_slot`'s persistent goal, plan step, and memory state.
    pub fn unit_info(&self, unit_slot: u32) -> Result<ResidentInfo> {
        self.life.info(unit_slot)
    }

    /// Inspect `unit_slot`'s bounded A\* planner status and diagnostics.
    pub fn plan_info(&self, unit_slot: u32) -> Result<PlanInfo> {
        self.life.plan_info(unit_slot)
    }

    /// Run one deterministic, zero-allocation System 1 decision pulse over `units`.
    ///
    /// * `pulse` advances monotonically (`checked(true)`) and is echoed as `state_version`.
    /// * `raw_telemetry` holds `units.len() * adapter.num_fields()` floats.
    /// * `unit_slots` maps each row in `units` to its persistent slot in [`LifeTable`].
    #[allow(clippy::too_many_arguments)]
    pub fn pulse(
        &mut self,
        pulse: u64,
        raw_telemetry: &[f32],
        units: &[System1Unit],
        unit_slots: &[u32],
        outcomes: Option<&[u32]>,
        out_decisions: &mut [System1Decision],
        out_why: Option<&mut [System1Why]>,
    ) -> Result<System1Report> {
        let mut args = ThinkArgs::new(units, raw_telemetry)
            .state_version(pulse)
            .adapter(self.slots.live_adapter(), self.row_stride)
            .life(&mut self.life, unit_slots, pulse)
            .checked(true);
        if let Some(oc) = outcomes {
            args = args.outcomes(oc);
        }
        let mut out = ThinkOut::new(out_decisions);
        if let Some(w) = out_why {
            out = out.why(w);
        }
        self.thinker.think(self.slots.live_brain(), args, out)
    }

    /// Copy `pulse_decisions` into `active_decisions` only if `report.state_version == current_state_version`.
    ///
    /// Returns `Ok(0)` without modifying `active_decisions` when the result is stale
    /// (`CoreError::StaleState`), or `Ok(pulse_decisions.len() as u32)` when applied.
    pub fn apply_if_current(
        current_state_version: u64,
        report: &System1Report,
        pulse_decisions: &[System1Decision],
        active_decisions: &mut [System1Decision],
    ) -> Result<u32> {
        match apply_decisions(
            report,
            current_state_version,
            pulse_decisions,
            active_decisions,
        ) {
            Ok(()) => Ok(pulse_decisions.len() as u32),
            Err(CoreError::StaleState { .. }) => Ok(0),
            Err(e) => Err(e),
        }
    }

    /// Record observed outcomes/rewards for a decided batch into the fixed training ring.
    pub fn record_rewards(
        &mut self,
        state_version: u64,
        raw_telemetry: &[f32],
        units: &[System1Unit],
        decisions: &[System1Decision],
        rewards: &[f32],
    ) -> Result<u32> {
        let log = self.train_log.as_mut().ok_or(CoreError::InvalidInput(
            "training ring not enabled in System1Config",
        ))?;
        log.record_batch(
            state_version,
            Some(self.slots.live_adapter()),
            raw_telemetry,
            self.row_stride,
            units,
            decisions,
            rewards,
        )
    }

    /// Train an updated readable utility [`Brain`] offline from the recorded reward ring.
    pub fn train_policy(&self, opts: TrainOptions) -> Result<(Brain, TrainReport)> {
        let log = self.train_log.as_ref().ok_or(CoreError::InvalidInput(
            "training ring not enabled in System1Config",
        ))?;
        let file = TrainFile::from_bytes(&log.to_bytes())?;
        train(self.slots.live_brain(), &file, opts)
    }

    /// Validate and stage a new [`Brain`] + [`ObservationAdapter`] pair in the inactive slot,
    /// replaying the held-out rows before allowing flip.
    pub fn stage_policy(
        &mut self,
        brain: Brain,
        adapter: ObservationAdapter,
    ) -> Result<StageReport> {
        self.slots.stage(brain, adapter)
    }

    /// Parse, validate, and stage a new text policy + adapter pair in the inactive slot.
    pub fn stage_policy_text(
        &mut self,
        brain_text: &str,
        adapter_text: &str,
    ) -> Result<StageReport> {
        self.slots.stage_text(brain_text, adapter_text)
    }

    /// Atomically flip the staged policy pair into live service at a pulse boundary (`O(1)`).
    pub fn commit_policy_swap(&mut self) -> bool {
        self.slots.flip()
    }

    /// Exact byte size required for [`Self::snapshot`].
    pub fn snapshot_size(&self) -> usize {
        snapshot_size(Some(&self.thinker), Some(&self.life), None)
    }

    /// Serialize all persistent System 1 state (last tick + life/planner table) into `buf`
    /// without allocating.
    pub fn snapshot(&self, buf: &mut [u8]) -> Result<usize> {
        snapshot(Some(&self.thinker), Some(&self.life), None, buf)
    }

    /// Restore persistent System 1 state from a verified snapshot buffer without allocating.
    pub fn restore(&mut self, buf: &[u8]) -> Result<()> {
        restore(Some(&mut self.thinker), Some(&mut self.life), None, buf)
    }

    /// Compute the deterministic checksum of `decisions` at `pulse`.
    pub fn decisions_hash(pulse: u64, decisions: &[System1Decision]) -> u64 {
        decisions_hash(decisions, pulse)
    }

    /// Compute the deterministic checksum of the persistent [`LifeTable`] at `pulse`.
    pub fn life_hash(&self, pulse: u64) -> u64 {
        self.life.state_hash(pulse)
    }
}
