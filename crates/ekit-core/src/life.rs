//! Long-term life on the CPU thinker.
//!
//! A [`LifeTable`] is the fixed resident table the game sizes at create
//! (`max_residents`, from its own RAM budget). Each resident stores, in
//! structure-of-arrays form:
//! * `goal_id` and `goal_target_id`,
//! * a plan of [`PLAN_LEN`] verb ids and the current step,
//! * progress, pulses spent on the goal, and the pulse the goal is dropped,
//! * the goal saved while an interrupt is raised,
//! * a ring of the last [`MEMORY_LEN`] event ids the game reported.
//!
//! Nothing grows after create. Three clocks, and only the due one runs:
//! * **Life goal**, rarely: picked by `LifeTable::goal_pass` only for a
//!   resident with no goal, a completed goal, a passed deadline, or an
//!   interrupt that started or cleared.
//! * **Plan**, sometimes: filled from the goal's `plan` line when the goal
//!   changes, and refilled when its last step was done.
//! * **Action**, every pulse: the CPU thinker adds `goal_weight *
//!   advance[goal][verb]` to every verb's score and records progress.
//!
//! An interrupt (the game's flag) switches the resident to the brain's
//! `interrupt_goal`; when the flag clears, the saved goal comes back with its
//! progress, plan step and age. That return to the goal is what reads as a
//! person. The engine does not invent biography: memory only holds events
//! the game pushed. All of this is CPU only and deterministic; it never runs
//! inside `ekt_engine_tick` or on the GPU.
//!
//! **Planned goals** (`plan auto`, see [`crate::plan`]): the table also
//! keeps each resident's facts (the game's 64-bit word, [`LifeTable::set_facts`])
//! and its plan state. On the life path, after the goal clock, a resident
//! whose goal is `plan auto` checks its plan (`LifeTable::plan_pass_one`):
//! a step whose effects now hold is done; the plan is made again when there
//! is none, when the next step's `pre` fails, or when a fact a remaining
//! step or a `want` reads differs from what the plan expected at this step.
//! The plan's next step gets `plan_bonus` like a fixed plan's. The goal is
//! complete when its wants hold.

use crate::brain::{
    Brain, MAX_TARGETS, MAX_TARGET_FEATURES, MAX_TOTAL_TARGET_FEATURES, NO_ID, PLAN_LEN,
};
use crate::plan::{PlanInfo, PlanReport, PlanStatus, PlanWhy, Planner};
use crate::thinker::{ExtraTargetFeatures, NpcCandidates, MAX_POPULATION};

/// The target goal `g` is aimed at when it is picked: the nominated legal
/// target with the highest finite `game score + sum(target feature *
/// weight)` under the goal's target weights (ties to the lower slot), or
/// [`NO_ID`]. A goal without target weights ranks by game score alone. Each
/// verb still picks its own target when it acts.
pub(crate) fn goal_target(
    brain: &Brain,
    g: u32,
    cand: &NpcCandidates,
    extra: Option<(ExtraTargetFeatures<'_>, usize)>,
) -> u32 {
    let tw: &[f32] = brain
        .goals()
        .get(g as usize)
        .map_or(&[], |d| d.target_weights.as_slice());
    let tf = tw.len().min(MAX_TOTAL_TARGET_FEATURES);
    let mut best: Option<(usize, f32)> = None;
    for t in 0..MAX_TARGETS {
        if cand.target_mask & (1 << t) == 0 {
            continue;
        }
        let mut term = cand.target_scores[t];
        let feats = &cand.target_features[t * MAX_TARGET_FEATURES..][..MAX_TARGET_FEATURES];
        for (k, &wk) in tw[..tf].iter().enumerate() {
            if wk != 0.0 {
                let x = if k < MAX_TARGET_FEATURES {
                    feats[k]
                } else {
                    extra.map_or(0.0, |(ex, r)| ex.row_val(r, t, k))
                };
                term += wk * x;
            }
        }
        if !term.is_finite() {
            continue;
        }
        if best.is_none_or(|(_, s)| term > s) {
            best = Some((t, term));
        }
    }
    best.map_or(NO_ID, |(t, _)| cand.target_ids[t])
}
use crate::error::{CoreError, Result};

/// Fixed number of remembered events per resident.
pub const MEMORY_LEN: usize = 8;

/// `u32` words of one resident's state ([`LifeTable::row_words`]): goal,
/// target, the plan, 13 words of clocks and the saved goal, the event ring,
/// its count and head, the last goal change, then the planner state.
pub const LIFE_ROW_WORDS: usize = LIFE_ROW_WORDS_V8 + PLAN_STATE_WORDS;
/// Words of a resident's state in replay formats 8 to 10 (before the
/// planner): everything [`LIFE_ROW_WORDS`] holds but the planner words,
/// which read as 0 (no planner state).
pub const LIFE_ROW_WORDS_V8: usize = 2 + PLAN_LEN + 13 + MEMORY_LEN + 3;
/// The planner words at the end of a resident's state (replay format 11):
/// facts and plan facts (2 each), status, why, cap flag, cost bits, nodes,
/// planned pulse (2).
const PLAN_STATE_WORDS: usize = 11;

/// Why a resident's goal was (re)picked in the last `LifeTable::goal_pass`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GoalChange {
    /// Nothing changed.
    None = 0,
    /// A goal was picked for a resident that had none, or whose goal was done.
    Picked = 1,
    /// The deadline passed before the goal was done.
    Deadline = 2,
    /// The interrupt started: the goal was saved and `interrupt_goal` set.
    Interrupted = 3,
    /// The interrupt cleared: the saved goal was restored.
    Resumed = 4,
}

/// Saved state of a goal paused by an interrupt.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Saved {
    goal: u32,
    target: u32,
    step: u32,
    progress: f32,
    pulses: u32,
    /// Pulses the goal had left when paused (`u64::MAX` = no deadline).
    left: u64,
}

/// Snapshot of one resident (for the C API and tests).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResidentInfo {
    /// Active goal id, or `NO_ID`.
    pub goal_id: u32,
    /// Target the goal is aimed at (the best nominated target when it was picked), or `NO_ID`.
    pub goal_target_id: u32,
    /// Plan verb ids (`NO_ID` past the plan's end).
    pub plan: [u32; PLAN_LEN],
    /// Index of the next plan step.
    pub plan_step: u32,
    /// Non-zero while an interrupt holds the resident on `interrupt_goal`.
    pub interrupted: u32,
    /// Progress toward `complete_at`.
    pub progress: f32,
    /// Pulses spent on the active goal.
    pub pulses_on_goal: u32,
    /// Pulse at which the goal is dropped (`u64::MAX` = no deadline).
    pub deadline_pulse: u64,
    /// The last events, oldest first; `memory_len` are valid.
    pub memory: [u32; MEMORY_LEN],
    /// Number of valid entries in `memory` (`0..=8`).
    pub memory_len: u32,
    /// Reserved, `0`.
    pub reserved: u32,
}

/// The fixed resident table. See the module docs.
#[derive(Clone, Debug)]
pub struct LifeTable {
    goal: Vec<u32>,
    target: Vec<u32>,
    plan: Vec<[u32; PLAN_LEN]>,
    step: Vec<u32>,
    progress: Vec<f32>,
    pulses: Vec<u32>,
    deadline: Vec<u64>,
    interrupted: Vec<bool>,
    saved: Vec<Saved>,
    memory: Vec<[u32; MEMORY_LEN]>,
    mem_len: Vec<u8>,
    mem_head: Vec<u8>,
    /// What the last goal pass did to each resident (for the trace).
    change: Vec<GoalChange>,
    /// The game's facts per resident (`set_facts`).
    facts: Vec<u64>,
    /// The facts the current plan (or failed search) started from.
    plan_facts: Vec<u64>,
    /// [`PlanStatus`] per resident.
    plan_status: Vec<u8>,
    /// [`PlanWhy`] per resident, and whether the last search hit its cap.
    plan_why: Vec<u8>,
    plan_cap: Vec<bool>,
    /// Diagnostics of the last search: cost, nodes, pulse.
    plan_cost: Vec<f32>,
    plan_nodes: Vec<u32>,
    plan_pulse: Vec<u64>,
}

fn filled<T: Clone>(n: usize, v: T) -> Result<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|_| CoreError::CapacityExceeded("not enough memory for max_residents"))?;
    out.resize(n, v);
    Ok(out)
}

impl LifeTable {
    /// Allocate the table for `max_residents` residents (`1..=`
    /// [`MAX_POPULATION`]; more is `CapacityExceeded` before anything is
    /// allocated). Nothing grows later.
    pub fn new(max_residents: u32) -> Result<Self> {
        if max_residents == 0 {
            return Err(CoreError::InvalidShape("max_residents must be >= 1"));
        }
        if max_residents > MAX_POPULATION {
            return Err(CoreError::CapacityExceeded(
                "max_residents above MAX_POPULATION (1048576)",
            ));
        }
        let n = max_residents as usize;
        Ok(Self {
            goal: filled(n, NO_ID)?,
            target: filled(n, NO_ID)?,
            plan: filled(n, [NO_ID; PLAN_LEN])?,
            step: filled(n, 0)?,
            progress: filled(n, 0.0)?,
            pulses: filled(n, 0)?,
            deadline: filled(n, u64::MAX)?,
            interrupted: filled(n, false)?,
            saved: filled(n, Saved::default())?,
            memory: filled(n, [NO_ID; MEMORY_LEN])?,
            mem_len: filled(n, 0)?,
            mem_head: filled(n, 0)?,
            change: filled(n, GoalChange::None)?,
            facts: filled(n, 0)?,
            plan_facts: filled(n, 0)?,
            plan_status: filled(n, 0)?,
            plan_why: filled(n, 0)?,
            plan_cap: filled(n, false)?,
            plan_cost: filled(n, 0.0)?,
            plan_nodes: filled(n, 0)?,
            plan_pulse: filled(n, 0)?,
        })
    }

    /// Number of residents the table was created for.
    pub fn max_residents(&self) -> u32 {
        self.goal.len() as u32
    }

    fn check(&self, r: u32) -> Result<usize> {
        let i = r as usize;
        if i < self.goal.len() {
            Ok(i)
        } else {
            Err(CoreError::InvalidId("resident index out of range"))
        }
    }

    /// Record an event the game reported (betrayed, helped, won, lost ...).
    /// The ring keeps the last [`MEMORY_LEN`]; it never grows.
    pub fn push_event(&mut self, resident: u32, event_id: u32) -> Result<()> {
        let i = self.check(resident)?;
        let h = self.mem_head[i] as usize;
        self.memory[i][h] = event_id;
        self.mem_head[i] = ((h + 1) % MEMORY_LEN) as u8;
        self.mem_len[i] = (self.mem_len[i] + 1).min(MEMORY_LEN as u8);
        Ok(())
    }

    /// Forget a resident (it left the game); its slot can be reused.
    pub fn clear(&mut self, resident: u32) -> Result<()> {
        let i = self.check(resident)?;
        self.goal[i] = NO_ID;
        self.target[i] = NO_ID;
        self.plan[i] = [NO_ID; PLAN_LEN];
        self.step[i] = 0;
        self.progress[i] = 0.0;
        self.pulses[i] = 0;
        self.deadline[i] = u64::MAX;
        self.interrupted[i] = false;
        self.saved[i] = Saved::default();
        self.memory[i] = [NO_ID; MEMORY_LEN];
        self.mem_len[i] = 0;
        self.mem_head[i] = 0;
        self.change[i] = GoalChange::None;
        self.facts[i] = 0;
        self.clear_plan_state(i);
        Ok(())
    }

    fn clear_plan_state(&mut self, i: usize) {
        self.plan_facts[i] = 0;
        self.plan_status[i] = 0;
        self.plan_why[i] = 0;
        self.plan_cap[i] = false;
        self.plan_cost[i] = 0.0;
        self.plan_nodes[i] = 0;
        self.plan_pulse[i] = 0;
    }

    /// Report a resident's world facts for the planner: bit `k` is fact `k`
    /// of the brain's `facts = ...` (bits past the declared facts are
    /// ignored by the planner but kept). Set them before the life call; they
    /// stay until set again.
    pub fn set_facts(&mut self, resident: u32, facts: u64) -> Result<()> {
        let i = self.check(resident)?;
        self.facts[i] = facts;
        Ok(())
    }

    /// The planner state of one resident.
    pub fn plan_info(&self, resident: u32) -> Result<PlanInfo> {
        let i = self.check(resident)?;
        Ok(PlanInfo {
            facts: self.facts[i],
            plan_facts: self.plan_facts[i],
            planned_pulse: self.plan_pulse[i],
            status: self.plan_status[i] as u32,
            why: self.plan_why[i] as u32,
            cost: self.plan_cost[i],
            nodes_expanded: self.plan_nodes[i],
            hit_node_cap: self.plan_cap[i] as u32,
            reserved: 0,
        })
    }

    /// [`Self::push_event`], recorded: the event goes into `log` first (a
    /// life event; the file becomes replay format 11), so the replay's life
    /// runs forward through it. The next life record of this resident
    /// carries its state with the event anyway; recording the event lets the
    /// replay tell a recorded change from one made behind its back. On error
    /// nothing is recorded or changed. Allocates nothing.
    pub fn push_event_recorded(
        &mut self,
        log: &mut crate::ReplayLog,
        resident: u32,
        event_id: u32,
    ) -> Result<()> {
        self.check(resident)?;
        log.record_life_op(crate::replay::OP_REMEMBER, resident, u64::from(event_id))?;
        self.push_event(resident, event_id)
    }

    /// [`Self::clear`], recorded (see [`Self::push_event_recorded`]).
    pub fn clear_recorded(&mut self, log: &mut crate::ReplayLog, resident: u32) -> Result<()> {
        self.check(resident)?;
        log.record_life_op(crate::replay::OP_FORGET, resident, 0)?;
        self.clear(resident)
    }

    /// [`Self::set_facts`], recorded (see [`Self::push_event_recorded`]):
    /// the new facts go into `log` first (a life event; the file becomes
    /// replay format 11), so the replay's life runs forward through them.
    pub fn set_facts_recorded(
        &mut self,
        log: &mut crate::ReplayLog,
        resident: u32,
        facts: u64,
    ) -> Result<()> {
        self.check(resident)?;
        log.record_life_op(crate::replay::OP_SET_FACTS, resident, facts)?;
        self.set_facts(resident, facts)
    }

    /// Snapshot of one resident.
    pub fn info(&self, resident: u32) -> Result<ResidentInfo> {
        let i = self.check(resident)?;
        let n = self.mem_len[i] as usize;
        let mut memory = [NO_ID; MEMORY_LEN];
        // Oldest first.
        let start = (self.mem_head[i] as usize + MEMORY_LEN - n) % MEMORY_LEN;
        for (k, m) in memory.iter_mut().take(n).enumerate() {
            *m = self.memory[i][(start + k) % MEMORY_LEN];
        }
        Ok(ResidentInfo {
            goal_id: self.goal[i],
            goal_target_id: self.target[i],
            plan: self.plan[i],
            plan_step: self.step[i],
            interrupted: self.interrupted[i] as u32,
            progress: self.progress[i],
            pulses_on_goal: self.pulses[i],
            deadline_pulse: self.deadline[i],
            memory,
            memory_len: n as u32,
            reserved: 0,
        })
    }

    /// One resident's whole state as [`LIFE_ROW_WORDS`] opaque words: goal,
    /// target, plan, step, progress, pulses on goal, deadline, the interrupt
    /// flag and the goal it saved, the event ring as stored (with its head),
    /// what the last goal pass did and, since replay format 11, the planner
    /// state (facts, plan facts, status, why, cap flag, cost, nodes, planned
    /// pulse). A replay record carries these words for each resident it
    /// touched, before and after the call, so the call re-decides from them
    /// alone (replay format 8; 11 with the planner words). The layout is the
    /// engine's, versioned with the replay format; treat it as opaque.
    pub fn row_words(&self, resident: u32) -> Result<[u32; LIFE_ROW_WORDS]> {
        let i = self.check(resident)?;
        let mut w = [0u32; LIFE_ROW_WORDS];
        let s = &self.saved[i];
        w[0] = self.goal[i];
        w[1] = self.target[i];
        w[2..2 + PLAN_LEN].copy_from_slice(&self.plan[i]);
        let mut q = 2 + PLAN_LEN;
        let mut put = |v: u32| {
            w[q] = v;
            q += 1;
        };
        put(self.step[i]);
        put(self.progress[i].to_bits());
        put(self.pulses[i]);
        put(self.deadline[i] as u32);
        put((self.deadline[i] >> 32) as u32);
        put(u32::from(self.interrupted[i]));
        put(s.goal);
        put(s.target);
        put(s.step);
        put(s.progress.to_bits());
        put(s.pulses);
        put(s.left as u32);
        put((s.left >> 32) as u32);
        for &m in &self.memory[i] {
            put(m);
        }
        put(u32::from(self.mem_len[i]));
        put(u32::from(self.mem_head[i]));
        put(self.change[i] as u32);
        // Replay format 11: the planner state.
        put(self.facts[i] as u32);
        put((self.facts[i] >> 32) as u32);
        put(self.plan_facts[i] as u32);
        put((self.plan_facts[i] >> 32) as u32);
        put(u32::from(self.plan_status[i]));
        put(u32::from(self.plan_why[i]));
        put(u32::from(self.plan_cap[i]));
        put(self.plan_cost[i].to_bits());
        put(self.plan_nodes[i]);
        put(self.plan_pulse[i] as u32);
        put((self.plan_pulse[i] >> 32) as u32);
        debug_assert_eq!(q, LIFE_ROW_WORDS);
        Ok(w)
    }

    /// Words [`Self::set_row_words`] accepts (checked, not applied): the
    /// first [`LIFE_ROW_WORDS`] and the goal change they hold.
    pub(crate) fn check_row_words(w: &[u32]) -> Result<(&[u32], GoalChange)> {
        let w = w.get(..LIFE_ROW_WORDS).ok_or(CoreError::InvalidShape(
            "resident state is LIFE_ROW_WORDS words",
        ))?;
        let m = 2 + PLAN_LEN + 13;
        let (len, head) = (w[m + MEMORY_LEN], w[m + MEMORY_LEN + 1]);
        let change = match w[m + MEMORY_LEN + 2] {
            0 => GoalChange::None,
            1 => GoalChange::Picked,
            2 => GoalChange::Deadline,
            3 => GoalChange::Interrupted,
            4 => GoalChange::Resumed,
            _ => {
                return Err(CoreError::InvalidShape(
                    "resident state: unknown goal change",
                ))
            }
        };
        if len as usize > MEMORY_LEN || head as usize >= MEMORY_LEN || w[2 + PLAN_LEN + 5] > 1 {
            return Err(CoreError::InvalidShape("resident state: bad memory ring"));
        }
        // The plan step (and the one an interrupt saved) indexes the plan.
        // The table never holds one past `PLAN_LEN`, so stored words that
        // do (a corrupt snapshot or replay) are refused here, before any
        // call can slice the plan with them.
        let b = 2 + PLAN_LEN;
        if w[b] > PLAN_LEN as u32 || w[b + 8] > PLAN_LEN as u32 {
            return Err(CoreError::InvalidShape(
                "resident state: plan step past the plan",
            ));
        }
        let p = LIFE_ROW_WORDS_V8;
        if w[p + 4] > PlanStatus::Failed as u32
            || w[p + 5] > PlanWhy::FactChanged as u32
            || w[p + 6] > 1
        {
            return Err(CoreError::InvalidShape("resident state: bad planner state"));
        }
        Ok((w, change))
    }

    /// Set one resident's whole state from [`Self::row_words`]. Words that
    /// cannot come from `row_words` (a memory count above [`MEMORY_LEN`], an
    /// unknown goal change, a plan step above [`PLAN_LEN`]) are refused and
    /// nothing changes.
    pub fn set_row_words(&mut self, resident: u32, w: &[u32]) -> Result<()> {
        let i = self.check(resident)?;
        let (w, change) = Self::check_row_words(w)?;
        let m = 2 + PLAN_LEN + 13;
        let (len, head) = (w[m + MEMORY_LEN], w[m + MEMORY_LEN + 1]);
        let p = LIFE_ROW_WORDS_V8;
        let u64_at = |k: usize| u64::from(w[k]) | (u64::from(w[k + 1]) << 32);
        let b = 2 + PLAN_LEN;
        self.goal[i] = w[0];
        self.target[i] = w[1];
        self.plan[i].copy_from_slice(&w[2..b]);
        self.step[i] = w[b];
        self.progress[i] = f32::from_bits(w[b + 1]);
        self.pulses[i] = w[b + 2];
        self.deadline[i] = u64_at(b + 3);
        self.interrupted[i] = w[b + 5] != 0;
        self.saved[i] = Saved {
            goal: w[b + 6],
            target: w[b + 7],
            step: w[b + 8],
            progress: f32::from_bits(w[b + 9]),
            pulses: w[b + 10],
            left: u64_at(b + 11),
        };
        self.memory[i].copy_from_slice(&w[m..m + MEMORY_LEN]);
        self.mem_len[i] = len as u8;
        self.mem_head[i] = head as u8;
        self.change[i] = change;
        self.facts[i] = u64_at(p);
        self.plan_facts[i] = u64_at(p + 2);
        self.plan_status[i] = w[p + 4] as u8;
        self.plan_why[i] = w[p + 5] as u8;
        self.plan_cap[i] = w[p + 6] != 0;
        self.plan_cost[i] = f32::from_bits(w[p + 7]);
        self.plan_nodes[i] = w[p + 8];
        self.plan_pulse[i] = u64_at(p + 9);
        Ok(())
    }

    /// Make this table a copy of `src` without allocating: the rollback
    /// snapshot / restore. Both must have the same
    /// [`Self::max_residents`], else [`CoreError::ShapeMismatch`] and this
    /// table is unchanged. (`clone` gives a new table; this reuses one.)
    pub fn copy_from(&mut self, src: &LifeTable) -> Result<()> {
        if src.goal.len() != self.goal.len() {
            return Err(CoreError::ShapeMismatch(
                "life tables have different max_residents",
            ));
        }
        self.goal.copy_from_slice(&src.goal);
        self.target.copy_from_slice(&src.target);
        self.plan.copy_from_slice(&src.plan);
        self.step.copy_from_slice(&src.step);
        self.progress.copy_from_slice(&src.progress);
        self.pulses.copy_from_slice(&src.pulses);
        self.deadline.copy_from_slice(&src.deadline);
        self.interrupted.copy_from_slice(&src.interrupted);
        self.saved.copy_from_slice(&src.saved);
        self.memory.copy_from_slice(&src.memory);
        self.mem_len.copy_from_slice(&src.mem_len);
        self.mem_head.copy_from_slice(&src.mem_head);
        self.change.copy_from_slice(&src.change);
        self.facts.copy_from_slice(&src.facts);
        self.plan_facts.copy_from_slice(&src.plan_facts);
        self.plan_status.copy_from_slice(&src.plan_status);
        self.plan_why.copy_from_slice(&src.plan_why);
        self.plan_cap.copy_from_slice(&src.plan_cap);
        self.plan_cost.copy_from_slice(&src.plan_cost);
        self.plan_nodes.copy_from_slice(&src.plan_nodes);
        self.plan_pulse.copy_from_slice(&src.plan_pulse);
        Ok(())
    }

    /// EKIT-AIHASH v1 of every resident's state from `seed`, for a lockstep
    /// or rollback checksum next to [`crate::decisions_hash`]: everything
    /// in the table that later decisions depend on. The lanes of
    /// [`crate::statehash`] are fed, resident by resident in index order,
    /// these 17 words each (`a | b << 32` packs two `u32`s, floats by their
    /// bits), and `rows` is the number of residents:
    ///
    /// ```text
    /// goal | goal_target << 32,  plan[0] | plan[1] << 32,  plan[2] | plan[3] << 32,
    /// plan[4] | plan[5] << 32,   plan[6] | plan[7] << 32,  plan_step | progress << 32,
    /// pulses_on_goal | interrupted << 32,  deadline_pulse,
    /// saved goal | saved target << 32,  saved step | saved progress << 32,
    /// saved pulses,  saved pulses left,  memory_len,
    /// memory[0] | memory[1] << 32, .. memory[6] | memory[7] << 32
    /// ```
    ///
    /// with `memory` oldest first as [`Self::info`] gives it (`NO_ID` past
    /// `memory_len`). A resident with planner state (non-zero facts, plan
    /// facts or plan status, see [`Self::plan_info`]) adds three words after
    /// its 17: `facts`, `plan_facts`, `plan_status`; a table that never saw
    /// the planner hashes exactly as before. The last goal pass's change and
    /// the plan diagnostics (why, cost, nodes, pulse), which only feed the
    /// trace and explain, are not part of it. Allocates nothing.
    pub fn state_hash(&self, seed: u64) -> u64 {
        const _: () = assert!(PLAN_LEN == 8 && MEMORY_LEN == 8, "EKIT-AIHASH v1 life rows");
        let pair = |a: u32, b: u32| u64::from(a) | u64::from(b) << 32;
        let mut h = crate::statehash::Lanes::new(seed);
        for i in 0..self.goal.len() {
            let p = &self.plan[i];
            let s = &self.saved[i];
            let n = self.mem_len[i] as usize;
            let start = (self.mem_head[i] as usize + MEMORY_LEN - n) % MEMORY_LEN;
            let mut m = self.memory[i];
            m.rotate_left(start);
            m[n..].fill(NO_ID);
            for w in [
                pair(self.goal[i], self.target[i]),
                pair(p[0], p[1]),
                pair(p[2], p[3]),
                pair(p[4], p[5]),
                pair(p[6], p[7]),
                pair(self.step[i], self.progress[i].to_bits()),
                pair(self.pulses[i], u32::from(self.interrupted[i])),
                self.deadline[i],
                pair(s.goal, s.target),
                pair(s.step, s.progress.to_bits()),
                u64::from(s.pulses),
                s.left,
                n as u64,
                pair(m[0], m[1]),
                pair(m[2], m[3]),
                pair(m[4], m[5]),
                pair(m[6], m[7]),
            ] {
                h.word(w);
            }
            if self.facts[i] | self.plan_facts[i] != 0 || self.plan_status[i] != 0 {
                h.word(self.facts[i]);
                h.word(self.plan_facts[i]);
                h.word(u64::from(self.plan_status[i]));
            }
        }
        h.finish(self.goal.len() as u64)
    }

    /// Active goal of a resident (`NO_ID` if none). Panics never; out of range gives `NO_ID`.
    pub(crate) fn goal_of(&self, i: usize) -> u32 {
        self.goal.get(i).copied().unwrap_or(NO_ID)
    }

    pub(crate) fn plan_step_of(&self, i: usize) -> u32 {
        self.step[i]
    }

    pub(crate) fn pulses_of(&self, i: usize) -> u32 {
        self.pulses[i]
    }

    pub(crate) fn change_of(&self, i: usize) -> GoalChange {
        self.change[i]
    }

    fn set_goal(&mut self, brain: &Brain, i: usize, g: u32, target: u32, pulse: u64) {
        let def = &brain.goals()[g as usize];
        self.goal[i] = g;
        self.target[i] = target;
        self.plan[i] = def.plan;
        self.step[i] = 0;
        self.progress[i] = 0.0;
        self.pulses[i] = 0;
        self.deadline[i] = if def.deadline == 0 {
            u64::MAX
        } else {
            pulse.saturating_add(u64::from(def.deadline))
        };
        self.mark_plan_needed(brain, i);
    }

    /// A goal was set: a `plan auto` goal needs a plan, any other has none.
    fn mark_plan_needed(&mut self, brain: &Brain, i: usize) {
        if brain.planner().auto(self.goal[i]) {
            self.plan[i] = [NO_ID; PLAN_LEN];
            self.step[i] = 0;
            self.plan_status[i] = PlanStatus::Pending as u8;
            self.plan_why[i] = PlanWhy::GoalSet as u8;
        } else if self.plan_status[i] != 0 {
            let f = self.facts[i];
            self.clear_plan_state(i);
            self.facts[i] = f;
        }
    }

    /// Are goal `g`'s wants met by resident `i`'s facts (a `plan auto` goal)?
    fn wants_met(&self, brain: &Brain, i: usize, g: u32) -> bool {
        let pl = brain.planner();
        pl.auto(g) && pl.goals[g as usize].met(self.facts[i])
    }

    /// The life-goal clock for one resident: runs only when due. `features`
    /// is that resident's adapted feature row. Deterministic: the best goal
    /// by `bias + sum(feature * weight)`, ties to the lowest id, excluding
    /// `interrupt_goal` unless interrupted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn goal_pass_one(
        &mut self,
        brain: &Brain,
        i: usize,
        features: &[f32],
        interrupt: bool,
        cand: &NpcCandidates,
        extra: Option<(ExtraTargetFeatures<'_>, usize)>,
        pulse: u64,
    ) {
        self.change[i] = GoalChange::None;
        let goals = brain.goals();
        if goals.is_empty() {
            return;
        }
        // A table used with another brain may hold goal ids that brain lacks:
        // treat them as "no goal" instead of indexing past the goal list.
        let n = goals.len() as u32;
        if self.goal[i] != NO_ID && self.goal[i] >= n {
            self.goal[i] = NO_ID;
            self.plan[i] = [NO_ID; PLAN_LEN];
        }
        if self.saved[i].goal != NO_ID && self.saved[i].goal >= n {
            self.saved[i].goal = NO_ID;
        }
        let ig = brain.interrupt_goal();
        // Interrupt edges first.
        if interrupt && !self.interrupted[i] && ig != NO_ID {
            self.saved[i] = Saved {
                goal: self.goal[i],
                target: self.target[i],
                step: self.step[i],
                progress: self.progress[i],
                pulses: self.pulses[i],
                left: if self.deadline[i] == u64::MAX {
                    u64::MAX
                } else {
                    self.deadline[i].saturating_sub(pulse)
                },
            };
            self.interrupted[i] = true;
            let target = goal_target(brain, ig, cand, extra);
            self.set_goal(brain, i, ig, target, pulse);
            self.change[i] = GoalChange::Interrupted;
            return;
        }
        if !interrupt && self.interrupted[i] {
            let s = self.saved[i];
            self.interrupted[i] = false;
            self.goal[i] = s.goal;
            self.target[i] = s.target;
            self.plan[i] = if s.goal == NO_ID {
                [NO_ID; PLAN_LEN]
            } else {
                goals[s.goal as usize].plan
            };
            self.step[i] = s.step;
            self.progress[i] = s.progress;
            self.pulses[i] = s.pulses;
            // A planned goal plans again from the facts it comes back to.
            self.mark_plan_needed(brain, i);
            // The paused time does not count against the deadline.
            self.deadline[i] = if s.left == u64::MAX {
                u64::MAX
            } else {
                pulse.saturating_add(s.left)
            };
            self.change[i] = GoalChange::Resumed;
            // Fall through: a resumed goal that is already complete or out of
            // time is re-picked now, like any other due goal.
        }
        if self.interrupted[i] {
            return; // Stay on interrupt_goal while the flag is up.
        }
        let g = self.goal[i];
        let due = if g == NO_ID
            || self.progress[i] >= goals[g as usize].complete_at
            || self.wants_met(brain, i, g)
        {
            Some(GoalChange::Picked)
        } else if pulse >= self.deadline[i] {
            Some(GoalChange::Deadline)
        } else {
            None
        };
        let Some(why) = due else {
            return;
        };
        let mut best = NO_ID;
        let mut best_u = f32::NEG_INFINITY;
        for (gi, def) in goals.iter().enumerate() {
            // A planned goal whose wants already hold has nothing to do.
            if gi as u32 == ig || self.wants_met(brain, i, gi as u32) {
                continue;
            }
            let u = def.bias
                + features
                    .iter()
                    .zip(&def.weights)
                    .map(|(x, w)| x * w)
                    .sum::<f32>();
            if u.is_finite() && (best == NO_ID || u > best_u) {
                best_u = u;
                best = gi as u32;
            }
        }
        if best == NO_ID {
            return;
        }
        let target = goal_target(brain, best, cand, extra);
        self.set_goal(brain, i, best, target, pulse);
        self.change[i] = why;
    }

    /// Plan clock helper: skip plan steps whose verb is not legal this pulse
    /// (masked or out of range), so a masked step cannot stall the plan.
    pub(crate) fn skip_illegal_steps(&mut self, brain: &Brain, i: usize, row_mask: &[f32]) {
        // A planned step is done by its effects, never skipped.
        if self.goal[i] == NO_ID || brain.planner().auto(self.goal[i]) {
            return;
        }
        let legal = |v: u32| {
            row_mask
                .get(v as usize)
                .is_some_and(|&m| crate::thinker::is_legal(m))
        };
        let len = self.plan[i].iter().take_while(|&&p| p != NO_ID).count();
        if len == 0 || !self.plan[i][..len].iter().any(|&p| legal(p)) {
            return;
        }
        while !legal(self.plan[i][self.step[i] as usize % len]) {
            self.step[i] = ((self.step[i] as usize + 1) % len) as u32;
        }
        self.step[i] = (self.step[i] as usize % len) as u32;
    }

    /// Goal term added to `verb`'s score for resident `i`.
    pub(crate) fn goal_bonus(&self, brain: &Brain, i: usize, verb: usize) -> f32 {
        let g = self.goal[i];
        if g == NO_ID {
            return 0.0;
        }
        let Some(def) = brain.goals().get(g as usize) else {
            return 0.0;
        };
        let plan_bonus = match self.plan[i].get(self.step[i] as usize) {
            Some(&p) if p as usize == verb => brain.plan_bonus(),
            _ => 0.0,
        };
        brain.goal_weight() * def.advance.get(verb).copied().unwrap_or(0.0) + plan_bonus
    }

    /// The memory term: each `remember` line whose event is among resident
    /// `i`'s last events adds its weight to its action's logit (times
    /// `(MEMORY_LEN - k) / MEMORY_LEN` with `fade`, `k` = how many events
    /// came after its newest occurrence).
    pub(crate) fn add_memory(&self, brain: &Brain, i: usize, logits: &mut [f32]) {
        let len = self.mem_len[i] as usize;
        if len == 0 {
            return;
        }
        let head = self.mem_head[i] as usize;
        for m in brain.remembers() {
            let newest = (0..len)
                .find(|&k| self.memory[i][(head + MEMORY_LEN - 1 - k) % MEMORY_LEN] == m.event);
            if let (Some(k), Some(l)) = (newest, logits.get_mut(m.action as usize)) {
                let f = if m.fade {
                    (MEMORY_LEN - k) as f32 / MEMORY_LEN as f32
                } else {
                    1.0
                };
                *l += m.weight * f;
            }
        }
    }

    /// The action clock: record that resident `i` executed `verb` this pulse.
    pub(crate) fn record_action(&mut self, brain: &Brain, i: usize, verb: usize) {
        let g = self.goal[i];
        if g == NO_ID {
            return;
        }
        let Some(def) = brain.goals().get(g as usize) else {
            return;
        };
        self.progress[i] += def.advance.get(verb).copied().unwrap_or(0.0).max(0.0);
        self.pulses[i] = self.pulses[i].saturating_add(1);
        if brain.planner().auto(g) {
            return; // A planned step advances when its effects hold.
        }
        let s = self.step[i] as usize;
        if s < PLAN_LEN && self.plan[i][s] as usize == verb {
            self.step[i] += 1;
            // Plan clock: refill when the last step is done.
            if self.step[i] as usize >= PLAN_LEN || self.plan[i][self.step[i] as usize] == NO_ID {
                self.step[i] = 0;
            }
        }
    }
}

impl LifeTable {
    /// The plan clock of a `plan auto` goal, for resident `i` (after its
    /// goal pass, before scoring). `inputs` is the row's input columns.
    ///
    /// 1. Steps whose effects all hold in the facts are done (in order).
    /// 2. A plan is needed when the status is `Pending`; when it is `Ready`
    ///    and a fact read by a remaining step's `pre` or a `want` differs
    ///    from the facts the plan predicted at this step (this covers the
    ///    next step's `pre` failing, a want met or lost early, and a
    ///    finished plan whose wants do not hold); or when it is `Failed` and
    ///    the facts changed since.
    /// 3. With a node budget, a row whose search could not be paid in full
    ///    (`budget - spent < plan_nodes`) is left `Pending` with its
    ///    previous plan (`plans_deferred`); otherwise the search runs and
    ///    its expansions are spent.
    ///
    /// Deterministic: the result depends on the brain, the facts and the
    /// inputs only (and, with a budget, on how much earlier rows spent).
    pub(crate) fn plan_pass_one(
        &mut self,
        brain: &Brain,
        i: usize,
        inputs: &[f32],
        planner: &mut Planner,
        report: &mut PlanReport,
        pulse: u64,
    ) {
        let pl = brain.planner();
        let g = self.goal[i];
        if !pl.auto(g) {
            return;
        }
        let goal = pl.goals[g as usize];
        let facts = self.facts[i] & pl.fact_mask();
        let len = self.plan[i].iter().take_while(|&&p| p != NO_ID).count();
        let act = |v: u32| pl.actions.get(v as usize).copied().unwrap_or_default();
        let why = match PlanStatus::from_u8(self.plan_status[i]) {
            PlanStatus::Ready => {
                // Done steps: their effects hold.
                while (self.step[i] as usize) < len
                    && act(self.plan[i][self.step[i] as usize]).done_in(facts)
                {
                    self.step[i] += 1;
                }
                // Never past the plan, whatever step the table was given:
                // the two slices below must hold.
                let k = (self.step[i] as usize).min(len);
                // What the plan expected now, and which facts it still reads.
                let mut expect = self.plan_facts[i];
                for &v in &self.plan[i][..k] {
                    expect = act(v).apply(expect);
                }
                let mut reads = goal.want_on | goal.want_off;
                for &v in &self.plan[i][k..len] {
                    reads |= act(v).pre_on | act(v).pre_off;
                }
                if (facts ^ expect) & reads == 0 {
                    return;
                }
                if k < len && !act(self.plan[i][k]).applies(facts) {
                    PlanWhy::StepFailed
                } else {
                    PlanWhy::FactChanged
                }
            }
            PlanStatus::Pending => PlanWhy::from_u8(self.plan_why[i]),
            PlanStatus::Failed => {
                if facts == self.plan_facts[i] {
                    return;
                }
                PlanWhy::FactChanged
            }
            PlanStatus::None => PlanWhy::GoalSet,
        };
        self.plan_why[i] = why as u8;
        if report.node_budget != 0
            && report.node_budget.saturating_sub(report.nodes_expanded) < pl.max_nodes
        {
            // Keep the previous plan; plan in a later call.
            self.plan_status[i] = PlanStatus::Pending as u8;
            report.plans_deferred += 1;
            return;
        }
        let r = planner.search(pl, facts, goal, inputs, brain.plan_len());
        report.nodes_expanded = report.nodes_expanded.saturating_add(r.expanded);
        self.plan_facts[i] = facts;
        self.plan_cost[i] = r.cost;
        self.plan_nodes[i] = r.expanded;
        self.plan_pulse[i] = pulse;
        self.plan_cap[i] = r.hit_node_cap;
        self.step[i] = 0;
        if r.found {
            self.plan[i] = r.steps;
            self.plan_status[i] = PlanStatus::Ready as u8;
            report.plans_made += 1;
        } else {
            self.plan[i] = [NO_ID; PLAN_LEN];
            self.plan_status[i] = PlanStatus::Failed as u8;
            report.plans_failed += 1;
        }
    }
}
