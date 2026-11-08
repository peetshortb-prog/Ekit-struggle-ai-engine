//! Bounded, deterministic planner (GOAP-like, brain format 18).
//!
//! A brain names up to [`MAX_FACTS`] boolean world facts (`facts = ...`),
//! gives actions preconditions, effects and a cost, and gives goals wanted
//! facts with `plan auto`:
//!
//! ```text
//! facts = has_medkit, door_open, player_healed, near_player
//! plan_nodes = 128
//!
//! action open_door
//!   pre !door_open
//!   eff door_open
//!   cost 1
//!
//! action fetch_medkit
//!   pre door_open, !has_medkit
//!   eff has_medkit
//!   cost 2
//!   cost_feature medkit_dist 0.1
//!
//! goal heal_player
//!   want player_healed
//!   plan auto
//! ```
//!
//! **Where the facts live.** The game reports each resident's facts as one
//! 64-bit word (bit `k` = fact `k` of `facts = ...`) in the life table
//! ([`crate::LifeTable::set_facts`], C `ekt_life_set_facts`), before the
//! life call. The candidates row has no word to spare, and plans are
//! resident state like the goal they serve.
//!
//! **Search.** A* over fact words, from the reported facts to any word where
//! every wanted fact holds. An action applies when its `pre` holds; it sets
//! its `eff` bits (`!x` clears). Bounds, all hard and clock-free:
//! * depth: at most the brain's `plan_len` steps (`1..=8`);
//! * nodes: at most `plan_nodes` expansions per search (`1..=`
//!   [`MAX_PLAN_NODES`], default [`DEFAULT_PLAN_NODES`]);
//! * per call: the thinker's node budget across rows
//!   ([`crate::CpuThinker::set_plan_budget`]).
//!
//! Search nodes are `(facts, depth)` pairs; a node is dropped when another
//! one with the same facts, no more depth and no more cost exists, so the
//! plan is the cheapest within `plan_len` steps whenever the node cap is not
//! hit. The heuristic is `ceil(unmet wanted facts / most wanted facts one
//! action fixes) * cheapest action cost`: admissible, so the first goal
//! popped is optimal. The open list is ordered by `f = g + h` (lower first),
//! then `g` (higher first: the deeper of two equal `f`), then the action
//! that made the node (lower id first), then the fact word, then the depth
//! (lower first): a total order, so no tie is left to memory layout. The
//! node index is a fixed-capacity open-addressing table with a fixed mixing
//! function (no random seed); it only answers "is this node there", never
//! decides an order. Costs are `f32` sums in step order (no fused
//! multiply-add, IEEE defaults from [`crate::fpenv`]): the same plan, cost
//! and node count on every machine.
//!
//! **Costs.** `cost <n>` (default 1) plus every `cost_feature <feature>
//! <weight> [curve ...] [times ...]` line times that row's input column, in
//! file order. A cost that is not finite drops the action from that row's
//! search; others are clamped to `MIN_PLAN_COST..=1e6`.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::brain::{Brain, MAX_UTILITY_WEIGHT, NO_ID, PLAN_LEN};
use crate::error::{CoreError, Result};

/// Most facts one brain may declare (`facts = ...`): one 64-bit word.
pub const MAX_FACTS: usize = 64;
/// Largest `plan_nodes` (expansions per search).
pub const MAX_PLAN_NODES: u32 = 1024;
/// `plan_nodes` of a brain that does not set it.
pub const DEFAULT_PLAN_NODES: u32 = 256;
/// Smallest cost a planner action can have (`1/1024`): the heuristic and
/// the search's termination need every step to cost something.
pub const MIN_PLAN_COST: f32 = 1.0 / 1024.0;
/// Most `cost_feature` lines one brain may have.
pub const MAX_COST_TERMS: usize = 256;
/// Most actions with an `eff` line (planner actions) one brain may have.
pub const MAX_PLAN_ACTIONS: usize = 64;

/// One action's planner lines. All zero (no `eff`) for an action the planner
/// never uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlanAction {
    /// Facts `pre` needs true.
    pub pre_on: u64,
    /// Facts `pre` needs false (`!x`).
    pub pre_off: u64,
    /// Facts `eff` sets.
    pub eff_on: u64,
    /// Facts `eff` clears (`!x`).
    pub eff_off: u64,
    /// `cost <n>` (default 1).
    pub cost: f32,
}

impl Default for PlanAction {
    fn default() -> Self {
        Self {
            pre_on: 0,
            pre_off: 0,
            eff_on: 0,
            eff_off: 0,
            cost: 1.0,
        }
    }
}

impl PlanAction {
    /// Does the planner use this action (it has an `eff` line)?
    pub fn is_planner(&self) -> bool {
        self.eff_on | self.eff_off != 0
    }

    /// Does `pre` hold in `s`?
    pub fn applies(&self, s: u64) -> bool {
        s & self.pre_on == self.pre_on && s & self.pre_off == 0
    }

    /// `s` after the action's effects.
    pub fn apply(&self, s: u64) -> u64 {
        (s | self.eff_on) & !self.eff_off
    }

    /// Do the action's effects already hold in `s`?
    pub fn done_in(&self, s: u64) -> bool {
        s & self.eff_on == self.eff_on && s & self.eff_off == 0
    }
}

/// A `cost_feature` line: `weight * input[input]` added to an action's cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CostTerm {
    /// Action id.
    pub action: u32,
    /// Input column (a feature, or a curve / `times` column).
    pub input: u32,
    /// Weight.
    pub weight: f32,
}

/// A goal's planner lines.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanGoal {
    /// `plan auto`: the planner fills the plan.
    pub auto: bool,
    /// Facts the goal wants true.
    pub want_on: u64,
    /// Facts the goal wants false (`!x`).
    pub want_off: u64,
}

impl PlanGoal {
    /// Do the wanted facts hold in `s`?
    pub fn met(&self, s: u64) -> bool {
        s & self.want_on == self.want_on && s & self.want_off == 0
    }

    /// Number of wanted facts that do not hold in `s`.
    pub fn unmet(&self, s: u64) -> u32 {
        ((self.want_on & !s) | (self.want_off & s)).count_ones()
    }
}

/// Everything a brain says to the planner. Empty (no facts) for a brain
/// without one.
#[derive(Clone, Debug, PartialEq)]
pub struct PlanDef {
    /// Fact names; bit `k` of a fact word is `facts[k]`.
    pub facts: Vec<String>,
    /// Per action (`len == action_count`, or empty without facts).
    pub actions: Vec<PlanAction>,
    /// `cost_feature` lines, in file order.
    pub cost_terms: Vec<CostTerm>,
    /// Per goal (`len == goal count`, or empty without facts).
    pub goals: Vec<PlanGoal>,
    /// `plan_nodes`: most expansions per search.
    pub max_nodes: u32,
}

impl Default for PlanDef {
    fn default() -> Self {
        Self {
            facts: Vec::new(),
            actions: Vec::new(),
            cost_terms: Vec::new(),
            goals: Vec::new(),
            max_nodes: DEFAULT_PLAN_NODES,
        }
    }
}

impl PlanDef {
    /// No facts declared (the brain has no planner).
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    /// Mask of the declared facts.
    pub fn fact_mask(&self) -> u64 {
        match self.facts.len() {
            0 => 0,
            64 => u64::MAX,
            n => (1u64 << n) - 1,
        }
    }

    /// Is goal `g` a `plan auto` goal?
    pub fn auto(&self, g: u32) -> bool {
        self.goals.get(g as usize).is_some_and(|p| p.auto)
    }

    /// Number of planner actions (with an `eff` line).
    pub fn planner_actions(&self) -> usize {
        self.actions.iter().filter(|a| a.is_planner()).count()
    }

    /// Check the definition against a brain's shape.
    pub(crate) fn validate(&self, n_actions: usize, n_goals: usize, n_inputs: usize) -> Result<()> {
        let bad = CoreError::InvalidBrain;
        if self.facts.is_empty() {
            if !self.actions.is_empty() || !self.goals.is_empty() || !self.cost_terms.is_empty() {
                return Err(bad("planner lines need 'facts = ...'"));
            }
            return Ok(());
        }
        if self.facts.len() > MAX_FACTS {
            return Err(bad("more than 64 facts"));
        }
        if self.max_nodes == 0 || self.max_nodes > MAX_PLAN_NODES {
            return Err(bad("plan_nodes out of range"));
        }
        if self.actions.len() != n_actions || self.goals.len() != n_goals {
            return Err(bad("planner lines do not fit the brain"));
        }
        let m = self.fact_mask();
        for a in &self.actions {
            let bits = a.pre_on | a.pre_off | a.eff_on | a.eff_off;
            if bits & !m != 0 || a.pre_on & a.pre_off != 0 || a.eff_on & a.eff_off != 0 {
                return Err(bad(
                    "an action's pre or eff names a fact twice or one the brain lacks",
                ));
            }
            if !a.cost.is_finite() || a.cost < 0.0 || a.cost > MAX_UTILITY_WEIGHT {
                return Err(bad("an action's cost is out of range"));
            }
        }
        if self.planner_actions() > MAX_PLAN_ACTIONS {
            return Err(bad("more than 64 actions with an eff line"));
        }
        if self.cost_terms.len() > MAX_COST_TERMS {
            return Err(bad("too many cost_feature lines"));
        }
        for t in &self.cost_terms {
            if t.action as usize >= n_actions
                || t.input as usize >= n_inputs
                || !t.weight.is_finite()
                || t.weight.abs() > MAX_UTILITY_WEIGHT
            {
                return Err(bad("a cost_feature line is out of range"));
            }
        }
        let any_planner = self.actions.iter().any(PlanAction::is_planner);
        for g in &self.goals {
            if (g.want_on | g.want_off) & !m != 0 || g.want_on & g.want_off != 0 {
                return Err(bad("a goal wants a fact twice or one the brain lacks"));
            }
            if g.auto != (g.want_on | g.want_off != 0) {
                return Err(bad("'plan auto' and 'want' go together"));
            }
            if g.auto && !any_planner {
                return Err(bad("'plan auto' needs an action with an 'eff' line"));
            }
        }
        Ok(())
    }

    /// Fact word as text: `door_open, !has_medkit` (only `mask` bits).
    pub fn facts_text(&self, on: u64, off: u64) -> String {
        let mut out = Vec::new();
        for (k, n) in self.facts.iter().enumerate() {
            if on >> k & 1 == 1 {
                out.push(n.clone());
            } else if off >> k & 1 == 1 {
                out.push(format!("!{n}"));
            }
        }
        out.join(", ")
    }
}

/// Action `a`'s cost for a row with input columns `inputs`: `cost` plus each
/// of its `cost_feature` terms in file order, clamped to
/// `MIN_PLAN_COST..=1e6`; `None` when the sum is not finite (the action is
/// left out of that row's search).
pub fn action_cost(def: &PlanDef, a: usize, inputs: &[f32]) -> Option<f32> {
    let mut c = def.actions.get(a)?.cost;
    for t in def.cost_terms.iter().filter(|t| t.action as usize == a) {
        c += t.weight * inputs.get(t.input as usize).copied().unwrap_or(0.0);
    }
    if !c.is_finite() {
        return None;
    }
    Some(c.clamp(MIN_PLAN_COST, MAX_UTILITY_WEIGHT))
}

/// What one search found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SearchResult {
    /// A plan was found (possibly empty: the wants already hold).
    pub found: bool,
    /// The search stopped at `plan_nodes` expansions without a plan.
    pub hit_node_cap: bool,
    /// The plan's action ids, [`NO_ID`] past `len`.
    pub steps: [u32; PLAN_LEN],
    /// Steps in the plan.
    pub len: u32,
    /// Sum of the steps' costs, in step order (0 without a plan).
    pub cost: f32,
    /// Nodes expanded.
    pub expanded: u32,
}

#[derive(Clone, Copy, Debug)]
struct Node {
    state: u64,
    g: f32,
    parent: u32,
    action: u16,
    depth: u8,
    closed: bool,
    slot: u32,
}

/// An open-list entry. `BinaryHeap` pops the greatest, so "greater" means
/// "expanded first": lower `f`, then higher `g`, then lower action id,
/// lower fact word, lower depth.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Entry {
    f: u32,
    g: u32,
    action: u16,
    state: u64,
    depth: u8,
    idx: u32,
}

impl Ord for Entry {
    fn cmp(&self, o: &Self) -> Ordering {
        o.f.cmp(&self.f)
            .then(self.g.cmp(&o.g))
            .then(o.action.cmp(&self.action))
            .then(o.state.cmp(&self.state))
            .then(o.depth.cmp(&self.depth))
            .then(o.idx.cmp(&self.idx))
    }
}

impl PartialOrd for Entry {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

const EMPTY: u32 = u32::MAX;
const ROOT_ACTION: u16 = u16::MAX;

fn mix(state: u64, depth: u8) -> u64 {
    // splitmix64's finalizer: a fixed function, no seed.
    let mut z = state ^ (u64::from(depth) << 58 | u64::from(depth));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// The planner's fixed scratch: node pool, open list and node index, sized
/// for a brain by [`Planner::for_brain`]; a search allocates nothing.
#[derive(Debug, Default)]
pub struct Planner {
    nodes: Vec<Node>,
    open: BinaryHeap<Entry>,
    table: Vec<u32>,
    acts: Vec<(u16, f32)>,
}

/// Nodes a search may create for `def`: the root and up to one per planner
/// action per expansion.
fn pool_for(def: &PlanDef) -> usize {
    1 + def.max_nodes as usize * def.planner_actions().max(1)
}

impl Planner {
    /// Scratch sized for `brain` (empty for a brain without a planner).
    pub fn for_brain(brain: &Brain) -> Result<Self> {
        let mut p = Self::default();
        p.ensure(brain.planner())?;
        Ok(p)
    }

    /// Grow the scratch for `def` if it is too small (a hot-swapped brain
    /// with a larger `plan_nodes` or more planner actions). Allocates only
    /// then.
    pub fn ensure(&mut self, def: &PlanDef) -> Result<()> {
        if def.is_empty() {
            return Ok(());
        }
        let n = pool_for(def);
        let cap = (2 * n).next_power_of_two();
        let oom = |_| CoreError::CapacityExceeded("not enough memory for the planner");
        if self.nodes.capacity() < n {
            self.nodes
                .try_reserve_exact(n - self.nodes.len())
                .map_err(oom)?;
        }
        if self.open.capacity() < n {
            self.open
                .try_reserve_exact(n - self.open.len())
                .map_err(oom)?;
        }
        if self.table.len() < cap {
            self.table
                .try_reserve_exact(cap - self.table.len())
                .map_err(oom)?;
            self.table.resize(cap, EMPTY);
        }
        if self.acts.capacity() < MAX_PLAN_ACTIONS {
            self.acts.try_reserve_exact(MAX_PLAN_ACTIONS).map_err(oom)?;
        }
        Ok(())
    }

    fn find(&self, state: u64, depth: u8) -> Option<u32> {
        let m = self.table.len() - 1;
        let mut s = mix(state, depth) as usize & m;
        loop {
            match self.table[s] {
                EMPTY => return None,
                i if self.nodes[i as usize].state == state
                    && self.nodes[i as usize].depth == depth =>
                {
                    return Some(i)
                }
                _ => s = (s + 1) & m,
            }
        }
    }

    fn insert(&mut self, node: Node) -> u32 {
        let m = self.table.len() - 1;
        let mut s = mix(node.state, node.depth) as usize & m;
        while self.table[s] != EMPTY {
            s = (s + 1) & m;
        }
        let idx = self.nodes.len() as u32;
        self.table[s] = idx;
        self.nodes.push(Node {
            slot: s as u32,
            ..node
        });
        idx
    }

    fn reset(&mut self) {
        for n in &self.nodes {
            self.table[n.slot as usize] = EMPTY;
        }
        self.nodes.clear();
        self.open.clear();
    }

    /// The cheapest plan of at most `max_depth` steps from `start` to a fact
    /// word where `goal`'s wants hold, expanding at most `def.max_nodes`
    /// nodes. `inputs` is the row's input columns (for `cost_feature`).
    /// Deterministic; allocates nothing when the scratch was sized by
    /// [`Self::ensure`] for `def`.
    pub fn search(
        &mut self,
        def: &PlanDef,
        start: u64,
        goal: PlanGoal,
        inputs: &[f32],
        max_depth: u32,
    ) -> SearchResult {
        let mut res = SearchResult {
            found: false,
            hit_node_cap: false,
            steps: [NO_ID; PLAN_LEN],
            len: 0,
            cost: 0.0,
            expanded: 0,
        };
        if goal.met(start) {
            res.found = true;
            return res;
        }
        if def.is_empty() || self.ensure(def).is_err() {
            return res;
        }
        // The row's usable actions and their costs, in action id order.
        self.acts.clear();
        let mut min_cost = f32::INFINITY;
        let mut most_fixed = 0u32;
        for (a, pa) in def.actions.iter().enumerate() {
            if !pa.is_planner() || self.acts.len() >= MAX_PLAN_ACTIONS {
                continue;
            }
            let Some(c) = action_cost(def, a, inputs) else {
                continue;
            };
            self.acts.push((a as u16, c));
            min_cost = min_cost.min(c);
            most_fixed = most_fixed
                .max(((pa.eff_on & goal.want_on) | (pa.eff_off & goal.want_off)).count_ones());
        }
        if most_fixed == 0 {
            return res; // No action moves a wanted fact.
        }
        let h = |s: u64| goal.unmet(s).div_ceil(most_fixed) as f32 * min_cost;
        let max_depth = max_depth.min(PLAN_LEN as u32) as u8;
        self.reset();
        let root = self.insert(Node {
            state: start,
            g: 0.0,
            parent: EMPTY,
            action: ROOT_ACTION,
            depth: 0,
            closed: false,
            slot: 0,
        });
        self.open.push(Entry {
            f: h(start).to_bits(),
            g: 0,
            action: ROOT_ACTION,
            state: start,
            depth: 0,
            idx: root,
        });
        while let Some(e) = self.open.pop() {
            let n = self.nodes[e.idx as usize];
            if n.closed || n.g.to_bits() != e.g {
                continue; // stale entry
            }
            if goal.met(n.state) {
                // Walk back to the root.
                let mut len = n.depth as usize;
                res.len = len as u32;
                let mut i = e.idx;
                while self.nodes[i as usize].parent != EMPTY {
                    len -= 1;
                    res.steps[len] = u32::from(self.nodes[i as usize].action);
                    i = self.nodes[i as usize].parent;
                }
                // `g` is the steps' costs summed in step order.
                res.cost = n.g;
                res.found = true;
                return res;
            }
            if res.expanded >= def.max_nodes {
                res.hit_node_cap = true;
                return res;
            }
            res.expanded += 1;
            self.nodes[e.idx as usize].closed = true;
            if n.depth >= max_depth {
                continue;
            }
            let d2 = n.depth + 1;
            for k in 0..self.acts.len() {
                let (a, c) = self.acts[k];
                let pa = &def.actions[a as usize];
                if !pa.applies(n.state) {
                    continue;
                }
                let s2 = pa.apply(n.state);
                if s2 == n.state {
                    continue;
                }
                let g2 = n.g + c;
                // Dominated by a node with the same facts, no more depth and
                // no more cost?
                let mut same = None;
                let mut dominated = false;
                for d in 0..=d2 {
                    if let Some(j) = self.find(s2, d) {
                        let o = self.nodes[j as usize];
                        if o.g <= g2 {
                            dominated = true;
                            break;
                        }
                        if d == d2 {
                            same = Some(j);
                        }
                    }
                }
                if dominated {
                    continue;
                }
                let node = Node {
                    state: s2,
                    g: g2,
                    parent: e.idx,
                    action: a,
                    depth: d2,
                    closed: false,
                    slot: 0,
                };
                let idx = match same {
                    Some(j) => {
                        let slot = self.nodes[j as usize].slot;
                        self.nodes[j as usize] = Node { slot, ..node };
                        j
                    }
                    None => {
                        if self.nodes.len() >= self.nodes.capacity() {
                            continue; // Never with a sized scratch.
                        }
                        self.insert(node)
                    }
                };
                if self.open.len() >= self.open.capacity() {
                    continue; // Never with a sized scratch.
                }
                self.open.push(Entry {
                    f: (g2 + h(s2)).to_bits(),
                    g: g2.to_bits(),
                    action: a,
                    state: s2,
                    depth: d2,
                    idx,
                });
            }
        }
        res
    }
}

/// What the planner did in one decision call (C `EktPlanReport`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanReport {
    /// Searches that found a plan.
    pub plans_made: u32,
    /// Searches that found none (no plan within `plan_len` steps, or the
    /// node cap was hit).
    pub plans_failed: u32,
    /// Rows that needed a plan but were left for a later call because the
    /// call's node budget could not cover a full search; they keep their
    /// previous plan.
    pub plans_deferred: u32,
    /// Nodes expanded by every search of the call.
    pub nodes_expanded: u32,
    /// The call's node budget (`0` = none).
    pub node_budget: u32,
    /// Reserved, `0`.
    pub reserved: u32,
}

/// A resident's plan state (C `EKT_PLAN_*`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlanStatus {
    /// The goal is not `plan auto` (or there is no goal).
    #[default]
    None = 0,
    /// The plan in the plan slots is current.
    Ready = 1,
    /// A plan is needed and not made yet (the goal just changed, or the
    /// call's node budget ran out); the plan slots hold the previous plan.
    Pending = 2,
    /// The last search found no plan; it is retried when the facts change.
    Failed = 3,
}

impl PlanStatus {
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Ready,
            2 => Self::Pending,
            3 => Self::Failed,
            _ => Self::None,
        }
    }
}

/// Why the resident's current plan was made (C `EKT_PLAN_WHY_*`).
#[repr(u32)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PlanWhy {
    /// No plan was made yet.
    #[default]
    None = 0,
    /// The goal was picked, interrupted into, or resumed.
    GoalSet = 1,
    /// The next step's `pre` no longer held in the facts.
    StepFailed = 2,
    /// A fact the plan read (a later step's `pre` or a `want`) is not what
    /// the plan expected at this step, or a failed search's facts changed.
    FactChanged = 3,
}

impl PlanWhy {
    pub(crate) fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::GoalSet,
            2 => Self::StepFailed,
            3 => Self::FactChanged,
            _ => Self::None,
        }
    }

    /// Lower-case name for text.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::GoalSet => "goal set",
            Self::StepFailed => "next step's pre failed",
            Self::FactChanged => "a fact the plan read changed",
        }
    }
}

/// One resident's planner state (C `EktPlanInfo`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PlanInfo {
    /// The facts the game last reported (`ekt_life_set_facts`).
    pub facts: u64,
    /// The facts the current plan (or failed search) started from.
    pub plan_facts: u64,
    /// The pulse the plan was made.
    pub planned_pulse: u64,
    /// [`PlanStatus`] code.
    pub status: u32,
    /// [`PlanWhy`] code.
    pub why: u32,
    /// The plan's cost (sum of its steps' costs, in step order).
    pub cost: f32,
    /// Nodes the search that made it expanded.
    pub nodes_expanded: u32,
    /// Non-zero when that search stopped at `plan_nodes` without a plan.
    pub hit_node_cap: u32,
    /// Reserved, `0`.
    pub reserved: u32,
}
