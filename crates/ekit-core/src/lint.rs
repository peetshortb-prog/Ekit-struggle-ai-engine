//! Brain lint: lines that load fine but will not do what they look like.
//!
//! [`lint`] never refuses a brain (the loader does that); it lists what a
//! designer would want to know before shipping one. Each message starts
//! with the line it is about (`line 12: ...`, or `line 3 (base.brain line
//! 12): ...` for an included file) when the brain was read from text.
//!
//! * `min-format`: the brain declares a `min_format` below the feature
//!   level a construct it uses needs ([`format_needs`] lists each construct
//!   and its level): an engine that only knows the declared level would
//!   refuse the file, so the declaration promises something false.
//! * `life-only`: `remember` lines and `goal` blocks are read only by a
//!   think call that is given a life table (`ThinkArgs::life`, C
//!   `ekt_think` with `life`).
//!   A plain think call scores the brain without them.
//! * `unread-feature`: a feature no action, style, goal, `consider` line or
//!   `times` reads with a non-zero weight. The game still has to send it.
//! * `unread-target-feature`: the same for a target feature.
//! * `unused-event`: an event no `remember` line uses; `ekt_life_event`
//!   calls for it change nothing.
//! * `squad-only`: `token`, `role` and target hysteresis lines are read only
//!   by the squad path (`CpuThinker::think_squad`, C
//!   `ekt_thinker_think_squad`). A plain think call ignores them.
//! * `unused-token`: a token pool no action's `needs_token` names.
//! * `token-on-supervisor`: `safe_action` or `survive_action` needs a token,
//!   so the supervisor's fallback can itself be refused.
//! * `no-default-role`: every role has a `max`, so members past the sum of
//!   the maxes get no role (and no `only_role` verb); end with a role
//!   without `max`.
//! * `unreachable-role`: a role after one without `max`, which never gets a
//!   member.
//! * `unused-role`: a role no `role_bias` or `only_role` line names.
//! * `role-limited-supervisor`: `safe_action` or `survive_action` is
//!   limited by `only_role`, so NPCs without those roles can not fall back.
//! * `never-legal`: a verb that is vetoed in every situation: a `consider`
//!   line whose curve is 0 over the feature's whole range (or, under
//!   `scoring = considerations`, `weight 0` in every style). Not even the
//!   supervisor can play it.
//! * `never-wins`: a verb whose best possible score is below another
//!   verb's worst in every style, so whenever both are legal it loses (with
//!   `variety = N`, below N other verbs). `safe_action` and
//!   `survive_action` are exempt: the supervisor plays them anyway.
//! * `curve-range`: a curve whose parameters sit outside the feature's
//!   declared range: a `step` that is always 0 or 1, a `logistic` midpoint
//!   outside the range, a `clamp` that clamps nothing, `points` breakpoints
//!   the feature never reaches, or a curve that is constant there.
//! * `idle-style`: a style block, or one line of it, that changes nothing.
//! * `saturating-weights`: (utility) a verb whose score spans more than 20
//!   over the declared ranges: past a gap of about 10 the softmax gives one
//!   verb ~100%, so `confidence_threshold`, `variety` and the score bars
//!   stop telling verbs apart.
//! * `twin-actions`: two verbs with identical lines: under utility they
//!   split one verb's probability between them; under considerations the
//!   later one never wins.
//! * `idle-variety`: `variety` under `scoring = considerations` with
//!   `temperature = 0`: all the probability is on the best verb, so there
//!   is nothing to vary.
//! * `unreachable-mode`: a mode no chain of transitions from the initial
//!   mode leads to (a game may still send it as `mode_id`, but the brain
//!   never enters it).
//! * `mode-no-legal`: a mode whose `legal` verbs are all vetoed in every
//!   situation (`never-legal`): a row in it has nothing legal and keeps its
//!   last decision.
//! * `mode-no-exit`: a reachable mode no transition leaves: once in it, an
//!   NPC stays.
//! * `min-stay-exit`: a `min_stay` that holds nothing back (every way out
//!   is an `interrupt` transition, which ignores it) or that is longer than
//!   an exit's own `after`, so that `after` never matters.
//! * `mode-condition-range`: a transition condition that is never true (the
//!   transition never fires) or always true (the condition changes nothing)
//!   over the feature's declared range.
//! * `idle-mode-bias`: a mode's `bias` line for a verb its `legal` line
//!   leaves out.
//! * `routine-only`: needs and orders are read only by routine calls
//!   (`CpuThinker::think_batch_routine`, C `ekt_thinker_think_routine`); a
//!   plain call reads every need as 0 and no order.
//! * `schedule-overlap`: a schedule block whose hours an earlier block
//!   (for the same styles) already holds in part: the first block wins
//!   there, so the later one never applies in the overlap.
//! * `schedule-gap`: hours of the schedule's period no block holds (for
//!   some style): a row then has no block and nothing of the schedule
//!   applies.
//! * `need-unsatisfied`: a need no verb satisfies (no `satisfied_by`): it
//!   only rises and sits at 1.
//! * `need-unread`: a need no action reads (no `need <name>` term).
//!
//! [`lint_orders`] checks the brains of a chain of command together:
//! `order-unread` (an order one brain issues and no brain reads with a
//! `when order` line) and `order-never-issued` (a `when order` line for an
//! order no brain issues).
//! * `unreachable-want`: a `plan auto` goal wants a fact value (`x` or
//!   `!x`) that no action's `eff` makes: the planner can only find a plan
//!   while the game already reports it.
//! * `impossible-pre`: an action's `pre` needs a fact value no `eff` makes,
//!   so the planner can use the action only while the game reports that
//!   value (never after a step that changed it); or a `pre` on an action
//!   with no `eff`, which the planner never uses.
//! * `fact-never-set`: a declared fact no `eff` line sets or clears: only
//!   the game changes it (and, when nothing reads it either, it is unused).
//!
//! The score checks use the declared ranges (`range <feature> <lo> <hi>`,
//! `target_range <name> <lo> <hi>` in the header); a feature without one may
//! take any value, except where a curve bounds it. They assume the game
//! nominates targets the way the brain's target lines expect and count the
//! switch, goal and memory terms at their extremes.
//!
//! A trained multi-layer brain has no per-feature lines, so only
//! `life-only` and `unused-event` apply to it.

use crate::brain::{
    consideration_factor, consideration_mod_factor, Brain, Scoring, MAX_TARGET_FEATURES,
    MAX_TOTAL_TARGET_FEATURES,
};
use crate::curve::CurveKind;
use crate::modes::{CmpOp, Condition};

/// One lint finding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Warning {
    /// Stable short code (`life-only`, `unread-feature`, ...).
    pub code: &'static str,
    /// A plain sentence naming the line or name.
    pub message: String,
}

/// One construct a brain uses and the lowest `min_format` (brain feature
/// level, `spec/brain-v1.md` section 14) an engine needs to read it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FormatNeed {
    /// The level it needs.
    pub level: u32,
    /// What it is, in the brain file's own words (`` `consider` lines ``).
    pub what: &'static str,
    /// Its first line in the text (0 when the brain was not read from
    /// text, or the construct has no line of its own).
    pub line: usize,
}

/// Every construct `brain` uses whose feature level is above 1, with the
/// level it needs, lowest level first (one entry per construct: its first
/// line). The highest `level` is the lowest `min_format` the brain can
/// truthfully declare; [`lint`] warns (`min-format`) when it declares less.
/// The levels are `spec/brain-v1.md` section 14's, and 16 to 18 for the
/// squad, routine and planner sections that came after it.
pub fn format_needs(brain: &Brain) -> Vec<FormatNeed> {
    let lines = &brain.annotations().lines;
    let first = |v: &[usize]| v.iter().copied().find(|&l| l > 0).unwrap_or(0);
    let mut out = Vec::new();
    let mut need = |level: u32, what: &'static str, used: bool, line: usize| {
        if used {
            out.push(FormatNeed { level, what, line });
        }
    };
    let fc = brain.feature_count();
    let cols = brain.feature_count()..brain.input_count();
    let a = brain.action_count() as usize;
    need(
        3,
        "`target_features` and action `target` lines",
        !brain.target_feature_names().is_empty(),
        lines.target_features,
    );
    need(
        4,
        "`goal` blocks",
        !brain.goals().is_empty(),
        first(&lines.goals),
    );
    need(
        6,
        "`plan_len`",
        brain.plan_len() != crate::brain::DEFAULT_PLAN_LEN as u32,
        0,
    );
    need(
        7,
        "goal `target` lines",
        brain
            .goals()
            .iter()
            .any(|g| g.target_weights.iter().any(|&w| w != 0.0)),
        first(&lines.goals),
    );
    // The first line of a derived column that has a curve (or `times`).
    let col_line = |times: bool| {
        cols.clone()
            .filter(|&c| {
                if times {
                    brain.input_times(c).is_some()
                } else {
                    brain.input_curve(c).is_some()
                }
            })
            .filter_map(|c| lines.curves.get((c - fc) as usize).copied())
            .find(|&l| l > 0)
            .unwrap_or(0)
    };
    need(
        8,
        "response curves on `feature` lines",
        cols.clone().any(|c| brain.input_curve(c).is_some()),
        col_line(false),
    );
    // No line of its own is kept: the first such action's line.
    let switching = (0..a)
        .find(|&v| brain.verb_switch_cost_override(v).is_some() || brain.keep_bonus(v) != 0.0);
    need(
        9,
        "per-action `switch_cost` or `keep_bonus`",
        switching.is_some(),
        switching
            .and_then(|v| lines.actions.get(v).copied())
            .unwrap_or(0),
    );
    need(
        9,
        "`consider` lines",
        !brain.considers().is_empty(),
        first(&lines.considers),
    );
    need(
        10,
        "`min_commit` or `cooldown`",
        brain.has_verb_timing(),
        lines
            .min_commit
            .iter()
            .chain(&lines.cooldown)
            .map(|&(_, l)| l)
            .filter(|&l| l > 0)
            .min()
            .unwrap_or(0),
    );
    need(
        10,
        "curves on `target` lines",
        !brain.target_curves().is_empty(),
        first(&lines.target_curves),
    );
    need(
        11,
        "`events` and `remember` lines",
        !brain.event_names().is_empty() || !brain.remembers().is_empty(),
        first(&lines.remembers),
    );
    need(12, "`variety`", brain.variety() != 1, lines.variety);
    need(
        13,
        "`times` on `feature` lines",
        cols.clone().any(|c| brain.input_times(c).is_some()),
        col_line(true),
    );
    need(
        14,
        "`scoring = considerations`",
        brain.scoring() == crate::brain::Scoring::Considerations,
        0,
    );
    need(15, "`modes`", brain.has_modes(), lines.modes);
    let co = brain.coordination();
    need(
        16,
        "squad lines (`token`, `role`, target hysteresis)",
        !co.tokens.is_empty()
            || !co.roles.is_empty()
            || co.target_switch_cost != 0.0
            || co.target_keep_bonus != 0.0,
        0,
    );
    need(
        17,
        "routine lines (`schedule`, `need`, orders)",
        !brain.routine().is_empty(),
        0,
    );
    need(
        18,
        "the planner (`facts`, `pre`, `want`, `plan auto`)",
        brain.has_planner(),
        lines.facts,
    );
    need(
        20,
        "more than 4 `target_features`",
        brain.target_feature_names().len() > MAX_TARGET_FEATURES,
        lines.target_features,
    );
    out.sort_by_key(|n| n.level);
    out
}

/// A logit's widest possible span before the softmax is all-or-nothing.
const SATURATION_SPAN: f64 = 20.0;

/// A closed interval of possible values (`-inf` / `+inf` = unbounded).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Iv {
    lo: f64,
    hi: f64,
}

impl Iv {
    const ALL: Iv = Iv {
        lo: f64::NEG_INFINITY,
        hi: f64::INFINITY,
    };

    fn pt(x: f64) -> Iv {
        Iv { lo: x, hi: x }
    }

    fn new(a: f64, b: f64) -> Iv {
        if a.is_nan() || b.is_nan() {
            return Iv::ALL;
        }
        Iv {
            lo: a.min(b),
            hi: a.max(b),
        }
    }

    fn finite(self) -> bool {
        self.lo.is_finite() && self.hi.is_finite()
    }

    fn add(self, o: Iv) -> Iv {
        let lo = self.lo + o.lo;
        let hi = self.hi + o.hi;
        Iv {
            lo: if lo.is_nan() { f64::NEG_INFINITY } else { lo },
            hi: if hi.is_nan() { f64::INFINITY } else { hi },
        }
    }

    fn mul(self, o: Iv) -> Iv {
        let p = [
            self.lo * o.lo,
            self.lo * o.hi,
            self.hi * o.lo,
            self.hi * o.hi,
        ];
        if p.iter().any(|v| v.is_nan()) {
            return Iv::ALL;
        }
        Iv {
            lo: p.iter().copied().fold(f64::INFINITY, f64::min),
            hi: p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }

    fn scale(self, w: f64) -> Iv {
        if w == 0.0 {
            Iv::pt(0.0)
        } else {
            self.mul(Iv::pt(w))
        }
    }

    fn hull(self, o: Iv) -> Iv {
        Iv {
            lo: self.lo.min(o.lo),
            hi: self.hi.max(o.hi),
        }
    }
}

fn range_iv(r: Option<(f32, f32)>) -> Iv {
    r.map_or(Iv::ALL, |(lo, hi)| Iv::new(f64::from(lo), f64::from(hi)))
}

/// The curve's possible outputs for inputs in `x`.
fn curve_iv(kind: &CurveKind, x: Iv) -> Iv {
    let at = |v: f64| f64::from(kind.apply(v as f32));
    match kind {
        CurveKind::Clamp { lo, hi } => {
            let (lo, hi) = (f64::from(*lo), f64::from(*hi));
            Iv::new(x.lo.clamp(lo, hi), x.hi.clamp(lo, hi))
        }
        CurveKind::Step { at } => {
            let at = f64::from(*at);
            if x.hi < at {
                Iv::pt(0.0)
            } else if x.lo >= at {
                Iv::pt(1.0)
            } else {
                Iv::new(0.0, 1.0)
            }
        }
        CurveKind::Logistic { k, .. } => {
            // Monotonic; an unbounded end is the curve's limit.
            let end = |v: f64| {
                if v.is_finite() {
                    at(v)
                } else if (v > 0.0) == (*k > 0.0) {
                    1.0
                } else {
                    0.0
                }
            };
            Iv::new(end(x.lo), end(x.hi))
        }
        CurveKind::Points(pts) => {
            let (x0, xn) = (f64::from(pts[0].0), f64::from(pts[pts.len() - 1].0));
            let mut out = Iv::new(at(x.lo.clamp(x0, xn)), at(x.hi.clamp(x0, xn)));
            for &(px, py) in pts {
                let px = f64::from(px);
                if px >= x.lo && px <= x.hi {
                    out = out.hull(Iv::pt(f64::from(py)));
                }
            }
            out
        }
    }
}

/// A response clamped to `0..=1`, as the engine reads a consideration.
fn clamp01(x: Iv) -> Iv {
    Iv::new(x.lo.clamp(0.0, 1.0), x.hi.clamp(0.0, 1.0))
}

/// `consideration_factor` is increasing in its response: the bounds map.
fn factor_iv(r: Iv, m: f32) -> Iv {
    let f = |v: f64| f64::from(consideration_factor(v as f32, m));
    Iv::new(f(r.lo), f(r.hi))
}

struct Ctx<'a> {
    brain: &'a Brain,
    a: usize,
    tf: usize,
}

impl Ctx<'_> {
    fn at(&self, line: usize) -> String {
        match self.brain.annotations().label(line) {
            Some(l) => format!("{l}: "),
            None => String::new(),
        }
    }

    fn name(&self, v: usize) -> &str {
        &self.brain.action_names()[v]
    }

    fn action_line(&self, v: usize) -> String {
        self.at(self
            .brain
            .annotations()
            .lines
            .actions
            .get(v)
            .copied()
            .unwrap_or(0))
    }

    /// The possible values of input column `col`.
    fn col_iv(&self, col: usize) -> Iv {
        let b = self.brain;
        let f = b.input_feature(col as u32) as usize;
        let mut x = range_iv(b.feature_range(f));
        if let Some(k) = b.input_curve(col as u32) {
            x = curve_iv(k, x);
        }
        if let Some(t) = b.input_times(col as u32) {
            x = x.mul(range_iv(b.feature_range(t as usize)));
        }
        x
    }

    /// The response interval (clamped to 0..1) of target line `k` of `v`.
    fn target_response(&self, v: usize, k: usize) -> Iv {
        let b = self.brain;
        let x = range_iv(b.target_feature_range(k));
        let y = match b.target_curve(v as u32, k as u32) {
            Some(c) => curve_iv(c, x),
            None => x,
        };
        clamp01(y)
    }

    /// Switch, goal and memory terms of verb `v` at their extremes.
    fn extra_iv(&self, v: usize) -> Iv {
        let b = self.brain;
        let mut iv = Iv::pt(0.0);
        let mut sw = Iv::pt(0.0);
        let c = f64::from(b.verb_switch_cost(v));
        if c > 0.0 {
            sw = sw.hull(Iv::pt(-c));
        }
        let k = f64::from(b.keep_bonus(v));
        if k > 0.0 {
            sw = sw.hull(Iv::pt(k));
        }
        iv = iv.add(sw);
        let mut goal = Iv::pt(0.0);
        for (gi, g) in b.goals().iter().enumerate() {
            let mut t = f64::from(b.goal_weight()) * f64::from(g.advance[v]);
            goal = goal.hull(Iv::pt(t));
            // A planner action may be any `plan auto` goal's next step.
            let planned = b.planner().auto(gi as u32)
                && b.planner().actions.get(v).is_some_and(|a| a.is_planner());
            if g.plan.contains(&(v as u32)) || planned {
                t += f64::from(b.plan_bonus());
                goal = goal.hull(Iv::pt(t));
            }
        }
        iv = iv.add(goal);
        let mut mem = Iv::pt(0.0);
        for m in b.remembers().iter().filter(|m| m.action as usize == v) {
            let w = f64::from(m.weight);
            mem = Iv::new(mem.lo + w.min(0.0), mem.hi + w.max(0.0));
        }
        // A mode's bias line, in whichever mode the NPC is.
        let mut mode = Iv::pt(0.0);
        for m in &b.modes().modes {
            for &(u, w) in &m.bias {
                if u as usize == v {
                    mode = mode.hull(Iv::pt(f64::from(w)));
                }
            }
        }
        // Routine terms: a block's or an order's bias (or the cost of an
        // ignored order) in whichever block or order applies, and each need
        // term over the need's whole range.
        let rt = b.routine();
        let mut block = Iv::pt(0.0);
        for bl in rt.schedule.iter().flat_map(|s| &s.blocks) {
            for &(u, w) in &bl.effect.bias {
                if u as usize == v {
                    block = block.hull(Iv::pt(f64::from(w)));
                }
            }
        }
        let mut order = Iv::pt(0.0);
        for r in &rt.order_rules {
            let mut t = 0.0;
            for &(u, w) in &r.effect.bias {
                if u as usize == v {
                    t += f64::from(w);
                }
            }
            order = order.hull(Iv::pt(t));
            if let (Some(l), Some(o)) = (&r.effect.legal, &rt.ignore) {
                if !l[v] {
                    order = order.hull(Iv::pt(t - f64::from(o.cost)));
                }
            }
        }
        let mut need = Iv::pt(0.0);
        for t in rt.need_terms.iter().filter(|t| t.action as usize == v) {
            let x = Iv::new(0.0, 1.0);
            let y = t.curve.as_ref().map_or(x, |c| curve_iv(c, x));
            need = need.add(y.scale(f64::from(t.weight)));
        }
        iv.add(mem).add(mode).add(block).add(order).add(need)
    }

    /// Utility: verb `v`'s feature terms (bias + weighted columns) in
    /// `style`.
    fn feature_logit(&self, style: u32, v: usize) -> Iv {
        let b = self.brain;
        let w = b.layer_weights_styled(style, 0).unwrap_or(&[]);
        let bias = b.layer_bias_styled(style, 0).unwrap_or(&[]);
        let mut iv = Iv::pt(f64::from(bias.get(v).copied().unwrap_or(0.0)));
        for col in 0..b.input_count() as usize {
            let wv = w.get(col * self.a + v).copied().unwrap_or(0.0);
            if wv != 0.0 {
                iv = iv.add(self.col_iv(col).scale(f64::from(wv)));
            }
        }
        iv
    }

    /// Utility: verb `v`'s target term relative to the best game score,
    /// hulled with 0 (no target nominated).
    fn target_logit(&self, style: u32, v: usize) -> Iv {
        let tw = self.brain.target_weights_styled(style).unwrap_or(&[]);
        let mut iv = Iv::pt(0.0);
        let mut any = false;
        for k in 0..self.tf {
            let w = tw.get(v * self.tf + k).copied().unwrap_or(0.0);
            if w != 0.0 {
                any = true;
                let x = range_iv(self.brain.target_feature_range(k));
                let x = match self.brain.target_curve(v as u32, k as u32) {
                    Some(c) => curve_iv(c, x),
                    None => x,
                };
                iv = iv.add(x.scale(f64::from(w)));
            }
        }
        if any {
            iv.hull(Iv::pt(0.0))
        } else {
            Iv::pt(0.0)
        }
    }

    /// The range of verb `v`'s `consider` gate (utility: their product).
    fn gate_iv(&self, v: usize) -> Iv {
        let mut iv = Iv::pt(1.0);
        for c in self
            .brain
            .considers()
            .iter()
            .filter(|c| c.action as usize == v)
        {
            let x = range_iv(self.brain.feature_range(c.feature as usize));
            iv = iv.mul(clamp01(curve_iv(&c.kind, x)));
        }
        iv
    }

    /// Considerations: verb `v`'s `weight * product` in `style`, the upper
    /// bound leaving target lines out (no target nominated skips them).
    fn cons_base(&self, style: u32, v: usize) -> Iv {
        let b = self.brain;
        let m = consideration_mod_factor(b.consideration_count(v));
        let mut lo = 1.0f64;
        let mut hi = 1.0f64;
        for c in b.considers().iter().filter(|c| c.action as usize == v) {
            let x = range_iv(b.feature_range(c.feature as usize));
            let f = factor_iv(clamp01(curve_iv(&c.kind, x)), m);
            lo *= f.lo;
            hi *= f.hi;
        }
        for k in 0..self.tf {
            if b.target_weight(v, k) != 0.0 {
                lo *= factor_iv(self.target_response(v, k), m).lo;
            }
        }
        let w = f64::from(b.action_weight(style, v).unwrap_or(1.0));
        Iv::new(lo * w, hi * w)
    }

    /// Verb `v`'s whole score interval in `style`, and whether it can be
    /// vetoed (a zero gate or a zero considerations product).
    fn score(&self, style: u32, v: usize) -> (Iv, bool) {
        if self.brain.scoring() == Scoring::Considerations {
            let base = self.cons_base(style, v);
            (base.add(self.extra_iv(v)), base.lo <= 0.0)
        } else {
            let iv = self
                .feature_logit(style, v)
                .add(self.target_logit(style, v))
                .add(self.extra_iv(v));
            // A gate below 1 scales the probability down: such a verb does
            // not dominate reliably.
            (iv, self.gate_iv(v).lo < 1.0)
        }
    }
}

/// Everything about `brain` that loads but may not do what it looks like.
/// Empty for a clean brain.
pub fn lint(brain: &Brain) -> Vec<Warning> {
    let mut out = Vec::new();
    let mut warn = |code, message: String| out.push(Warning { code, message });
    let lines = &brain.annotations().lines;
    let cx = Ctx {
        brain,
        a: brain.action_count() as usize,
        tf: brain
            .target_feature_names()
            .len()
            .min(MAX_TOTAL_TARGET_FEATURES),
    };

    // A declared min_format below what the lines need: an engine of that
    // format refuses them (or, for the few without a binary trace, reads
    // the brain as something it is not). One warning per construct.
    let declared = brain.min_abi();
    for n in format_needs(brain)
        .into_iter()
        .filter(|n| n.level > declared)
    {
        warn(
            "min-format",
            format!(
                "{}declares min_format {declared} but uses {}, which needs {}: set min_format = {} (the highest level a line needs)",
                cx.at(n.line),
                n.what,
                n.level,
                format_needs(brain).last().map_or(n.level, |m| m.level)
            ),
        );
    }

    if !brain.remembers().is_empty() {
        warn(
            "life-only",
            format!(
                "{}{} remember line(s) are read only by a think call given a life table (ekt_think with `life`; Rust ThinkArgs::life); a call without one ignores them",
                cx.at(lines.remembers.first().copied().unwrap_or(0)),
                brain.remembers().len()
            ),
        );
    }
    if !brain.goals().is_empty() {
        warn(
            "life-only",
            format!(
                "{}{} goal block(s) are read only by a think call given a life table (ekt_think with `life`; Rust ThinkArgs::life); a call without one ignores them",
                cx.at(lines.goals.first().copied().unwrap_or(0)),
                brain.goals().len()
            ),
        );
    }

    let a = cx.a;
    if brain.num_layers() == 1 {
        let fc = brain.feature_count() as usize;
        let cols = brain.input_count() as usize;
        let mut read = vec![false; fc];
        let mark_col = |read: &mut Vec<bool>, col: usize| {
            let f = brain.input_feature(col as u32) as usize;
            if f < fc {
                read[f] = true;
            }
            if let Some(t) = brain.input_times(col as u32) {
                if (t as usize) < fc {
                    read[t as usize] = true;
                }
            }
        };
        for st in 0..brain.style_count() {
            if let Some(w) = brain.layer_weights_styled(st, 0) {
                for col in 0..cols {
                    if w[col * a..(col + 1) * a].iter().any(|&x| x != 0.0) {
                        mark_col(&mut read, col);
                    }
                }
            }
        }
        for g in brain.goals() {
            for (col, &x) in g.weights.iter().enumerate() {
                if x != 0.0 {
                    mark_col(&mut read, col);
                }
            }
        }
        for c in brain.considers() {
            if (c.feature as usize) < fc {
                read[c.feature as usize] = true;
            }
        }
        let co = brain.coordination();
        for &fi in co
            .token_priority
            .iter()
            .chain(co.roles.iter().map(|r| &r.prefer))
        {
            if (fi as usize) < fc {
                read[fi as usize] = true;
            }
        }
        for t in &brain.planner().cost_terms {
            if t.weight != 0.0 {
                mark_col(&mut read, t.input as usize);
            }
        }
        for t in &brain.modes().transitions {
            for c in &t.when {
                if let Condition::Feature { feature, .. } = *c {
                    if (feature as usize) < fc {
                        read[feature as usize] = true;
                    }
                }
            }
        }
        let rt = brain.routine();
        if let Some(sc) = &rt.schedule {
            read[sc.clock as usize] = true;
            if sc.offset != crate::NO_ID {
                read[sc.offset as usize] = true;
            }
        }
        for c in rt.ignore.iter().flat_map(|o| &o.when) {
            if let Condition::Feature { feature, .. } = *c {
                read[feature as usize] = true;
            }
        }
        for (f, name) in brain.feature_names().iter().enumerate() {
            if !read[f] {
                warn(
                    "unread-feature",
                    format!(
                        "{}feature '{name}' is never read (no action, style, goal, consider, times, cost_feature, transition, schedule or ignore_orders line reads it); the game still has to send it",
                        cx.at(lines.features)
                    ),
                );
            }
        }

        let tf = brain.target_feature_names().len();
        let mut tread = vec![false; tf];
        for st in 0..brain.style_count() {
            if let Some(tw) = brain.target_weights_styled(st) {
                for (i, &x) in tw.iter().enumerate() {
                    if x != 0.0 {
                        tread[i % tf.max(1)] = true;
                    }
                }
            }
        }
        for g in brain.goals() {
            for (k, &x) in g.target_weights.iter().enumerate() {
                if x != 0.0 && k < tf {
                    tread[k] = true;
                }
            }
        }
        for (k, name) in brain.target_feature_names().iter().enumerate() {
            if !tread[k] {
                warn(
                    "unread-target-feature",
                    format!(
                        "{}target feature '{name}' is never read (no target line weighs it)",
                        cx.at(lines.target_features)
                    ),
                );
            }
        }

        semantic(&cx, &mut warn);
    }

    let co = brain.coordination();
    if co.is_active() {
        warn(
            "squad-only",
            "token, role and target hysteresis lines are read only by the squad path (think_squad, ekt_thinker_think_squad); a plain think call ignores them".to_owned(),
        );
    }
    for (p, t) in co.tokens.iter().enumerate() {
        if !co.needs_token.contains(&(p as u32)) {
            warn(
                "unused-token",
                format!(
                    "token pool '{}' is declared but no action has 'needs_token {}'",
                    t.name, t.name
                ),
            );
        }
    }
    let names = brain.action_names();
    let supervisor = [brain.safe_action_id(), brain.survive_action_id()];
    for (i, &v) in supervisor.iter().enumerate() {
        if i == 1 && v == supervisor[0] {
            continue;
        }
        let which = if i == 0 {
            "safe_action"
        } else {
            "survive_action"
        };
        let v = v as usize;
        if co
            .needs_token
            .get(v)
            .is_some_and(|&p| p != crate::brain::NO_ID)
        {
            warn(
                "token-on-supervisor",
                format!("{which} '{}' needs a token: an NPC refused one falls back to its next verb, not to {which}", names[v]),
            );
        }
        if co.only_roles.get(v).is_some_and(|&m| m != 0) {
            warn(
                "role-limited-supervisor",
                format!("{which} '{}' is limited by only_role: NPCs without those roles can not fall back to it", names[v]),
            );
        }
    }
    if !co.roles.is_empty() {
        match co.roles.iter().position(|r| r.max == crate::brain::NO_ID) {
            None => {
                let seats: u64 = co.roles.iter().map(|r| u64::from(r.max)).sum();
                warn(
                    "no-default-role",
                    format!("every role has a max ({seats} seats in all): squad members past {seats} get no role; end with a role without max (e.g. 'role support')"),
                );
            }
            Some(open) => {
                for r in &co.roles[open + 1..] {
                    warn(
                        "unreachable-role",
                        format!("role '{}' comes after role '{}', which has no max and takes every member left: '{}' is never assigned", r.name, co.roles[open].name, r.name),
                    );
                }
            }
        }
        for (ri, r) in co.roles.iter().enumerate() {
            let used = co.role_biases.iter().any(|b| b.role as usize == ri)
                || co.only_roles.iter().any(|&m| (m >> ri) & 1 == 1);
            if !used {
                warn(
                    "unused-role",
                    format!("role '{}' is assigned but no role_bias or only_role line names it; holding it changes nothing", r.name),
                );
            }
        }
    }
    if brain.has_modes() {
        mode_checks(&cx, &mut warn);
    }
    if !brain.routine().is_empty() {
        routine_checks(&cx, &mut warn);
    }
    if brain.has_planner() {
        plan_checks(&cx, &mut warn);
    }

    for (e, name) in brain.event_names().iter().enumerate() {
        if !brain.remembers().iter().any(|m| m.event as usize == e) {
            warn(
                "unused-event",
                format!("event '{name}' has no remember line; recording it changes nothing"),
            );
        }
    }
    out
}

/// The checks that read the declared ranges, the styles and the verbs'
/// lines together (one-layer brains).
fn semantic(cx: &Ctx, warn: &mut impl FnMut(&'static str, String)) {
    let b = cx.brain;
    let a = cx.a;
    let lines = &b.annotations().lines;
    let cons = b.scoring() == Scoring::Considerations;
    let styles = b.style_count();

    // never-legal: vetoed in every situation.
    let mut never_legal = vec![false; a];
    for (v, nl) in never_legal.iter_mut().enumerate() {
        let mut why = None;
        for (i, c) in b.considers().iter().enumerate() {
            if c.action as usize != v {
                continue;
            }
            let x = range_iv(b.feature_range(c.feature as usize));
            if clamp01(curve_iv(&c.kind, x)).hi <= 0.0 {
                why = Some(format!(
                    "{}its consider line on '{}' is 0 over the feature's whole range, so action '{}' is vetoed in every situation",
                    cx.at(lines.considers.get(i).copied().unwrap_or(0)),
                    b.feature_names()[c.feature as usize],
                    cx.name(v)
                ));
                break;
            }
        }
        if why.is_none()
            && cons
            && (0..styles).all(|st| b.action_weight(st, v).unwrap_or(1.0) <= 0.0)
        {
            why = Some(format!(
                "{}action '{}' has weight 0 in every style, so it always scores 0 and is vetoed",
                cx.action_line(v),
                cx.name(v)
            ));
        }
        if let Some(m) = why {
            *nl = true;
            warn(
                "never-legal",
                format!("{m}; not even the supervisor can play it"),
            );
        }
    }

    // never-wins: dominated by at least `need` other verbs in every style.
    let need = if cons && b.temperature() == 0.0 {
        1
    } else {
        b.variety().max(1) as usize
    };
    let exempt = |v: usize| v == b.safe_action_id() as usize || v == b.survive_action_id() as usize;
    let scores: Vec<Vec<(Iv, bool)>> = (0..styles)
        .map(|st| (0..a).map(|v| cx.score(st, v)).collect())
        .collect();
    for v in 0..a {
        if never_legal[v] || exempt(v) {
            continue;
        }
        let mut example = None;
        let dominated = scores.iter().all(|row| {
            let (sv, _) = row[v];
            let doms: Vec<usize> = (0..a)
                .filter(|&u| {
                    let (su, vetoable) = row[u];
                    u != v && !never_legal[u] && !vetoable && su.lo > sv.hi
                })
                .collect();
            if let Some(&u) = doms.first() {
                example.get_or_insert((u, sv.hi, row[u].0.lo));
            }
            doms.len() >= need
        });
        // A dominated verb always has an example (`need >= 1`).
        if let (true, Some((u, mine, theirs))) = (dominated, example) {
            let others = if need > 1 {
                format!(
                    " (and below {} other verbs, with variety = {need})",
                    need - 1
                )
            } else {
                String::new()
            };
            warn(
                "never-wins",
                format!(
                    "{}action '{}' can never win when '{}' is also legal: its best score under the declared ranges ({mine:.3}) is below '{}''s worst ({theirs:.3}){others}",
                    cx.action_line(v),
                    cx.name(v),
                    cx.name(u),
                    cx.name(u)
                ),
            );
        }
    }

    // saturating-weights (utility): a verb's feature score spans too much.
    if !cons {
        for v in 0..a {
            let worst = (0..styles)
                .map(|st| cx.feature_logit(st, v))
                .filter(|iv| iv.finite())
                .max_by(|x, y| (x.hi - x.lo).total_cmp(&(y.hi - y.lo)));
            if let Some(iv) = worst {
                if iv.hi - iv.lo > SATURATION_SPAN {
                    warn(
                        "saturating-weights",
                        format!(
                            "{}action '{}' scores from {:.3} to {:.3} over the declared ranges; past a gap of about 10 the softmax gives one verb ~100%, so confidence_threshold, variety and the score bars stop telling verbs apart (scale its weights down)",
                            cx.action_line(v),
                            cx.name(v),
                            iv.lo,
                            iv.hi
                        ),
                    );
                }
            }
        }
    }

    curve_ranges(cx, warn);

    // idle-style: a whole style, or one of its lines, that changes nothing.
    let base_w = b.style_weights(0).unwrap_or(&[]);
    let base_tw = b.target_weights_styled(0).unwrap_or(&[]);
    let n_in = b.input_count() as usize;
    for st in 1..styles {
        let same = b.style_weights(st).unwrap_or(&[]) == base_w
            && b.target_weights_styled(st).unwrap_or(&[]) == base_tw;
        let line = lines.styles.get(st as usize).copied().unwrap_or(0);
        if same {
            warn(
                "idle-style",
                format!(
                    "{}style '{}' changes nothing: every line it has sets the default's value",
                    cx.at(line),
                    b.style_names()[st as usize]
                ),
            );
            continue;
        }
        for &(s2, v, kind, idx, ln) in &lines.style_lines {
            if s2 != st {
                continue;
            }
            let (v, idx) = (v as usize, idx as usize);
            let (mine, base) = match kind {
                0 => (
                    b.layer_weights_styled(st, 0)
                        .and_then(|w| w.get(idx * a + v)),
                    b.layer_weights_styled(0, 0)
                        .and_then(|w| w.get(idx * a + v)),
                ),
                1 => (
                    b.layer_bias_styled(st, 0).and_then(|w| w.get(v)),
                    b.layer_bias_styled(0, 0).and_then(|w| w.get(v)),
                ),
                _ => (
                    b.target_weights_styled(st)
                        .and_then(|w| w.get(v * cx.tf + idx)),
                    base_tw.get(v * cx.tf + idx),
                ),
            };
            if mine.is_some() && mine == base {
                let what = match kind {
                    0 if idx < n_in => format!("'{}'", b.input_label(idx as u32)),
                    1 if cons => "its weight".to_owned(),
                    1 => "its bias".to_owned(),
                    _ => format!("target '{}'", b.target_feature_names()[idx]),
                };
                warn(
                    "idle-style",
                    format!(
                        "{}style '{}' sets {what} of '{}' to the default's value; the line changes nothing",
                        cx.at(ln),
                        b.style_names()[st as usize],
                        cx.name(v)
                    ),
                );
            }
        }
    }

    // twin-actions: two verbs with the same lines.
    let same_lines = |v: usize, u: usize| {
        let col = |st: u32, x: usize| -> Vec<f32> {
            let w = b.layer_weights_styled(st, 0).unwrap_or(&[]);
            let bias = b.layer_bias_styled(st, 0).unwrap_or(&[]);
            let tw = b.target_weights_styled(st).unwrap_or(&[]);
            let mut c: Vec<f32> = (0..n_in).map(|k| w[k * a + x]).collect();
            c.push(bias[x]);
            c.extend((0..cx.tf).map(|k| tw[x * cx.tf + k]));
            c
        };
        let considers = |x: usize| -> Vec<(u32, &CurveKind)> {
            b.considers()
                .iter()
                .filter(|c| c.action as usize == x)
                .map(|c| (c.feature, &c.kind))
                .collect()
        };
        let tcurves = |x: usize| -> Vec<Option<&CurveKind>> {
            (0..cx.tf)
                .map(|k| b.target_curve(x as u32, k as u32))
                .collect()
        };
        let remembers = |x: usize| -> Vec<(u32, u32, bool)> {
            b.remembers()
                .iter()
                .filter(|m| m.action as usize == x)
                .map(|m| (m.event, m.weight.to_bits(), m.fade))
                .collect()
        };
        (0..styles).all(|st| col(st, v) == col(st, u))
            && considers(v) == considers(u)
            && tcurves(v) == tcurves(u)
            && remembers(v) == remembers(u)
            && b.verb_switch_cost_override(v) == b.verb_switch_cost_override(u)
            && b.keep_bonus(v) == b.keep_bonus(u)
            && b.min_commit(v) == b.min_commit(u)
            && b.cooldown(v) == b.cooldown(u)
            && b.goals().iter().all(|g| g.advance[v] == g.advance[u])
            && b.modes().modes.iter().all(|m| {
                let bias = |x: usize| {
                    m.bias
                        .iter()
                        .find(|&&(y, _)| y as usize == x)
                        .map(|&(_, w)| w.to_bits())
                };
                m.allows(v) == m.allows(u) && bias(v) == bias(u)
            })
    };
    for u in 0..a {
        if let Some(v) = (0..u).find(|&v| same_lines(v, u)) {
            let effect = if cons {
                format!(
                    "they always tie and ties go to the first, so '{}' never wins",
                    cx.name(u)
                )
            } else {
                "they always score alike and split one verb's probability, which can push both under confidence_threshold".to_owned()
            };
            warn(
                "twin-actions",
                format!(
                    "{}action '{}' has the same lines as '{}': {effect}",
                    cx.action_line(u),
                    cx.name(u),
                    cx.name(v)
                ),
            );
        }
    }

    // idle-variety: nothing to vary with all the probability on one verb.
    if cons && b.variety() > 1 && b.temperature() == 0.0 {
        warn(
            "idle-variety",
            format!(
                "{}variety = {} does nothing under 'scoring = considerations' with temperature = 0 (all the probability is on the best verb); set a temperature above 0",
                cx.at(lines.variety),
                b.variety()
            ),
        );
    }
}

/// `curve-range`: curve parameters outside the declared range.
fn curve_ranges(cx: &Ctx, warn: &mut impl FnMut(&'static str, String)) {
    let b = cx.brain;
    let lines = &b.annotations().lines;
    let mut check = |line: usize, name: &str, range: Option<(f32, f32)>, kind: &CurveKind| {
        let Some((lo, hi)) = range else {
            return;
        };
        let at = cx.at(line);
        let r = format!("'{name}''s declared range {lo}..{hi}");
        let msg = match kind {
            CurveKind::Step { at: s } if *s <= lo => Some(format!(
                "step at={s} is at or below {r}: the curve is always 1"
            )),
            CurveKind::Step { at: s } if *s > hi => {
                Some(format!("step at={s} is above {r}: the curve is always 0"))
            }
            CurveKind::Logistic { mid, .. } if *mid < lo || *mid > hi => Some(format!(
                "logistic mid={mid} is outside {r}: only one tail of the curve is ever used"
            )),
            CurveKind::Clamp { lo: cl, hi: ch } if *cl <= lo && *ch >= hi => Some(format!(
                "clamp lo={cl} hi={ch} covers {r}: it changes nothing"
            )),
            CurveKind::Clamp { lo: cl, hi: ch } if *ch <= lo || *cl >= hi => Some(format!(
                "clamp lo={cl} hi={ch} lies outside {r}: the curve is constant"
            )),
            CurveKind::Points(pts) => {
                let out: Vec<String> = pts
                    .iter()
                    .filter(|p| p.0 < lo || p.0 > hi)
                    .map(|p| format!("{}:{}", p.0, p.1))
                    .collect();
                (!out.is_empty()).then(|| {
                    format!(
                        "points {} lie outside {r}: the feature never reaches them",
                        out.join(" ")
                    )
                })
            }
            _ => None,
        };
        let msg = msg.or_else(|| {
            let y = curve_iv(kind, range_iv(range));
            (y.lo == y.hi).then(|| format!("the curve is constant ({}) over {r}", y.lo as f32))
        });
        if let Some(m) = msg {
            warn("curve-range", format!("{at}{m}"));
        }
    };
    for (i, c) in b.curves().iter().enumerate() {
        if let Some(k) = &c.kind {
            let f = c.feature as usize;
            check(
                lines.curves.get(i).copied().unwrap_or(0),
                &b.feature_names()[f],
                b.feature_range(f),
                k,
            );
        }
    }
    for (i, c) in b.considers().iter().enumerate() {
        let f = c.feature as usize;
        check(
            lines.considers.get(i).copied().unwrap_or(0),
            &b.feature_names()[f],
            b.feature_range(f),
            &c.kind,
        );
    }
    for (i, c) in b.target_curves().iter().enumerate() {
        let k = c.target_feature as usize;
        check(
            lines.target_curves.get(i).copied().unwrap_or(0),
            &b.target_feature_names()[k],
            b.target_feature_range(k),
            &c.kind,
        );
    }
}

/// Hours of `[0, period)` held by the blocks `blocks` (each `(lo, hi)`,
/// wrapping when `lo > hi`), as sorted, merged intervals.
fn covered(blocks: &[(f32, f32)], period: f32) -> Vec<(f32, f32)> {
    let mut iv: Vec<(f32, f32)> = Vec::new();
    for &(lo, hi) in blocks {
        if lo < hi {
            iv.push((lo, hi));
        } else {
            iv.push((lo, period));
            iv.push((0.0, hi));
        }
    }
    iv.retain(|&(a, b)| a < b);
    iv.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut out: Vec<(f32, f32)> = Vec::new();
    for (a, b) in iv {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

/// The routine checks (`routine-only`, `schedule-overlap`,
/// `schedule-gap`, `need-unsatisfied`, `need-unread`).
fn routine_checks(cx: &Ctx, warn: &mut impl FnMut(&'static str, String)) {
    let b = cx.brain;
    let rt = b.routine();
    let rl = &rt.lines;
    if rt.uses_rows() {
        let what = match (
            rt.needs.is_empty(),
            rt.issues.is_empty() && rt.order_rules.is_empty() && rt.ignore.is_none(),
        ) {
            (false, false) => "needs and orders are",
            (false, true) => "needs are",
            _ => "orders are",
        };
        let first = rl
            .needs
            .first()
            .or(rl.issues.first())
            .or(rl.order_rules.first())
            .copied()
            .unwrap_or(rl.ignore);
        warn(
            "routine-only",
            format!(
                "{}{what} read only by routine calls (think_batch_routine, ekt_thinker_think_routine); a plain think call reads every need as 0 and no order",
                cx.at(first)
            ),
        );
    }
    if let Some(sc) = &rt.schedule {
        let at = |i: usize| cx.at(rl.blocks.get(i).copied().unwrap_or(rl.schedule));
        let styles_of = |m: u32| {
            if m == 0 {
                (1u32 << b.style_count()) - 1
            } else {
                m
            }
        };
        for (j, bj) in sc.blocks.iter().enumerate() {
            for bi in &sc.blocks[..j] {
                // Only when the earlier block applies to every style the
                // later one does.
                let (si, sj) = (styles_of(bi.styles), styles_of(bj.styles));
                if si & sj != sj {
                    continue;
                }
                let a = covered(&[(bi.lo, bi.hi)], sc.period);
                let c = covered(&[(bj.lo, bj.hi)], sc.period);
                let overlap = a.iter().any(|x| c.iter().any(|y| x.0 < y.1 && y.0 < x.1));
                if overlap {
                    warn(
                        "schedule-overlap",
                        format!(
                            "{}block '{}' ({:?}..{:?}) overlaps block '{}' ({:?}..{:?}) above it, which wins where both hold",
                            at(j), bj.name, bj.lo, bj.hi, bi.name, bi.lo, bi.hi
                        ),
                    );
                    break;
                }
            }
        }
        for st in 0..b.style_count() {
            let mine: Vec<(f32, f32)> = sc
                .blocks
                .iter()
                .filter(|x| x.for_style(st))
                .map(|x| (x.lo, x.hi))
                .collect();
            let cov = covered(&mine, sc.period);
            let mut gaps = Vec::new();
            let mut t = 0.0f32;
            for &(a, c) in &cov {
                if a > t {
                    gaps.push((t, a));
                }
                t = t.max(c);
            }
            if t < sc.period {
                gaps.push((t, sc.period));
            }
            if !gaps.is_empty() {
                let list: Vec<String> = gaps.iter().map(|(a, c)| format!("{a:?}..{c:?}")).collect();
                let who = if b.style_count() > 1 {
                    format!(" for style '{}'", b.style_names()[st as usize])
                } else {
                    String::new()
                };
                warn(
                    "schedule-gap",
                    format!(
                        "{}no block holds {}{who}: a row then has no block and the schedule changes nothing",
                        cx.at(rl.schedule),
                        list.join(", ")
                    ),
                );
            }
        }
    }
    for (i, n) in rt.needs.iter().enumerate() {
        let at = cx.at(rl.needs.get(i).copied().unwrap_or(0));
        if n.satisfied_by.is_empty() && n.decay > 0.0 {
            warn(
                "need-unsatisfied",
                format!(
                    "{at}need '{}' has no satisfied_by verb: it only rises and stays at 1",
                    n.name
                ),
            );
        }
        if !rt.need_terms.iter().any(|t| t.need as usize == i) {
            warn(
                "need-unread",
                format!(
                    "{at}need '{}' is read by no action (no 'need {}' line): it changes no decision",
                    n.name, n.name
                ),
            );
        }
    }
}

/// The brains of one chain of command, checked together: an order some
/// brain issues that no brain reads (`order-unread`), and a `when order`
/// line for an order no brain issues (`order-never-issued`).
pub fn lint_orders(brains: &[&Brain]) -> Vec<Warning> {
    let mut out = Vec::new();
    let mut issued: Vec<&str> = Vec::new();
    for b in brains {
        for (i, is) in b.routine().issues.iter().enumerate() {
            if issued.contains(&is.order.as_str()) {
                continue;
            }
            issued.push(&is.order);
            let read = brains
                .iter()
                .any(|o| o.routine().order_rules.iter().any(|r| r.code == is.code));
            if !read {
                let at = b
                    .annotations()
                    .label(b.routine().lines.issues.get(i).copied().unwrap_or(0))
                    .map_or(String::new(), |l| format!("{l}: "));
                out.push(Warning {
                    code: "order-unread",
                    message: format!(
                        "{at}order '{}' is issued but no brain reads it (no 'when order = {}' line): it changes no decision",
                        is.order, is.order
                    ),
                });
            }
        }
    }
    for b in brains {
        for (i, r) in b.routine().order_rules.iter().enumerate() {
            let Some(name) = &r.order else { continue };
            let sent = brains
                .iter()
                .any(|o| o.routine().issues.iter().any(|x| x.code == r.code));
            if !sent {
                let at = b
                    .annotations()
                    .label(b.routine().lines.order_rules.get(i).copied().unwrap_or(0))
                    .map_or(String::new(), |l| format!("{l}: "));
                out.push(Warning {
                    code: "order-never-issued",
                    message: format!(
                        "{at}'when order = {name}' reads an order no brain issues (no 'issue {name}' line): it never applies"
                    ),
                });
            }
        }
    }
    out
}

/// The mode checks (`unreachable-mode`, `mode-no-legal`, `mode-no-exit`,
/// `min-stay-exit`, `mode-condition-range`, `idle-mode-bias`).
fn mode_checks(cx: &Ctx, warn: &mut impl FnMut(&'static str, String)) {
    let b = cx.brain;
    let ms = b.modes();
    let lines = &b.annotations().lines;
    let names = b.mode_names();
    let mode_at = |m: usize| {
        let l = lines.mode_blocks.get(m).copied().unwrap_or(0);
        cx.at(if l == 0 { lines.modes } else { l })
    };
    let tr_at = |i: usize| cx.at(lines.transitions.get(i).copied().unwrap_or(0));
    let reach = ms.reachable();
    for (m, &r) in reach.iter().enumerate() {
        if !r {
            warn(
                "unreachable-mode",
                format!(
                    "{}mode '{}' can never be entered: no transition from the initial mode '{}' (or a mode it can reach) leads to it",
                    mode_at(m),
                    names[m],
                    names[0]
                ),
            );
        }
    }
    // Verbs vetoed in every situation (as `never-legal` finds them).
    let cons = b.scoring() == Scoring::Considerations;
    let dead: Vec<bool> = (0..cx.a)
        .map(|v| {
            b.considers().iter().any(|c| {
                c.action as usize == v
                    && clamp01(curve_iv(
                        &c.kind,
                        range_iv(b.feature_range(c.feature as usize)),
                    ))
                    .hi <= 0.0
            }) || (cons
                && (0..b.style_count()).all(|st| b.action_weight(st, v).unwrap_or(1.0) <= 0.0))
        })
        .collect();
    for (m, md) in ms.modes.iter().enumerate() {
        if let Some(l) = &md.legal {
            if (0..cx.a).filter(|&v| l[v]).all(|v| dead[v]) {
                warn(
                    "mode-no-legal",
                    format!(
                        "{}every verb mode '{}' allows is vetoed in every situation, so a row in it has no legal verb and keeps its last decision",
                        mode_at(m),
                        md.name
                    ),
                );
            }
            for &(v, _) in &md.bias {
                if !l[v as usize] {
                    warn(
                        "idle-mode-bias",
                        format!(
                            "{}mode '{}' biases '{}', which its legal line leaves out; the bias changes nothing",
                            mode_at(m),
                            md.name,
                            cx.name(v as usize)
                        ),
                    );
                }
            }
        }
        let exits: Vec<(usize, &crate::modes::Transition)> = ms
            .transitions
            .iter()
            .enumerate()
            .filter(|(_, t)| (t.from == m as u32 || t.from == crate::NO_ID) && t.to != m as u32)
            .collect();
        if exits.is_empty() && reach[m] && ms.modes.len() > 1 {
            warn(
                "mode-no-exit",
                format!(
                    "{}no transition leaves mode '{}': once an NPC enters it, it stays",
                    mode_at(m),
                    md.name
                ),
            );
        }
        if md.min_stay > 0 {
            if exits.iter().all(|(_, t)| t.urgent()) {
                warn(
                    "min-stay-exit",
                    format!(
                        "{}min_stay {} of mode '{}' holds nothing back: {}",
                        mode_at(m),
                        md.min_stay,
                        md.name,
                        if exits.is_empty() {
                            "no transition leaves the mode"
                        } else {
                            "every way out is an 'interrupt' transition, which ignores min_stay"
                        }
                    ),
                );
            } else {
                for &(i, t) in &exits {
                    if !t.urgent() && t.after > 0 && t.after < md.min_stay {
                        warn(
                            "min-stay-exit",
                            format!(
                                "{}transition {} waits 'after {} pulses' but min_stay {} of mode '{}' is longer, so the after never matters",
                                tr_at(i),
                                i + 1,
                                t.after,
                                md.min_stay,
                                md.name
                            ),
                        );
                    }
                }
            }
        }
    }
    for (i, t) in ms.transitions.iter().enumerate() {
        for c in &t.when {
            let Condition::Feature { feature, op, value } = *c else {
                continue;
            };
            let Some((lo, hi)) = b.feature_range(feature as usize) else {
                continue;
            };
            let (never, always) = match op {
                CmpOp::Gt => (hi <= value, lo > value),
                CmpOp::Ge => (hi < value, lo >= value),
                CmpOp::Lt => (lo >= value, hi < value),
                CmpOp::Le => (lo > value, hi <= value),
            };
            if never || always {
                let fname = &b.feature_names()[feature as usize];
                warn(
                    "mode-condition-range",
                    format!(
                        "{}transition {}: '{fname} {} {value}' is {} over '{fname}''s declared range {lo}..{hi}, so {}",
                        tr_at(i),
                        i + 1,
                        op.as_str(),
                        if never { "never true" } else { "always true" },
                        if never {
                            "the transition never fires"
                        } else {
                            "the condition changes nothing"
                        }
                    ),
                );
            }
        }
    }
}

/// The planner checks (`unreachable-want`, `impossible-pre`,
/// `fact-never-set`).
fn plan_checks(cx: &Ctx, warn: &mut impl FnMut(&'static str, String)) {
    let b = cx.brain;
    let pl = b.planner();
    let lines = &b.annotations().lines;
    let (mut makes_on, mut makes_off, mut reads) = (0u64, 0u64, 0u64);
    for a in &pl.actions {
        if a.is_planner() {
            makes_on |= a.eff_on;
            makes_off |= a.eff_off;
        }
        reads |= a.pre_on | a.pre_off;
    }
    for g in &pl.goals {
        reads |= g.want_on | g.want_off;
    }
    let value = |k: usize, on: bool| {
        if on {
            pl.facts[k].clone()
        } else {
            format!("!{}", pl.facts[k])
        }
    };
    for (gi, g) in pl.goals.iter().enumerate() {
        if !g.auto {
            continue;
        }
        let at = cx.at(lines.wants.get(gi).copied().unwrap_or(0));
        for k in 0..pl.facts.len() {
            let bit = 1u64 << k;
            for (want, makes, on) in [(g.want_on, makes_on, true), (g.want_off, makes_off, false)] {
                if want & bit != 0 && makes & bit == 0 {
                    warn(
                        "unreachable-want",
                        format!(
                            "{at}goal '{}' wants '{}' but no action's eff makes it: the planner finds a plan only while the game already reports it",
                            b.goals()[gi].name,
                            value(k, on)
                        ),
                    );
                }
            }
        }
    }
    for (v, a) in pl.actions.iter().enumerate() {
        if a.pre_on | a.pre_off == 0 {
            continue;
        }
        let at = cx.at(lines.pre.get(v).copied().unwrap_or(0));
        if !a.is_planner() {
            warn(
                "impossible-pre",
                format!(
                    "{at}action '{}' has a pre line but no eff line: the planner never uses it, and the pre changes nothing",
                    cx.name(v)
                ),
            );
            continue;
        }
        for k in 0..pl.facts.len() {
            let bit = 1u64 << k;
            for (pre, makes, on) in [(a.pre_on, makes_on, true), (a.pre_off, makes_off, false)] {
                if pre & bit != 0 && makes & bit == 0 {
                    warn(
                        "impossible-pre",
                        format!(
                            "{at}action '{}' needs '{}' but no action's eff makes it: the planner can use it only while the game reports it",
                            cx.name(v),
                            value(k, on)
                        ),
                    );
                }
            }
        }
    }
    for (k, name) in pl.facts.iter().enumerate() {
        let bit = 1u64 << k;
        if (makes_on | makes_off) & bit == 0 {
            let tail = if reads & bit == 0 {
                "and no pre or want reads it: it is unused"
            } else {
                "only the game changes it (ekt_life_set_facts)"
            };
            warn(
                "fact-never-set",
                format!(
                    "{}fact '{name}' is never set or cleared by an eff line; {tail}",
                    cx.at(lines.facts)
                ),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codes(text: &str) -> Vec<(&'static str, String)> {
        lint(&Brain::from_text(text).unwrap())
            .into_iter()
            .map(|w| (w.code, w.message))
            .collect()
    }

    const BASE: &str = "brain_version = 1\nschema_version = 1\nmin_format = 8\nconfidence_threshold = 0.0\nsafe_action = hold\nsurvive_action = hold\nfeatures = a, b\naction hold\n  bias 1.0\naction go\n  feature a 1.0\n";

    #[test]
    fn a_clean_brain_has_no_warnings() {
        let text = BASE.replace("  feature a 1.0\n", "  feature a 1.0\n  feature b -1.0\n");
        assert_eq!(codes(&text), vec![]);
    }

    #[test]
    fn an_unread_feature_is_named() {
        let w = codes(BASE);
        assert_eq!(w.len(), 1, "{w:?}");
        assert_eq!(w[0].0, "unread-feature");
        assert!(w[0].1.contains("'b'"), "{w:?}");
        assert!(w[0].1.starts_with("line 7: "), "{w:?}");
    }

    #[test]
    fn squad_misuse_is_named() {
        let text = BASE
            .replace("features = a, b\n", "features = a, b\ntoken shots max 2\ntoken spare max 1\nrole lead max 1 prefer b\nrole wing max 2\n")
            .replace("  bias 1.0\n", "  bias 1.0\n  needs_token shots\n")
            .replace("  feature a 1.0\n", "  feature a 1.0\n  only_role lead\n");
        let w = codes(&text);
        let c: Vec<&str> = w.iter().map(|x| x.0).collect();
        for want in [
            "squad-only",
            "unused-token",
            "token-on-supervisor",
            "no-default-role",
            "unused-role",
        ] {
            assert!(c.contains(&want), "{want} missing: {w:?}");
        }
        // `prefer b` reads b.
        assert!(!c.contains(&"unread-feature"), "{w:?}");
        let open = text.replace("role wing max 2\n", "role rest\nrole late max 1\n");
        let c: Vec<&str> = codes(&open).iter().map(|x| x.0).collect();
        assert!(
            c.contains(&"unreachable-role") && !c.contains(&"no-default-role"),
            "{c:?}"
        );
    }

    #[test]
    fn times_and_consider_count_as_reads() {
        // `times` needs min_format 13 (else `min-format` says so).
        let t = BASE
            .replace("min_format = 8\n", "min_format = 13\n")
            .replace("  feature a 1.0\n", "  feature a 1.0 times b\n");
        assert_eq!(codes(&t), vec![]);
        let c = BASE
            .replace("min_format = 8\n", "min_format = 9\n")
            .replace(
                "  feature a 1.0\n",
                "  feature a 1.0\n  consider b curve step at=0.5\n",
            );
        assert_eq!(codes(&c), vec![]);
    }

    #[test]
    fn intervals_follow_the_curves() {
        let x = Iv::new(0.0, 1.0);
        assert_eq!(
            curve_iv(&CurveKind::Clamp { lo: 0.25, hi: 0.5 }, x),
            Iv::new(0.25, 0.5)
        );
        assert_eq!(curve_iv(&CurveKind::Step { at: 2.0 }, x), Iv::pt(0.0));
        assert_eq!(curve_iv(&CurveKind::Step { at: 0.5 }, x), Iv::new(0.0, 1.0));
        let l = curve_iv(&CurveKind::Logistic { mid: 0.5, k: -4.0 }, Iv::ALL);
        assert_eq!(l, Iv::new(0.0, 1.0));
        let p = CurveKind::Points(vec![(0.0, 0.0), (0.5, 2.0), (1.0, 1.0)]);
        assert_eq!(curve_iv(&p, Iv::new(0.25, 0.75)), Iv::new(1.0, 2.0));
        assert_eq!(curve_iv(&p, Iv::ALL), Iv::new(0.0, 2.0));
        assert_eq!(Iv::ALL.scale(0.0), Iv::pt(0.0));
        assert_eq!(
            Iv::new(-1.0, 2.0).mul(Iv::new(3.0, 4.0)),
            Iv::new(-4.0, 8.0)
        );
        assert_eq!(Iv::ALL.add(Iv::pt(1.0)), Iv::ALL);
    }
}
