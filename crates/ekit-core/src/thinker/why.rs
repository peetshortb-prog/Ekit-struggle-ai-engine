//! The per-row "why" snapshot of [`super::CpuThinker::think`]: the top
//! verbs with their scores, each one's terms, the vetoes that fired, the
//! mode and the supervisor's reason. Fixed size, written without
//! allocating, so a game can ask for it every tick and draw it in its own
//! debugger.

use super::{
    eff_clock, CpuThinker, NpcCandidates, RowStatus, TraceReason, MAX_TARGET_FEATURES, NO_ID,
};
use crate::brain::{
    consideration_factor, Brain, MAX_TOTAL_TARGET_FEATURES, RULE_ACTION, RULE_CONSIDER,
    RULE_COOLDOWN, RULE_MIN_COMMIT, RULE_TERM,
};

use super::args::{CandidateSet, ExtraTargetFeatures, OUTCOME_FAILED};

/// Layout version of [`Why`] written in [`Why::version`].
pub const WHY_VERSION: u32 = 1;
/// Most verbs one snapshot lists ([`Why::verbs`]).
pub const WHY_MAX_VERBS: usize = 4;
/// Most terms listed per verb.
pub const WHY_TERMS_PER_VERB: usize = 4;
/// Size of [`Why::terms`] (`WHY_MAX_VERBS * WHY_TERMS_PER_VERB`).
pub const WHY_MAX_TERMS: usize = WHY_MAX_VERBS * WHY_TERMS_PER_VERB;
/// Most vetoes one snapshot lists ([`Why::vetoes`]).
pub const WHY_MAX_VETOES: usize = 8;

/// A term on an input column: `value * weight` (a feature, or a curve
/// column reading one).
pub const WHY_TERM_FEATURE: u32 = 0;
/// A consideration (`consider` line): `contribution` is the factor that
/// multiplies the verb's score.
pub const WHY_TERM_CONSIDER: u32 = 1;

/// The row's mode does not allow the verb.
pub const WHY_VETO_MODE: u32 = 1;
/// The schedule block or the active order does not allow it.
pub const WHY_VETO_ROUTINE: u32 = 2;
/// A consideration scored it 0 (`source` = the `consider` line's index in
/// the brain, or `NO_ID` for a weight of 0).
pub const WHY_VETO_CONSIDER: u32 = 3;
/// `min_commit` holds the current verb (`source` = that verb).
pub const WHY_VETO_MIN_COMMIT: u32 = 4;
/// The verb is cooling down (`cooldown`).
pub const WHY_VETO_COOLDOWN: u32 = 5;
/// The verb's action just failed (`OUTCOME_FAILED`).
pub const WHY_VETO_OUTCOME: u32 = 6;
/// A reason none of the codes above names (today a squad role line). A
/// later version may give such a reason its own code: read an unknown code
/// as this one.
pub const WHY_VETO_OTHER: u32 = 7;

/// Where a line is in the brain's source text. All zero = not known: the
/// brain carries no source map (line and column count from 1). The file is
/// the rule's ([`crate::brain::SourceMap::rule`] by the `rule_id` next to
/// the span).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct SourceSpan {
    /// Line, from 1; 0 = unknown.
    pub line: u32,
    /// Column, from 1; 0 = unknown.
    pub column: u32,
}

/// One of the top verbs of a row.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WhyVerb {
    /// Brain action id.
    pub action_id: u32,
    /// Its probability: the softmax over the row's legal verbs (after any
    /// `consider` factors). Under `scoring = considerations`, the softmax
    /// of `score / temperature`, or with `temperature = 0` 1 for the best
    /// legal verb and 0 for the rest; the score itself is `logit`.
    pub probability: f32,
    /// What its terms add up to before the softmax (the score under
    /// considerations).
    pub logit: f32,
    /// Its `bias` (one-layer utility brains; the weight under
    /// considerations; 0 otherwise).
    pub bias: f32,
    /// Its best target's or candidate's term (utility brains), 0 without one.
    pub target_term: f32,
    /// `- switch_cost` or `+ keep_bonus`.
    pub switch_term: f32,
    /// The mode's `bias` line for it.
    pub mode_term: f32,
    /// The rest of `logit`: goal, memory, routine and role terms, a
    /// multi-layer brain's network output, and rounding.
    pub other_term: f32,
    /// Product of its `consider` factors (1 without any).
    pub consider: f32,
    /// The target or candidate id it aims at, or `NO_ID`.
    pub target_id: u32,
    /// That candidate's index in the row's run (`NO_ID`: none, or no
    /// candidate scoring).
    pub candidate_index: u32,
    /// Its terms: `Why::terms[term_first..term_first + term_count]`.
    pub term_first: u32,
    /// Number of its terms (the largest by magnitude, at most
    /// `WHY_TERMS_PER_VERB`).
    pub term_count: u32,
    /// The stable id of its `action` line ([`crate::brain::rule_id`]), 0
    /// when the brain has no source map.
    pub rule_id: u32,
}

/// One term of a verb.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WhyTerm {
    /// The verb it belongs to.
    pub action_id: u32,
    /// `WHY_TERM_FEATURE` or `WHY_TERM_CONSIDER`.
    pub kind: u32,
    /// The input column (feature terms) or the `consider` line's index.
    pub input: u32,
    /// The feature it reads.
    pub feature: u32,
    /// The value it read.
    pub value: f32,
    /// The weight (feature terms) or the curve's response (considerations).
    pub weight: f32,
    /// What it adds to the logit (feature terms) or multiplies the score by
    /// (considerations).
    pub contribution: f32,
    /// The line it comes from: the action's `feature` line, the row's
    /// style's `<action> feature` line when that style set the weight, or
    /// the `consider` line (all zero without a source map).
    pub span: SourceSpan,
    /// That line's stable id ([`crate::brain::rule_id`]), 0 when unknown.
    pub rule_id: u32,
}

/// One verb of the row's legal list the brain took out this pulse.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct WhyVeto {
    /// The verb taken out.
    pub action_id: u32,
    /// `WHY_VETO_*`.
    pub kind: u32,
    /// Kind-specific: the `consider` line, the verb `min_commit` holds, or
    /// `NO_ID`.
    pub source: u32,
    /// The line that vetoed it: the `consider` line, or the `min_commit`
    /// / `cooldown` line (all zero for other kinds or without a source map).
    pub span: SourceSpan,
    /// That line's stable id ([`crate::brain::rule_id`]), 0 when unknown.
    pub rule_id: u32,
    /// Always 0.
    pub reserved2: [u32; 2],
}

/// Why one row decided what it did (version [`WHY_VERSION`]).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Why {
    /// `size_of::<Why>()` of the version written.
    pub struct_size: u32,
    /// [`WHY_VERSION`].
    pub version: u32,
    /// The row's `npc_id`.
    pub npc_id: u32,
    /// The row's [`RowStatus`] code.
    pub status: u32,
    /// The supervisor's [`TraceReason`] code (0 for a row not decided).
    pub reason: u32,
    /// The row's mode after the call.
    pub mode_id: u32,
    /// The style it was scored with.
    pub style_id: u32,
    /// The outcome the call was given for it (`OUTCOME_*`).
    pub outcome: u32,
    /// The decision's verb, target and candidate index (`NO_ID` for a row
    /// not decided, which keeps its decision).
    pub action_id: u32,
    /// See `action_id`.
    pub target_id: u32,
    /// See `action_id`.
    pub candidate_index: u32,
    /// Entries of `verbs` used (legal verbs, best first, lowest id on ties).
    pub verb_count: u32,
    /// Entries of `terms` used.
    pub term_count: u32,
    /// Entries of `vetoes` used.
    pub veto_count: u32,
    /// Vetoes that fired, listed or not.
    pub vetoes_total: u32,
    /// Always 0.
    pub reserved0: u32,
    /// The top verbs.
    pub verbs: [WhyVerb; WHY_MAX_VERBS],
    /// Their terms.
    pub terms: [WhyTerm; WHY_MAX_TERMS],
    /// The vetoes, in action id order.
    pub vetoes: [WhyVeto; WHY_MAX_VETOES],
    /// Always 0.
    pub reserved_tail: [u32; 8],
}

impl Default for Why {
    fn default() -> Self {
        Self {
            struct_size: std::mem::size_of::<Why>() as u32,
            version: WHY_VERSION,
            npc_id: 0,
            status: 0,
            reason: 0,
            mode_id: 0,
            style_id: 0,
            outcome: 0,
            action_id: NO_ID,
            target_id: NO_ID,
            candidate_index: NO_ID,
            verb_count: 0,
            term_count: 0,
            veto_count: 0,
            vetoes_total: 0,
            reserved0: 0,
            verbs: [WhyVerb::default(); WHY_MAX_VERBS],
            terms: [WhyTerm::default(); WHY_MAX_TERMS],
            vetoes: [WhyVeto::default(); WHY_MAX_VETOES],
            reserved_tail: [0; 8],
        }
    }
}

/// What the call knew about one row, for [`CpuThinker::fill_why`].
pub(super) struct RowCtx<'a> {
    pub cand: &'a NpcCandidates,
    pub outcome: u32,
    pub cset: Option<&'a CandidateSet<'a>>,
    pub extra: Option<ExtraTargetFeatures<'a>>,
    pub decided: bool,
    pub action_id: u32,
    pub target_id: u32,
    pub candidate_index: u32,
    pub reason: TraceReason,
}

impl Why {
    /// Write the one canonical NaN wherever a float of the snapshot is a
    /// NaN. A row whose scores overflowed carries NaN in its logits and
    /// terms, and which NaN bits the hardware made differs between x86, Arm
    /// and WebAssembly; a tool that hashes or diffs snapshots across
    /// machines must see the same bytes. No other value changes.
    fn canonicalise_nans(&mut self) {
        let fix = |x: &mut f32| *x = crate::dmath::canonical_nan(*x);
        for v in &mut self.verbs {
            for x in [
                &mut v.probability,
                &mut v.logit,
                &mut v.bias,
                &mut v.target_term,
                &mut v.switch_term,
                &mut v.mode_term,
                &mut v.other_term,
                &mut v.consider,
            ] {
                fix(x);
            }
        }
        for t in &mut self.terms {
            for x in [&mut t.value, &mut t.weight, &mut t.contribution] {
                fix(x);
            }
        }
    }
}

impl CpuThinker {
    /// Row `r`'s snapshot (after the call's step 3c).
    pub(super) fn fill_why(&self, brain: &Brain, r: usize, x: &RowCtx<'_>, out: &mut Why) {
        self.fill_why_terms(brain, r, x, out);
        out.canonicalise_nans();
    }

    /// [`Self::fill_why`] with the floats as the call computed them.
    fn fill_why_terms(&self, brain: &Brain, r: usize, x: &RowCtx<'_>, out: &mut Why) {
        *out = Why::default();
        let a = brain.action_count() as usize;
        let f = brain.input_count() as usize;
        let cand = x.cand;
        out.npc_id = cand.npc_id;
        out.status = self.row_status[r] as u32;
        out.mode_id = self.modes_out[r].mode_id;
        out.outcome = x.outcome;
        if !x.decided {
            return;
        }
        out.reason = x.reason as u32;
        out.style_id = u32::from(self.row_style[r]);
        out.action_id = x.action_id;
        out.target_id = x.target_id;
        out.candidate_index = x.candidate_index;
        let cons = brain.scoring() == crate::brain::Scoring::Considerations;
        let map = brain.source_map();
        let mask = &self.mask_buf[r * a..(r + 1) * a];
        let legal = |v: usize| super::is_legal(mask[v]);
        let rank_row = if cons {
            &self.logits[r * a..(r + 1) * a]
        } else {
            &self.probs[r * a..(r + 1) * a]
        };
        let rank = |v: usize| {
            let p = rank_row[v];
            if p.is_finite() {
                p
            } else {
                f32::NEG_INFINITY
            }
        };
        // Top verbs: best rank first, lowest id on ties (selection, no sort).
        let mut picked = [usize::MAX; WHY_MAX_VERBS];
        let mut n = 0;
        while n < WHY_MAX_VERBS {
            let mut best = usize::MAX;
            for v in (0..a).filter(|&v| legal(v) && !picked[..n].contains(&v)) {
                if best == usize::MAX || rank(v) > rank(best) {
                    best = v;
                }
            }
            if best == usize::MAX {
                break;
            }
            picked[n] = best;
            n += 1;
        }
        let style = u32::from(self.row_style[r]);
        let feats = &self.feat_buf[r * f..(r + 1) * f];
        let one_layer = brain.num_layers() == 1;
        let w = brain.layer_weights_styled(style, 0).unwrap_or(&[]);
        let bias = brain.layer_bias_styled(style, 0).unwrap_or(&[]);
        let (last, _, _, _) = eff_clock(cand, x.outcome);
        let fc = brain.feature_count() as usize;
        let mut nt = 0usize;
        for (i, &v) in picked[..n].iter().enumerate() {
            let vb = &mut out.verbs[i];
            vb.action_id = v as u32;
            vb.probability = self.probs[r * a + v];
            vb.logit = self.logits[r * a + v];
            vb.consider = 1.0;
            vb.target_id = NO_ID;
            vb.candidate_index = NO_ID;
            vb.term_first = nt as u32;
            vb.rule_id = map.span(RULE_ACTION, v as u32, 0).0;
            // The verb's target or candidate, as the call chose it.
            let (tid, ci, tterm) = self.verb_target(brain, r, v, cand, x.cset, x.extra);
            vb.target_id = tid;
            vb.candidate_index = ci;
            if cons {
                vb.bias = bias.get(v).copied().unwrap_or(1.0);
                vb.consider = self.logits[r * a + v];
                // The verb's considerations, smallest factor first.
                let mut used = [usize::MAX; WHY_TERMS_PER_VERB];
                for k in 0..WHY_TERMS_PER_VERB {
                    let mut best: Option<(usize, f32)> = None;
                    for (ci, c) in brain.considers().iter().enumerate() {
                        if c.action as usize != v || used[..k].contains(&ci) {
                            continue;
                        }
                        let fv = consideration_factor(
                            c.kind.apply(feats[c.feature as usize]),
                            self.cons_mod[v],
                        );
                        if best.is_none_or(|(_, b)| fv < b) {
                            best = Some((ci, fv));
                        }
                    }
                    let Some((ci, fv)) = best else { break };
                    used[k] = ci;
                    let c = &brain.considers()[ci];
                    let xv = feats[c.feature as usize];
                    let (rule_id, line, column) = map.span(RULE_CONSIDER, ci as u32, 0);
                    out.terms[nt] = WhyTerm {
                        action_id: v as u32,
                        kind: WHY_TERM_CONSIDER,
                        input: ci as u32,
                        feature: brain.input_feature(c.feature),
                        value: xv,
                        weight: c.kind.apply(xv),
                        contribution: fv,
                        span: SourceSpan { line, column },
                        rule_id,
                    };
                    nt += 1;
                }
                vb.term_count = nt as u32 - vb.term_first;
                continue;
            }
            vb.target_term = tterm;
            vb.switch_term = if last != NO_ID && (last as usize) < a {
                if last as usize != v {
                    let c = brain.verb_switch_cost(v);
                    if c > 0.0 {
                        -c
                    } else {
                        0.0
                    }
                } else {
                    let k = brain.keep_bonus(v);
                    if k > 0.0 {
                        k
                    } else {
                        0.0
                    }
                }
            } else {
                0.0
            };
            if brain.has_modes() {
                let md = &brain.modes().modes[self.modes_out[r].mode_id as usize];
                vb.mode_term = md
                    .bias
                    .iter()
                    .filter(|&&(u, _)| u as usize == v)
                    .map(|&(_, b)| b)
                    .sum();
            }
            if !brain.considers().is_empty() {
                vb.consider = self.gate[r * a + v];
            }
            let mut known = vb.target_term + vb.switch_term + vb.mode_term;
            if one_layer {
                vb.bias = bias.get(v).copied().unwrap_or(0.0);
                known += vb.bias;
                for (k, &xk) in feats.iter().enumerate() {
                    let wk = w.get(k * a + v).copied().unwrap_or(0.0);
                    if wk != 0.0 {
                        known += xk * wk;
                    }
                }
                // The largest feature terms by magnitude, first column on ties.
                let mut used = [usize::MAX; WHY_TERMS_PER_VERB];
                for t in 0..WHY_TERMS_PER_VERB {
                    let mut best: Option<(usize, f32)> = None;
                    for (k, &xk) in feats.iter().enumerate() {
                        let wk = w.get(k * a + v).copied().unwrap_or(0.0);
                        if wk == 0.0 || used[..t].contains(&k) {
                            continue;
                        }
                        let c = (xk * wk).abs();
                        if best.is_none_or(|(_, b)| c > b) {
                            best = Some((k, c));
                        }
                    }
                    let Some((k, _)) = best else { break };
                    used[t] = k;
                    let wk = w[k * a + v];
                    // The row's style's `feature` line when it set this
                    // weight, else the action's own line.
                    let (rule_id, line, column) = match map.style_span(style, v as u32, k as u32) {
                        (0, _, _) => map.span(RULE_TERM, v as u32, k as u32),
                        s => s,
                    };
                    out.terms[nt] = WhyTerm {
                        action_id: v as u32,
                        kind: WHY_TERM_FEATURE,
                        input: k as u32,
                        feature: if k < fc {
                            k as u32
                        } else {
                            brain.input_feature(k as u32)
                        },
                        value: feats[k],
                        weight: wk,
                        contribution: feats[k] * wk,
                        span: SourceSpan { line, column },
                        rule_id,
                    };
                    nt += 1;
                }
            }
            vb.other_term = if vb.logit.is_finite() && known.is_finite() {
                vb.logit - known
            } else {
                0.0
            };
            vb.term_count = nt as u32 - vb.term_first;
        }
        out.verb_count = n as u32;
        out.term_count = nt as u32;
        // Vetoes: every verb of the legal list the brain took out.
        let lc = (cand.legal_count as usize).min(cand.legal_verbs.len());
        let mut nv = 0usize;
        for v in 0..a {
            if legal(v) || !cand.legal_verbs[..lc].contains(&(v as u32)) {
                continue;
            }
            let (kind, source) = self.veto_of(brain, r, v, cand, x.outcome);
            out.vetoes_total += 1;
            if nv < WHY_MAX_VETOES {
                let (rule_id, line, column) = match kind {
                    WHY_VETO_CONSIDER if source != NO_ID => map.span(RULE_CONSIDER, source, 0),
                    WHY_VETO_MIN_COMMIT => map.span(RULE_MIN_COMMIT, source, 0),
                    WHY_VETO_COOLDOWN => map.span(RULE_COOLDOWN, v as u32, 0),
                    _ => (0, 0, 0),
                };
                out.vetoes[nv] = WhyVeto {
                    action_id: v as u32,
                    kind,
                    source,
                    span: SourceSpan { line, column },
                    rule_id,
                    ..WhyVeto::default()
                };
                nv += 1;
            }
        }
        out.veto_count = nv as u32;
    }

    /// Verb `v`'s target or candidate: `(id, candidate index, term)`.
    fn verb_target(
        &self,
        brain: &Brain,
        r: usize,
        v: usize,
        cand: &NpcCandidates,
        cset: Option<&CandidateSet<'_>>,
        extra: Option<ExtraTargetFeatures<'_>>,
    ) -> (u32, u32, f32) {
        let a = brain.action_count() as usize;
        let style = u32::from(self.row_style[r]);
        let tf = brain
            .target_feature_names()
            .len()
            .min(MAX_TOTAL_TARGET_FEATURES);
        let tw = brain
            .target_weights_styled(style)
            .and_then(|t| t.get(v * tf..(v + 1) * tf))
            .unwrap_or(&[]);
        let term = |score: f32, feats: &[f32], cand_idx: Option<usize>, slot_idx: usize| {
            let mut t = score;
            for (k, &wk) in tw.iter().enumerate() {
                if wk != 0.0 {
                    let x = if k < MAX_TARGET_FEATURES {
                        feats[k]
                    } else {
                        match (extra, cand_idx) {
                            (Some(ex), Some(ci)) => ex.cand_val(ci, k),
                            (Some(ex), None) => ex.row_val(r, slot_idx, k),
                            (None, _) => 0.0,
                        }
                    };
                    let x = brain
                        .target_curve(v as u32, k as u32)
                        .map_or(x, |c| c.apply(x));
                    t += wk * x;
                }
            }
            if t.is_finite() {
                t
            } else {
                0.0
            }
        };
        match cset {
            Some(cs) => match self.best_c[r * a + v] {
                u16::MAX => (NO_ID, NO_ID, 0.0),
                i => {
                    let first = cs.runs[r].first as usize;
                    let c = &cs.row(r)[i as usize];
                    (
                        c.id,
                        u32::from(i),
                        term(c.score, &c.features, Some(first + i as usize), 0),
                    )
                }
            },
            None => match self.best_t[r * a + v] {
                u8::MAX => (NO_ID, NO_ID, 0.0),
                t => {
                    let t = t as usize;
                    let fs =
                        &cand.target_features[t * MAX_TARGET_FEATURES..][..MAX_TARGET_FEATURES];
                    (
                        cand.target_ids[t],
                        NO_ID,
                        term(cand.target_scores[t], fs, None, t),
                    )
                }
            },
        }
    }

    /// Why listed verb `v` was taken out of row `r`.
    fn veto_of(
        &self,
        brain: &Brain,
        r: usize,
        v: usize,
        cand: &NpcCandidates,
        outcome: u32,
    ) -> (u32, u32) {
        let a = brain.action_count() as usize;
        if brain.has_modes() && !brain.modes().modes[self.modes_out[r].mode_id as usize].allows(v) {
            return (WHY_VETO_MODE, NO_ID);
        }
        let rt = brain.routine();
        if !rt.is_empty() {
            let blocked = rt
                .schedule
                .as_ref()
                .and_then(|sc| sc.blocks.get(self.rt_block[r] as usize))
                .and_then(|b| b.effect.legal.as_ref())
                .is_some_and(|l| !l[v]);
            let ordered = !self.rt_ignored[r]
                && rt
                    .order_rules
                    .get(self.rt_rule[r] as usize)
                    .and_then(|o| o.effect.legal.as_ref())
                    .is_some_and(|l| !l[v]);
            if blocked || ordered {
                return (WHY_VETO_ROUTINE, NO_ID);
            }
        }
        let cons = brain.scoring() == crate::brain::Scoring::Considerations;
        let f = brain.input_count() as usize;
        let feats = &self.feat_buf[r * f..(r + 1) * f];
        let line = brain.considers().iter().position(|c| {
            c.action as usize == v && {
                let g = c.kind.apply(feats[c.feature as usize]);
                !(g.is_finite() && g > 0.0)
            }
        });
        if let Some(l) = line {
            return (WHY_VETO_CONSIDER, l as u32);
        }
        let style = u32::from(self.row_style[r]);
        let weight = brain
            .layer_bias_styled(style, 0)
            .and_then(|b| b.get(v).copied())
            .unwrap_or(1.0);
        if cons && weight == 0.0 {
            return (WHY_VETO_CONSIDER, NO_ID);
        }
        let (last, prev, age, failed) = eff_clock(cand, outcome);
        if outcome == OUTCOME_FAILED
            && failed != NO_ID
            && failed as usize == v
            && cand.interrupt == 0
        {
            return (WHY_VETO_OUTCOME, NO_ID);
        }
        if brain.has_verb_timing() && cand.interrupt == 0 {
            if last != NO_ID
                && (last as usize) < a
                && last as usize != v
                && age < brain.min_commit(last as usize)
            {
                return (WHY_VETO_MIN_COMMIT, last);
            }
            if prev as usize == v && prev != last && age < brain.cooldown(v) {
                return (WHY_VETO_COOLDOWN, NO_ID);
            }
        }
        (WHY_VETO_OTHER, NO_ID)
    }
}

/// `RowStatus` is a `u32` enum: the codes `Why::status` carries.
const _: () = assert!(std::mem::size_of::<RowStatus>() == 4);
