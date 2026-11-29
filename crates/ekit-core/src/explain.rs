//! Explain one NPC row: every term behind every verb's score.
//!
//! [`explain_row`] answers "why did this NPC do that?" for one row of a
//! decision call. Per verb it lists the bias, each feature (or curve column)
//! times its weight, the best target's term, the goal and memory terms (with
//! a life table), the switch cost or keep bonus, the `consider` factor and
//! any veto, the logit they sum to, and the engine's own probability.
//!
//! The decision and probabilities come from running the real CPU thinker on
//! this one row (on a copy of the life table, so nothing the game owns
//! changes); the terms are recomputed from the brain beside it. The terms
//! sum to the logit up to float rounding; the probability and the decision
//! are exactly the engine's. One-layer (text) brains only: a trained
//! multi-layer brain has no per-feature terms.
//!
//! Under `scoring = considerations` a verb has no feature terms: its
//! [`VerbExplanation::factors`] list every consideration (its `consider`
//! lines, then its target lines for the target it aims at), `bias` is its
//! `weight`, `consider` the product of the factors and `logit` the score
//! (`weight * consider` plus the goal, memory and switch terms), computed
//! in the thinker's order: without a life table it is the engine's score
//! bit for bit.

use crate::brain::{
    consideration_factor, consideration_mod_factor, Brain, Scoring, MAX_LEGAL_VERBS, MAX_TARGETS,
    MAX_TARGET_FEATURES, MAX_TOTAL_TARGET_FEATURES, NO_ID,
};
use crate::error::{CoreError, Result};
use crate::life::LifeTable;
use crate::modes::{Condition, ModeState, TransitionCheck};
use crate::thinker::{
    CpuThinker, Decision, ExtraTargetFeatures, NpcCandidates, ObservationAdapter, ThinkArgs,
    ThinkOut, Why, WhyTerm, WHY_TERM_CONSIDER, WHY_VETO_COOLDOWN, WHY_VETO_MIN_COMMIT,
};

/// One input column times its weight, for one verb.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Term {
    /// Input column: a feature id (`< feature_count`), or a curve column
    /// (`feature_count + i` is `Brain::curves()[i]`).
    pub input: u32,
    /// The feature the column reads (the curve's feature for a curve column).
    pub feature: u32,
    /// The column's value for this row (after the adapter and the curve).
    pub value: f32,
    /// The verb's weight on it (in the row's style).
    pub weight: f32,
    /// `value * weight`.
    pub contribution: f32,
}

/// One consideration of a verb: a `consider` line, or (under `scoring =
/// considerations`) a target line for the verb's chosen target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Factor {
    /// `true` for a target line (`feature` is then a target feature id).
    pub target: bool,
    /// The feature (or target feature) the line reads.
    pub feature: u32,
    /// Its value for this row (or for the chosen target).
    pub value: f32,
    /// The curve's output, clamped to `0..=1` (non-finite counts as 0).
    pub response: f32,
    /// What multiplies the verb's score: under considerations the response
    /// compensated for the verb's consideration count; under utility the
    /// response itself.
    pub factor: f32,
}

/// Everything behind one verb's score.
#[derive(Clone, Debug, PartialEq)]
pub struct VerbExplanation {
    /// Brain action id.
    pub action: u32,
    /// In the row's legal list.
    pub legal: bool,
    /// The verb's bias (in the row's style).
    pub bias: f32,
    /// Non-zero feature and curve terms, in column order.
    pub terms: Vec<Term>,
    /// The target this verb aims at, or [`NO_ID`].
    pub target_id: u32,
    /// The best target's term (game score plus target-feature weights), 0
    /// when no target is nominated.
    pub target_term: f32,
    /// `goal_weight * advance` (+ plan bonus) from the resident's goal.
    pub goal_term: f32,
    /// `remember` lines that fired.
    pub memory_term: f32,
    /// `- switch_cost` (another verb than the current one) or `+ keep_bonus`.
    pub switch_term: f32,
    /// The row's mode's `bias` line for this verb (0 without one).
    pub mode_term: f32,
    /// Product of the verb's `consider` factors (1 without any); 0 vetoes.
    /// Under considerations, the product of every factor, target lines
    /// included.
    pub consider: f32,
    /// Each consideration, in the order the engine multiplies them.
    pub factors: Vec<Factor>,
    /// Removed by `min_commit` or `cooldown` this pulse.
    pub timing_veto: bool,
    /// The score the terms add up to (before the mask and the softmax).
    pub logit: f32,
    /// The engine's probability for this verb (0 for a verb that could not
    /// win this row).
    pub probability: f32,
}

/// One row, explained.
#[derive(Clone, Debug, PartialEq)]
pub struct RowExplanation {
    /// The style the row was scored with (the interrupt style when the flag
    /// was up).
    pub style: u32,
    /// One entry per brain verb, in action id order.
    pub verbs: Vec<VerbExplanation>,
    /// The engine's decision for the row.
    pub decision: Decision,
    /// The supervisor's reason (`TraceReason` code).
    pub reason: u32,
    /// The row's mode after the step (all zero for a brain without modes).
    pub mode: ModeState,
    /// Every transition, checked for this row: why the one that fired did,
    /// and why the others did not. Empty without modes.
    pub transitions: Vec<TransitionCheck>,
}

/// Explain one row. `raw` is the row's raw fields (with `adapter`) or its
/// features (without). `life` is `(table, resident, pulse)` for the life
/// path; the table is not changed. `prev` is the row's live decision before
/// the call.
pub fn explain_row(
    brain: &Brain,
    adapter: Option<&ObservationAdapter>,
    raw: &[f32],
    cand: &NpcCandidates,
    prev: Decision,
    life: Option<(&LifeTable, u32, u64)>,
) -> Result<RowExplanation> {
    explain_row_with_extra(brain, adapter, raw, cand, prev, life, None)
}

/// Explain one row with optional side-array target features (for brains
/// declaring 5 to 16 `target_features`).
pub fn explain_row_with_extra(
    brain: &Brain,
    adapter: Option<&ObservationAdapter>,
    raw: &[f32],
    cand: &NpcCandidates,
    prev: Decision,
    life: Option<(&LifeTable, u32, u64)>,
    extra: Option<ExtraTargetFeatures<'_>>,
) -> Result<RowExplanation> {
    if brain.num_layers() != 1 {
        return Err(CoreError::InvalidBrain(
            "explain needs a one-layer (text) brain",
        ));
    }
    let a = brain.action_count() as usize;
    let fc = brain.feature_count() as usize;
    let f = brain.input_count() as usize;

    // The engine's own result for this row.
    let mut thinker = CpuThinker::new(brain, 1, 1)?;
    let mut sample = *cand;
    sample.trace_sample = 1;
    let mut d = [prev];
    let stride = raw.len();
    let mut table = life.map(|(t, _, _)| t.clone());
    if extra.is_some() || brain.target_feature_names().len() > MAX_TARGET_FEATURES {
        let samples = [sample];
        let residents = life.map(|(_, resident, _)| [resident]);
        let mut args = ThinkArgs::new(&samples, raw).maybe_adapter(adapter, stride);
        if let (Some(t), Some(res), Some((_, _, pulse))) = (&mut table, &residents, life) {
            args = args.life(t, res, pulse);
        }
        if let Some(ex) = extra {
            args = args.with_extra_target_features(ex);
        }
        thinker.think(brain, args, ThinkOut::new(&mut d))?;
    } else {
        match (&mut table, life) {
            (Some(t), Some((_, resident, pulse))) => {
                thinker.think_batch_life(
                    brain,
                    t,
                    &[resident],
                    pulse,
                    0,
                    adapter,
                    raw,
                    stride,
                    &[sample],
                    &mut d,
                    1,
                )?;
            }
            _ => {
                thinker.think_batch(brain, 0, adapter, raw, stride, &[sample], &mut d, 1)?;
            }
        }
    }
    let probs: Vec<f32> = thinker
        .row_scores(0)
        .ok_or(CoreError::InvalidId(
            "the row failed (bad input, style or legal list): nothing to explain",
        ))?
        .to_vec();
    let reason = thinker.traces().first().map_or(0, |t| t.reason);
    let mode = thinker.row_modes().first().copied().unwrap_or_default();

    // The inputs, as the thinker builds them.
    let mut inputs = vec![0.0f32; f];
    match adapter {
        Some(ad) => ad.adapt_row(raw, &mut inputs[..fc])?,
        None => inputs[..fc].copy_from_slice(raw.get(..fc).ok_or(CoreError::LengthMismatch {
            expected: fc,
            got: raw.len(),
        })?),
    }
    brain.expand_inputs(&mut inputs);

    let style = brain.row_style(cand.style_id, cand.interrupt != 0, mode.mode_id);
    let mode_def = brain.modes().modes.get(mode.mode_id as usize);
    let transitions = if brain.has_modes() {
        brain.modes().check(
            &inputs[..fc],
            cand.interrupt != 0,
            cand.mode_id,
            cand.mode_age_pulses,
        )
    } else {
        Vec::new()
    };
    let mode_term = |v: usize| {
        mode_def.map_or(0.0, |m| {
            m.bias
                .iter()
                .find(|&&(u, _)| u as usize == v)
                .map_or(0.0, |&(_, b)| b)
        })
    };
    let w = brain.layer_weights_styled(style, 0).unwrap_or(&[]);
    let bias = brain.layer_bias_styled(style, 0).unwrap_or(&[]);
    let tw_all = brain.target_weights_styled(style).unwrap_or(&[]);
    let tf = brain
        .target_feature_names()
        .len()
        .min(MAX_TOTAL_TARGET_FEATURES);
    let target_feat = |t: usize, k: usize| -> f32 {
        if k < MAX_TARGET_FEATURES {
            cand.target_features[t * MAX_TARGET_FEATURES + k]
        } else {
            extra.map_or(0.0, |ex| ex.row_val(0, t, k))
        }
    };
    let lc = (cand.legal_count as usize).min(MAX_LEGAL_VERBS);
    let legal = |v: usize| {
        cand.legal_verbs[..lc].contains(&(v as u32)) && mode_def.is_none_or(|m| m.allows(v))
    };

    // Goal and memory terms, on a copy of the table taken before the call.
    let mut goal = vec![0.0f32; a];
    let mut memory = vec![0.0f32; a];
    if let Some((t, resident, pulse)) = life {
        let mut t = t.clone();
        let i = resident as usize;
        let mask: Vec<f32> = (0..a).map(|v| if legal(v) { 1.0 } else { 0.0 }).collect();
        if !brain.goals().is_empty() && mask.iter().any(|&m| m > 0.0) {
            t.goal_pass_one(
                brain,
                i,
                &inputs,
                cand.interrupt != 0,
                cand,
                extra.map(|ex| (ex, 0)),
                pulse,
            );
            if brain.has_planner() {
                let mut p = crate::plan::Planner::for_brain(brain)?;
                let mut rep = crate::plan::PlanReport::default();
                t.plan_pass_one(brain, i, &inputs, &mut p, &mut rep, pulse);
            }
            t.skip_illegal_steps(brain, i, &mask);
            for (v, g) in goal.iter_mut().enumerate() {
                *g = t.goal_bonus(brain, i, v);
            }
        }
        t.add_memory(brain, i, &mut memory);
    }

    let cons = brain.scoring() == Scoring::Considerations;
    let mut verbs = Vec::with_capacity(a);
    for v in 0..a {
        if cons {
            let x = explain_considerations(
                brain,
                style,
                &inputs,
                cand,
                extra,
                v,
                goal[v],
                memory[v],
                mode_term(v),
            );
            let age = cand.verb_age_pulses;
            let timing_veto = timing_vetoed(brain, cand, v, age, &legal);
            verbs.push(VerbExplanation {
                legal: legal(v),
                timing_veto,
                probability: probs.get(v).copied().unwrap_or(0.0),
                goal_term: goal[v],
                memory_term: memory[v],
                ..x
            });
            continue;
        }
        let mut terms = Vec::new();
        let mut logit = bias.get(v).copied().unwrap_or(0.0);
        for (k, &x) in inputs.iter().enumerate() {
            let wv = w.get(k * a + v).copied().unwrap_or(0.0);
            if wv != 0.0 {
                let feature = if k < fc {
                    k as u32
                } else {
                    brain.curves()[k - fc].feature
                };
                terms.push(Term {
                    input: k as u32,
                    feature,
                    value: x,
                    weight: wv,
                    contribution: x * wv,
                });
                logit += x * wv;
            }
        }
        logit += goal[v] + memory[v];
        logit += mode_term(v);
        // Switch cost / keep bonus.
        let last = cand.last_verb_id;
        let mut switch_term = 0.0f32;
        if last != NO_ID && (last as usize) < a {
            if last as usize != v {
                let c = brain.verb_switch_cost(v);
                if c > 0.0 {
                    switch_term = -c;
                }
            } else {
                let k = brain.keep_bonus(v);
                if k > 0.0 {
                    switch_term = k;
                }
            }
        }
        logit += switch_term;
        // Best target, as the thinker picks it.
        let tw = tw_all.get(v * tf..(v + 1) * tf).unwrap_or(&[]);
        let mut best: Option<(usize, f32)> = None;
        for t in 0..MAX_TARGETS {
            if cand.target_mask & (1u32 << t) == 0 {
                continue;
            }
            let mut term = cand.target_scores[t];
            for (k, &wk) in tw.iter().enumerate() {
                if wk != 0.0 {
                    let x = target_feat(t, k);
                    let x = brain
                        .target_curve(v as u32, k as u32)
                        .map_or(x, |c| c.apply(x));
                    term += wk * x;
                }
            }
            let term = if term.is_finite() {
                term
            } else {
                f32::NEG_INFINITY
            };
            if best.is_none_or(|(_, b)| term > b) {
                best = Some((t, term));
            }
        }
        let (target_id, target_term) = match best {
            Some((t, term)) if term.is_finite() => (cand.target_ids[t], term),
            Some((t, _)) => (cand.target_ids[t], 0.0),
            None => (NO_ID, 0.0),
        };
        logit += target_term;
        // Consider factors.
        let mut consider = 1.0f32;
        let mut factors = Vec::new();
        for c in brain.considers().iter().filter(|c| c.action as usize == v) {
            let x = inputs[c.feature as usize];
            let g = c.kind.apply(x);
            let g = if g.is_finite() {
                g.clamp(0.0, 1.0)
            } else {
                0.0
            };
            consider *= g;
            factors.push(Factor {
                target: false,
                feature: c.feature,
                value: x,
                response: g,
                factor: g,
            });
        }
        let age = cand.verb_age_pulses;
        let timing_veto = timing_vetoed(brain, cand, v, age, &legal);
        verbs.push(VerbExplanation {
            action: v as u32,
            legal: legal(v),
            bias: bias.get(v).copied().unwrap_or(0.0),
            terms,
            target_id,
            target_term,
            goal_term: goal[v],
            memory_term: memory[v],
            switch_term,
            mode_term: mode_term(v),
            consider,
            factors,
            timing_veto,
            logit,
            probability: probs.get(v).copied().unwrap_or(0.0),
        });
    }
    let mut out = RowExplanation {
        style,
        verbs,
        decision: d[0],
        reason,
        mode,
        transitions,
    };
    out.canonicalise_nans();
    Ok(out)
}

impl RowExplanation {
    /// Write the one canonical NaN wherever a float of the explanation is a
    /// NaN (an overflowed row): the hardware's NaN bits differ between
    /// platforms, and explanations are compared across machines.
    fn canonicalise_nans(&mut self) {
        let fix = |x: &mut f32| *x = crate::dmath::canonical_nan(*x);
        for v in &mut self.verbs {
            for x in [
                &mut v.bias,
                &mut v.target_term,
                &mut v.goal_term,
                &mut v.memory_term,
                &mut v.switch_term,
                &mut v.mode_term,
                &mut v.consider,
                &mut v.logit,
                &mut v.probability,
            ] {
                fix(x);
            }
            for t in &mut v.terms {
                for x in [&mut t.value, &mut t.weight, &mut t.contribution] {
                    fix(x);
                }
            }
            for f in &mut v.factors {
                for x in [&mut f.value, &mut f.response, &mut f.factor] {
                    fix(x);
                }
            }
        }
    }
}

/// Timing vetoes, as the thinker applies them (never under interrupt).
fn timing_vetoed(
    brain: &Brain,
    cand: &NpcCandidates,
    v: usize,
    age: u32,
    legal: &dyn Fn(usize) -> bool,
) -> bool {
    let a = brain.action_count() as usize;
    brain.has_verb_timing()
        && cand.interrupt == 0
        && legal(v)
        && ((cand.prev_verb_id as usize == v
            && cand.prev_verb_id != cand.last_verb_id
            && age < brain.cooldown(v)
            && (0..a).any(|u| u != v && legal(u)))
            || (cand.last_verb_id != NO_ID
                && (cand.last_verb_id as usize) < a
                && cand.last_verb_id as usize != v
                && legal(cand.last_verb_id as usize)
                && age < brain.min_commit(cand.last_verb_id as usize)))
}

/// The switch cost or keep bonus term of verb `v`.
fn switch_term_of(brain: &Brain, cand: &NpcCandidates, v: usize) -> f32 {
    let a = brain.action_count() as usize;
    let last = cand.last_verb_id;
    if last != NO_ID && (last as usize) < a {
        if last as usize != v {
            let c = brain.verb_switch_cost(v);
            if c > 0.0 {
                return -c;
            }
        } else {
            let k = brain.keep_bonus(v);
            if k > 0.0 {
                return k;
            }
        }
    }
    0.0
}

/// One target feature's contribution to one verb's score on one target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetFeatureExplanation {
    /// Target feature id (`0..brain.target_feature_names().len()`).
    pub feature: u32,
    /// Raw target feature value passed for this target.
    pub value: f32,
    /// Value after the verb's `target_curve` (or `value` when uncurved).
    pub response: f32,
    /// Weight on this target feature for `(style, action)`.
    pub weight: f32,
    /// `weight * response` (0 when `weight == 0`).
    pub contribution: f32,
}

/// Per-target breakdown for one `(style, action, target)`.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetExplanation {
    /// Action id this target was scored for.
    pub action: u32,
    /// Style id used to read target weights.
    pub style: u32,
    /// Target id (`target_ids[slot]` or `candidate.id`).
    pub target_id: u32,
    /// Base game-supplied `target_score` before feature contributions.
    pub target_score: f32,
    /// Total target term (`target_score` plus feature contributions, 0 when
    /// non-finite), matching [`VerbExplanation::target_term`] and
    /// `WhyVerb::target_term`.
    pub target_term: f32,
    /// One entry per brain target feature (`0..tf`).
    pub features: Vec<TargetFeatureExplanation>,
}

/// Explain every target feature's contribution for one `(style, action, target)`.
///
/// `target_features` holds the target's `tf` raw feature values (`0..tf`,
/// including any side-array features `4..tf`), and `target_score` is the
/// game-supplied base score on that target slot or candidate. Under utility
/// scoring, `target_score + sum(features[k].contribution) == target_term` (up
/// to float rounding, zero when non-finite), matching
/// `WhyVerb::target_term` and [`VerbExplanation::target_term`].
pub fn explain_target(
    brain: &Brain,
    style: u32,
    action: u32,
    target_id: u32,
    target_score: f32,
    target_features: &[f32],
) -> Result<TargetExplanation> {
    let a = brain.action_count() as usize;
    let v = action as usize;
    if v >= a {
        return Err(CoreError::InvalidId("unknown action id"));
    }
    if (style as usize) >= brain.style_names().len() {
        return Err(CoreError::InvalidId("unknown style id"));
    }
    let tf = brain
        .target_feature_names()
        .len()
        .min(MAX_TOTAL_TARGET_FEATURES);
    if target_features.len() < tf {
        return Err(CoreError::LengthMismatch {
            expected: tf,
            got: target_features.len(),
        });
    }
    let tw = brain
        .target_weights_styled(style)
        .and_then(|t| t.get(v * tf..(v + 1) * tf))
        .unwrap_or(&[]);
    let mut features = Vec::with_capacity(tf);
    let mut total = target_score;
    for (k, &x) in target_features[..tf].iter().enumerate() {
        let weight = tw.get(k).copied().unwrap_or(0.0);
        let response = brain
            .target_curve(action, k as u32)
            .map_or(x, |c| c.apply(x));
        let contribution = if weight != 0.0 {
            let term = weight * response;
            total += term;
            term
        } else {
            0.0
        };
        features.push(TargetFeatureExplanation {
            feature: k as u32,
            value: crate::dmath::canonical_nan(x),
            response: crate::dmath::canonical_nan(response),
            weight: crate::dmath::canonical_nan(weight),
            contribution: crate::dmath::canonical_nan(contribution),
        });
    }
    let target_term = if total.is_finite() { total } else { 0.0 };
    Ok(TargetExplanation {
        action,
        style,
        target_id,
        target_score: crate::dmath::canonical_nan(target_score),
        target_term: crate::dmath::canonical_nan(target_term),
        features,
    })
}

/// One verb under `scoring = considerations`, in the thinker's order
/// (`legal`, `timing_veto` and `probability` are filled by the caller).
#[allow(clippy::too_many_arguments)]
fn explain_considerations(
    brain: &Brain,
    style: u32,
    inputs: &[f32],
    cand: &NpcCandidates,
    extra: Option<ExtraTargetFeatures<'_>>,
    v: usize,
    goal: f32,
    memory: f32,
    mode_term: f32,
) -> VerbExplanation {
    let m = consideration_mod_factor(brain.consideration_count(v));
    let mut factors = Vec::new();
    let mut product = 1.0f32;
    for c in brain.considers().iter().filter(|c| c.action as usize == v) {
        let x = inputs[c.feature as usize];
        let y = c.kind.apply(x);
        let factor = consideration_factor(y, m);
        product *= factor;
        factors.push(Factor {
            target: false,
            feature: c.feature,
            value: x,
            response: consideration_factor(y, 0.0),
            factor,
        });
    }
    let tf = brain
        .target_feature_names()
        .len()
        .min(MAX_TOTAL_TARGET_FEATURES);
    let target_feat = |t: usize, k: usize| -> f32 {
        if k < MAX_TARGET_FEATURES {
            cand.target_features[t * MAX_TARGET_FEATURES + k]
        } else {
            extra.map_or(0.0, |ex| ex.row_val(0, t, k))
        }
    };
    let lines: Vec<usize> = (0..tf)
        .filter(|&k| brain.target_weight(v, k) != 0.0)
        .collect();
    let mut target_id = NO_ID;
    if lines.is_empty() {
        // The best game-scored target (first on ties, non-finite last).
        let mut best: Option<(usize, f32)> = None;
        for t in 0..MAX_TARGETS {
            if cand.target_mask & (1u32 << t) == 0 {
                continue;
            }
            let s = cand.target_scores[t];
            let s = if s.is_finite() { s } else { f32::NEG_INFINITY };
            if best.is_none_or(|(_, b)| s > b) {
                best = Some((t, s));
            }
        }
        if let Some((t, _)) = best {
            target_id = cand.target_ids[t];
        }
    } else {
        let mut best: Option<(usize, f32)> = None;
        for t in 0..MAX_TARGETS {
            if cand.target_mask & (1u32 << t) == 0 {
                continue;
            }
            let mut p = product;
            for &k in &lines {
                let x = target_feat(t, k);
                let y = brain
                    .target_curve(v as u32, k as u32)
                    .map_or(x, |c| c.apply(x));
                p *= consideration_factor(y, m);
            }
            if best.is_none_or(|(_, b)| p > b) {
                best = Some((t, p));
            }
        }
        if let Some((t, p)) = best {
            target_id = cand.target_ids[t];
            product = p;
            for &k in &lines {
                let x = target_feat(t, k);
                let y = brain
                    .target_curve(v as u32, k as u32)
                    .map_or(x, |c| c.apply(x));
                factors.push(Factor {
                    target: true,
                    feature: k as u32,
                    value: x,
                    response: consideration_factor(y, 0.0),
                    factor: consideration_factor(y, m),
                });
            }
        }
    }
    let weight = brain.action_weight(style, v).unwrap_or(1.0);
    let switch_term = switch_term_of(brain, cand, v);
    // The thinker: weight * product, then the goal and memory terms (life
    // path), the mode's bias, then the switch term.
    let mut logit = product * weight;
    logit += goal;
    logit += memory;
    logit += mode_term;
    logit += switch_term;
    VerbExplanation {
        action: v as u32,
        legal: false,
        bias: weight,
        terms: Vec::new(),
        target_id,
        target_term: 0.0,
        goal_term: 0.0,
        memory_term: 0.0,
        switch_term,
        mode_term,
        consider: product,
        factors,
        timing_veto: false,
        logit,
        probability: 0.0,
    }
}

/// The mode part of an explanation as plain lines: the mode the row was
/// decided in, the transition that fired and why, and why each other
/// transition out of the row's mode did not. Empty for a brain without
/// modes.
pub fn mode_text(brain: &Brain, cand: &NpcCandidates, x: &RowExplanation) -> String {
    if !brain.has_modes() {
        return String::new();
    }
    let names = brain.mode_names();
    let name = |m: u32| names.get(m as usize).map_or("?", String::as_str);
    let mut s = String::new();
    let m = x.mode;
    if m.transition != 0 {
        s.push_str(&format!(
            "mode {}: entered from {} by transition {} (after {} pulses there)\n",
            name(m.mode_id),
            name(m.from_mode_id),
            m.transition,
            cand.mode_age_pulses
        ));
    } else {
        s.push_str(&format!(
            "mode {}: stays ({} pulses in it, this one included)\n",
            name(m.mode_id),
            m.mode_age_pulses
        ));
    }
    let lines = &brain.annotations().lines.transitions;
    for c in &x.transitions {
        if !c.from_matches {
            continue;
        }
        let t = &brain.modes().transitions[c.transition as usize - 1];
        let at = lines
            .get(c.transition as usize - 1)
            .and_then(|&l| brain.annotations().label(l))
            .map_or(String::new(), |l| format!(" ({l})"));
        let conds: Vec<String> = c
            .conditions
            .iter()
            .map(|k| match k.condition {
                Condition::Feature { feature, op, value } => format!(
                    "{} = {} {} {} {}",
                    brain.feature_names()[feature as usize],
                    k.value,
                    op.as_str(),
                    value,
                    if k.holds { "yes" } else { "no" }
                ),
                Condition::Interrupt(want) => format!(
                    "{}interrupt {}",
                    if want { "" } else { "not " },
                    if k.holds { "yes" } else { "no" }
                ),
            })
            .collect();
        let state = if c.fired {
            "fired".to_owned()
        } else if c.held_by_min_stay {
            format!(
                "held: min_stay {} of {}",
                brain.modes().modes[cand.mode_id as usize].min_stay,
                name(cand.mode_id)
            )
        } else if c.waiting_after {
            format!("waiting: after {} pulses", t.after)
        } else if c.conditions.iter().all(|k| k.holds) {
            "not tried: an earlier transition fired".to_owned()
        } else {
            "conditions not met".to_owned()
        };
        s.push_str(&format!(
            "transition {}{at} -> {}: {state}{}{}\n",
            c.transition,
            name(t.to),
            if conds.is_empty() { "" } else { "; " },
            conds.join(", ")
        ));
    }
    s
}

/// Why a resident follows its plan, as plain lines: its goal and what it
/// wants, the facts the game reported, and the plan's state: which steps,
/// which step is next, its cost, the search's node count, the pulse it was
/// made and why (goal set, the next step's `pre` failed, a fact it read
/// changed), or why there is none (no plan within `plan_len` steps, the
/// node cap, the call's node budget). Reads the table as the last life call
/// left it; changes nothing. Tools use: it allocates.
pub fn plan_text(brain: &Brain, life: &LifeTable, resident: u32) -> Result<String> {
    use crate::plan::{PlanStatus, PlanWhy};
    let info = life.info(resident)?;
    let p = life.plan_info(resident)?;
    let pl = brain.planner();
    let Some(goal) = brain.goals().get(info.goal_id as usize) else {
        return Ok("no goal\n".to_owned());
    };
    let names = brain.action_names();
    let steps: Vec<&str> = info
        .plan
        .iter()
        .take_while(|&&v| v != NO_ID)
        .map(|&v| names.get(v as usize).map_or("?", String::as_str))
        .collect();
    let chain = |s: &[&str]| {
        if s.is_empty() {
            "(no steps: the wants already hold)".to_owned()
        } else {
            s.join(" -> ")
        }
    };
    let mut s = String::new();
    if !pl.auto(info.goal_id) {
        s.push_str(&format!(
            "goal {}: fixed plan {} (step {})\n",
            goal.name,
            chain(&steps),
            info.plan_step
        ));
        return Ok(s);
    }
    let g = pl.goals[info.goal_id as usize];
    let m = pl.fact_mask();
    s.push_str(&format!(
        "goal {} (plan auto) wants {}\n",
        goal.name,
        pl.facts_text(g.want_on, g.want_off)
    ));
    s.push_str(&format!(
        "facts: {}\n",
        pl.facts_text(p.facts & m, !p.facts & m)
    ));
    let why = PlanWhy::from_u8(p.why as u8).as_str();
    match PlanStatus::from_u8(p.status as u8) {
        PlanStatus::Ready => {
            s.push_str(&format!(
                "plan {} (made at pulse {} because: {why}; cost {}, {} nodes expanded)\n",
                chain(&steps),
                p.planned_pulse,
                p.cost,
                p.nodes_expanded
            ));
            if let Some(&v) = info
                .plan
                .get(info.plan_step as usize)
                .filter(|&&v| v != NO_ID)
            {
                let a = pl.actions[v as usize];
                let pre = pl.facts_text(a.pre_on, a.pre_off);
                s.push_str(&format!(
                    "next step {} ({} of {}): needs {}, makes {}\n",
                    names[v as usize],
                    info.plan_step + 1,
                    steps.len(),
                    if pre.is_empty() { "nothing" } else { &pre },
                    pl.facts_text(a.eff_on, a.eff_off)
                ));
            } else {
                s.push_str("every step is done\n");
            }
        }
        PlanStatus::Pending => s.push_str(&format!(
            "plan pending ({why}): the call's node budget ran out; keeping {}\n",
            if steps.is_empty() {
                "no plan".to_owned()
            } else {
                format!("the previous plan {}", chain(&steps))
            }
        )),
        PlanStatus::Failed => s.push_str(&format!(
            "no plan ({why}): {} after {} nodes at pulse {}; retried when the facts change\n",
            if p.hit_node_cap != 0 {
                "the search hit plan_nodes".to_owned()
            } else {
                format!(
                    "nothing reaches the wants within plan_len {}",
                    brain.plan_len()
                )
            },
            p.nodes_expanded,
            p.planned_pulse
        )),
        PlanStatus::None => s.push_str("no plan yet\n"),
    }
    Ok(s)
}

/// Write a compact, zero-allocation summary of one row's [`Why`] snapshot into `out`.
pub fn write_why_summary<W: core::fmt::Write>(
    out: &mut W,
    brain: &Brain,
    why: &Why,
) -> core::fmt::Result {
    let action_name = if why.action_id == NO_ID {
        "none"
    } else {
        brain
            .action_names()
            .get(why.action_id as usize)
            .map_or("?", String::as_str)
    };
    out.write_str(action_name)?;
    if brain.has_modes() {
        if let Some(mode_name) = brain.mode_names().get(why.mode_id as usize) {
            write!(out, " [{mode_name}]")?;
        }
    }
    if why.target_id != NO_ID {
        write!(out, " -> #{}", why.target_id)?;
    }

    let v_count = (why.verb_count as usize).min(why.verbs.len());
    let chosen_verb = why.verbs[..v_count]
        .iter()
        .find(|v| v.action_id == why.action_id)
        .or_else(|| why.verbs[..v_count].first());

    let mut top: [Option<&WhyTerm>; 2] = [None, None];
    let mut target_note = false;
    let mut committed = false;
    if let Some(vb) = chosen_verb {
        let start = (vb.term_first as usize).min(why.terms.len());
        let end = start
            .saturating_add(vb.term_count as usize)
            .min(why.terms.len());
        for t in &why.terms[start..end] {
            if t.contribution.abs() < 0.05 {
                continue;
            }
            let abs = t.contribution.abs();
            if top[0].is_none_or(|a| abs > a.contribution.abs()) {
                top[1] = top[0];
                top[0] = Some(t);
            } else if top[1].is_none_or(|b| abs > b.contribution.abs()) {
                top[1] = Some(t);
            }
        }
        target_note = top[0].is_none() && vb.target_term.abs() >= 0.05;
        committed = vb.switch_term > 0.05;
    }

    let veto_count = (why.veto_count as usize).min(why.vetoes.len());
    let has_min_commit = why.vetoes[..veto_count]
        .iter()
        .any(|v| v.kind == WHY_VETO_MIN_COMMIT);
    let has_cooldown = why.vetoes[..veto_count]
        .iter()
        .any(|v| v.kind == WHY_VETO_COOLDOWN);
    if has_min_commit {
        committed = true;
    }

    let mut any_detail = false;
    let mut sep = |out: &mut W| -> core::fmt::Result {
        if !any_detail {
            any_detail = true;
            out.write_str(" (")
        } else {
            out.write_str(", ")
        }
    };
    for t in top.into_iter().flatten() {
        if let Some(fname) = brain.feature_names().get(t.feature as usize) {
            sep(out)?;
            if t.kind == WHY_TERM_CONSIDER {
                write!(out, "consider:{fname}")?;
            } else {
                let sign = if t.contribution >= 0.0 { '+' } else { '-' };
                write!(out, "{sign}{fname}")?;
            }
        }
    }
    if target_note {
        sep(out)?;
        out.write_str("target score")?;
    }
    if committed {
        sep(out)?;
        out.write_str("committed")?;
    } else if has_cooldown {
        sep(out)?;
        out.write_str("cooldown")?;
    }
    if any_detail {
        out.write_char(')')?;
    }
    Ok(())
}
