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

use crate::brain::{Brain, MAX_LEGAL_VERBS, MAX_TARGETS, MAX_TARGET_FEATURES, NO_ID};
use crate::error::{CoreError, Result};
use crate::life::LifeTable;
use crate::thinker::{CpuThinker, Decision, NpcCandidates, ObservationAdapter};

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
    /// Product of the verb's `consider` factors (1 without any); 0 vetoes.
    pub consider: f32,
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
    let probs: Vec<f32> = thinker
        .row_scores(0)
        .ok_or(CoreError::InvalidId(
            "the row failed (bad input, style or legal list): nothing to explain",
        ))?
        .to_vec();
    let reason = thinker.traces().first().map_or(0, |t| t.reason);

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

    let style = if cand.interrupt != 0 && brain.interrupt_style() != NO_ID {
        brain.interrupt_style()
    } else {
        cand.style_id
    };
    let w = brain.layer_weights_styled(style, 0).unwrap_or(&[]);
    let bias = brain.layer_bias_styled(style, 0).unwrap_or(&[]);
    let tw_all = brain.target_weights_styled(style).unwrap_or(&[]);
    let tf = brain.target_feature_names().len().min(MAX_TARGET_FEATURES);
    let lc = (cand.legal_count as usize).min(MAX_LEGAL_VERBS);
    let legal = |v: usize| cand.legal_verbs[..lc].contains(&(v as u32));

    // Goal and memory terms, on a copy of the table taken before the call.
    let mut goal = vec![0.0f32; a];
    let mut memory = vec![0.0f32; a];
    if let Some((t, resident, pulse)) = life {
        let mut t = t.clone();
        let i = resident as usize;
        let mask: Vec<f32> = (0..a).map(|v| if legal(v) { 1.0 } else { 0.0 }).collect();
        if !brain.goals().is_empty() && mask.iter().any(|&m| m > 0.0) {
            t.goal_pass_one(brain, i, &inputs, cand.interrupt != 0, cand, pulse);
            t.skip_illegal_steps(i, &mask);
            for (v, g) in goal.iter_mut().enumerate() {
                *g = t.goal_bonus(brain, i, v);
            }
        }
        t.add_memory(brain, i, &mut memory);
    }

    let mut verbs = Vec::with_capacity(a);
    for v in 0..a {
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
                    let x = cand.target_features[t * MAX_TARGET_FEATURES + k];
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
        for c in brain.considers().iter().filter(|c| c.action as usize == v) {
            let x = inputs[c.feature as usize];
            let g = c.kind.apply(x);
            consider *= if g.is_finite() {
                g.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        // Timing vetoes (as the thinker applies them; never under interrupt).
        let age = cand.verb_age_pulses;
        let timing_veto = brain.has_verb_timing()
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
                    && age < brain.min_commit(cand.last_verb_id as usize)));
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
            consider,
            timing_veto,
            logit,
            probability: probs.get(v).copied().unwrap_or(0.0),
        });
    }
    Ok(RowExplanation {
        style,
        verbs,
        decision: d[0],
        reason,
    })
}
