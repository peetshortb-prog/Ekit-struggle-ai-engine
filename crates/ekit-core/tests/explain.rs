//! `explain_row`: every term behind every verb, matching the engine.

use ekit_core::explain::explain_row;
use ekit_core::{Brain, Decision, LifeTable, NpcCandidates, ObservationAdapter, NO_ID};

const BRAIN: &str = include_str!("../../../examples/showcase_soldier.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");

fn cand() -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: 7,
        target_mask: 0b11,
        waypoint_mask: 0b1,
        last_verb_id: 2, // flanking
        ..NpcCandidates::default()
    };
    c.target_ids[..2].copy_from_slice(&[70, 80]);
    c.target_scores[..2].copy_from_slice(&[0.1, 0.9]);
    c.target_features[0] = 3.0; // distance of target 70
    c.target_features[4] = 9.0; // distance of target 80
    c.waypoint_ids[0] = 5;
    c.legal_count = 4;
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    c.verb_age_pulses = 5;
    c
}

/// Softmax of the explained logits over the verbs that could win, times
/// the consider factors, renormalised: what the engine computes.
fn from_terms(verbs: &[ekit_core::explain::VerbExplanation]) -> Vec<f64> {
    let live =
        |v: &ekit_core::explain::VerbExplanation| v.legal && v.consider > 0.0 && !v.timing_veto;
    let m = verbs
        .iter()
        .filter(|v| live(v))
        .map(|v| v.logit)
        .fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f64> = verbs
        .iter()
        .map(|v| {
            if live(v) {
                f64::from((v.logit - m).exp()) * f64::from(v.consider)
            } else {
                0.0
            }
        })
        .collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|x| x / s).collect()
}

#[test]
fn the_terms_add_up_to_what_the_engine_decided() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    // health, rounds, cover_m, danger, objective
    let raw = [100.0f32, 10.0, 5.0, 0.0, 0.5];
    let x = explain_row(&brain, Some(&ad), &raw, &cand(), Decision::default(), None).unwrap();
    assert_eq!(x.verbs.len(), 4);
    let advance = &x.verbs[brain.verb_id("advance").unwrap() as usize];
    // `feature ammo_ratio 2.0` with 10 rounds -> ammo_ratio 1.0.
    let ammo = advance.terms.iter().find(|t| t.input == 1).unwrap();
    assert_eq!(
        (ammo.value, ammo.weight, ammo.contribution),
        (1.0, 2.0, 2.0)
    );
    // Flanking now: every other verb pays switch_cost 1.0 (flee its own 0.2).
    assert_eq!(advance.switch_term, -1.0);
    assert_eq!(x.verbs[3].switch_term, -0.2);
    // Distance is clamped at 5 m by the target curve: target 70 (3 m) is
    // 0.1 - 1.5 = -1.4, target 80 (9 m -> 5) is 0.9 - 2.5 = -1.6.
    assert_eq!(advance.target_id, 70);
    assert!((advance.target_term + 1.4).abs() < 1e-6);
    // The logit is the sum of what is listed.
    let sum: f32 = advance.bias
        + advance.terms.iter().map(|t| t.contribution).sum::<f32>()
        + advance.goal_term
        + advance.memory_term
        + advance.switch_term
        + advance.target_term;
    assert!((sum - advance.logit).abs() < 1e-5);
    // Recomputed probabilities match the engine's, and so does the winner.
    let p = from_terms(&x.verbs);
    for (v, q) in x.verbs.iter().zip(&p) {
        assert!(
            (f64::from(v.probability) - q).abs() < 1e-5,
            "{}: {} vs {q}",
            v.action,
            v.probability
        );
    }
    let best = x
        .verbs
        .iter()
        .max_by(|a, b| a.probability.total_cmp(&b.probability))
        .unwrap();
    assert_eq!(x.decision.action_id, best.action);
}

#[test]
fn vetoes_and_memory_are_named_and_the_table_is_left_alone() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let mut life = LifeTable::new(2).unwrap();
    life.push_event(1, brain.event_id("was_shot").unwrap())
        .unwrap();
    let before = life.info(1).unwrap();
    // No ammo: the consider gate vetoes advance.
    let raw = [100.0f32, 0.0, 5.0, 0.0, 0.5];
    let mut c = cand();
    c.last_verb_id = NO_ID;
    let x = explain_row(
        &brain,
        Some(&ad),
        &raw,
        &c,
        Decision::default(),
        Some((&life, 1, 3)),
    )
    .unwrap();
    let advance = &x.verbs[1];
    assert_eq!(advance.consider, 0.0);
    assert_eq!(advance.probability, 0.0);
    let flee = &x.verbs[3];
    assert_eq!(
        flee.memory_term, 8.0,
        "was_shot is the newest event: full weight"
    );
    assert_eq!(x.decision.action_id, 3);
    assert_eq!(life.info(1).unwrap(), before);

    // A flank started 1 pulse ago holds (min_commit 3): others are vetoed.
    let mut c = cand();
    c.verb_age_pulses = 1;
    let x = explain_row(
        &brain,
        Some(&ad),
        &[100.0, 10.0, 5.0, 0.0, 0.5],
        &c,
        Decision::default(),
        None,
    )
    .unwrap();
    assert!(x.verbs[1].timing_veto && x.verbs[3].timing_veto && !x.verbs[2].timing_veto);
    assert_eq!(x.decision.action_id, 2);
}

/// An overflowed row's explanation carries NaN; it is the canonical one on
/// every platform (x86 would hand out 0xffc00000, Arm 0x7fc00000).
#[test]
fn an_overflowing_row_is_explained_with_the_canonical_nan() {
    let brain = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let big = 3.0e38f32;
    let raw = [big, -big, big, -big, big];
    let mut c = cand();
    c.last_verb_id = NO_ID;
    let x = explain_row(&brain, None, &raw, &c, Decision::default(), None).unwrap();
    let mut floats = Vec::new();
    for v in &x.verbs {
        floats.extend([
            v.bias,
            v.target_term,
            v.goal_term,
            v.memory_term,
            v.switch_term,
            v.mode_term,
            v.consider,
            v.logit,
            v.probability,
        ]);
        for t in &v.terms {
            floats.extend([t.value, t.weight, t.contribution]);
        }
        for f in &v.factors {
            floats.extend([f.value, f.response, f.factor]);
        }
    }
    let nans: Vec<u32> = floats
        .iter()
        .filter(|x| x.is_nan())
        .map(|x| x.to_bits())
        .collect();
    assert!(!nans.is_empty(), "the row did not overflow");
    assert!(
        nans.iter()
            .all(|&b| b == ekit_core::dmath::CANONICAL_NAN_BITS),
        "{nans:x?}"
    );
}
