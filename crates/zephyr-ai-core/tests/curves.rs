//! Response curves: `feature <name> <weight> curve <kind> <params>` on a
//! feature line reshapes the value before it is weighed. Each distinct
//! `(feature, curve)` pair is one extra input column, so a brain with curves
//! scores through the same matrix multiply as one without, on every path.

use zephyr_ai_core::{
    Brain, BrainSlots, CpuThinker, CurveKind, Decision, NpcCandidates, ObservationAdapter, NO_ID,
};

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;

fn edit(from: &str, to: &str) -> String {
    assert_eq!(BRAIN.matches(from).count(), 1, "{from:?}");
    BRAIN.replacen(from, to, 1)
}

fn cand(npc: u32) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: npc,
        trace_sample: 1,
        target_mask: 0b1,
        waypoint_mask: 0b1,
        ..NpcCandidates::default()
    };
    c.target_ids[0] = 70;
    c.target_scores[0] = 0.5;
    c.legal_count = 4;
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    c
}

/// Decide `rows` raw rows with `brain`; returns the thinker for traces/scores.
fn decide(brain: &Brain, raw: &[f32]) -> (Vec<Decision>, CpuThinker) {
    let adapter = ObservationAdapter::from_text(ADAPTER, brain).unwrap();
    let n = raw.len() / FIELDS;
    let mut th = CpuThinker::new(brain, n as u32, n as u32).unwrap();
    let cands: Vec<NpcCandidates> = (0..n as u32).map(cand).collect();
    let mut d = vec![Decision::default(); n];
    th.think_batch(
        brain,
        1,
        Some(&adapter),
        raw,
        FIELDS,
        &cands,
        &mut d,
        n as u32,
    )
    .unwrap();
    (d, th)
}

/// `hp, rounds, cover_m, danger, objective`: full health, low cover, with
/// `danger` rising 0..3 (threat_level = danger).
fn rows() -> Vec<f32> {
    (0..7)
        .flat_map(|i| [100.0, 20.0, 5.0, i as f32 * 0.5, 0.5])
        .collect()
}

#[test]
fn a_logistic_curve_makes_fear_kick_in_above_the_midpoint() {
    // Linear: flee's threat term grows 1.5 per unit of threat from zero.
    // Curved: nothing below ~1.5 threat, then almost the full 8.0 at once.
    let curved = Brain::from_text(&edit(
        "  feature threat_level 1.5\n",
        "  feature threat_level 8.0 curve logistic mid=1.8 k=12\n",
    ))
    .unwrap();
    let linear = Brain::from_text(BRAIN).unwrap();
    assert_eq!(curved.feature_count(), 5);
    assert_eq!(curved.input_count(), 6);
    assert_eq!(curved.curves().len(), 1);
    assert_eq!(
        curved.input_feature(5),
        curved.feature_id("threat_level").unwrap()
    );
    assert_eq!(
        curved.input_label(5),
        "threat_level curve logistic mid=1.8 k=12.0"
    );
    let flee = curved.verb_id("flee").unwrap();

    let raw = rows();
    let (d_lin, _) = decide(&linear, &raw);
    let (d_cur, th) = decide(&curved, &raw);
    // Below the midpoint the curve contributes nothing, so flee is not chosen;
    // above it the curve saturates and flee wins. The linear brain, whose
    // flee term is 1.5 per unit of threat, never gets there at these rows.
    let first_flee = |d: &[Decision]| d.iter().position(|x| x.action_id == flee);
    assert_eq!(d_cur[0].action_id, d_lin[0].action_id, "calm row agrees");
    assert_eq!(first_flee(&d_cur), Some(4), "{d_cur:?}");
    assert!(d_cur[4..].iter().all(|x| x.action_id == flee));
    assert!(d_cur[..4].iter().all(|x| x.action_id != flee));
    assert_ne!(first_flee(&d_lin), Some(4), "{d_lin:?}");
    // The trace names the game's feature, not the internal column.
    let t = th.traces().iter().find(|t| t.action_id == flee).unwrap();
    assert_eq!(t.top_feature_id, curved.feature_id("threat_level").unwrap());
    // The scores the viewer shows come from the same pass.
    assert!(th.row_scores(6).is_some());
}

#[test]
fn every_curve_shape_round_trips_through_text_and_bytes() {
    let text = edit(
        "action flee\n  feature hp_ratio -2.0\n  feature threat_level 1.5\n",
        "action flee\n  feature hp_ratio -2.0 curve clamp lo=0.0 hi=0.5\n  feature threat_level 1.5 curve logistic mid=0.7 k=8.0\n  feature ammo_ratio -1.0 curve step at=0.2\n  feature cover_dist 0.5 curve points 0.0:0.0 2.0:0.2 6.0:1.0\n  feature threat_level 0.25\n",
    );
    let brain = Brain::from_text(&text).unwrap();
    assert_eq!(brain.curves().len(), 4);
    assert_eq!(brain.input_count(), 9);
    // The plain threat_level weight and the curved one are different columns.
    let a = brain.action_count() as usize;
    let flee = brain.verb_id("flee").unwrap() as usize;
    let w = brain.layer_weights(0).unwrap();
    let tl = brain.feature_id("threat_level").unwrap() as usize;
    assert_eq!(w[tl * a + flee], 0.25);
    let col = (5..9)
        .find(|&c| matches!(brain.input_curve(c), Some(CurveKind::Logistic { .. })))
        .unwrap() as usize;
    assert_eq!(w[col * a + flee], 1.5);

    let again = Brain::from_text(&brain.to_text().unwrap()).unwrap();
    assert_eq!(again.to_text().unwrap(), brain.to_text().unwrap());
    assert_eq!(again.curves(), brain.curves());
    let bytes = brain.to_bytes();
    let back = Brain::from_bytes(&bytes).unwrap();
    assert_eq!(back.to_text().unwrap(), brain.to_text().unwrap());
    assert_eq!(back.to_bytes(), bytes);
    // A brain without curves writes no curve lines and has no extra columns.
    let plain = Brain::from_text(BRAIN).unwrap();
    assert!(plain.curves().is_empty());
    assert_eq!(plain.input_count(), plain.feature_count());
    assert!(!plain.to_text().unwrap().contains("curve"));
}

#[test]
fn curves_work_in_styles_and_goals_and_share_columns() {
    // The same (feature, curve) under two actions and a style is one column.
    let text = edit(
        "action flee\n  feature hp_ratio -2.0\n",
        "action flee\n  feature hp_ratio -2.0 curve clamp lo=0.0 hi=0.5\n",
    )
    .replacen(
        "action flank\n  feature hp_ratio 0.5\n",
        "action flank\n  feature hp_ratio 0.5 curve clamp lo=0.0 hi=0.5\n",
        1,
    )
    .replacen(
        "  advance bias 1.0\n",
        "  advance bias 1.0\n  flee feature hp_ratio -4.0 curve clamp lo=0.0 hi=0.5\n",
        1,
    )
    .replacen(
        "goal resupply\n  bias 1.5\n  feature ammo_ratio -2.0\n",
        "goal resupply\n  bias 1.5\n  feature ammo_ratio -2.0 curve step at=0.3\n",
        1,
    );
    let brain = Brain::from_text(&text).unwrap();
    assert_eq!(brain.curves().len(), 2, "{:?}", brain.curves());
    let goal = brain.goals().iter().find(|g| g.name == "resupply").unwrap();
    assert_eq!(goal.weights.len(), brain.input_count() as usize);
    assert_eq!(goal.weights[6], -2.0);
    let st = brain.style_id("aggressive").unwrap();
    let sw = brain.layer_weights_styled(st, 0).unwrap();
    let a = brain.action_count() as usize;
    let flee = brain.verb_id("flee").unwrap() as usize;
    assert_eq!(sw[5 * a + flee], -4.0);
    let round = Brain::from_text(&brain.to_text().unwrap()).unwrap();
    assert_eq!(round.to_text().unwrap(), brain.to_text().unwrap());
}

#[test]
fn curve_errors_name_the_line() {
    let bad = |from: &str, to: &str| Brain::from_text(&edit(from, to)).unwrap_err().to_string();
    let e = bad(
        "  feature threat_level 1.5\n",
        "  feature threat_level 1.5 curve sigmoid mid=0.5 k=1\n",
    );
    // The line of the curved feature line, whatever the sample file grows to.
    let line = BRAIN
        .lines()
        .position(|l| l == "  feature threat_level 1.5")
        .unwrap()
        + 1;
    assert!(
        e.starts_with(&format!("brain line {line}:")) && e.contains("unknown curve 'sigmoid'"),
        "{e}"
    );
    let e = bad(
        "  feature threat_level 1.5\n",
        "  feature threat_level 1.5 curve logistic mid=0.5\n",
    );
    assert!(e.contains("mid=<number> k=<number>"), "{e}");
    let e = bad(
        "  feature threat_level 1.5\n",
        "  feature threat_level 1.5 curve points 1:0 0:1\n",
    );
    assert!(e.contains("strictly increase"), "{e}");
    let e = bad(
        "  feature threat_level 1.5\n",
        "  feature threat_level 1.5 bend logistic mid=0.5 k=1\n",
    );
    assert!(e.contains("optionally 'curve"), "{e}");
    // The same column twice in one action is an error, as before.
    let e = bad(
        "  feature threat_level 1.5\n",
        "  feature threat_level 1.5 curve step at=1\n  feature threat_level 2.0 curve step at=1\n",
    );
    assert!(e.contains("listed twice"), "{e}");
}

#[test]
fn a_hot_swap_may_add_or_drop_curves() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let raw = rows();
    let n = (raw.len() / FIELDS) as u32;
    let cands: Vec<NpcCandidates> = (0..n).map(cand).collect();
    let mut slots = BrainSlots::new(brain, adapter, &raw, FIELDS, &cands).unwrap();
    // One thinker, created for the curve-less brain, serves both.
    let mut th = CpuThinker::new(slots.live_brain(), n, n).unwrap();
    let flee = slots.live_brain().verb_id("flee").unwrap();
    let think = |th: &mut CpuThinker, s: &BrainSlots| {
        let mut d = vec![Decision::default(); n as usize];
        th.think_batch(
            s.live_brain(),
            1,
            Some(s.live_adapter()),
            &raw,
            FIELDS,
            &cands,
            &mut d,
            n,
        )
        .unwrap();
        d
    };
    let before = think(&mut th, &slots);
    let curved = edit(
        "  feature threat_level 1.5\n",
        "  feature threat_level 8.0 curve logistic mid=1.8 k=12\n",
    )
    .replacen("brain_version = 1", "brain_version = 2", 1);
    let rep = slots.stage_text(&curved, ADAPTER).unwrap();
    assert!(rep.changed_rows >= 1, "{rep:?}");
    assert!(slots.flip());
    assert_eq!(slots.live_brain().curves().len(), 1);
    let after = think(&mut th, &slots);
    assert_ne!(
        before.iter().map(|d| d.action_id).collect::<Vec<_>>(),
        after.iter().map(|d| d.action_id).collect::<Vec<_>>()
    );
    assert_eq!(after[6].action_id, flee);
    // And back to a brain without curves.
    let plain = BRAIN.replacen("brain_version = 1", "brain_version = 3", 1);
    slots.stage_text(&plain, ADAPTER).unwrap();
    assert!(slots.flip());
    let back = think(&mut th, &slots);
    assert_eq!(
        back.iter().map(|d| d.action_id).collect::<Vec<_>>(),
        before.iter().map(|d| d.action_id).collect::<Vec<_>>()
    );
    let _ = NO_ID;
}
