//! The strategy sample: `examples/diplomat.brain` on the CPU thinker with a
//! resident table, one row per ruler, a daily pulse. Plans run to eight
//! steps (`plan_len = 8`); an interrupt switches to the survive goal and the
//! long plan resumes where it stopped when the war is over.

use ekit_core::thinker::TraceReason;
use ekit_core::{
    Brain, CpuThinker, Decision, LifeTable, NpcCandidates, ObservationAdapter, DEFAULT_PLAN_LEN,
    NO_ID, PLAN_LEN,
};

const BRAIN: &str = include_str!("../../../examples/diplomat.brain");
const ADAPTER: &str = include_str!("../../../examples/diplomat.adapter");

/// A ruler's day: every court move legal, two neighbouring courts nominated.
fn court(interrupt: bool, verbs: usize) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: 1,
        interrupt: interrupt as u32,
        trace_sample: 1,
        target_mask: 0b11,
        waypoint_mask: 0,
        ..NpcCandidates::default()
    };
    c.target_ids[..2].copy_from_slice(&[501, 502]);
    c.target_scores[..2].copy_from_slice(&[0.2, 0.1]);
    // Court 501: distant and weaker; court 502: close and stronger.
    c.target_features[0] = 0.7;
    c.target_features[1] = 0.6;
    c.target_features[ekit_core::MAX_TARGET_FEATURES] = 0.2;
    c.target_features[ekit_core::MAX_TARGET_FEATURES + 1] = 1.4;
    c.legal_count = verbs as u32;
    for v in 0..verbs {
        c.legal_verbs[v] = v as u32;
    }
    c
}

#[test]
fn the_diplomat_plans_eight_moves_and_resumes_after_a_war() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    assert_eq!(brain.plan_len(), PLAN_LEN as u32);
    assert_eq!(
        Brain::from_text(include_str!("../../../examples/sample_role.brain"))
            .unwrap()
            .plan_len(),
        DEFAULT_PLAN_LEN as u32
    );
    let verbs = brain.action_count() as usize;
    let fields = adapter.num_fields() as usize;
    let alliance = brain.goal_id("forge_alliance").unwrap();
    let survive = brain.goal_id("survive_the_war").unwrap();
    let sue = brain.verb_id("sue_for_peace").unwrap();
    let treaty = brain.verb_id("sign_treaty").unwrap();
    let plan: Vec<u32> = brain.goals()[alliance as usize]
        .plan
        .iter()
        .copied()
        .take_while(|&p| p != NO_ID)
        .collect();
    assert_eq!(plan.len(), 8, "the alliance plan uses all eight steps");
    assert_eq!(plan[6], treaty);

    let mut th = CpuThinker::new(&brain, 1, 1).unwrap();
    let mut life = LifeTable::new(4).unwrap();
    // A calm, rich court with an heir and a worrying neighbour: gold, prestige,
    // war score, border threat, heir, truce days.
    let calm = [600.0f32, 40.0, 0.0, 0.6, 1.0, 0.0];
    let mut d = [Decision::default()];
    let mut day =
        |th: &mut CpuThinker, life: &mut LifeTable, pulse: u64, raw: &[f32; 6], interrupt: bool| {
            let rep = th
                .think_batch_life(
                    &brain,
                    life,
                    &[2],
                    pulse,
                    pulse,
                    Some(&adapter),
                    raw,
                    fields,
                    &[court(interrupt, verbs)],
                    &mut d,
                    1,
                )
                .unwrap();
            assert_eq!(rep.rows_processed, 1);
            let t = th.traces()[0];
            (d[0], t)
        };

    // Days 1..9: the alliance goal and its plan, step by step past four.
    let mut max_step = 0u32;
    for pulse in 1..=9u64 {
        let (dec, t) = day(&mut th, &mut life, pulse, &calm, false);
        assert_eq!(t.goal_id, alliance, "day {pulse}: {t:?}");
        let info = life.info(2).unwrap();
        max_step = max_step.max(info.plan_step);
        // The plan's step is the verb chosen (plan_bonus makes it win).
        if (info.plan_step as usize) < plan.len() && info.plan_step > 0 {
            assert_eq!(
                dec.action_id,
                plan[info.plan_step as usize - 1],
                "day {pulse}: {dec:?} {info:?}"
            );
        }
        assert_eq!(
            dec.target_id, 502,
            "every move courts the close, strong neighbour (the threat)"
        );
    }
    assert!(
        max_step >= 5,
        "the plan went past the old four steps: {max_step}"
    );
    let before = life.info(2).unwrap();
    assert_eq!(before.goal_id, alliance);
    assert!(before.progress > 0.0);

    // Days 10..12: the war goes badly, the game raises the interrupt.
    let losing = [100.0f32, 20.0, -40.0, 0.9, 1.0, 0.0];
    for pulse in 10..=12u64 {
        let (dec, t) = day(&mut th, &mut life, pulse, &losing, true);
        assert_eq!(dec.action_id, sue, "day {pulse}: {dec:?}");
        assert_eq!(t.reason, TraceReason::Interrupt as u32);
        assert_eq!(t.goal_id, survive);
    }
    let during = life.info(2).unwrap();
    assert_eq!((during.goal_id, during.interrupted), (survive, 1));

    // Day 13: peace. The alliance goal is back with its progress and its step.
    let (_, t) = day(&mut th, &mut life, 13, &calm, false);
    assert_eq!(t.goal_id, alliance);
    assert_eq!(t.reason, TraceReason::ResumedGoal as u32);
    let after = life.info(2).unwrap();
    assert_eq!(after.goal_id, alliance);
    assert!(after.progress >= before.progress, "{after:?} vs {before:?}");
    assert_eq!(after.plan[..8].to_vec(), plan);
    assert!(after.plan_step >= before.plan_step);

    // Text round trip keeps plan_len; the default is not written out.
    let again = Brain::from_text(&brain.to_text().unwrap()).unwrap();
    assert_eq!(again, brain);
    assert!(brain.to_text().unwrap().contains("plan_len = 8"));
    let bytes = brain.to_bytes();
    assert_eq!(Brain::from_bytes(&bytes).unwrap().plan_len(), 8);
    let soldier = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    assert!(!soldier.to_text().unwrap().contains("plan_len"));
}
