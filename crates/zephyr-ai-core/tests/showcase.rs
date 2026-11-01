//! The showcase brain (`examples/showcase_soldier.brain`) uses every
//! designer line; this keeps it loading, round-tripping and deciding.

use zephyr_ai_core::{
    Brain, CpuThinker, Decision, LifeTable, NpcCandidates, ObservationAdapter, NO_ID,
};

const BRAIN: &str = include_str!("../../../examples/showcase_soldier.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");

fn cand() -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: 7,
        target_mask: 0b11,
        waypoint_mask: 0b1,
        ..NpcCandidates::default()
    };
    c.target_ids[..2].copy_from_slice(&[70, 80]);
    c.target_scores[..2].copy_from_slice(&[0.1, 0.9]);
    c.waypoint_ids[0] = 5;
    c.legal_count = 4;
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    c
}

#[test]
fn the_showcase_brain_loads_round_trips_and_uses_every_line() {
    let brain = Brain::from_text(BRAIN).unwrap();
    assert_eq!(brain.considers().len(), 2);
    assert!(brain.has_verb_switching() && brain.has_verb_timing());
    assert_eq!(brain.target_curves().len(), 1);
    assert_eq!(brain.remembers().len(), 3);
    assert_eq!(brain.event_id("was_shot"), Some(0));
    assert_eq!(Brain::from_text(&brain.to_text().unwrap()).unwrap(), brain);
    assert_eq!(Brain::from_bytes(&brain.to_bytes()).unwrap(), brain);
}

#[test]
fn a_shot_soldier_runs_and_an_unarmed_one_never_advances() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let flee = brain.verb_id("flee").unwrap();
    let advance = brain.verb_id("advance").unwrap();
    let mut th = CpuThinker::new(&brain, 1, 0).unwrap();
    let mut life = LifeTable::new(4).unwrap();
    // health, rounds, cover_m, danger, objective
    let calm = [100.0f32, 10.0, 5.0, 0.0, 0.5];
    let mut d = [Decision::default()];
    let think = |th: &mut CpuThinker, life: &mut LifeTable, raw: &[f32], d: &mut [Decision]| {
        th.think_batch_life(&brain, life, &[1], 1, 1, Some(&ad), raw, 5, &[cand()], d, 1)
            .unwrap();
    };
    think(&mut th, &mut life, &calm, &mut d);
    assert_eq!(d[0].action_id, advance, "calm and armed: advance");
    life.push_event(1, brain.event_id("was_shot").unwrap())
        .unwrap();
    think(&mut th, &mut life, &calm, &mut d);
    assert_eq!(d[0].action_id, flee, "just shot: run");
    // No ammo: advance is vetoed, whatever else happens.
    let mut fresh = LifeTable::new(4).unwrap();
    think(&mut th, &mut fresh, &[100.0, 0.0, 5.0, 0.0, 0.5], &mut d);
    assert_ne!(d[0].action_id, advance);
    assert_ne!(d[0].action_id, NO_ID);
}
