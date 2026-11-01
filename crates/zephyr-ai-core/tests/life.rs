//! Build-order step 3: long-term life on the CPU thinker.
//!
//! A resident keeps a goal, a fixed 4-step plan and the last 8 events; an
//! interrupt switches it to `interrupt_goal` and, when it clears, the same
//! goal comes back with its progress. Decisions repeat for the same inputs.

use zephyr_ai_core::life::GoalChange;
use zephyr_ai_core::thinker::TraceReason;
use zephyr_ai_core::{
    Brain, CpuThinker, Decision, LifeTable, NpcCandidates, ObservationAdapter, MEMORY_LEN, NO_ID,
    PLAN_LEN,
};

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");

fn cand(interrupt: bool) -> NpcCandidates {
    let mut c = NpcCandidates {
        npc_id: 1,
        interrupt: interrupt as u32,
        trace_sample: 1,
        target_mask: 0b11,
        waypoint_mask: 0b1,
        ..NpcCandidates::default()
    };
    c.target_ids = [70, 80, 0, 0, 0, 0, 0, 0];
    c.target_scores = [0.1, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    c.waypoint_ids[0] = 5;
    c.legal_count = 4;
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    c
}

struct World {
    brain: Brain,
    adapter: ObservationAdapter,
    th: CpuThinker,
    life: LifeTable,
}

impl World {
    fn new(brain_text: &str) -> Self {
        let brain = Brain::from_text(brain_text).unwrap();
        let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        let th = CpuThinker::new(&brain, 4, 4).unwrap();
        Self {
            brain,
            adapter,
            th,
            life: LifeTable::new(16).unwrap(),
        }
    }
    /// One pulse for resident 3; returns (decision, trace reason, trace goal).
    fn pulse(&mut self, pulse: u64, fields: [f32; 5], interrupt: bool) -> (Decision, u32, u32) {
        let mut d = [Decision::default()];
        let rep = self
            .th
            .think_batch_life(
                &self.brain,
                &mut self.life,
                &[3],
                pulse,
                pulse,
                Some(&self.adapter),
                &fields,
                5,
                &[cand(interrupt)],
                &mut d,
                1,
            )
            .unwrap();
        assert_eq!(rep.rows_processed, 1);
        let t = self.th.traces()[0];
        (d[0], t.reason, t.goal_id)
    }
}

const CALM: [f32; 5] = [100.0, 10.0, 5.0, 0.0, 0.0];

#[test]
fn interrupt_then_the_same_goal_resumes_with_its_progress() {
    let mut w = World::new(BRAIN);
    let take_hill = w.brain.goal_id("take_hill").unwrap();
    let stay_alive = w.brain.goal_id("stay_alive").unwrap();
    let flee = w.brain.verb_id("flee").unwrap();

    // Calm: take_hill (1.0 + 0.5 * ammo 1.0 = 1.5) beats resupply (1.5 - 2.0 = -0.5).
    for p in 0..2 {
        let (_, _, g) = w.pulse(p, CALM, false);
        assert_eq!(g, take_hill);
    }
    let before = w.life.info(3).unwrap();
    assert_eq!(before.goal_id, take_hill);
    assert_eq!(
        before.goal_target_id, 80,
        "aimed at the best nominated target"
    );
    assert!(before.progress > 0.0);
    assert_eq!(before.pulses_on_goal, 2);

    // Under attack: the verb is survive_action and the goal is stay_alive.
    for p in 2..4 {
        let (d, reason, g) = w.pulse(p, CALM, true);
        assert_eq!(d.verb_id, flee);
        assert_eq!(reason, TraceReason::Interrupt as u32);
        assert_eq!(g, stay_alive);
    }
    let during = w.life.info(3).unwrap();
    assert_eq!((during.goal_id, during.interrupted), (stay_alive, 1));

    // The interrupt clears: the old goal is active again with its progress and age.
    let (_, reason, g) = w.pulse(4, CALM, false);
    assert_eq!(g, take_hill, "previous goal_id is the active goal again");
    assert_eq!(reason, TraceReason::ResumedGoal as u32);
    let after = w.life.info(3).unwrap();
    assert_eq!(after.goal_id, take_hill);
    assert_eq!(after.interrupted, 0);
    assert!(
        after.progress >= before.progress,
        "progress kept: {after:?} vs {before:?}"
    );
    assert_eq!(after.pulses_on_goal, before.pulses_on_goal + 1);
    // Paused for 2 pulses: the deadline moved by 2.
    assert_eq!(after.deadline_pulse, before.deadline_pulse + 2);
}

#[test]
fn the_active_goal_changes_a_close_call() {
    // Out of ammo: resupply (1.5 - 2.0 * 0) beats take_hill (1.0 + 0.5 * 0).
    let low_ammo = [100.0, 0.0, 0.0, 0.0, 0.0];
    let mut w = World::new(BRAIN);
    let hold = w.brain.verb_id("hold_cover").unwrap();
    let advance = w.brain.verb_id("advance").unwrap();

    // Without life: advance (1.0) beats hold_cover (0.5).
    let mut d = [Decision::default()];
    w.th.think_batch(
        &w.brain,
        0,
        Some(&w.adapter),
        &low_ammo,
        5,
        &[cand(false)],
        &mut d,
        1,
    )
    .unwrap();
    assert_eq!(d[0].verb_id, advance);

    // With the resupply goal, hold_cover gets +1.0 and wins (1.5 vs 1.0).
    let (d, _, g) = w.pulse(0, low_ammo, false);
    assert_eq!(g, w.brain.goal_id("resupply").unwrap());
    assert_eq!(d.verb_id, hold);
}

#[test]
fn goals_complete_and_deadlines_repick() {
    // take_hill is done at 4.0 progress, then a new goal is picked.
    let mut w = World::new(BRAIN);
    let take_hill = w.brain.goal_id("take_hill").unwrap();
    let mut seen = Vec::new();
    for p in 0..12 {
        let (d, _, g) = w.pulse(p, CALM, false);
        let i = w.life.info(3).unwrap();
        seen.push((g, d.verb_id, i.progress, i.pulses_on_goal));
        assert!(
            i.progress <= 4.0 + 1.0,
            "progress capped by completion: {i:?}"
        );
    }
    // Progress rose to complete_at, then the goal was re-picked: progress and age restart.
    let restart = seen
        .windows(2)
        .position(|w| w[1].3 == 1 && w[0].3 > 1)
        .unwrap_or_else(|| panic!("no re-pick: {seen:?}"));
    assert!(
        seen[restart].2 >= 4.0,
        "re-picked only once complete: {seen:?}"
    );
    assert_eq!(seen[0].0, take_hill);

    // A goal that cannot advance is dropped at its deadline.
    let stuck = BRAIN
        .replace("  advance advance 1.0\n  advance flank 0.5\n", "")
        .replace("deadline 30", "deadline 3");
    let mut w = World::new(&stuck);
    let mut changes = Vec::new();
    for p in 0..8 {
        let (_, _, g) = w.pulse(p, CALM, false);
        changes.push((p, g, w.life.info(3).unwrap().deadline_pulse));
    }
    assert_eq!(changes[0].1, take_hill);
    assert_eq!(changes[0].2, 3);
    assert_eq!(
        changes[3].2, 6,
        "deadline passed at pulse 3: re-picked, new deadline"
    );
    let _ = GoalChange::Deadline;
}

#[test]
fn plan_and_memory_are_fixed_length() {
    let w = World::new(BRAIN);
    let g = &w.brain.goals()[w.brain.goal_id("take_hill").unwrap() as usize];
    assert_eq!(g.plan.len(), PLAN_LEN);
    let flank = w.brain.verb_id("flank").unwrap();
    assert_eq!(g.plan[0], flank);

    let mut life = LifeTable::new(2).unwrap();
    for e in 1..=10 {
        life.push_event(1, e).unwrap();
    }
    let i = life.info(1).unwrap();
    assert_eq!(i.memory_len as usize, MEMORY_LEN);
    assert_eq!(i.memory, [3, 4, 5, 6, 7, 8, 9, 10], "last 8, oldest first");
    assert_eq!(life.info(0).unwrap().memory_len, 0);
    assert!(
        life.push_event(2, 1).is_err(),
        "no growth past max_residents"
    );
    life.clear(1).unwrap();
    assert_eq!(life.info(1).unwrap().goal_id, NO_ID);

    // Text form round-trips the goals.
    let again = Brain::from_text(&w.brain.to_text().unwrap()).unwrap();
    assert_eq!(again, w.brain);
}

#[test]
fn goal_lines_get_plain_errors() {
    for (from, to, needle) in [
        (
            "plan flank advance advance hold_cover",
            "plan flank advance advance hold_cover flee",
            "plans 5 steps but plan_len is 4",
        ),
        (
            "plan flank advance advance hold_cover",
            "plan flank advance advance hold_cover flee flee flee flee flee",
            "1 to 8",
        ),
        (
            "goal_weight = 1.0",
            "goal_weight = 1.0\nplan_len = 9",
            "1 to 8",
        ),
        (
            "goal_weight = 1.0",
            "goal_weight = 1.0\nplan_len = 0",
            "1 to 8",
        ),
        (
            "advance flank 0.5",
            "advance dance 0.5",
            "unknown action 'dance'",
        ),
        (
            "interrupt_goal = stay_alive",
            "interrupt_goal = nap",
            "not a goal",
        ),
        ("  complete_at 3.0\n", "\n", "needs a 'complete_at"),
    ] {
        let bad = BRAIN.replacen(from, to, 1);
        match Brain::from_text(&bad) {
            Err(zephyr_ai_core::CoreError::FileSyntax { msg, .. }) => {
                assert!(msg.contains(needle), "{to}: {msg}")
            }
            other => panic!("{to}: expected a plain error, got {other:?}"),
        }
    }
}

#[test]
fn life_is_deterministic() {
    let run = || {
        let mut w = World::new(BRAIN);
        (0..20)
            .map(|p| {
                let (d, r, g) = w.pulse(p, CALM, p % 7 == 3);
                (d.verb_id, d.target_id, d.score.to_bits(), r, g)
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(run(), run());
}

#[test]
fn validator_step3_regressions() {
    // 1. A table used with another brain (fewer goals) does not panic.
    let low_ammo = [100.0, 0.0, 0.0, 0.0, 0.0];
    let mut w = World::new(BRAIN);
    w.pulse(0, low_ammo, false); // picks resupply (id 1)
    let one_goal = BRAIN
        .replace("interrupt_goal = stay_alive\n", "")
        .split("\ngoal resupply")
        .next()
        .unwrap()
        .to_owned();
    let b2 = Brain::from_text(&one_goal).unwrap();
    assert_eq!(b2.goals().len(), 1);
    w.brain = b2;
    let (_, _, g) = w.pulse(1, CALM, false);
    assert_eq!(g, 0, "foreign goal id dropped, a valid goal picked");

    // 2. A long interrupt does not eat the paused goal's deadline.
    let mut w = World::new(BRAIN);
    let take_hill = w.brain.goal_id("take_hill").unwrap();
    w.pulse(0, CALM, false);
    let before = w.life.info(3).unwrap();
    assert_eq!(before.deadline_pulse, 30);
    for p in 1..40 {
        w.pulse(p, CALM, true);
    }
    let (_, reason, g) = w.pulse(40, CALM, false);
    assert_eq!((g, reason), (take_hill, TraceReason::ResumedGoal as u32));
    let after = w.life.info(3).unwrap();
    assert_eq!(
        after.deadline_pulse,
        40 + 29,
        "29 pulses were left when paused"
    );
    let (_, _, g) = w.pulse(41, CALM, false);
    assert_eq!(g, take_hill, "not dropped right after resuming");

    // 3. An interrupt toggling every pulse cannot keep a goal past completion.
    let mut w = World::new(BRAIN);
    for p in 0..30 {
        w.pulse(p, CALM, p % 2 == 1);
        let i = w.life.info(3).unwrap();
        if i.goal_id == take_hill {
            assert!(i.progress <= 4.0 + 1.0, "pulse {p}: {i:?}");
        }
    }
}

#[test]
fn the_plan_steers_the_action() {
    let mut w = World::new(BRAIN);
    let flank = w.brain.verb_id("flank").unwrap();
    let advance = w.brain.verb_id("advance").unwrap();
    // Plan: flank, advance, advance, hold_cover. With plan_bonus 1.0 the first
    // step (flank) beats advance, then the plan moves on.
    let (d0, _, _) = w.pulse(0, CALM, false);
    assert_eq!(d0.verb_id, flank);
    assert_eq!(w.life.info(3).unwrap().plan_step, 1);
    let (d1, _, _) = w.pulse(1, CALM, false);
    assert_eq!(d1.verb_id, advance);
    assert_eq!(w.life.info(3).unwrap().plan_step, 2);

    // A masked plan step is skipped instead of stalling the plan.
    let mut w = World::new(BRAIN);
    let mut d = [Decision::default()];
    let mut c = cand(false);
    c.legal_count = 0;
    for v in (0..4u32).filter(|&v| v != flank) {
        c.legal_verbs[c.legal_count as usize] = v;
        c.legal_count += 1;
    }
    w.th.think_batch_life(
        &w.brain,
        &mut w.life,
        &[3],
        0,
        0,
        Some(&w.adapter),
        &CALM,
        5,
        &[c],
        &mut d,
        1,
    )
    .unwrap();
    assert_eq!(d[0].verb_id, advance);
    assert_eq!(
        w.life.info(3).unwrap().plan_step,
        2,
        "masked flank skipped, advance done"
    );
}

#[test]
fn a_row_with_no_legal_verb_leaves_its_resident_alone() {
    let mut w = World::new(BRAIN);
    let take_hill = w.brain.goal_id("take_hill").unwrap();
    let stay_alive = w.brain.goal_id("stay_alive").unwrap();
    let mut empty = cand(true);
    empty.legal_count = 0;
    let prev = Decision {
        verb_id: 7,
        action_id: 7,
        target_id: 1,
        waypoint_id: 2,
        score: 0.5,
    };
    let mut d = [prev];
    // An interrupt on a row with nothing legal: no goal is picked, the
    // interrupt edge is not consumed, and the decision is kept.
    let rep =
        w.th.think_batch_life(
            &w.brain,
            &mut w.life,
            &[3],
            0,
            0,
            Some(&w.adapter),
            &CALM,
            5,
            &[empty],
            &mut d,
            1,
        )
        .unwrap();
    assert_eq!((rep.rows_processed, rep.rows_no_legal), (0, 1));
    assert_eq!(d[0].score, prev.score);
    assert_eq!(w.life.info(3).unwrap().goal_id, NO_ID, "no goal was picked");
    // The same interrupt on a normal row still starts the interrupt goal.
    let (_, reason, g) = w.pulse(1, CALM, true);
    assert_eq!(reason, TraceReason::Interrupt as u32);
    assert_eq!(g, stay_alive);
    let _ = take_hill;
}

/// A goal's `target <feature> <weight>` lines decide which nominated target
/// the goal is aimed at when it is picked; without them the best game score
/// wins, as before.
#[test]
fn a_goal_aims_at_the_target_its_weights_prefer() {
    let plain = World::new(BRAIN);
    // take_hill prefers the near target: distance weighs against.
    let near = BRAIN.replacen(
        "goal take_hill\n  bias 1.0\n",
        "goal take_hill\n  bias 1.0\n  target distance -1.0\n",
        1,
    );
    assert_ne!(near, BRAIN);
    let mut w = World::new(&near);
    let g = w.brain.goal_id("take_hill").unwrap();
    assert_eq!(w.brain.goals()[g as usize].target_weights, vec![-1.0, 0.0]);
    assert_eq!(
        plain.brain.goals()[g as usize].target_weights,
        vec![0.0, 0.0]
    );
    // Two targets: 70 scores 0.9 but is 5 m away; 80 scores 0.1 at 0.5 m.
    let mut c = cand(false);
    c.target_scores = [0.9, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    c.target_features[0] = 5.0; // slot 0 distance
    c.target_features[4] = 0.5; // slot 1 distance
    let mut d = [Decision::default()];
    for (world, want) in [(&mut World::new(BRAIN), 70u32), (&mut w, 80u32)] {
        world
            .th
            .think_batch_life(
                &world.brain,
                &mut world.life,
                &[1],
                1,
                1,
                Some(&world.adapter),
                &CALM,
                5,
                &[c],
                &mut d,
                1,
            )
            .unwrap();
        let info = world.life.info(1).unwrap();
        assert_eq!(info.goal_id, g);
        assert_eq!(info.goal_target_id, want, "{info:?}");
    }
    // Text and binary round trips keep the goal's target weights.
    let again = Brain::from_text(&w.brain.to_text().unwrap()).unwrap();
    assert_eq!(again, w.brain);
    assert!(w
        .brain
        .to_text()
        .unwrap()
        .contains("  target distance -1.0\n"));
    assert_eq!(Brain::from_bytes(&w.brain.to_bytes()).unwrap(), w.brain);
    // Plain errors: an unknown target feature, a feature weighed twice, a
    // target line outside any block.
    for (to, needle) in [
        (
            "goal take_hill\n  bias 1.0\n  target range -1.0\n",
            "unknown target feature 'range'",
        ),
        (
            "goal take_hill\n  bias 1.0\n  target distance -1.0\n  target distance 2.0\n",
            "twice",
        ),
    ] {
        let bad = BRAIN.replacen("goal take_hill\n  bias 1.0\n", to, 1);
        match Brain::from_text(&bad) {
            Err(zephyr_ai_core::CoreError::FileSyntax { msg, .. }) => {
                assert!(msg.contains(needle), "{msg}")
            }
            other => panic!("expected a plain error, got {other:?}"),
        }
    }
}

/// The sample brain with two events and `remember` lines on flee and hold_cover.
fn remembering() -> String {
    BRAIN
        .replacen(
            "target_features = distance, threat\n",
            "target_features = distance, threat\nevents = was_shot, heard_noise\n",
            1,
        )
        .replacen(
            "action flee\n",
            "action flee\n  remember was_shot 12.0\n",
            1,
        )
        .replacen(
            "action hold_cover\n",
            "action hold_cover\n  remember heard_noise 3.0 fade\n",
            1,
        )
}

#[test]
fn a_remembered_event_moves_the_decision_until_it_is_forgotten() {
    let text = remembering();
    let mut w = World::new(&text);
    assert_eq!(w.brain.event_id("was_shot"), Some(0));
    assert_eq!(w.brain.event_id("heard_noise"), Some(1));
    assert_eq!(w.brain.remembers().len(), 2);
    let flee = w.brain.verb_id("flee").unwrap();

    let (d, _, _) = w.pulse(1, CALM, false);
    assert_ne!(d.action_id, flee, "nothing remembered yet");

    w.life.push_event(3, 0).unwrap(); // was_shot
    let (d, _, _) = w.pulse(2, CALM, false);
    assert_eq!(d.action_id, flee, "a soldier who was shot runs");

    // Eight later events push it out of the 8-event memory.
    for _ in 0..MEMORY_LEN {
        w.life.push_event(3, 99).unwrap();
    }
    let (d, _, _) = w.pulse(3, CALM, false);
    assert_ne!(d.action_id, flee, "forgotten");
}

#[test]
fn fade_weighs_a_recent_event_more_than_an_old_one() {
    let text = remembering();
    let hold_score = |events: &[u32]| {
        let mut w = World::new(&text);
        for &e in events {
            w.life.push_event(3, e).unwrap();
        }
        w.pulse(1, CALM, false);
        w.th.row_scores(0).unwrap()[w.brain.verb_id("hold_cover").unwrap() as usize]
    };
    let none = hold_score(&[]);
    let old = hold_score(&[1, 99, 99, 99, 99, 99, 99, 99]);
    let fresh = hold_score(&[99, 99, 99, 99, 99, 99, 99, 1]);
    assert!(none < old && old < fresh, "{none} < {old} < {fresh}");
}

#[test]
fn memory_lines_round_trip_and_name_their_mistakes() {
    let brain = Brain::from_text(&remembering()).unwrap();
    assert_eq!(Brain::from_text(&brain.to_text().unwrap()).unwrap(), brain);
    assert_eq!(Brain::from_bytes(&brain.to_bytes()).unwrap(), brain);
    // Without the life table the lines change nothing.
    let plain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let decide = |b: &Brain| {
        let mut th = CpuThinker::new(b, 1, 0).unwrap();
        let mut d = [Decision::default()];
        th.think_batch(b, 0, Some(&ad), &CALM, 5, &[cand(false)], &mut d, 1)
            .unwrap();
        d[0]
    };
    assert_eq!(decide(&brain), decide(&plain));

    for (from, to, want) in [
        (
            "action flee\n",
            "action flee\n  remember nothing 1.0\n",
            "unknown event 'nothing'",
        ),
        (
            "action flee\n",
            "action flee\n  remember was_shot 1.0 loud\n",
            "expected 'remember",
        ),
        (
            "action flee\n",
            "action flee\n  remember was_shot 1\n  remember was_shot 2\n",
            "remembered twice",
        ),
        (
            "goal take_hill\n",
            "goal take_hill\n  remember was_shot 1\n",
            "inside an 'action' block",
        ),
    ] {
        let text = remembering().replacen(from, to, 1);
        let e = Brain::from_text(&text).unwrap_err().to_string();
        assert!(e.contains(want), "{to:?}: {e}");
    }
}
