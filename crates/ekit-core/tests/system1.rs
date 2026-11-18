//! End-to-end integration tests for [`ekit_core::System1Engine`]:
//! a domain-agnostic System 1 (fast reflex + utility + supervisor + offline trainer)
//! paired with System 2 (64-bit world facts + bounded A* `plan auto` + goal resume).

use ekit_core::thinker::TraceReason;
use ekit_core::{
    unit_with_legal_ops, Brain, CoreError, ObservationAdapter, PlanWhy, System1Config,
    System1Decision, System1Engine, TrainOptions, NO_ID,
};

const AUTONOMIC_BRAIN: &str = r#"# Autonomic Node System 1 Policy
brain_version = 1
schema_version = 1
confidence_threshold = 0.05
switch_cost = 0.5
safe_action = hold_steady
survive_action = circuit_break
goal_weight = 1.0
plan_bonus = 4.0
plan_len = 6
plan_nodes = 64
interrupt_goal = emergency_recover
features = load, error_rate, patch_urgency
facts = node_drained, patches_applied, service_healthy

action hold_steady
  bias 0.4
  feature load -0.2

action drain_traffic
  feature patch_urgency 1.0
  pre !node_drained
  eff node_drained
  cost 1

action apply_patch
  feature patch_urgency 1.0
  pre node_drained, !patches_applied
  eff patches_applied
  cost 1

action restore_service
  feature patch_urgency 1.0
  pre patches_applied, !service_healthy
  eff service_healthy
  cost 1

action circuit_break
  feature error_rate 5.0
  eff !node_drained

goal maintenance
  bias 1.0
  feature patch_urgency 2.0
  want service_healthy
  plan auto

goal emergency_recover
  bias 0.2
  want node_drained
  plan auto
"#;

const AUTONOMIC_ADAPTER: &str = r#"# Raw node telemetry -> normalized policy features
schema_version = 1
map cpu_pct -> load scale=0.01 bias=0.0 default=0.0
map err_rate -> error_rate scale=1.0 bias=0.0 default=0.0
map patch_due -> patch_urgency scale=1.0 bias=0.0 default=0.0
"#;

fn make_engine(train_ring_bytes: usize) -> System1Engine {
    let brain = Brain::from_text(AUTONOMIC_BRAIN).unwrap();
    let adapter = ObservationAdapter::from_text(AUTONOMIC_ADAPTER, &brain).unwrap();
    let mut replay_unit = unit_with_legal_ops(1, &[0, 1, 2, 3, 4]).unwrap();
    replay_unit.trace_sample = 1;
    let replay_raw = [20.0f32, 0.0, 1.0];
    System1Engine::new(
        brain,
        adapter,
        System1Config {
            max_units: 16,
            max_batch: 16,
            max_trace: 16,
            train_ring_bytes,
        },
        &replay_raw,
        &[replay_unit],
    )
    .unwrap()
}

fn plan_steps(engine: &System1Engine, slot: u32) -> Vec<u32> {
    engine
        .unit_info(slot)
        .unwrap()
        .plan
        .iter()
        .copied()
        .take_while(|&p| p != NO_ID)
        .collect()
}

#[test]
fn system2_plan_auto_interrupt_resume_and_corrupt_isolation() {
    let mut eng = make_engine(0);
    let b = eng.live_brain().clone();
    let hold = b.verb_id("hold_steady").unwrap();
    let drain = b.verb_id("drain_traffic").unwrap();
    let patch = b.verb_id("apply_patch").unwrap();
    let restore = b.verb_id("restore_service").unwrap();
    let breaker = b.verb_id("circuit_break").unwrap();
    let maintenance = b.goal_id("maintenance").unwrap();
    let emergency = b.goal_id("emergency_recover").unwrap();

    // Facts bitmask matching `facts = node_drained, patches_applied, service_healthy`:
    const NODE_DRAINED: u64 = 1 << 0;
    const PATCHES_APPLIED: u64 = 1 << 1;

    // 1. System 2 facts start at 0 -> `plan auto` synthesizes [drain, patch, restore].
    eng.set_facts(0, 0).unwrap();
    let mut u0 = unit_with_legal_ops(10, &[hold, drain, patch, restore, breaker]).unwrap();
    u0.trace_sample = 1;
    let mut d0 = [System1Decision::default()];
    let mut why0 = [Default::default()];
    let rep = eng
        .pulse(
            1,
            &[30.0, 0.0, 1.0],
            &[u0],
            &[0],
            None,
            &mut d0,
            Some(&mut why0),
        )
        .unwrap();
    assert_eq!(rep.rows_processed, 1);
    assert_eq!(rep.state_version, 1);
    assert_eq!(d0[0].action_id, drain);
    assert_eq!(eng.unit_info(0).unwrap().goal_id, maintenance);
    assert_eq!(plan_steps(&eng, 0), vec![drain, patch, restore]);

    // Closed legal list verification: index matches action_id in u0.legal_verbs.
    assert_eq!(u0.legal_verbs[d0[0].verb_id as usize], d0[0].action_id);

    // System 1 reports `drain_traffic` completed: System 2 flips fact NODE_DRAINED.
    eng.set_facts(0, NODE_DRAINED).unwrap();
    let rep = eng
        .pulse(2, &[30.0, 0.0, 1.0], &[u0], &[0], None, &mut d0, None)
        .unwrap();
    assert_eq!(rep.rows_processed, 1);
    assert_eq!(d0[0].action_id, patch);

    // 2. Microsecond safety interrupt mid-plan -> immediately forces `circuit_break`.
    u0.interrupt = 1;
    let mut why_int = [Default::default()];
    let rep = eng
        .pulse(
            3,
            &[30.0, 0.0, 1.0],
            &[u0],
            &[0],
            None,
            &mut d0,
            Some(&mut why_int),
        )
        .unwrap();
    assert_eq!(rep.rows_processed, 1);
    assert_eq!(d0[0].action_id, breaker);
    assert_eq!(eng.unit_info(0).unwrap().goal_id, emergency);
    assert_eq!(
        eng.thinker().traces()[0].reason,
        TraceReason::Interrupt as u32
    );

    // Clear interrupt -> previous `maintenance` goal resumes at its remaining plan step!
    u0.interrupt = 0;
    let mut why_res = [Default::default()];
    let _rep = eng
        .pulse(
            4,
            &[30.0, 0.0, 1.0],
            &[u0],
            &[0],
            None,
            &mut d0,
            Some(&mut why_res),
        )
        .unwrap();
    assert_eq!(eng.unit_info(0).unwrap().goal_id, maintenance);
    assert_eq!(
        eng.thinker().traces()[0].reason,
        TraceReason::ResumedGoal as u32
    );
    assert_eq!(plan_steps(&eng, 0), vec![patch, restore]);
    assert_eq!(d0[0].action_id, patch);

    // Complete patch -> plan cleanly advances to step 1 (`restore_service`).
    eng.set_facts(0, NODE_DRAINED | PATCHES_APPLIED).unwrap();
    let rep = eng
        .pulse(5, &[30.0, 0.0, 1.0], &[u0], &[0], None, &mut d0, None)
        .unwrap();
    assert_eq!(d0[0].action_id, restore);
    assert_eq!(eng.unit_info(0).unwrap().plan_step, 1);
    assert_eq!(eng.plan_info(0).unwrap().why, PlanWhy::GoalSet as u32);

    // 3. Stale-state guard (`apply_if_current`) and corrupt telemetry isolation.
    let mut live_decisions = [System1Decision {
        action_id: hold,
        ..System1Decision::default()
    }];
    // World already moved to state_version = 99: stale report (version 5) must NOT apply.
    assert_eq!(
        System1Engine::apply_if_current(99, &rep, &d0, &mut live_decisions).unwrap(),
        0
    );
    assert_eq!(live_decisions[0].action_id, hold);
    // Matching state_version (5): applies cleanly.
    assert_eq!(
        System1Engine::apply_if_current(5, &rep, &d0, &mut live_decisions).unwrap(),
        1
    );
    assert_eq!(live_decisions[0].action_id, restore);

    // Batch of 2 units: unit 10 has `f32::INFINITY` telemetry -> keeps its prior decision,
    // while unit 20 has valid telemetry and decides normally.
    // Note: pass strictly increasing `npc_id` (checked = true). Also test closed legal list on u1.
    let u0_keep = unit_with_legal_ops(10, &[hold, drain, patch, restore, breaker]).unwrap();
    let u1_closed = unit_with_legal_ops(20, &[hold, restore]).unwrap();
    let prev0 = System1Decision {
        verb_id: 0,
        action_id: hold,
        target_id: 42,
        waypoint_id: 7,
        score: 0.77,
    };
    let mut batch_dec = [prev0, System1Decision::default()];
    let bad_batch = eng
        .pulse(
            6,
            &[
                f32::INFINITY,
                0.0,
                1.0, // unit 10: corrupt sensor
                25.0,
                0.0,
                1.0, // unit 20: valid sensor
            ],
            &[u0_keep, u1_closed],
            &[0, 1],
            None,
            &mut batch_dec,
            None,
        )
        .unwrap();
    assert_eq!(bad_batch.rows_failed, 1);
    assert_eq!(bad_batch.rows_processed, 1);
    assert_eq!(batch_dec[0].action_id, prev0.action_id);
    assert_eq!(batch_dec[0].target_id, prev0.target_id);
    assert!(u1_closed.legal_verbs[..2].contains(&batch_dec[1].action_id));
}

#[test]
fn offline_training_fail_closed_hotswap_and_deterministic_snapshot() {
    let mut eng = make_engine(16 * 1024);
    let b = eng.live_brain().clone();
    let hold = b.verb_id("hold_steady").unwrap();
    let drain = b.verb_id("drain_traffic").unwrap();
    let breaker = b.verb_id("circuit_break").unwrap();

    // Record several telemetry pulses with explicit rewards.
    eng.push_event(0, 77).unwrap();
    let unit = unit_with_legal_ops(1, &[hold, drain, breaker]).unwrap();
    let raw_batch = [
        20.0f32, 0.0, 1.0, // calm
        90.0f32, 2.0, 0.0, // error spike
    ];
    let u2 = unit_with_legal_ops(2, &[hold, drain, breaker]).unwrap();
    let mut decs = [System1Decision::default(); 2];
    eng.pulse(1, &raw_batch, &[unit, u2], &[0, 1], None, &mut decs, None)
        .unwrap();
    let recorded = eng
        .record_rewards(1, &raw_batch, &[unit, u2], &decs, &[1.5, 4.0])
        .unwrap();
    assert_eq!(recorded, 2);

    // Offline training returns an updated readable Brain (`weights_changed > 0`).
    let (trained_brain, train_rep) = eng
        .train_policy(TrainOptions {
            learning_rate: 0.1,
            passes: 4,
            max_change: 1.0,
        })
        .unwrap();
    assert!(train_rep.weights_changed > 0);
    assert_eq!(train_rep.rows_used, 2);

    // Reject a bad hot-swap (schema mismatch) without disturbing live slot or generation.
    let bad_adapter = AUTONOMIC_ADAPTER.replace("schema_version = 1", "schema_version = 9");
    let err = eng
        .stage_policy_text(AUTONOMIC_BRAIN, &bad_adapter)
        .unwrap_err();
    assert!(matches!(
        err,
        CoreError::InvalidBrain(_) | CoreError::InvalidAdapter(_) | CoreError::FileSyntax { .. }
    ));
    assert_eq!(eng.policy_generation(), 0);

    // Stage trained policy and commit swap at pulse boundary -> preserves unit memory & goals!
    let stage_rep = eng
        .stage_policy(trained_brain, eng.live_adapter().clone())
        .unwrap();
    assert_eq!(stage_rep.replay_rows, 1);
    assert!(eng.commit_policy_swap());
    assert_eq!(eng.policy_generation(), 1);
    assert_eq!(eng.unit_info(0).unwrap().memory_len, 1);
    assert_eq!(eng.unit_info(0).unwrap().memory[0], 77);

    // Deterministic snapshot & rollback proof:
    let mut snap = vec![0u8; eng.snapshot_size()];
    let written = eng.snapshot(&mut snap).unwrap();
    assert_eq!(written, snap.len());

    let mut dec_a = [System1Decision::default(); 2];
    eng.pulse(2, &raw_batch, &[unit, u2], &[0, 1], None, &mut dec_a, None)
        .unwrap();
    let hash_d_a = System1Engine::decisions_hash(2, &dec_a);
    let hash_l_a = eng.life_hash(2);

    // Run extra pulses that mutate state, then restore snapshot and re-run pulse 2.
    let mut dec_extra = [System1Decision::default(); 2];
    eng.pulse(
        3,
        &raw_batch,
        &[unit, u2],
        &[0, 1],
        None,
        &mut dec_extra,
        None,
    )
    .unwrap();
    eng.restore(&snap).unwrap();

    let mut dec_b = [System1Decision::default(); 2];
    eng.pulse(2, &raw_batch, &[unit, u2], &[0, 1], None, &mut dec_b, None)
        .unwrap();
    assert_eq!(dec_a, dec_b);
    assert_eq!(System1Engine::decisions_hash(2, &dec_b), hash_d_a);
    assert_eq!(eng.life_hash(2), hash_l_a);
}
