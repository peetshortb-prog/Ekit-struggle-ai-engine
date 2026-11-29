//! Tests for Fatelock Asks #1, #2, and #3:
//! - Ask #1: Composable `ThinkArgs` (`.squad(...)` + `.routine(...)`) combining
//!   LifeTable + Modes + Curves + CandidateSet + Outcomes + Squad Tokens + Routine + Why
//!   in ONE `CpuThinker::think()` call.
//! - Ask #2: `SharedTokenBoard` `per_target` claiming directly integrated with `CandidateSet`.
//! - Ask #3: Optional `Candidate::token_slot_id` for deterministic 1-to-1 squad
//!   cover-slot / breach / casualty assignment (and rejection on non-squad calls).

use ekit_core::{
    Brain, Candidate, CandidateRun, CoreError, CpuThinker, Decision, LifeTable,
    NpcCandidates, ObservationAdapter, OrderBoard, ReplayFile, ReplayLog, RoutineRow,
    SharedTokenBoard, SquadRow, ThinkArgs, ThinkCall, ThinkCallSquad, ThinkOut, Why,
    MAX_TARGET_FEATURES, NO_ID, OUTCOME_FAILED, OUTCOME_NONE, THINK_OPTION_CANDIDATES,
    THINK_OPTION_OUTCOMES, THINK_OPTION_ROUTINE, THINK_OPTION_SQUAD, WHY_VERSION,
};

fn no_decision() -> Decision {
    Decision {
        verb_id: NO_ID,
        action_id: NO_ID,
        target_id: NO_ID,
        waypoint_id: NO_ID,
        score: 0.0,
    }
}

fn cand(id: u32, action_id: u32, score: f32, f0: f32, token_slot_id: u32) -> Candidate {
    let mut features = [0.0; MAX_TARGET_FEATURES];
    features[0] = f0;
    Candidate {
        id,
        action_id,
        score,
        features,
        token_slot_id,
    }
}

/// Brain exercising every subsystem at once: goals (LifeTable), modes, curves,
/// target features (CandidateSet), roles + per_target token pool (Squad), and needs (Routine).
const FULL_BRAIN: &str = r#"
brain_version = 1
schema_version = 1
min_format = 17
confidence_threshold = 0.0
safe_action = hold
survive_action = hold
features = threat, fatigue, leadership
target_features = quality
modes = calm, combat

role leader max 1 prefer leadership
role rifleman

token engage_slot max 1 per_target

need rest decay 0.10 satisfied_by rest_action 0.25

action hold
  bias 0.2
  need rest 1.0

action engage
  bias 0.5
  feature threat 1.0 curve logistic mid=0.5 k=4
  target quality 1.0
  needs_token engage_slot

action rest_action
  bias 0.1
  need rest 2.0

goal fight
  feature threat 2.0
  advance engage 1.5
  complete_at 4.0

goal recover
  feature fatigue 2.0
  advance hold 1.5
  complete_at 4.0

mode combat
  bias engage 0.4

transition calm -> combat when threat > 0.5
"#;

#[test]
fn ask1_composable_think_args_combines_all_subsystems_in_one_call() {
    let brain = Brain::from_text(FULL_BRAIN).unwrap();
    let hold = brain.verb_id("hold").unwrap();
    let engage = brain.verb_id("engage").unwrap();
    let rest_action = brain.verb_id("rest_action").unwrap();

    let mut thinker = CpuThinker::new(&brain, 8, 0).unwrap();
    let mut life = LifeTable::new(4).unwrap();
    let residents = [0u32, 1u32];

    // Two soldiers in squad 7: soldier 10 has higher leadership (wins leader role),
    // both see high threat (0.9 -> mode switches to combat, goal picks fight, logistic curve fires).
    // Soldier 11 had `rest_action` fail last pulse (OUTCOME_FAILED) so it is vetoed this pulse.
    let inputs: [f32; 6] = [
        0.9, 0.1, 0.9, // row 0: npc 10
        0.9, 0.1, 0.2, // row 1: npc 11
    ];
    let mut npcs = [
        NpcCandidates {
            npc_id: 10,
            legal_count: 3,
            ..NpcCandidates::default()
        },
        NpcCandidates {
            npc_id: 11,
            legal_count: 3,
            last_verb_id: rest_action,
            ..NpcCandidates::default()
        },
    ];
    npcs[0].legal_verbs[..3].copy_from_slice(&[hold, engage, rest_action]);
    npcs[1].legal_verbs[..3].copy_from_slice(&[hold, engage, rest_action]);

    // Both soldiers see two enemy candidates: 100 (quality 1.0) and 200 (quality 0.4).
    let list = [
        cand(100, engage, 0.5, 1.0, 0),
        cand(200, engage, 0.2, 0.4, 0),
        cand(100, engage, 0.5, 1.0, 0),
        cand(200, engage, 0.2, 0.4, 0),
    ];
    let runs = [
        CandidateRun { first: 0, count: 2 },
        CandidateRun { first: 2, count: 2 },
    ];
    let outcomes = [OUTCOME_NONE, OUTCOME_FAILED];
    let mut squad = [
        SquadRow {
            squad_id: 7,
            ..SquadRow::default()
        },
        SquadRow {
            squad_id: 7,
            ..SquadRow::default()
        },
    ];
    let mut board = SharedTokenBoard::with_capacity(8);
    let mut routine = [
        RoutineRow {
            needs: [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            group_id: 0,
            ..RoutineRow::default()
        },
        RoutineRow {
            needs: [0.3, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            group_id: 0,
            ..RoutineRow::default()
        },
    ];
    let mut orders = OrderBoard::new(2).unwrap();

    let mut decisions = [no_decision(); 2];
    let mut out_cand = [NO_ID; 2];
    let mut why = [Why::default(); 2];

    let args = ThinkArgs::new(&npcs, &inputs[..])
        .state_version(1)
        .life(&mut life, &residents, 1)
        .candidates(&runs, &list)
        .outcomes(&outcomes)
        .squad(&mut squad, Some(&mut board))
        .routine(&mut routine, Some(&mut orders), 1);
    let out = ThinkOut::new(&mut decisions)
        .candidate(&mut out_cand)
        .why(&mut why);

    let report = thinker.think(&brain, args, out).unwrap();
    assert_eq!(report.rows_processed, 2);
    assert_eq!(
        report.think_options,
        THINK_OPTION_CANDIDATES
            | THINK_OPTION_OUTCOMES
            | THINK_OPTION_SQUAD
            | THINK_OPTION_ROUTINE
    );

    // Both engage, and per_target max 1 splits them 1-to-1 across candidates 100 and 200!
    assert_eq!(decisions[0].action_id, engage);
    assert_eq!(decisions[1].action_id, engage);
    assert_ne!(decisions[0].target_id, decisions[1].target_id);
    assert_eq!(board.count("engage_slot", 100), 1);
    assert_eq!(board.count("engage_slot", 200), 1);

    // Roles assigned (npc 10 has leadership 0.9 -> role 0 = leader; npc 11 -> role 1 = rifleman).
    assert_eq!(squad[0].role_id, 0);
    assert_eq!(squad[1].role_id, 1);

    // LifeTable updated goals for both residents.
    assert_eq!(life.info(0).unwrap().goal_id, brain.goal_id("fight").unwrap());
    assert_eq!(life.info(1).unwrap().goal_id, brain.goal_id("fight").unwrap());

    // Routine stepped needs (rest grew by +0.10 from 0.30 to 0.40).
    assert!((routine[0].needs[0] - 0.40).abs() < 1e-5);
    assert!((routine[1].needs[0] - 0.40).abs() < 1e-5);

    // Candidate index and Why snapshot both populated.
    assert!(out_cand[0] != NO_ID && out_cand[1] != NO_ID);
    assert_eq!(why[0].version, WHY_VERSION);
    assert_eq!(why[1].version, WHY_VERSION);

    // think_range must refuse squad and routine batches.
    let mut d_rng = [no_decision(); 1];
    let err = thinker
        .think_range(
            &brain,
            ThinkArgs::new(&npcs, &inputs[..]).squad(&mut squad, None),
            ThinkOut::new(&mut d_rng),
            0,
            1,
        )
        .unwrap_err();
    assert!(matches!(err, CoreError::InvalidShape(_)));

    let err = thinker
        .think_range(
            &brain,
            ThinkArgs::new(&npcs, &inputs[..]).routine(&mut routine, None, 2),
            ThinkOut::new(&mut d_rng),
            0,
            1,
        )
        .unwrap_err();
    assert!(matches!(err, CoreError::InvalidShape(_)));
}

#[test]
fn ask2_shared_token_board_per_target_works_with_candidate_set_across_brains() {
    let brain_a = Brain::from_text(FULL_BRAIN).unwrap();
    let brain_b = Brain::from_text(&FULL_BRAIN.replace("bias 0.5", "bias 0.6")).unwrap();
    let hold_a = brain_a.verb_id("hold").unwrap();
    let engage_a = brain_a.verb_id("engage").unwrap();
    let hold_b = brain_b.verb_id("hold").unwrap();
    let engage_b = brain_b.verb_id("engage").unwrap();

    let mut th_a = CpuThinker::new(&brain_a, 4, 0).unwrap();
    let mut th_b = CpuThinker::new(&brain_b, 4, 0).unwrap();
    let mut board = SharedTokenBoard::with_capacity(8);

    // Call 1 (brain_a): 1 soldier claims candidate 100 (best score).
    let in_a = [0.9f32, 0.0, 0.5];
    let mut npc_a = [NpcCandidates {
        npc_id: 1,
        legal_count: 2,
        ..NpcCandidates::default()
    }];
    npc_a[0].legal_verbs[..2].copy_from_slice(&[hold_a, engage_a]);
    let list_a = [
        cand(100, engage_a, 0.9, 1.0, 0),
        cand(200, engage_a, 0.2, 0.2, 0),
    ];
    let runs_a = [CandidateRun { first: 0, count: 2 }];
    let mut sq_a = [SquadRow {
        squad_id: 1,
        ..SquadRow::default()
    }];
    let mut dec_a = [no_decision()];
    let mut oc_a = [NO_ID];
    th_a.think(
        &brain_a,
        ThinkArgs::new(&npc_a, &in_a[..])
            .candidates(&runs_a, &list_a)
            .squad(&mut sq_a, Some(&mut board)),
        ThinkOut::new(&mut dec_a).candidate(&mut oc_a),
    )
    .unwrap();
    assert_eq!(dec_a[0].action_id, engage_a);
    assert_eq!(dec_a[0].target_id, 100);
    assert_eq!(oc_a[0], 0);
    assert_eq!(board.count("engage_slot", 100), 1);

    // Call 2 (brain_b): 2 soldiers share the same board. Both prefer 100 > 200.
    // Because 100 is already claimed on `board`, one overflows to 200 and the other drops to hold!
    let in_b = [0.9f32, 0.0, 0.5, 0.9, 0.0, 0.4];
    let mut npc_b = [
        NpcCandidates {
            npc_id: 2,
            legal_count: 2,
            ..NpcCandidates::default()
        },
        NpcCandidates {
            npc_id: 3,
            legal_count: 2,
            ..NpcCandidates::default()
        },
    ];
    npc_b[0].legal_verbs[..2].copy_from_slice(&[hold_b, engage_b]);
    npc_b[1].legal_verbs[..2].copy_from_slice(&[hold_b, engage_b]);
    let list_b = [
        cand(100, engage_b, 0.9, 1.0, 0),
        cand(200, engage_b, 0.4, 0.5, 0),
        cand(100, engage_b, 0.9, 1.0, 0),
        cand(200, engage_b, 0.4, 0.5, 0),
    ];
    let runs_b = [
        CandidateRun { first: 0, count: 2 },
        CandidateRun { first: 2, count: 2 },
    ];
    let mut sq_b = [
        SquadRow {
            squad_id: 1,
            ..SquadRow::default()
        },
        SquadRow {
            squad_id: 1,
            ..SquadRow::default()
        },
    ];
    let mut dec_b = [no_decision(); 2];
    let mut oc_b = [NO_ID; 2];
    th_b.think(
        &brain_b,
        ThinkArgs::new(&npc_b, &in_b[..])
            .candidates(&runs_b, &list_b)
            .squad(&mut sq_b, Some(&mut board)),
        ThinkOut::new(&mut dec_b).candidate(&mut oc_b),
    )
    .unwrap();

    // Soldier 2 (lower npc_id tie-breaker) gets candidate 200 (index 1); Soldier 3 falls back to hold.
    assert_eq!(dec_b[0].action_id, engage_b);
    assert_eq!(dec_b[0].target_id, 200);
    assert_eq!(oc_b[0], 1);
    assert_eq!(dec_b[1].action_id, hold_b);
    assert_eq!(board.count("engage_slot", 100), 1);
    assert_eq!(board.count("engage_slot", 200), 1);
}

#[test]
fn ask3_candidate_token_slot_id_assigns_1_to_1_and_is_row_order_invariant() {
    let brain = Brain::from_text(FULL_BRAIN).unwrap();
    let hold = brain.verb_id("hold").unwrap();
    let engage = brain.verb_id("engage").unwrap();

    let run_order = |order: [usize; 3]| -> Vec<(u32, u32, u32)> {
        let mut thinker = CpuThinker::new(&brain, 8, 0).unwrap();
        let base_ids = [10u32, 20, 30];
        let base_inputs = [
            [0.9f32, 0.0, 0.8],
            [0.9f32, 0.0, 0.5],
            [0.9f32, 0.0, 0.2],
        ];
        // Distinct Candidate.id per soldier, but shared token_slot_id 500 (primary breach/cover)
        // and 501 (secondary cover): max 1 per slot!
        let base_cands = [
            vec![
                cand(1001, engage, 0.9, 1.0, 500),
                cand(1002, engage, 0.4, 0.5, 501),
            ],
            vec![
                cand(2001, engage, 0.8, 1.0, 500),
                cand(2002, engage, 0.4, 0.5, 501),
            ],
            vec![
                cand(3001, engage, 0.7, 1.0, 500),
                cand(3002, engage, 0.4, 0.5, 501),
            ],
        ];
        let mut inputs = Vec::new();
        let mut npcs = Vec::new();
        let mut list = Vec::new();
        let mut runs = Vec::new();
        let mut squad = Vec::new();
        for &idx in &order {
            inputs.extend_from_slice(&base_inputs[idx]);
            let mut c = NpcCandidates {
                npc_id: base_ids[idx],
                legal_count: 2,
                ..NpcCandidates::default()
            };
            c.legal_verbs[..2].copy_from_slice(&[hold, engage]);
            npcs.push(c);
            let first = list.len() as u32;
            list.extend_from_slice(&base_cands[idx]);
            runs.push(CandidateRun {
                first,
                count: base_cands[idx].len() as u32,
            });
            squad.push(SquadRow {
                squad_id: 9,
                ..SquadRow::default()
            });
        }
        let mut board = SharedTokenBoard::with_capacity(8);
        let mut decisions = vec![no_decision(); 3];
        thinker
            .think(
                &brain,
                ThinkArgs::new(&npcs, &inputs)
                    .candidates(&runs, &list)
                    .squad(&mut squad, Some(&mut board)),
                ThinkOut::new(&mut decisions),
            )
            .unwrap();
        // Verify board recorded the token_slot_ids (500 & 501), NOT the individual candidate ids!
        assert_eq!(board.count("engage_slot", 500), 1);
        assert_eq!(board.count("engage_slot", 501), 1);
        assert_eq!(board.count("engage_slot", 1001), 0);

        let mut res: Vec<(u32, u32, u32)> = npcs
            .iter()
            .zip(&decisions)
            .map(|(n, d)| (n.npc_id, d.action_id, d.target_id))
            .collect();
        res.sort_by_key(|&(id, _, _)| id);
        res
    };

    let a = run_order([0, 1, 2]);
    let b = run_order([2, 0, 1]);
    assert_eq!(a, b, "1-to-1 token_slot_id assignment must be row-order invariant");
    // npc 10 gets slot 500 (id 1001), npc 20 overflows to slot 501 (id 2002), npc 30 holds.
    assert_eq!(a[0], (10, engage, 1001));
    assert_eq!(a[1], (20, engage, 2002));
    assert_eq!(a[2].1, hold);

    // Non-squad call must still reject non-zero token_slot_id.
    let mut thinker = CpuThinker::new(&brain, 4, 0).unwrap();
    let mut npc = [NpcCandidates {
        npc_id: 1,
        legal_count: 2,
        ..NpcCandidates::default()
    }];
    npc[0].legal_verbs[..2].copy_from_slice(&[hold, engage]);
    let list = [cand(1001, engage, 0.9, 1.0, 500)];
    let runs = [CandidateRun { first: 0, count: 1 }];
    let mut dec = [no_decision()];
    let err = thinker
        .think(
            &brain,
            ThinkArgs::new(&npc, &[0.9f32, 0.0, 0.5][..]).candidates(&runs, &list),
            ThinkOut::new(&mut dec),
        )
        .unwrap_err();
    assert!(matches!(err, CoreError::InvalidShape(_)));
}

#[test]
fn ask3_record_think_with_squad_and_token_slot_id_round_trips_via_replay() {
    let brain = Brain::from_text(FULL_BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(
        "schema_version = 1\nmap threat -> threat scale=1.0 bias=0.0 default=0.0\nmap fatigue -> fatigue scale=1.0 bias=0.0 default=0.0\nmap leadership -> leadership scale=1.0 bias=0.0 default=0.0\n",
        &brain,
    )
    .unwrap();
    let hold = brain.verb_id("hold").unwrap();
    let engage = brain.verb_id("engage").unwrap();

    let mut thinker = CpuThinker::new(&brain, 4, 0).unwrap();
    let mut log = ReplayLog::new(&brain, &ad, 1 << 20, 2).unwrap();

    let inputs = [0.9f32, 0.0, 0.8, 0.9, 0.0, 0.2];
    let mut npcs = [
        NpcCandidates {
            npc_id: 10,
            legal_count: 2,
            ..NpcCandidates::default()
        },
        NpcCandidates {
            npc_id: 20,
            legal_count: 2,
            ..NpcCandidates::default()
        },
    ];
    npcs[0].legal_verbs[..2].copy_from_slice(&[hold, engage]);
    npcs[1].legal_verbs[..2].copy_from_slice(&[hold, engage]);

    let list = [
        cand(1001, engage, 0.9, 1.0, 500),
        cand(1002, engage, 0.4, 0.5, 501),
        cand(2001, engage, 0.8, 1.0, 500),
        cand(2002, engage, 0.4, 0.5, 501),
    ];
    let runs = [
        CandidateRun { first: 0, count: 2 },
        CandidateRun { first: 2, count: 2 },
    ];
    let mut squad = [
        SquadRow {
            squad_id: 9,
            ..SquadRow::default()
        },
        SquadRow {
            squad_id: 9,
            ..SquadRow::default()
        },
    ];
    let squad_before = squad;
    let mut board = SharedTokenBoard::with_capacity(8);
    let claims_before = board.claims().to_vec();

    let before = [no_decision(); 2];
    let mut after = before;
    let mut out_cand = [NO_ID; 2];
    let rep = thinker
        .think(
            &brain,
            ThinkArgs::new(&npcs, &inputs[..])
                .adapter(&ad, 3)
                .state_version(42)
                .candidates(&runs, &list)
                .squad(&mut squad, Some(&mut board)),
            ThinkOut::new(&mut after).candidate(&mut out_cand),
        )
        .unwrap();

    // Without squad attached, record_think must still refuse non-zero token_slot_id.
    let err = log
        .record_think(
            &ThinkCall::new(42, &inputs[..], 3, &npcs, &before, &after, &rep)
                .candidates(&runs, &list),
        )
        .unwrap_err();
    assert!(matches!(err, CoreError::InvalidShape(_)));

    // With squad attached, record_think succeeds and round-trips bit-identically.
    let call = ThinkCall::new(42, &inputs[..], 3, &npcs, &before, &after, &rep)
        .candidates(&runs, &list)
        .out_candidate(&out_cand)
        .modes(thinker.row_modes())
        .squad(ThinkCallSquad::new(&squad_before, &squad).shared_claims(&claims_before));
    log.record_think(&call).unwrap();

    let file = ReplayFile::from_bytes(&log.to_bytes()).unwrap();
    let replay_rep = file.replay().unwrap();
    assert_eq!(replay_rep.records, 1);
    assert_eq!(replay_rep.mismatched_records, 0, "{replay_rep:?}");
}
