//! `CpuThinker::think` (the args call of the 1.0 API) and its options:
//! the plain call decides exactly as `think_batch` / `think_batch_life`,
//! candidate scoring scores a list like target slots, action outcomes end
//! the current verb, fixed-point rows convert exactly, the why snapshot
//! explains the decision, and `think_range` splits a batch without changing
//! a bit.

use ekit_core::thinker::{WHY_VETO_MIN_COMMIT, WHY_VETO_OUTCOME};
use ekit_core::{
    q16_16_to_f32, q48_16_to_f32, Brain, Candidate, CandidateRun, CoreError, CpuThinker, Decision,
    LifeTable, NpcCandidates, ObservationAdapter, RowStatus, ThinkArgs, ThinkOut, Why, NO_ID,
    OUTCOME_FAILED, OUTCOME_NONE, OUTCOME_RUNNING, OUTCOME_SUCCEEDED, WHY_VERSION,
};

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");
const FIELDS: usize = 5;

/// The sample role with a curve on a target line, so candidates go through
/// the target curves too.
fn brain() -> Brain {
    Brain::from_text(&BRAIN.replacen(
        "  target distance -0.5\n",
        "  target distance -0.5 curve logistic mid=0.5 k=4\n",
        1,
    ))
    .unwrap()
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
    fn f(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * (self.next() % 10_000) as f32 / 10_000.0
    }
}

/// A seeded batch: raw rows, candidate rows with up to `targets` legal targets.
fn batch(seed: u64, rows: usize, targets: usize) -> (Vec<f32>, Vec<NpcCandidates>) {
    let mut rng = Rng(seed);
    let mut raw = Vec::new();
    let mut cands = Vec::new();
    for r in 0..rows {
        raw.extend([
            rng.f(0.0, 100.0),
            rng.f(0.0, 30.0),
            rng.f(0.0, 10.0),
            rng.f(0.0, 1.5),
            rng.f(0.0, 1.0),
        ]);
        let mut c = NpcCandidates {
            npc_id: r as u32,
            trace_sample: (r % 3 == 0) as u32,
            interrupt: (r % 11 == 5) as u32,
            style_id: (r % 2) as u32,
            ..NpcCandidates::default()
        };
        let legal: Vec<u32> = (0..4)
            .filter(|v| !(r + *v as usize).is_multiple_of(7))
            .collect();
        c.legal_count = legal.len() as u32;
        c.legal_verbs[..legal.len()].copy_from_slice(&legal);
        let nt = (r % (targets + 1)).min(32);
        for t in 0..nt {
            c.target_ids[t] = 100 + (r * 40 + t) as u32;
            c.target_scores[t] = rng.f(-0.5, 0.5);
            c.target_features[t * 4] = rng.f(0.0, 2.0);
            c.target_features[t * 4 + 1] = rng.f(0.0, 1.0);
            c.target_mask |= 1 << t;
        }
        if r % 4 == 1 {
            c.last_verb_id = (r % 4) as u32;
        }
        cands.push(c);
    }
    (raw, cands)
}

/// The same targets as a candidate list (one run per row, in slot order).
fn as_candidates(cands: &[NpcCandidates]) -> (Vec<CandidateRun>, Vec<Candidate>) {
    let mut runs = Vec::new();
    let mut list = Vec::new();
    for c in cands {
        let first = list.len() as u32;
        for t in 0..32 {
            if c.target_mask & (1 << t) != 0 {
                let mut fs = [0.0; 4];
                fs.copy_from_slice(&c.target_features[t * 4..t * 4 + 4]);
                list.push(Candidate {
                    id: c.target_ids[t],
                    action_id: NO_ID,
                    score: c.target_scores[t],
                    features: fs,
                    token_slot_id: 0,
                });
            }
        }
        runs.push(CandidateRun {
            first,
            count: list.len() as u32 - first,
        });
    }
    (runs, list)
}

fn bits(d: &[Decision]) -> Vec<[u32; 5]> {
    d.iter()
        .map(|d| {
            [
                d.verb_id,
                d.action_id,
                d.target_id,
                d.waypoint_id,
                d.score.to_bits(),
            ]
        })
        .collect()
}

#[test]
fn the_plain_args_call_decides_as_think_batch_and_think_batch_life() {
    let brain = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let (raw, cands) = batch(7, 40, 8);
    let n = cands.len();
    let mut a = CpuThinker::new(&brain, 64, 64).unwrap();
    let mut b = CpuThinker::new(&brain, 64, 64).unwrap();
    let mut da = vec![Decision::default(); n];
    let mut db = vec![Decision::default(); n];
    let ra = a
        .think_batch(
            &brain,
            3,
            Some(&ad),
            &raw,
            FIELDS,
            &cands,
            &mut da,
            n as u32,
        )
        .unwrap();
    let args = ThinkArgs::new(&cands, &raw)
        .adapter(&ad, FIELDS)
        .state_version(3);
    let rb = b.think(&brain, args, ThinkOut::new(&mut db)).unwrap();
    assert_eq!(bits(&da), bits(&db));
    assert_eq!(
        (
            ra.rows_processed,
            ra.rows_failed,
            ra.rows_no_legal,
            ra.trace_count
        ),
        (
            rb.rows_processed,
            rb.rows_failed,
            rb.rows_no_legal,
            rb.trace_count
        )
    );
    assert_eq!(a.traces(), b.traces());

    // Life, three pulses.
    let residents: Vec<u32> = (0..n as u32).collect();
    let mut la = LifeTable::new(n as u32).unwrap();
    let mut lb = LifeTable::new(n as u32).unwrap();
    for pulse in 0..3 {
        a.think_batch_life(
            &brain,
            &mut la,
            &residents,
            pulse,
            0,
            Some(&ad),
            &raw,
            FIELDS,
            &cands,
            &mut da,
            n as u32,
        )
        .unwrap();
        let args = ThinkArgs::new(&cands, &raw)
            .adapter(&ad, FIELDS)
            .life(&mut lb, &residents, pulse);
        b.think(&brain, args, ThinkOut::new(&mut db)).unwrap();
        assert_eq!(bits(&da), bits(&db), "pulse {pulse}");
        assert_eq!(a.traces(), b.traces());
    }
    assert_eq!(la.state_hash(0), lb.state_hash(0));
}

#[test]
fn candidates_score_like_target_slots_and_return_the_winning_index() {
    let brain = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let (raw, cands) = batch(11, 48, 32);
    let n = cands.len();
    let (runs, list) = as_candidates(&cands);
    // The same rows with no target slots at all: the list replaces them.
    let bare: Vec<NpcCandidates> = cands
        .iter()
        .map(|c| NpcCandidates {
            target_mask: 0,
            ..*c
        })
        .collect();
    let mut th = CpuThinker::new(&brain, 64, 64).unwrap();
    let mut want = vec![Decision::default(); n];
    th.think_batch(
        &brain,
        0,
        Some(&ad),
        &raw,
        FIELDS,
        &cands,
        &mut want,
        n as u32,
    )
    .unwrap();
    let mut got = vec![Decision::default(); n];
    let mut idx = vec![7u32; n];
    let args = ThinkArgs::new(&bare, &raw)
        .adapter(&ad, FIELDS)
        .candidates(&runs, &list);
    th.think(&brain, args, ThinkOut::new(&mut got).candidate(&mut idx))
        .unwrap();
    assert_eq!(bits(&want), bits(&got));
    for r in 0..n {
        match idx[r] {
            NO_ID => assert_eq!(got[r].target_id, NO_ID, "row {r}"),
            i => {
                let c = list[(runs[r].first + i) as usize];
                assert_eq!(c.id, got[r].target_id, "row {r}");
            }
        }
    }
    assert!(idx.iter().filter(|&&i| i != NO_ID).count() > 20);
}

#[test]
fn candidates_go_past_32_and_can_be_for_one_verb() {
    let brain = Brain::from_text(&BRAIN.replace("switch_cost = 1.5", "switch_cost = 0.0")).unwrap();
    let advance = brain.verb_id("advance").unwrap();
    let flank = brain.verb_id("flank").unwrap();
    // advance: target distance -0.5 (nearest wins); flank: threat -1.0.
    let mut list: Vec<Candidate> = (0..200)
        .map(|i| Candidate {
            id: 1000 + i,
            action_id: NO_ID,
            score: 0.0,
            features: [5.0 + i as f32 * 0.01, 1.0, 0.0, 0.0],
            token_slot_id: 0,
        })
        .collect();
    list[150].features[0] = 0.1; // the nearest, deep in the list
    list[60].features[1] = 0.0; // the safest
    list[60].action_id = advance; // ... but only advance may pick it
    list[61].features[1] = 0.05; // the safest flank may pick
    let runs = [CandidateRun {
        first: 0,
        count: 200,
    }];
    let raw = [80.0, 20.0, 1.0, 0.1, 0.5];
    for (verb, want) in [(advance, 1150), (flank, 1061)] {
        let mut c = NpcCandidates {
            legal_count: 1,
            ..NpcCandidates::default()
        };
        c.legal_verbs[0] = verb;
        let mut th = CpuThinker::new(&brain, 1, 1).unwrap();
        let mut d = [Decision::default()];
        let mut idx = [0u32];
        let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
        th.think(
            &brain,
            ThinkArgs::new(std::slice::from_ref(&c), &raw)
                .adapter(&ad, FIELDS)
                .candidates(&runs, &list),
            ThinkOut::new(&mut d).candidate(&mut idx),
        )
        .unwrap();
        assert_eq!(d[0].target_id, want, "verb {verb}");
        assert_eq!(idx[0], want - 1000);
    }
}

#[test]
fn a_bad_candidate_list_fails_the_whole_call() {
    let brain = brain();
    let (raw, cands) = batch(3, 2, 0);
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let list = [Candidate::default(); 4];
    let mut th = CpuThinker::new(&brain, 4, 4).unwrap();
    let mut d = vec![Decision::default(); 2];
    let try_runs =
        |th: &mut CpuThinker, d: &mut [Decision], runs: &[CandidateRun], list: &[Candidate]| {
            th.think(
                &brain,
                ThinkArgs::new(&cands, &raw)
                    .adapter(&ad, FIELDS)
                    .candidates(runs, list),
                ThinkOut::new(d),
            )
        };
    let past = [CandidateRun { first: 2, count: 3 }, CandidateRun::default()];
    assert!(matches!(
        try_runs(&mut th, &mut d, &past, &list),
        Err(CoreError::InvalidShape(_))
    ));
    let one = [CandidateRun::default()];
    assert!(matches!(
        try_runs(&mut th, &mut d, &one, &list),
        Err(CoreError::LengthMismatch { .. })
    ));
    let mut bad = list;
    bad[1].token_slot_id = 1;
    let ok = [
        CandidateRun { first: 0, count: 1 },
        CandidateRun { first: 2, count: 2 },
    ];
    assert!(try_runs(&mut th, &mut d, &ok, &list).is_ok());
    assert!(matches!(
        try_runs(&mut th, &mut d, &ok, &bad),
        Err(CoreError::InvalidShape(_))
    ));
    let long = vec![Candidate::default(); 1025];
    let huge = [
        CandidateRun {
            first: 0,
            count: 1025,
        },
        CandidateRun::default(),
    ];
    assert!(matches!(
        try_runs(&mut th, &mut d, &huge, &long),
        Err(CoreError::CapacityExceeded(_))
    ));
}

/// The sample role, switching free, with `lines` under `flank`.
fn flank_brain(lines: &str) -> Brain {
    let free = BRAIN.replace("switch_cost = 1.5", "switch_cost = 0.0");
    Brain::from_text(&free.replacen(
        "  target threat -1.0\n",
        &format!("  target threat -1.0\n{lines}"),
        1,
    ))
    .unwrap()
}

fn decide_outcome(brain: &Brain, c: NpcCandidates, outcome: u32) -> (Decision, Why, RowStatus) {
    decide_outcome_on(brain, c, outcome, [100.0, 10.0, 5.0, 0.0, 0.5])
}

fn decide_outcome_on(
    brain: &Brain,
    c: NpcCandidates,
    outcome: u32,
    raw: [f32; 5],
) -> (Decision, Why, RowStatus) {
    let mut th = CpuThinker::new(brain, 1, 1).unwrap();
    let mut d = [Decision::default()];
    let mut why = [Why::default()];
    let oc = [outcome];
    th.think(
        brain,
        ThinkArgs::new(std::slice::from_ref(&c), &raw).outcomes(&oc),
        ThinkOut::new(&mut d).why(&mut why),
    )
    .unwrap();
    (d[0], why[0], th.row_status()[0])
}

#[test]
fn an_outcome_ends_the_current_verb_and_a_failure_is_not_retried_at_once() {
    // Features as direct values: advance wins this row when free.
    let brain = flank_brain("  min_commit 5\n  cooldown 2\n");
    let flank = brain.verb_id("flank").unwrap();
    let advance = brain.verb_id("advance").unwrap();
    let mut c = NpcCandidates {
        legal_count: 4,
        last_verb_id: flank,
        verb_age_pulses: 1,
        ..NpcCandidates::default()
    };
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    // None and running: min_commit holds flank.
    for oc in [OUTCOME_NONE, OUTCOME_RUNNING] {
        let (d, why, _) = decide_outcome(&brain, c, oc);
        assert_eq!(d.action_id, flank, "outcome {oc}");
        assert!(why.vetoes[..why.veto_count as usize]
            .iter()
            .all(|v| v.kind == WHY_VETO_MIN_COMMIT && v.source == flank));
        assert_eq!(why.vetoes_total, 3);
    }
    // Succeeded: flank ended now, so its cooldown (2) keeps it out.
    let (d, why, _) = decide_outcome(&brain, c, OUTCOME_SUCCEEDED);
    assert_eq!(d.action_id, advance);
    assert_eq!(why.outcome, OUTCOME_SUCCEEDED);
    // Failed, with flank the brain's favourite: still not retried this pulse.
    let fav = flank_brain("  bias 100.0\n");
    let (d, _, _) = decide_outcome(&fav, c, OUTCOME_SUCCEEDED);
    assert_eq!(d.action_id, flank, "a success may pick the verb again");
    let (d, why, _) = decide_outcome(&fav, c, OUTCOME_FAILED);
    assert_ne!(d.action_id, flank);
    assert_eq!(why.veto_count, 1);
    assert_eq!(why.vetoes[0].action_id, flank);
    assert_eq!(why.vetoes[0].kind, WHY_VETO_OUTCOME);
    // ... unless it is the only legal verb.
    let mut only = c;
    only.legal_count = 1;
    only.legal_verbs[0] = flank;
    assert_eq!(
        decide_outcome(&fav, only, OUTCOME_FAILED).0.action_id,
        flank
    );
    // An outcome code the engine does not know fails the row.
    let (d, why, st) = decide_outcome(&brain, c, 4);
    assert_eq!(d, Decision::default());
    assert_eq!(st, RowStatus::ReservedSet);
    assert_eq!(why.status, RowStatus::ReservedSet as u32);
    assert_eq!(why.action_id, NO_ID);
}

#[test]
fn an_outcome_drops_the_switch_cost_and_keep_bonus() {
    // switch_cost 1.5 keeps flank against a slightly better advance.
    let brain = Brain::from_text(BRAIN).unwrap();
    let flank = brain.verb_id("flank").unwrap();
    let mut c = NpcCandidates {
        legal_count: 4,
        last_verb_id: flank,
        ..NpcCandidates::default()
    };
    c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
    // advance 2.0, flank 1.6: the switch cost (1.5) keeps flank.
    let raw = [0.0, 1.0, 0.4, 0.0, 0.0];
    let (held, why, _) = decide_outcome_on(&brain, c, OUTCOME_RUNNING, raw);
    let (free, why_free, _) = decide_outcome_on(&brain, c, OUTCOME_SUCCEEDED, raw);
    let switch_of = |w: &Why, v: u32| {
        w.verbs[..w.verb_count as usize]
            .iter()
            .find(|x| x.action_id == v)
            .map(|x| x.switch_term)
    };
    assert_eq!(held.action_id, flank);
    assert_eq!(switch_of(&why, free.action_id), Some(-1.5));
    assert_ne!(free.action_id, flank);
    assert!(why_free.verbs.iter().all(|v| v.switch_term == 0.0));
}

#[test]
fn fixed_point_rows_decide_as_their_exact_float_values() {
    let brain = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let (raw, cands) = batch(5, 32, 4);
    // Round every value to a multiple of 2^-16 so the float rows are exact.
    let q16: Vec<i32> = raw.iter().map(|x| (x * 65536.0) as i32).collect();
    let q48: Vec<i64> = q16.iter().map(|&x| i64::from(x)).collect();
    let exact: Vec<f32> = q16.iter().map(|&x| x as f32 / 65536.0).collect();
    let n = cands.len();
    let mut th = CpuThinker::new(&brain, 64, 64).unwrap();
    let mut want = vec![Decision::default(); n];
    th.think_batch(
        &brain,
        0,
        Some(&ad),
        &exact,
        FIELDS,
        &cands,
        &mut want,
        n as u32,
    )
    .unwrap();
    for (name, args) in [
        (
            "q16",
            ThinkArgs::new(&cands, ekit_core::Inputs::Q16_16(&q16)),
        ),
        (
            "q48",
            ThinkArgs::new(&cands, ekit_core::Inputs::Q48_16(&q48)),
        ),
    ] {
        let mut got = vec![Decision::default(); n];
        th.think(&brain, args.adapter(&ad, FIELDS), ThinkOut::new(&mut got))
            .unwrap();
        assert_eq!(bits(&want), bits(&got), "{name}");
    }
    // A short fixed-point buffer fails the rows it does not cover.
    let mut got = vec![Decision::default(); n];
    let rep = th
        .think(
            &brain,
            ThinkArgs::new(&cands, ekit_core::Inputs::Q16_16(&q16[..FIELDS * 3]))
                .adapter(&ad, FIELDS),
            ThinkOut::new(&mut got),
        )
        .unwrap();
    assert_eq!(rep.rows_failed, n as u32 - 3);
}

#[test]
fn fixed_point_conversion_is_exact_up_to_256_and_rounds_to_nearest_even_above() {
    assert_eq!(q16_16_to_f32(65536), 1.0);
    assert_eq!(q16_16_to_f32(-1), -1.0 / 65536.0);
    assert_eq!(q16_16_to_f32(1 << 24), 256.0);
    assert_eq!(q16_16_to_f32(-(1 << 24)), -256.0);
    // 2^24 + 1 is halfway between two floats: ties to even (down).
    assert_eq!(q16_16_to_f32((1 << 24) + 1), 256.0);
    // 2^24 + 3 is halfway too: ties to even (up).
    assert_eq!(
        q16_16_to_f32((1 << 24) + 3),
        (16_777_220.0 / 65536.0) as f32
    );
    assert_eq!(q16_16_to_f32(i32::MAX), 32768.0);
    assert_eq!(q16_16_to_f32(i32::MIN), -32768.0);
    assert_eq!(q48_16_to_f32(1 << 40), 16_777_216.0);
    assert_eq!(q48_16_to_f32(i64::MIN), -140_737_488_355_328.0);
    assert!(q48_16_to_f32(i64::MAX).is_finite());
    // Every value in range converts exactly.
    for raw in (-(1i32 << 24)..=(1 << 24)).step_by(9973) {
        assert_eq!(f64::from(q16_16_to_f32(raw)), f64::from(raw) / 65536.0);
        assert_eq!(q48_16_to_f32(i64::from(raw)), q16_16_to_f32(raw));
    }
}

#[test]
fn the_why_snapshot_explains_the_decision() {
    let brain = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let (raw, cands) = batch(9, 24, 6);
    let n = cands.len();
    let mut th = CpuThinker::new(&brain, 64, 64).unwrap();
    let mut d = vec![Decision::default(); n];
    let mut why = vec![Why::default(); n];
    th.think(
        &brain,
        ThinkArgs::new(&cands, &raw).adapter(&ad, FIELDS),
        ThinkOut::new(&mut d).why(&mut why),
    )
    .unwrap();
    let mut decided = 0;
    for r in 0..n {
        let w = &why[r];
        assert_eq!(w.version, WHY_VERSION);
        assert_eq!(w.struct_size as usize, std::mem::size_of::<Why>());
        assert_eq!(w.npc_id, cands[r].npc_id);
        assert_eq!(w.status, th.row_status()[r] as u32);
        let Some(scores) = th.row_scores(r as u32) else {
            assert_eq!(w.verb_count, 0);
            continue;
        };
        decided += 1;
        assert_eq!(w.action_id, d[r].action_id);
        assert_eq!(w.target_id, d[r].target_id);
        assert_eq!(w.mode_id, th.row_modes()[r].mode_id);
        // Best first; the probabilities are the engine's.
        let vs = &w.verbs[..w.verb_count as usize];
        assert!(!vs.is_empty());
        for p in vs.windows(2) {
            assert!(p[0].probability >= p[1].probability);
        }
        for v in vs {
            assert_eq!(v.probability, scores[v.action_id as usize]);
            // One-layer brain: the parts add up to the logit.
            let terms = &w.terms[v.term_first as usize..][..v.term_count as usize];
            assert!(terms.iter().all(|t| t.action_id == v.action_id));
            let parts = v.bias + v.target_term + v.switch_term + v.mode_term + v.other_term;
            assert!(v.term_count as usize <= 4);
            assert!((v.logit - parts).abs() <= 10.0, "row {r}");
        }
        if cands[r].trace_sample != 0 {
            let t = th
                .traces()
                .iter()
                .find(|t| t.npc_id == cands[r].npc_id)
                .unwrap();
            assert_eq!(t.reason, w.reason);
        }
        // Each listed term points at its brain line (the sample brain's
        // source map), the unused slots stay zero.
        let n = w.term_count as usize;
        assert!(w.terms[..n]
            .iter()
            .all(|t| t.span.line > 0 && t.rule_id != 0));
        assert!(w.terms[n..]
            .iter()
            .all(|t| t.span.line == 0 && t.rule_id == 0));
    }
    assert!(decided > 10);
}

#[test]
fn the_why_terms_are_the_largest_contributions() {
    // One row, features direct: advance's terms are its feature weights.
    let brain = Brain::from_text(BRAIN).unwrap();
    let advance = brain.verb_id("advance").unwrap();
    let mut c = NpcCandidates {
        legal_count: 1,
        ..NpcCandidates::default()
    };
    c.legal_verbs[0] = advance;
    let raw = [0.5, 3.0, 0.0, 0.25, 0.1];
    let mut th = CpuThinker::new(&brain, 1, 1).unwrap();
    let mut d = [Decision::default()];
    let mut why = [Why::default()];
    th.think(
        &brain,
        ThinkArgs::new(std::slice::from_ref(&c), &raw),
        ThinkOut::new(&mut d).why(&mut why),
    )
    .unwrap();
    let w = &why[0];
    assert_eq!(w.verb_count, 1);
    let v = &w.verbs[0];
    let got: Vec<(u32, f32)> = w.terms[..v.term_count as usize]
        .iter()
        .map(|t| (t.input, t.contribution))
        .collect();
    // ammo 3.0*2.0, hp 0.5*1.0, threat 0.25*-1.0, progress 0.1*2.0.
    assert_eq!(got, vec![(1, 6.0), (0, 0.5), (3, -0.25), (4, 0.2)]);
    assert_eq!(v.bias, 0.0);
    assert_eq!(v.other_term, 0.0);
    assert_eq!(v.logit, 6.45);
}

#[test]
fn any_split_into_ranges_decides_the_same_bits() {
    let brain = brain();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let (raw, cands) = batch(13, 61, 12);
    let n = cands.len();
    let (runs, list) = as_candidates(&cands);
    let outcomes: Vec<u32> = (0..n).map(|r| (r % 4) as u32).collect();
    let q16: Vec<i32> = raw.iter().map(|x| (x * 65536.0) as i32).collect();
    let args = || {
        ThinkArgs::new(&cands, ekit_core::Inputs::Q16_16(&q16))
            .adapter(&ad, FIELDS)
            .candidates(&runs, &list)
            .outcomes(&outcomes)
    };
    let mut th = CpuThinker::new(&brain, 64, 64).unwrap();
    let mut want = vec![Decision::default(); n];
    let mut want_i = vec![0u32; n];
    let mut want_w = vec![Why::default(); n];
    th.think(
        &brain,
        args(),
        ThinkOut::new(&mut want)
            .candidate(&mut want_i)
            .why(&mut want_w),
    )
    .unwrap();
    for split in [
        vec![61],
        vec![1, 60],
        vec![30, 31],
        vec![7, 7, 7, 40],
        vec![13; 4].into_iter().chain([9]).collect::<Vec<_>>(),
    ] {
        let mut ranges = Vec::new();
        let mut at = 0u32;
        for len in split {
            ranges.push((at, len as u32));
            at += len as u32;
        }
        assert_eq!(at as usize, n);
        // Workers take the ranges in a shuffled order, each with its own thinker.
        let mut rng = Rng(at as u64 * 31 + ranges.len() as u64);
        for i in (1..ranges.len()).rev() {
            let j = rng.next() as usize % (i + 1);
            ranges.swap(i, j);
        }
        let mut got = vec![Decision::default(); n];
        let mut got_i = vec![0u32; n];
        let mut got_w = vec![Why::default(); n];
        for &(first, len) in &ranges {
            let mut worker = CpuThinker::new(&brain, len, 8).unwrap();
            let r = first as usize..(first + len) as usize;
            worker
                .think_range(
                    &brain,
                    args(),
                    ThinkOut::new(&mut got[r.clone()])
                        .candidate(&mut got_i[r.clone()])
                        .why(&mut got_w[r]),
                    first,
                    len,
                )
                .unwrap();
        }
        // The same split on threads: each worker holds its own `&mut` piece.
        let mut par = vec![Decision::default(); n];
        let mut par_i = vec![0u32; n];
        let mut par_w = vec![Why::default(); n];
        std::thread::scope(|s| {
            let (mut d, mut i, mut w) = (&mut par[..], &mut par_i[..], &mut par_w[..]);
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            for &(first, len) in &sorted {
                let (d0, d1) = std::mem::take(&mut d).split_at_mut(len as usize);
                let (i0, i1) = std::mem::take(&mut i).split_at_mut(len as usize);
                let (w0, w1) = std::mem::take(&mut w).split_at_mut(len as usize);
                (d, i, w) = (d1, i1, w1);
                let (brain, args) = (&brain, &args);
                s.spawn(move || {
                    let mut worker = CpuThinker::new(brain, len, 8).unwrap();
                    let out = ThinkOut::new(d0).candidate(i0).why(w0);
                    worker.think_range(brain, args(), out, first, len).unwrap();
                });
            }
        });
        assert_eq!(bits(&want), bits(&par), "threads {ranges:?}");
        assert_eq!(want_i, par_i);
        assert_eq!(want_w, par_w);
        assert_eq!(bits(&want), bits(&got), "{ranges:?}");
        assert_eq!(want_i, got_i);
        assert_eq!(want_w, got_w);
    }
    // Out of the batch, or a life batch: refused.
    let mut d = vec![Decision::default(); n];
    assert!(th
        .think_range(&brain, args(), ThinkOut::new(&mut d[..2]), 60, 2)
        .is_err());
    // Outputs must cover the range alone.
    assert!(matches!(
        th.think_range(&brain, args(), ThinkOut::new(&mut d), 0, 2),
        Err(CoreError::LengthMismatch { expected: 2, .. })
    ));
    let residents: Vec<u32> = (0..n as u32).collect();
    let mut life = LifeTable::new(n as u32).unwrap();
    assert!(matches!(
        th.think_range(
            &brain,
            ThinkArgs::new(&cands, &raw)
                .adapter(&ad, FIELDS)
                .life(&mut life, &residents, 0),
            ThinkOut::new(&mut d[..4]),
            0,
            4
        ),
        Err(CoreError::InvalidShape(_))
    ));
}

#[test]
fn candidates_score_like_target_slots_under_considerations() {
    let brain = Brain::from_text(
        "brain_version = 1
schema_version = 1
min_format = 15
confidence_threshold = 0.2
safe_action = hold
survive_action = flee
features = a, b, c
target_features = dist, hp
styles = steady, angry
scoring = considerations
action hold
  weight 0.4
action idle
  weight 0
action attack
  weight 2.0
  consider a curve clamp lo=0 hi=1
  consider b curve logistic mid=0.5 k=-6
  target dist curve points 0:1 10:0
  target hp curve clamp lo=0 hi=1
action flee
  consider c curve points 0:0 1:1
  consider a curve step at=0.25
  switch_cost 0.1
  keep_bonus 0.05

style angry
  attack weight 3.0
",
    )
    .unwrap();
    let mut rng = Rng(21);
    let mut raw = Vec::new();
    let mut cands = Vec::new();
    for i in 0..40 {
        raw.extend([rng.f(0.0, 1.2), rng.f(0.0, 1.0), rng.f(0.0, 1.0)]);
        let mut c = NpcCandidates {
            npc_id: i,
            style_id: i % 2,
            interrupt: (i % 9 == 4) as u32,
            legal_count: 4,
            ..NpcCandidates::default()
        };
        c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
        let nt = (i % 5) as usize;
        for t in 0..nt {
            c.target_ids[t] = 50 + t as u32;
            c.target_scores[t] = rng.f(0.0, 1.0);
            c.target_features[t * 4] = rng.f(0.0, 12.0);
            c.target_features[t * 4 + 1] = rng.f(0.0, 1.25);
            c.target_mask |= 1 << t;
        }
        cands.push(c);
    }
    let n = cands.len();
    let (runs, list) = as_candidates(&cands);
    let bare: Vec<NpcCandidates> = cands
        .iter()
        .map(|c| NpcCandidates {
            target_mask: 0,
            ..*c
        })
        .collect();
    let mut th = CpuThinker::new(&brain, 64, 64).unwrap();
    let mut want = vec![Decision::default(); n];
    th.think_batch(&brain, 0, None, &raw, 3, &cands, &mut want, n as u32)
        .unwrap();
    let mut got = vec![Decision::default(); n];
    let mut why = vec![Why::default(); n];
    th.think(
        &brain,
        ThinkArgs::new(&bare, &raw).candidates(&runs, &list),
        ThinkOut::new(&mut got).why(&mut why),
    )
    .unwrap();
    assert_eq!(bits(&want), bits(&got));
    // `idle` (weight 0) is vetoed by its weight, and named so.
    let idle = brain.verb_id("idle").unwrap();
    for w in why.iter().filter(|w| w.verb_count > 0) {
        assert!(w.vetoes[..w.veto_count as usize]
            .iter()
            .any(|v| v.action_id == idle && v.kind == ekit_core::thinker::WHY_VETO_CONSIDER));
    }
}

/// Finite inputs whose weighted sums overflow leave NaN in a row's logits,
/// probabilities and terms. The hardware's NaN differs between platforms
/// (x86 makes 0xffc00000, Arm 0x7fc00000); the snapshot must not.
#[test]
fn the_why_snapshot_of_an_overflowing_row_holds_only_the_canonical_nan() {
    let brain = brain();
    let mut c = NpcCandidates {
        npc_id: 1,
        ..NpcCandidates::default()
    };
    c.legal_count = brain.action_count();
    for v in 0..c.legal_count {
        c.legal_verbs[v as usize] = v;
    }
    let big = 3.0e38f32;
    let (_, why, _) = decide_outcome_on(&brain, c, 0, [big, -big, big, -big, big]);
    assert!(why.verb_count > 0);
    let mut floats = Vec::new();
    for v in &why.verbs {
        floats.extend([
            v.probability,
            v.logit,
            v.bias,
            v.target_term,
            v.switch_term,
            v.mode_term,
            v.other_term,
            v.consider,
        ]);
    }
    for t in &why.terms {
        floats.extend([t.value, t.weight, t.contribution]);
    }
    let nans: Vec<u32> = floats
        .iter()
        .filter(|x| x.is_nan())
        .map(|x| x.to_bits())
        .collect();
    assert!(nans.len() > 1, "the row did not overflow");
    assert!(
        nans.iter()
            .all(|&b| b == ekit_core::dmath::CANONICAL_NAN_BITS),
        "{nans:x?}"
    );
}
