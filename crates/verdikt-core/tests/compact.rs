//! A compact batch decides bit for bit as the same batch in full rows.

use verdikt_core::compact::{expand, CompactRow, CompactTarget, CompactWaypoint};
use verdikt_core::{
    Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter, MAX_TARGET_FEATURES, NO_ID,
};

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }
    fn n(&mut self, k: u32) -> u32 {
        (self.f() * k as f32) as u32 % k.max(1)
    }
}

#[test]
fn compact_and_full_rows_decide_the_same() {
    let brain = Brain::from_text(BRAIN).unwrap();
    let ad = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let mut rng = Rng(7);
    let n = 300usize;
    let (mut rows, mut targets, mut waypoints, mut legal) = (vec![], vec![], vec![], vec![]);
    let mut raw = vec![];
    for i in 0..n {
        raw.extend_from_slice(&[
            rng.f() * 100.0,
            rng.f() * 20.0,
            rng.f() * 6.0,
            rng.f() * 3.0,
            rng.f(),
        ]);
        let tc = rng.n(6);
        let wc = rng.n(4);
        let lc = rng.n(5); // 0 = no legal verb now and then
        let row = CompactRow {
            npc_id: 1000 + i as u32,
            interrupt: u32::from(rng.f() < 0.1),
            trace_sample: 1,
            style_id: rng.n(brain.style_count()),
            last_verb_id: if rng.f() < 0.3 { NO_ID } else { rng.n(4) },
            verb_age_pulses: rng.n(5),
            prev_verb_id: rng.n(4),
            variety_seed: rng.n(1000),
            first_target: targets.len() as u32,
            target_count: tc,
            first_waypoint: waypoints.len() as u32,
            waypoint_count: wc,
            first_legal: legal.len() as u32,
            legal_count: lc,
            ..Default::default()
        };
        for t in 0..tc {
            let mut features = [0.0; MAX_TARGET_FEATURES];
            for x in features.iter_mut() {
                *x = rng.f() * 10.0;
            }
            targets.push(CompactTarget {
                id: 70 + t,
                score: rng.f(),
                features,
            });
        }
        for w in 0..wc {
            waypoints.push(CompactWaypoint {
                id: 50 + w,
                cost: rng.f() * 5.0,
            });
        }
        for v in 0..lc {
            legal.push(v);
        }
        rows.push(row);
    }
    let mut full = vec![NpcCandidates::default(); n];
    expand(&rows, &targets, &waypoints, &legal, &mut full).unwrap();

    // The same batch written by hand in full rows.
    let mut by_hand = vec![NpcCandidates::default(); n];
    for (r, c) in rows.iter().zip(by_hand.iter_mut()) {
        c.npc_id = r.npc_id;
        c.interrupt = r.interrupt;
        c.trace_sample = 1;
        c.style_id = r.style_id;
        c.last_verb_id = r.last_verb_id;
        c.verb_age_pulses = r.verb_age_pulses;
        c.prev_verb_id = r.prev_verb_id;
        c.variety_seed = r.variety_seed;
        for k in 0..r.target_count as usize {
            let t = &targets[r.first_target as usize + k];
            c.target_ids[k] = t.id;
            c.target_scores[k] = t.score;
            c.target_features[k * MAX_TARGET_FEATURES..(k + 1) * MAX_TARGET_FEATURES]
                .copy_from_slice(&t.features);
            c.target_mask |= 1 << k;
        }
        for k in 0..r.waypoint_count as usize {
            let w = &waypoints[r.first_waypoint as usize + k];
            c.waypoint_ids[k] = w.id;
            c.waypoint_costs[k] = w.cost;
            c.waypoint_mask |= 1 << k;
        }
        c.legal_count = r.legal_count;
        for k in 0..r.legal_count as usize {
            c.legal_verbs[k] = legal[r.first_legal as usize + k];
        }
    }

    let decide = |cands: &[NpcCandidates]| {
        let mut th = CpuThinker::new(&brain, n as u32, n as u32).unwrap();
        let mut d = vec![Decision::default(); n];
        let rep = th
            .think_batch(&brain, 3, Some(&ad), &raw, 5, cands, &mut d, n as u32)
            .unwrap();
        (
            d,
            th.traces().to_vec(),
            rep.rows_processed,
            rep.rows_no_legal,
        )
    };
    let (a, ta, pa, na) = decide(&full);
    let (b, tb, pb, nb) = decide(&by_hand);
    assert!(
        na > 0 && pa > 200,
        "the batch covers both cases: {pa} decided, {na} no legal"
    );
    assert_eq!((pa, na), (pb, nb));
    for (x, y) in a.iter().zip(&b) {
        assert_eq!(
            (
                x.action_id,
                x.verb_id,
                x.target_id,
                x.waypoint_id,
                x.score.to_bits()
            ),
            (
                y.action_id,
                y.verb_id,
                y.target_id,
                y.waypoint_id,
                y.score.to_bits()
            )
        );
    }
    assert_eq!(ta, tb);
    let bytes = rows.len() * 96 + targets.len() * 24 + waypoints.len() * 8 + legal.len() * 4;
    println!(
        "compact: {bytes} bytes for {n} NPCs, full rows: {}",
        n * 1156
    );
    assert!(bytes * 4 < n * 1156);
}
