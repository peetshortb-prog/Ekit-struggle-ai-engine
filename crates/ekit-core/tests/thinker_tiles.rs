//! A decision call walks a batch of independent rows in tiles (256 rows
//! at a time) so each pass finds its rows in the cache. Which rows share a
//! tile must change nothing: this decides batches that span several tiles
//! and compares every observable word with two references that never tile,
//! a strict thinker (it checks every row first, so it keeps one tile) and
//! the same rows decided one per call.

use ekit_core::thinker::{ThinkArgs, ThinkOut, Why};
use ekit_core::{Brain, CpuThinker, Decision, NpcCandidates, NO_ID};

/// Three full tiles and a part of a fourth.
const ROWS: usize = 3 * 256 + 37;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n.max(1))) as u32
    }

    fn unit(&mut self) -> f32 {
        (self.next() % 1001) as f32 / 1000.0
    }
}

/// A seeded batch. With `faults`, some rows are bad (a NaN feature, a
/// style the brain lacks, a verb outside it) or have no legal verb.
fn batch(brain: &Brain, faults: bool) -> (Vec<f32>, Vec<NpcCandidates>, Vec<u32>) {
    let fc = brain.feature_count() as usize;
    let a = brain.action_count();
    let mut rng = Rng(0x0dd_ba11_5eed);
    let mut raw = Vec::new();
    let mut cands = Vec::new();
    let mut outcomes = Vec::new();
    for r in 0..ROWS {
        let fault = if faults { rng.below(12) } else { u32::MAX };
        for k in 0..fc {
            raw.push(if fault == 0 && k == 0 {
                f32::NAN
            } else if rng.below(40) == 0 {
                // Finite, and overflows once weighted.
                3.0e38
            } else {
                rng.unit()
            });
        }
        let mut c = NpcCandidates {
            npc_id: r as u32,
            interrupt: u32::from(rng.below(7) == 0),
            trace_sample: u32::from(rng.below(3) == 0),
            style_id: if fault == 1 {
                200
            } else {
                rng.below(brain.style_count().max(1))
            },
            last_verb_id: if rng.below(3) == 0 {
                NO_ID
            } else {
                rng.below(a)
            },
            prev_verb_id: if rng.below(3) == 0 {
                NO_ID
            } else {
                rng.below(a)
            },
            verb_age_pulses: rng.below(10),
            target_mask: rng.next() as u32 & 0xf,
            waypoint_mask: rng.next() as u32 & 0x7,
            ..NpcCandidates::default()
        };
        c.variety_seed = rng.next() as u32;
        for t in 0..4 {
            c.target_ids[t] = 50 + rng.below(9);
            c.target_scores[t] = rng.unit();
            c.waypoint_ids[t] = 70 + t as u32;
            c.waypoint_costs[t] = rng.unit() * 4.0;
            for k in 0..4 {
                c.target_features[t * 4 + k] = rng.unit() * 3.0;
            }
        }
        let n = if fault == 2 { 0 } else { 1 + rng.below(a) };
        c.legal_count = n;
        for v in &mut c.legal_verbs[..n as usize] {
            *v = if fault == 3 { a + 1 } else { rng.below(a) };
        }
        cands.push(c);
        outcomes.push(rng.below(4));
    }
    (raw, cands, outcomes)
}

fn decision_words(d: &Decision) -> [u32; 5] {
    [
        d.verb_id,
        d.action_id,
        d.target_id,
        d.waypoint_id,
        d.score.to_bits(),
    ]
}

/// A why snapshot as words (it holds only `u32` and `f32` fields).
fn why_words(w: &Why) -> &[u32] {
    bytemuck::cast_slice(std::slice::from_ref(w))
}

fn score_words(th: &CpuThinker, row: u32) -> Option<Vec<u32>> {
    let scores = th.row_scores(row)?;
    let inputs = th.row_inputs(row)?;
    Some(scores.iter().chain(inputs).map(|x| x.to_bits()).collect())
}

/// Everything a call over the whole batch leaves to read, as words.
fn observe(th: &CpuThinker, dec: &[Decision], why: &[Why]) -> Vec<u32> {
    let mut out = vec![th.nonfinite_rows()];
    out.extend(dec.iter().flat_map(decision_words));
    for t in th.traces() {
        out.extend([
            t.npc_id,
            t.action_id,
            t.target_id,
            t.waypoint_id,
            t.score.to_bits(),
            t.top_feature_id,
            t.reason,
            t.style_id,
            t.mode_id,
        ]);
    }
    out.extend(th.row_status().iter().map(|s| *s as u32));
    for m in th.row_modes() {
        out.extend([m.mode_id, m.mode_age_pulses, m.from_mode_id, m.transition]);
    }
    for r in 0..ROWS as u32 {
        match score_words(th, r) {
            Some(w) => {
                out.push(1);
                out.extend(w);
            }
            None => out.push(0),
        }
    }
    out.extend(why.iter().flat_map(|w| why_words(w).iter().copied()));
    out
}

fn brains() -> Vec<(&'static str, Brain)> {
    [
        (
            "sample_role",
            include_str!("../../../examples/sample_role.brain"),
        ),
        (
            "considerations_soldier",
            include_str!("../../../examples/considerations_soldier.brain"),
        ),
        (
            "stealth_guard_modes",
            include_str!("../../../examples/stealth_guard_modes.brain"),
        ),
        (
            "villager_schedule",
            include_str!("../../../examples/villager_schedule.brain"),
        ),
        (
            "showcase_soldier",
            include_str!("../../../examples/showcase_soldier.brain"),
        ),
    ]
    .into_iter()
    .map(|(name, text)| (name, Brain::from_text(text).unwrap()))
    .collect()
}

#[test]
fn a_tiled_batch_decides_as_a_strict_thinker_that_keeps_one_tile() {
    for (name, brain) in brains() {
        let (raw, cands, outcomes) = batch(&brain, false);
        let decide = |strict: bool, with_options: bool| {
            let mut th = CpuThinker::new(&brain, ROWS as u32, ROWS as u32).unwrap();
            th.set_strict(strict);
            let mut dec = vec![Decision::default(); ROWS];
            let mut why = vec![Why::default(); if with_options { ROWS } else { 0 }];
            let mut words = Vec::new();
            // Two pulses: the second starts from the first one's decisions.
            for pulse in 1..=2 {
                let mut args = ThinkArgs::new(&cands, &raw).state_version(pulse);
                let mut out = ThinkOut::new(&mut dec);
                if with_options {
                    args = args.outcomes(&outcomes);
                    out = out.why(&mut why);
                }
                let rep = th
                    .think(&brain, args, out)
                    .unwrap_or_else(|e| panic!("{name}: {e}"));
                words.extend([rep.rows_processed, rep.rows_failed, rep.rows_no_legal]);
                words.extend(observe(&th, &dec, &why));
            }
            words
        };
        for with_options in [false, true] {
            assert!(
                decide(false, with_options) == decide(true, with_options),
                "{name} (options {with_options}): the tiled call differs from the one-tile call"
            );
        }
    }
}

#[test]
fn a_tiled_batch_with_bad_rows_decides_as_one_row_per_call() {
    for (name, brain) in brains() {
        let (raw, cands, outcomes) = batch(&brain, true);
        let mut th = CpuThinker::new(&brain, ROWS as u32, ROWS as u32).unwrap();
        let mut dec = vec![Decision::default(); ROWS];
        let mut why = vec![Why::default(); ROWS];
        let rep = th
            .think(
                &brain,
                ThinkArgs::new(&cands, &raw).outcomes(&outcomes),
                ThinkOut::new(&mut dec).why(&mut why),
            )
            .unwrap();
        assert!(
            rep.rows_failed > 0 && rep.rows_no_legal > 0 && rep.rows_processed > 0,
            "{name}: the batch should hold every kind of row"
        );

        // The same rows, one per call.
        let mut one = CpuThinker::new(&brain, 1, 1).unwrap();
        let mut traces = Vec::new();
        for r in 0..ROWS {
            let mut d = [Decision::default()];
            let mut w = [Why::default()];
            one.think_range(
                &brain,
                ThinkArgs::new(&cands, &raw).outcomes(&outcomes),
                ThinkOut::new(&mut d).why(&mut w),
                r as u32,
                1,
            )
            .unwrap();
            assert_eq!(
                decision_words(&d[0]),
                decision_words(&dec[r]),
                "{name} row {r}: decision"
            );
            assert!(
                why_words(&w[0]) == why_words(&why[r]),
                "{name} row {r}: why snapshot"
            );
            assert_eq!(
                one.row_status()[0],
                th.row_status()[r],
                "{name} row {r}: status"
            );
            assert_eq!(
                one.row_modes()[0],
                th.row_modes()[r],
                "{name} row {r}: mode"
            );
            assert_eq!(
                score_words(&one, 0),
                score_words(&th, r as u32),
                "{name} row {r}: scores and inputs"
            );
            traces.extend_from_slice(one.traces());
        }
        assert!(traces == th.traces(), "{name}: traces");
    }
}
