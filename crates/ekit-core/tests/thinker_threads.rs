//! A multi-threaded `CpuThinker` decides exactly what one thread decides:
//! the same decisions, report counts, traces (first `max_trace`, in row
//! order) and non-finite count, bit for bit, at every thread count, with
//! and without an adapter, with bad and short rows. Errors are the same too.

use ekit_core::{
    Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter, MAX_TARGET_FEATURES,
    MIN_ROWS_PER_THREAD,
};

fn role(f: usize, a: usize) -> (String, String) {
    let feats: Vec<String> = (0..f).map(|i| format!("f{i}")).collect();
    let mut b = format!(
        "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.2\nswitch_cost = 0.5\n\
         safe_action = act0\nsurvive_action = act1\nfeatures = {}\ntarget_features = d0, d1, d2, d3\n\n",
        feats.join(", ")
    );
    for o in 0..a {
        b.push_str(&format!(
            "action act{o}\n  bias {:.2}\n",
            (o % 3) as f32 * 0.1
        ));
        for (i, name) in feats.iter().enumerate() {
            if (i + o) % 3 != 0 {
                b.push_str(&format!(
                    "  feature {name} {:.2}\n",
                    ((i * 7 + o * 3) % 11) as f32 / 5.0 - 1.0
                ));
            }
        }
        b.push_str(&format!(
            "  target d{} {:.2}\n",
            o % 4,
            if o % 2 == 0 { -0.5 } else { 0.3 }
        ));
    }
    let mut ad = String::from("schema_version = 1\n");
    for name in &feats {
        ad.push_str(&format!(
            "map raw_{name} -> {name} scale=0.01 bias=0.0 default=0.5\n"
        ));
    }
    (b, ad)
}

/// Deterministic pseudo-random numbers (no extra dependency).
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

fn cands(rows: usize, a: usize, rng: &mut Lcg) -> Vec<NpcCandidates> {
    (0..rows)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                interrupt: u32::from(rng.next().is_multiple_of(17)),
                trace_sample: u32::from(rng.next().is_multiple_of(5)),
                last_verb_id: rng.next() % a as u32,
                target_mask: rng.next() & 0xff,
                waypoint_mask: rng.next() & 0xff,
                ..NpcCandidates::default()
            };
            for t in 0..8 {
                c.target_ids[t] = 100 + t as u32;
                c.target_scores[t] = (rng.next() % 100) as f32 * 0.01;
                c.waypoint_ids[t] = 200 + t as u32;
                c.waypoint_costs[t] = (rng.next() % 7) as f32;
                for k in 0..MAX_TARGET_FEATURES {
                    c.target_features[t * MAX_TARGET_FEATURES + k] = (rng.next() % 5) as f32;
                }
            }
            // Some rows have no legal verb at all.
            let lc = (rng.next() as usize % (a.min(16) + 1)).min(a);
            c.legal_count = lc as u32;
            for (v, slot) in c.legal_verbs[..lc].iter_mut().enumerate() {
                *slot = v as u32;
            }
            c
        })
        .collect()
}

#[derive(Debug, PartialEq)]
struct Out {
    result: String,
    decisions: String,
    traces: String,
    nonfinite: u32,
}

#[allow(clippy::too_many_arguments)]
fn run(
    th: &mut CpuThinker,
    brain: &Brain,
    adapter: Option<&ObservationAdapter>,
    raw: &[f32],
    stride: usize,
    cands: &[NpcCandidates],
    rows: u32,
    prev: &[Decision],
) -> Out {
    let mut dec = prev.to_vec();
    let r = th.think_batch(brain, 7, adapter, raw, stride, cands, &mut dec, rows);
    // The wall time and whether workers ran differ between thinkers;
    // everything else must not.
    let result = match r {
        Ok(mut rep) => {
            rep.measured_cpu_ns = 0;
            rep.used_threads = 0;
            format!("{rep:?}")
        }
        Err(e) => format!("{e:?}"),
    };
    Out {
        result,
        // `{:?}` of f32 round-trips, so equal text means equal bits (NaN too).
        decisions: format!("{dec:?}"),
        traces: format!("{:?}", th.traces()),
        nonfinite: th.nonfinite_rows(),
    }
}

#[test]
fn threads_decide_bit_identically_to_one_thread() {
    let (bt, at) = role(24, 12);
    let brain = Brain::from_text(&bt).unwrap();
    let adapter = ObservationAdapter::from_text(&at, &brain).unwrap();
    let f = adapter.num_fields() as usize;
    let nf = brain.feature_count() as usize;
    let a = brain.action_count() as usize;
    let mut rng = Lcg(0x5eed);
    const MAX: u32 = 5000;
    let max_trace = 300;
    let mut one = CpuThinker::new(&brain, MAX, max_trace).unwrap();
    let mut many: Vec<CpuThinker> = [2u32, 3, 4, 7, 0]
        .iter()
        .map(|&t| CpuThinker::with_threads(&brain, MAX, max_trace, t).unwrap())
        .collect();
    assert_eq!(many[0].threads(), 2);
    assert_eq!(many[3].threads(), 7);
    assert_eq!(
        CpuThinker::with_threads(&brain, MAX, 1, 1)
            .unwrap()
            .threads(),
        1
    );

    let sizes = [
        1usize,
        (MIN_ROWS_PER_THREAD * 2 - 1) as usize,
        (MIN_ROWS_PER_THREAD * 2) as usize,
        1000,
        1999,
        MAX as usize,
    ];
    let mut compared = 0;
    for &rows in &sizes {
        let cs = cands(rows, a, &mut rng);
        let prev: Vec<Decision> = (0..rows)
            .map(|r| Decision {
                action_id: r as u32,
                ..Decision::default()
            })
            .collect();
        // Raw rows with NaN and infinite fields; the last case is cut short
        // so the tail rows fail one by one.
        let mut raw: Vec<f32> = (0..rows * f)
            .map(|_| match rng.next() % 50 {
                0 => f32::NAN,
                1 => f32::INFINITY,
                n => n as f32 * 3.0,
            })
            .collect();
        let feats: Vec<f32> = (0..rows * nf)
            .map(|_| match rng.next() % 60 {
                0 => f32::NAN,
                n => n as f32 * 0.02 - 0.5,
            })
            .collect();
        for case in 0..4 {
            let (ad, input, stride): (Option<&ObservationAdapter>, &[f32], usize) = match case {
                0 => (Some(&adapter), &raw, f),
                1 => (None, &feats, 0),
                2 => (Some(&adapter), &raw[..raw.len() * 2 / 3], f),
                _ => (None, &feats[..feats.len() / 2], 0),
            };
            let want = run(&mut one, &brain, ad, input, stride, &cs, rows as u32, &prev);
            for th in &mut many {
                let got = run(th, &brain, ad, input, stride, &cs, rows as u32, &prev);
                assert_eq!(
                    got,
                    want,
                    "rows {rows} case {case} threads {}",
                    th.threads()
                );
                compared += 1;
            }
        }
        raw.clear();
    }
    assert_eq!(compared, sizes.len() * 4 * 5);

    // Call-level errors come back the same from a threaded thinker.
    let cs = cands(1000, a, &mut rng);
    let raw = vec![1.0f32; 1000 * f];
    let prev = vec![Decision::default(); 1000];
    for (stride, rows, n_cands) in [(f + 1, 1000u32, 1000usize), (f, 6000, 1000), (f, 1000, 999)] {
        let want = run(
            &mut one,
            &brain,
            Some(&adapter),
            &raw,
            stride,
            &cs[..n_cands],
            rows,
            &prev[..n_cands],
        );
        assert!(
            want.result.contains("Err") || !want.result.contains("rows_processed"),
            "{want:?}"
        );
        for th in &mut many {
            let got = run(
                th,
                &brain,
                Some(&adapter),
                &raw,
                stride,
                &cs[..n_cands],
                rows,
                &prev[..n_cands],
            );
            assert_eq!(got.result, want.result);
        }
    }

    // A brain of another shape is refused the same way.
    let (bt2, _) = role(10, 3);
    let other = Brain::from_text(&bt2).unwrap();
    let want = run(
        &mut one,
        &other,
        None,
        &feats_of(1000, 10),
        0,
        &cs,
        1000,
        &prev,
    );
    for th in &mut many {
        let got = run(th, &other, None, &feats_of(1000, 10), 0, &cs, 1000, &prev);
        assert_eq!(got.result, want.result);
    }
}

fn feats_of(rows: usize, nf: usize) -> Vec<f32> {
    (0..rows * nf).map(|i| (i % 13) as f32 * 0.1).collect()
}

#[test]
fn a_threaded_thinker_starts_its_threads_once_and_stops_them_on_drop() {
    let (bt, _) = role(8, 4);
    let brain = Brain::from_text(&bt).unwrap();
    for _ in 0..20 {
        let mut th = CpuThinker::with_threads(&brain, 2048, 16, 4).unwrap();
        let mut rng = Lcg(1);
        let cs = cands(2048, 4, &mut rng);
        let feats = feats_of(2048, 8);
        let mut dec = vec![Decision::default(); 2048];
        for v in 0..5 {
            th.think_batch(&brain, v, None, &feats, 0, &cs, &mut dec, 2048)
                .unwrap();
        }
        // Dropped here: the worker threads are joined, nothing leaks or hangs.
    }
}

#[test]
fn every_batch_size_fits_the_worker_workspaces() {
    // Small max_batch with many threads: chunks are sized from the batch,
    // never past what each worker was given at creation.
    let (bt, _) = role(6, 4);
    let brain = Brain::from_text(&bt).unwrap();
    let mut rng = Lcg(9);
    for (max, threads) in [
        (767u32, 4u32),
        (1300, 8),
        (2 * MIN_ROWS_PER_THREAD, 3),
        (4096, 16),
    ] {
        let mut one = CpuThinker::new(&brain, max, 64).unwrap();
        let mut th = CpuThinker::with_threads(&brain, max, 64, threads).unwrap();
        let cs = cands(max as usize, 4, &mut rng);
        let feats = feats_of(max as usize, 6);
        let prev = vec![Decision::default(); max as usize];
        let mut rows = 1usize;
        while rows <= max as usize {
            let want = run(
                &mut one,
                &brain,
                None,
                &feats,
                0,
                &cs[..rows],
                rows as u32,
                &prev[..rows],
            );
            assert!(want.result.starts_with("ThinkReport"), "{want:?}");
            let got = run(
                &mut th,
                &brain,
                None,
                &feats,
                0,
                &cs[..rows],
                rows as u32,
                &prev[..rows],
            );
            assert_eq!(got, want, "max {max} threads {threads} rows {rows}");
            rows += 1 + rows / 7;
        }
    }
}

#[test]
fn a_smaller_batch_after_a_bigger_one_reports_only_its_own_rows() {
    // Review finding: a worker idle this call still added its non-finite
    // count from the call before ("rows 512: 0 vs 1024").
    // Weight +1 / -1 on every feature: huge features overflow the scores.
    let mut bt = String::from(
        "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.2\nswitch_cost = 0.0\nsafe_action = a0\nsurvive_action = a1\n\
         features = f0, f1, f2, f3\n\n",
    );
    for a in 0..3 {
        bt.push_str(&format!("action a{a}\n"));
        for f in 0..4 {
            bt.push_str(&format!(
                "  feature f{f} {}\n",
                if a % 2 == 0 { 1.0 } else { -1.0 }
            ));
        }
    }
    let brain = Brain::from_text(&bt).unwrap();
    let mut one = CpuThinker::new(&brain, 2048, 8).unwrap();
    let mut th = CpuThinker::with_threads(&brain, 2048, 8, 4).unwrap();
    let mut rng = Lcg(77);
    let cs = cands(2048, 3, &mut rng);
    let prev = vec![Decision::default(); 2048];
    let huge = vec![3.0e38f32; 2048 * 4];
    let calm = feats_of(2048, 4);
    let mut rows = 2048usize;
    let mut overflow = true;
    while rows >= 1 {
        let input: &[f32] = if overflow { &huge } else { &calm };
        let want = run(
            &mut one,
            &brain,
            None,
            input,
            0,
            &cs[..rows],
            rows as u32,
            &prev[..rows],
        );
        let got = run(
            &mut th,
            &brain,
            None,
            input,
            0,
            &cs[..rows],
            rows as u32,
            &prev[..rows],
        );
        assert_eq!(got, want, "rows {rows} overflow {overflow}");
        if overflow {
            assert!(
                want.nonfinite > 0,
                "the overflow call must produce non-finite rows"
            );
        }
        overflow = !overflow;
        rows = rows * 2 / 3;
    }
    // A thinker too small to ever split starts no thread.
    let small = CpuThinker::with_threads(&brain, 2 * MIN_ROWS_PER_THREAD - 1, 8, 8).unwrap();
    assert_eq!(small.threads(), 1);
}

#[test]
fn mixed_styles_are_bit_identical_on_threads() {
    let (bt, at) = role(12, 6);
    // Three styles; the second and third override a few weights.
    let bt = bt.replace(
        "target_features = d0, d1, d2, d3\n",
        "target_features = d0, d1, d2, d3\nstyles = s0, s1, s2\ninterrupt_style = s2\n",
    ) + "\nstyle s1\n  act0 feature f1 0.9\n  act3 bias -0.4\n  act2 target d1 0.7\n\nstyle s2\n  act1 feature f5 -0.9\n  act4 bias 0.6\n";
    let brain = Brain::from_text(&bt).unwrap();
    assert_eq!(brain.style_count(), 3);
    let adapter = ObservationAdapter::from_text(&at, &brain).unwrap();
    let f = adapter.num_fields() as usize;
    let mut rng = Lcg(31);
    let rows = 3000usize;
    let mut cs = cands(rows, 6, &mut rng);
    for c in cs.iter_mut() {
        // Mostly valid styles, now and then one the brain lacks.
        c.style_id = rng.next() % 4;
    }
    let raw: Vec<f32> = (0..rows * f)
        .map(|_| (rng.next() % 50) as f32 * 2.0)
        .collect();
    let prev = vec![Decision::default(); rows];
    let mut one = CpuThinker::new(&brain, rows as u32, 500).unwrap();
    let mut many = CpuThinker::with_threads(&brain, rows as u32, 500, 4).unwrap();
    let want = run(
        &mut one,
        &brain,
        Some(&adapter),
        &raw,
        f,
        &cs,
        rows as u32,
        &prev,
    );
    let got = run(
        &mut many,
        &brain,
        Some(&adapter),
        &raw,
        f,
        &cs,
        rows as u32,
        &prev,
    );
    assert_eq!(got, want);
    assert!(
        want.result.contains("rows_failed: ") && !want.result.contains("rows_failed: 0,"),
        "{}",
        want.result
    );
}
