//! CPU thinker throughput: ns per NPC row for `think_batch`, on the sample
//! role and on a larger generated role, at a few batch sizes. This is the
//! number step 7 compares against the game's own AI and against one
//! decision at a time. Build with `--release`; a debug build is ~10x slower.
//!
//! `cargo run --release -p ekit-core --example think_bench`
//!
//! The last block repeats the larger batches on 1, 2, 4 and one-per-core
//! threads; the speed-up is only as good as the cores the machine gives.

use std::time::Instant;

use ekit_core::{
    Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter, MAX_TARGET_FEATURES,
};

/// A readable utility brain with `f` features, `a` actions and 4 target features.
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

fn bench(
    label: &str,
    brain: &Brain,
    adapter: &ObservationAdapter,
    rows: usize,
    trace_every: u32,
    threads: u32,
) {
    let f = adapter.num_fields() as usize;
    let a = brain.action_count() as usize;
    let raw: Vec<f32> = (0..rows * f).map(|i| (i * 37 % 101) as f32).collect();
    let cands: Vec<NpcCandidates> = (0..rows)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                trace_sample: u32::from(trace_every != 0 && (r as u32).is_multiple_of(trace_every)),
                target_mask: 0xff,
                waypoint_mask: 0xff,
                ..NpcCandidates::default()
            };
            for t in 0..8 {
                c.target_ids[t] = 100 + t as u32;
                c.target_scores[t] = (t as f32) * 0.1;
                c.waypoint_ids[t] = 200 + t as u32;
                c.waypoint_costs[t] = ((t * 3 + r) % 7) as f32;
                for k in 0..MAX_TARGET_FEATURES {
                    c.target_features[t * MAX_TARGET_FEATURES + k] = ((t + k + r) % 5) as f32;
                }
            }
            let lc = a.min(16);
            c.legal_count = lc as u32;
            for (v, slot) in c.legal_verbs[..lc].iter_mut().enumerate() {
                *slot = v as u32;
            }
            c.last_verb_id = (r % a) as u32;
            c
        })
        .collect();
    let mut th = CpuThinker::with_threads(brain, rows as u32, rows as u32, threads).unwrap();
    let mut dec = vec![Decision::default(); rows];
    // Warm up, then time.
    for _ in 0..3 {
        th.think_batch(
            brain,
            0,
            Some(adapter),
            &raw,
            f,
            &cands,
            &mut dec,
            rows as u32,
        )
        .unwrap();
    }
    // `EKT_BENCH_ITERS` fixes the iteration count (for a profiler run).
    let iters = std::env::var("EKT_BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or((2_000_000 / rows).clamp(5, 400));
    let t0 = Instant::now();
    for i in 0..iters {
        th.think_batch(
            brain,
            i as u64,
            Some(adapter),
            &raw,
            f,
            &cands,
            &mut dec,
            rows as u32,
        )
        .unwrap();
    }
    let ns_row = t0.elapsed().as_nanos() as f64 / (iters * rows) as f64;
    println!(
        "{label:<28} rows {rows:>6}  threads {:>2}  trace 1/{trace_every:<3}  {ns_row:7.1} ns/row  {:>8.0} rows/ms  (decision 0: verb {} score {:.3})",
        th.threads(),
        1e6 / ns_row,
        dec[0].action_id,
        dec[0].score
    );
}

fn main() {
    let sample = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let sample_ad = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &sample,
    )
    .unwrap();
    let (bt, at) = role(32, 16);
    let big = Brain::from_text(&bt).unwrap();
    let big_ad = ObservationAdapter::from_text(&at, &big).unwrap();
    println!(
        "think_bench ({} build)",
        if cfg!(debug_assertions) {
            "DEBUG"
        } else {
            "release"
        }
    );
    for rows in [64usize, 1024, 8192] {
        bench("sample role 5f x 4a", &sample, &sample_ad, rows, 0, 1);
        bench("sample role 5f x 4a", &sample, &sample_ad, rows, 16, 1);
        bench("role 32f x 16a, 4 target f", &big, &big_ad, rows, 0, 1);
        bench("role 32f x 16a, 4 target f", &big, &big_ad, rows, 16, 1);
    }
    // Worker threads (`CpuThinker::with_threads`; 0 = one per core). Below
    // 2 * MIN_ROWS_PER_THREAD rows a call stays on the caller's thread.
    for rows in [1024usize, 8192, 65536] {
        for threads in [1, 2, 4, 0] {
            bench("sample role 5f x 4a", &sample, &sample_ad, rows, 0, threads);
            bench(
                "role 32f x 16a, 4 target f",
                &big,
                &big_ad,
                rows,
                0,
                threads,
            );
        }
    }
}
