//! Step 9, the measurement: one command that prints what this machine's CPU
//! thinker and GPU profile do, as a Markdown report with the machine named.
//! Only numbers from the run are printed; nothing is estimated.
//!
//! `cargo run --release -p ekit-core --example measure [-- --rows 65536]`
//!
//! What it times:
//! * CPU thinker (`think_batch`): ns per NPC decision on the sample role and
//!   a larger generated role, at several batch sizes, on 1 thread and on one
//!   thread per core (`CpuThinker::with_threads(.., 0)`).
//! * GPU warmup (`GpuEngine::warmup`): the first-dispatch hitch each kernel
//!   pays before play, so a game knows what the load screen absorbs.
//! * The measured CPU/GPU cutoff (`GpuEngine::measure_cutoff`): the batch
//!   size from which the GPU thinker (the layers on the GPU, the CPU's own
//!   decision on its logits: the same three ids) beats the CPU thinker on
//!   this machine, or "never".
//!
//! This is the GPU profile on its own. The build order's step 9 also asks
//! for the same measurement beside a real-time game with a real crowd; that
//! needs the game, so it is a run the owner does, pasting this report.

use std::time::Instant;

use ekit_core::gpu::{ContextOptions, EngineOptions, GpuEngine, RingConfig};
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

fn cands(rows: usize, a: usize) -> Vec<NpcCandidates> {
    (0..rows)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                target_mask: 0xff,
                waypoint_mask: 0xff,
                last_verb_id: (r % a) as u32,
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
            c
        })
        .collect()
}

/// Median ns per row of `think_batch` over `rows` rows on `threads` threads.
fn cpu_ns_per_row(
    brain: &Brain,
    adapter: &ObservationAdapter,
    rows: usize,
    threads: u32,
) -> (f64, u32) {
    let f = adapter.num_fields() as usize;
    let a = brain.action_count() as usize;
    let raw: Vec<f32> = (0..rows * f).map(|i| (i * 37 % 101) as f32).collect();
    let cs = cands(rows, a);
    let mut th = CpuThinker::with_threads(brain, rows as u32, 0, threads).unwrap();
    let mut dec = vec![Decision::default(); rows];
    let mut run = |v: u64| {
        let t = Instant::now();
        th.think_batch(brain, v, Some(adapter), &raw, f, &cs, &mut dec, rows as u32)
            .unwrap();
        t.elapsed().as_nanos() as f64
    };
    for v in 0..3 {
        run(v);
    }
    let iters = (4_000_000 / rows).clamp(5, 200);
    let mut t: Vec<f64> = (0..iters).map(|i| run(i as u64)).collect();
    t.sort_by(|x, y| x.partial_cmp(y).unwrap());
    (t[t.len() / 2] / rows as f64, th.threads())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let max_rows: usize = args
        .windows(2)
        .find(|w| w[0] == "--rows")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(65_536);
    let build = if cfg!(debug_assertions) {
        "debug (numbers are not representative; build with --release)"
    } else {
        "release"
    };
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!("# Ekit measurement");
    println!();
    println!(
        "- OS: {} {}  \n- CPU cores available: {}  \n- build: {}  \n- commit: {}",
        std::env::consts::OS,
        std::env::consts::ARCH,
        cores,
        build,
        option_env!("EKT_COMMIT").unwrap_or("(set EKT_COMMIT to record it)")
    );
    println!();

    let sample = Brain::from_text(include_str!("../../../examples/sample_role.brain")).unwrap();
    let sample_ad = ObservationAdapter::from_text(
        include_str!("../../../examples/sample_role.adapter"),
        &sample,
    )
    .unwrap();
    let (bt, at) = role(32, 16);
    let big = Brain::from_text(&bt).unwrap();
    let big_ad = ObservationAdapter::from_text(&at, &big).unwrap();

    println!("## CPU thinker: ns per NPC decision (median call)");
    println!();
    println!("| role | rows | 1 thread | {cores} threads (one per core) |");
    println!("|---|---:|---:|---:|");
    let mut rows = 64usize;
    while rows <= max_rows {
        for (name, b, ad) in [
            ("sample role 5f x 4a", &sample, &sample_ad),
            ("role 32f x 16a", &big, &big_ad),
        ] {
            let (one, _) = cpu_ns_per_row(b, ad, rows, 1);
            let (many, n) = cpu_ns_per_row(b, ad, rows, 0);
            println!(
                "| {name} | {rows} | {one:.0} ns | {many:.0} ns ({n} threads, {:.2}x) |",
                one / many
            );
        }
        rows *= 8;
    }
    println!();

    let opts = ContextOptions {
        timestamp_queries: true,
        ..ContextOptions::default()
    };
    let eng = GpuEngine::new_headless_with(
        &opts,
        RingConfig::default(),
        EngineOptions {
            gpu_timing: true,
            ..EngineOptions::default()
        },
    );
    let mut eng = match eng {
        Ok(e) => e,
        Err(e) => {
            println!("## GPU profile\n\nno GPU adapter: {e}\n");
            return;
        }
    };
    let info = eng.context().adapter_info().clone();
    println!("## GPU profile");
    println!();
    println!(
        "- adapter: {} ({:?}, {:?}, driver {} {})",
        info.name, info.backend, info.device_type, info.driver, info.driver_info
    );
    println!();
    match eng.warmup() {
        Ok(w) => {
            println!(
                "### Warmup (load time): {} dispatches in {:.1} ms",
                w.dispatches,
                w.wall_ns as f64 / 1e6
            );
            println!();
            println!("| graph | first run | second run |");
            println!("|---|---:|---:|");
            let names = [
                "add",
                "mul",
                "matmul naive",
                "matmul tiled",
                "relu",
                "row sum",
                "softmax",
            ];
            for (i, n) in names.iter().enumerate() {
                println!(
                    "| {n} | {:.3} ms | {:.3} ms |",
                    w.first_run_ns[i] as f64 / 1e6,
                    w.second_run_ns[i] as f64 / 1e6
                );
            }
            println!();
        }
        Err(e) => println!("warmup failed: {e}\n"),
    }
    for (name, b) in [("sample role 5f x 4a", &sample), ("role 32f x 16a", &big)] {
        let mut th = CpuThinker::new(b, 1 << 16, 0).unwrap();
        match eng.measure_cutoff(b, &mut th, max_rows.min(1 << 16) as u32, 5) {
            Ok(c) => {
                println!(
                    "### Cutoff, {name}: GPU from {} rows (ring fits {} rows; median of {} runs)",
                    if c.cutoff_rows == u32::MAX {
                        "never".to_owned()
                    } else {
                        c.cutoff_rows.to_string()
                    },
                    c.gpu_max_batch,
                    c.runs
                );
                println!();
                println!("| rows | CPU think_batch | GPU thinker (same three ids) | GPU/CPU |");
                println!("|---:|---:|---:|---:|");
                for i in 0..c.sizes_measured as usize {
                    println!(
                        "| {} | {:.3} ms | {:.3} ms | {:.2}x |",
                        c.rows[i],
                        c.cpu_ns[i] as f64 / 1e6,
                        c.gpu_ns[i] as f64 / 1e6,
                        c.gpu_ns[i] as f64 / c.cpu_ns[i].max(1) as f64
                    );
                }
                println!();
            }
            Err(e) => println!("cutoff measurement failed for {name}: {e}\n"),
        }
    }
    println!(
        "Measured on the machine above only. A number for another machine comes from running this there."
    );
}
