//! What one row costs at its worst, for sizing a frame's slice
//! (docs/integration.md, "Bounding a frame"): a game that decides
//! `rows_per_frame` NPCs a frame through `think_range` spends about
//! `rows_per_frame * ns per row` of the slowest slice it measured here.
//!
//! For each shape of call it decides a batch slice by slice (256 rows, as a
//! frame would) many times and prints, per row, the median slice and the
//! slowest slice seen. The slowest slice is what a budget has to cover: it
//! includes whatever the machine did to that slice (a cache miss on cold
//! rows, an interrupt), which an average hides. It is an observation, not a
//! bound: run it on the hardware you ship on, with your brain.
//!
//! `cargo run --release -p ekit-core --example frame_cost`
//!
//! Prints a Markdown table (MEASUREMENTS.md section 1.5). `EKT_COST_PASSES`
//! sets how many times each batch is decided (default 60).

use std::time::Instant;

use ekit_core::{
    Brain, Candidate, CandidateRun, CpuThinker, Decision, NpcCandidates, ObservationAdapter,
    ThinkArgs, ThinkOut, Why, MAX_TARGET_FEATURES, NO_ID,
};

#[path = "../tests/common/generated_role.rs"]
mod generated_role;
use generated_role::role;

/// Rows a frame decides at a time here.
const SLICE: usize = 256;
/// Rows in the population the slices walk.
const ROWS: usize = 16 * SLICE;

/// What a shape adds to a plain call.
#[derive(Clone, Copy, PartialEq)]
enum Extra {
    None,
    /// A why snapshot per row.
    Why,
    /// Candidate scoring: this many candidates per row.
    Candidates(usize),
}

/// `ROWS` rows with `targets` target slots, every verb of the brain legal
/// (at most 64) and `trace_every` (0 = no traces).
fn rows(brain: &Brain, targets: usize, trace_every: u32) -> Vec<NpcCandidates> {
    let a = brain.action_count() as usize;
    (0..ROWS)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                trace_sample: u32::from(trace_every != 0 && (r as u32).is_multiple_of(trace_every)),
                target_mask: if targets >= 32 {
                    u32::MAX
                } else {
                    (1u32 << targets) - 1
                },
                waypoint_mask: 0xff,
                ..NpcCandidates::default()
            };
            for t in 0..targets {
                c.target_ids[t] = 100 + t as u32;
                c.target_scores[t] = (t as f32) * 0.1;
                for k in 0..MAX_TARGET_FEATURES {
                    c.target_features[t * MAX_TARGET_FEATURES + k] = ((t + k + r) % 5) as f32;
                }
            }
            for w in 0..8 {
                c.waypoint_ids[w] = 200 + w as u32;
                c.waypoint_costs[w] = ((w * 3 + r) % 7) as f32;
            }
            let legal = a.min(64);
            c.legal_count = legal as u32;
            for (v, slot) in c.legal_verbs[..legal].iter_mut().enumerate() {
                *slot = v as u32;
            }
            c.last_verb_id = (r % a) as u32;
            c
        })
        .collect()
}

/// Decide the batch slice by slice `passes` times; (median, slowest) ns
/// per row over the slices.
fn cost(
    brain: &Brain,
    adapter: &ObservationAdapter,
    npcs: &[NpcCandidates],
    extra: Extra,
    passes: usize,
) -> (f64, f64) {
    let f = adapter.num_fields() as usize;
    let raw: Vec<f32> = (0..ROWS * f).map(|i| (i * 37 % 101) as f32).collect();
    let (runs, list): (Vec<CandidateRun>, Vec<Candidate>) = match extra {
        Extra::Candidates(per_row) => {
            let list = (0..ROWS * per_row)
                .map(|i| Candidate {
                    id: i as u32,
                    action_id: NO_ID,
                    score: (i % 7) as f32 * 0.1,
                    features: [(i % 5) as f32, (i % 3) as f32, 0.0, 0.0],
                    token_slot_id: 0,
                })
                .collect();
            let runs = (0..ROWS)
                .map(|r| CandidateRun {
                    first: (r * per_row) as u32,
                    count: per_row as u32,
                })
                .collect();
            (runs, list)
        }
        _ => (Vec::new(), Vec::new()),
    };
    let mut th = CpuThinker::new(brain, SLICE as u32, SLICE as u32).unwrap();
    let mut dec = vec![Decision::default(); ROWS];
    let mut why = vec![Why::default(); SLICE];
    let mut chosen = vec![0u32; SLICE];
    let mut slices = Vec::with_capacity(passes * (ROWS / SLICE));
    // The first two passes warm the caches and are not counted.
    for pass in 0..passes + 2 {
        for (k, d) in dec.chunks_mut(SLICE).enumerate() {
            let mut args = ThinkArgs::new(npcs, raw.as_slice())
                .adapter(adapter, f)
                .state_version(pass as u64);
            let mut out = ThinkOut::new(d);
            match extra {
                Extra::None => {}
                Extra::Why => out = out.why(&mut why),
                Extra::Candidates(_) => {
                    args = args.candidates(&runs, &list);
                    out = out.candidate(&mut chosen);
                }
            }
            let t0 = Instant::now();
            th.think_range(brain, args, out, (k * SLICE) as u32, SLICE as u32)
                .unwrap();
            let ns = t0.elapsed().as_nanos() as f64 / SLICE as f64;
            if pass >= 2 {
                slices.push(ns);
            }
        }
    }
    slices.sort_by(|a, b| a.total_cmp(b));
    (slices[slices.len() / 2], slices[slices.len() - 1])
}

fn main() {
    let passes: usize = std::env::var("EKT_COST_PASSES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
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
        "frame_cost ({} build): {ROWS} rows decided in slices of {SLICE} through think_range, \
         1 thread, {passes} passes ({} slices per shape)\n",
        if cfg!(debug_assertions) {
            "DEBUG"
        } else {
            "release"
        },
        passes * (ROWS / SLICE)
    );
    println!("| shape | median ns per row | slowest slice, ns per row |");
    println!("|---|---:|---:|");
    let shapes: [(&str, &Brain, &ObservationAdapter, usize, u32, Extra); 7] = [
        (
            "sample role 5f x 4a, 2 targets",
            &sample,
            &sample_ad,
            2,
            0,
            Extra::None,
        ),
        (
            "sample role, 32 targets, every row traced",
            &sample,
            &sample_ad,
            32,
            1,
            Extra::None,
        ),
        (
            "sample role, 2 targets, why snapshot",
            &sample,
            &sample_ad,
            2,
            0,
            Extra::Why,
        ),
        (
            "sample role, 64 candidates per row",
            &sample,
            &sample_ad,
            0,
            0,
            Extra::Candidates(64),
        ),
        (
            "role 32f x 16a, 8 targets",
            &big,
            &big_ad,
            8,
            0,
            Extra::None,
        ),
        (
            "role 32f x 16a, 32 targets, every row traced",
            &big,
            &big_ad,
            32,
            1,
            Extra::None,
        ),
        (
            "role 32f x 16a, 32 targets, why snapshot",
            &big,
            &big_ad,
            32,
            0,
            Extra::Why,
        ),
    ];
    for (label, brain, adapter, targets, trace_every, extra) in shapes {
        let npcs = rows(brain, targets, trace_every);
        let (median, worst) = cost(brain, adapter, &npcs, extra, passes);
        println!("| {label} | {median:.0} | {worst:.0} |");
    }
}
