//! Step 9, the comparison the GPU tick exists for: one batch against one
//! script per NPC, same NPCs, same frame, same decision.
//!
//! `cargo run --release -p zephyr-ai-core --example crowd_vs_script [-- --rows 65536]`
//!
//! The "script" is what a studio has today: one object per NPC with its own
//! fields, one function call per NPC per frame that adapts its fields, scores
//! every legal verb against every nominated target, applies the supervisor
//! rules and picks. It does exactly the engine's arithmetic, per object, with
//! no batching, no threads and no GPU, so it is the floor of what a per-NPC
//! script costs: a real game script also walks its own data and branches on
//! game state, and costs more. The decisions must agree with the engine's;
//! the program checks that and stops if they do not.
//!
//! The engine side runs the same NPCs as one `think_budget` frame on the CPU
//! thinker (1 thread and one per core) and, when the machine has a GPU and a
//! measured cutoff below the crowd size, as one GPU pass of the brain graph.
//!
//! This is a stand-in for a game, and the report says so. The engine's rules
//! want the same comparison beside a real game; see the Bannerlord mod.

use std::time::Instant;

use zephyr_ai_core::gpu::{ContextOptions, EngineOptions, GpuEngine, RingConfig};
use zephyr_ai_core::{
    Brain, CpuThinker, CrowdCursor, Decision, NpcCandidates, ObservationAdapter,
    MAX_TARGET_FEATURES, NO_ID,
};

const BRAIN: &str = include_str!("../../../examples/sample_role.brain");
const ADAPTER: &str = include_str!("../../../examples/sample_role.adapter");

/// One NPC as a per-object script keeps it.
#[derive(Clone)]
struct Npc {
    fields: [f32; 5],
    cand: NpcCandidates,
    last: Decision,
}

/// A hand-written per-NPC script: adapt, score, supervise, pick. Written
/// plainly, the way a gameplay programmer writes it, from the brain file's
/// numbers.
fn script_decide(brain: &Brain, adapter: &ObservationAdapter, npc: &mut Npc, feats: &mut [f32]) {
    if adapter.adapt_row(&npc.fields, feats).is_err() {
        return; // bad row: keep the last decision
    }
    let a = brain.action_count() as usize;
    let w = brain.layer_weights(0).unwrap();
    let b = brain.layer_bias(0).unwrap();
    let tf = brain.target_feature_names().len();
    let c = &npc.cand;
    let lc = c.legal_count as usize;
    if lc == 0 {
        return;
    }
    // Score every legal verb against its best legal target.
    let mut best_v = NO_ID;
    let mut best_s = f32::NEG_INFINITY;
    let mut scores = [0.0f32; 16];
    let mut targets = [NO_ID; 16];
    for (slot, &v) in c.legal_verbs[..lc].iter().enumerate() {
        let v = v as usize;
        let mut u = b[v];
        for (k, &x) in feats.iter().enumerate() {
            u += w[k * a + v] * x;
        }
        if v as u32 != c.last_verb_id {
            u -= brain.switch_cost();
        }
        // Best target for this verb.
        let mut bt = NO_ID;
        let mut bts = f32::NEG_INFINITY;
        for t in 0..8 {
            if c.target_mask & (1 << t) == 0 {
                continue;
            }
            let mut term = c.target_scores[t];
            for k in 0..tf {
                term += brain.target_weight(v, k) * c.target_features[t * MAX_TARGET_FEATURES + k];
            }
            if term > bts {
                bts = term;
                bt = t as u32;
            }
        }
        if bt != NO_ID {
            u += bts;
        }
        scores[slot] = u;
        targets[slot] = bt;
        if u > best_s {
            best_s = u;
            best_v = slot as u32;
        }
    }
    // Supervisor: softmax confidence over the legal verbs, safe fallback, interrupt.
    let max = scores[..lc]
        .iter()
        .cloned()
        .fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = scores[..lc].iter().map(|s| (s - max).exp()).sum();
    let conf = (best_s - max).exp() / sum;
    let mut action = c.legal_verbs[best_v as usize];
    if c.interrupt != 0 {
        action = brain.survive_action_id();
    } else if conf < brain.confidence_threshold() {
        action = brain.safe_action_id();
    }
    let Some(slot) = c.legal_verbs[..lc].iter().position(|&x| x == action) else {
        return; // the forced verb is not legal: keep the last decision
    };
    // The chosen verb's own best target (a forced verb aims where it would have).
    let bt = targets[slot];
    npc.last = Decision {
        verb_id: slot as u32,
        action_id: action,
        target_id: if bt == NO_ID {
            NO_ID
        } else {
            c.target_ids[bt as usize]
        },
        waypoint_id: NO_ID,
        score: (scores[slot] - max).exp() / sum,
    };
}

fn make_npcs(n: usize) -> Vec<Npc> {
    (0..n)
        .map(|i| {
            let x = (i as u32).wrapping_mul(2654435761);
            let mut cand = NpcCandidates {
                npc_id: i as u32,
                interrupt: u32::from(x.is_multiple_of(23)),
                last_verb_id: x % 4,
                target_mask: 0b111,
                legal_count: 4,
                ..NpcCandidates::default()
            };
            cand.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
            for t in 0..3 {
                cand.target_ids[t] = 1000 + t as u32;
                cand.target_scores[t] = ((x >> (t * 3)) % 7) as f32 * 0.1;
                cand.target_features[t * MAX_TARGET_FEATURES] = ((x >> t) % 9) as f32;
                cand.target_features[t * MAX_TARGET_FEATURES + 1] = ((x >> (t + 4)) % 4) as f32;
            }
            Npc {
                fields: [
                    (x % 100) as f32,
                    ((x >> 7) % 30) as f32,
                    ((x >> 11) % 12) as f32,
                    ((x >> 15) % 5) as f32 * 0.5,
                    ((x >> 19) % 2) as f32,
                ],
                cand,
                last: Decision::default(),
            }
        })
        .collect()
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let max_rows: usize = args
        .windows(2)
        .find(|w| w[0] == "--rows")
        .and_then(|w| w[1].parse().ok())
        .unwrap_or(65_536);
    let brain = Brain::from_text(BRAIN).unwrap();
    let adapter = ObservationAdapter::from_text(ADAPTER, &brain).unwrap();
    let f = adapter.num_fields() as usize;
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!("## One batch vs one script per NPC (stand-in scene, sample role)");
    println!();
    println!(
        "Per frame, every NPC decides once. The script is the engine's own arithmetic per object (the floor of a script's cost). Build: {}.",
        if cfg!(debug_assertions) { "DEBUG, not representative" } else { "release" }
    );
    println!();
    println!("| NPCs | script per NPC | engine batch, 1 thread | engine batch, {cores} threads | GPU pass |");
    println!("|---:|---:|---:|---:|---:|");

    let gpu = GpuEngine::new_headless_with(
        &ContextOptions {
            timestamp_queries: true,
            ..ContextOptions::default()
        },
        RingConfig::default(),
        EngineOptions {
            gpu_timing: true,
            ..EngineOptions::default()
        },
    )
    .ok();
    let mut gpu = gpu;
    let mut n = 1024usize;
    while n <= max_rows {
        let mut npcs = make_npcs(n);
        let mut feats = vec![0.0f32; f];
        let frames = (2_000_000 / n).clamp(3, 50);
        // Script.
        let mut t_script = Vec::new();
        for _ in 0..frames {
            let t = Instant::now();
            for npc in npcs.iter_mut() {
                script_decide(&brain, &adapter, npc, &mut feats);
            }
            t_script.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let script_dec: Vec<(u32, u32)> = npcs
            .iter()
            .map(|p| (p.last.action_id, p.last.target_id))
            .collect();

        // Engine batch: the same NPCs as rows.
        let raw: Vec<f32> = npcs.iter().flat_map(|p| p.fields).collect();
        let cands: Vec<NpcCandidates> = npcs.iter().map(|p| p.cand).collect();
        let mut row_ms = Vec::new();
        for threads in [1u32, 0] {
            let mut th = CpuThinker::with_threads(&brain, n as u32, 0, threads).unwrap();
            let mut cur = CrowdCursor::new(n as u32).unwrap();
            cur.set_fixed_rows(n as u32);
            let mut dec = vec![Decision::default(); n];
            let mut ts = Vec::new();
            for _ in 0..frames {
                let t = Instant::now();
                th.think_budget(
                    &brain,
                    &mut cur,
                    0,
                    1,
                    Some(&adapter),
                    &raw,
                    f,
                    &cands,
                    &mut dec,
                )
                .unwrap();
                ts.push(t.elapsed().as_secs_f64() * 1e3);
            }
            if threads == 1 {
                // The batch must decide what the script decided.
                let mismatches = dec
                    .iter()
                    .zip(&script_dec)
                    .filter(|(d, s)| (d.action_id, d.target_id) != **s)
                    .count();
                assert_eq!(
                    mismatches, 0,
                    "the script and the engine disagree on {mismatches} of {n} NPCs"
                );
            }
            row_ms.push(median(&mut ts));
        }

        // GPU: one pass of the brain graph plus the action pick.
        let gpu_cell = match gpu.as_mut() {
            Some(eng) if n <= brain.max_batch(&eng.ring_config()) as usize => {
                let mut feats_all = vec![0.0f32; n * brain.feature_count() as usize];
                for (i, p) in npcs.iter().enumerate() {
                    let fc = brain.feature_count() as usize;
                    let _ = adapter.adapt_row(&p.fields, &mut feats_all[i * fc..(i + 1) * fc]);
                }
                let a = brain.action_count() as usize;
                let mask: Vec<f32> = cands
                    .iter()
                    .flat_map(|c| {
                        (0..a).map(move |v| {
                            f32::from(c.legal_verbs[..c.legal_count as usize].contains(&(v as u32)))
                        })
                    })
                    .collect();
                let graph = brain.build_graph(n as u32).unwrap();
                match eng.prepare(&graph) {
                    Ok(plan) => {
                        let mut bound: [&[f32]; 16] = [&[]; 16];
                        let k = brain
                            .bind_inputs(&feats_all, &mask, n as u32, &mut bound)
                            .unwrap();
                        let mut scores = vec![0.0f32; n * a];
                        let mut actions = vec![0u32; n];
                        let mut ts = Vec::new();
                        for _ in 0..frames.min(10) {
                            let t = Instant::now();
                            eng.run(&plan, &bound[..k], &mut [&mut scores]).unwrap();
                            brain
                                .select_actions(&mask, &mut scores, &mut actions, n as u32)
                                .unwrap();
                            ts.push(t.elapsed().as_secs_f64() * 1e3);
                        }
                        format!("{:.3} ms", median(&mut ts))
                    }
                    Err(e) => format!("n/a ({e})"),
                }
            }
            Some(_) => "n/a (ring)".to_owned(),
            None => "no GPU".to_owned(),
        };
        println!(
            "| {n} | {:.3} ms | {:.3} ms | {:.3} ms | {gpu_cell} |",
            median(&mut t_script),
            row_ms[0],
            row_ms[1]
        );
        n *= 4;
    }
    println!();
    println!("The GPU column is the brain graph alone (features and mask; no target terms, switch cost or goals), so it decides less than the CPU columns; compare it with them only above the measured cutoff.");
}
