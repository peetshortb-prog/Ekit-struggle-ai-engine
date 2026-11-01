//! Heap allocations made by `GpuEngine::tick`, measured with a counting
//! global allocator (own test binary, so the allocator is process-wide and
//! only this test runs in it).
//!
//! The engine's own tick code allocates nothing; wgpu allocates internally
//! when it encodes and submits a command buffer, registers a map callback and
//! hands out a mapped range. The dispatch-cap watchdog adds no allocations:
//! harvest-only ticks with overruns allocate no more than without.
//! This test reports those numbers and checks that ticking does not grow the
//! heap: live bytes after many jobs return to the same level.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Duration;

use zephyr_ai_core::gpu::{
    ContextOptions, EngineOptions, GpuContext, GpuEngine, PlanOptions, RingConfig, SliceOptions,
};
use zephyr_ai_core::{CoreError, Graph, Shape};

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicI64 = AtomicI64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        LIVE.fetch_add(l.size() as i64, Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        LIVE.fetch_add(l.size() as i64, Ordering::Relaxed);
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as i64, Ordering::Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        LIVE.fetch_add(new as i64 - l.size() as i64, Ordering::Relaxed);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn data(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

/// Allocation counts per tick go into fixed histograms (the last bucket
/// means "at least HIST - 1"), so recording a sample never allocates, however
/// many ticks a slow adapter needs.
const HIST: usize = 512;

fn record(h: &mut [u64; HIST], allocs: u64) {
    h[(allocs as usize).min(HIST - 1)] += 1;
}

/// (samples, p50, max) of a histogram.
fn summary(h: &[u64; HIST]) -> (u64, usize, usize) {
    let n: u64 = h.iter().sum();
    let mut acc = 0;
    let mut p50 = 0;
    for (i, &c) in h.iter().enumerate() {
        acc += c;
        if acc * 2 >= n && c > 0 {
            p50 = i;
            break;
        }
    }
    let max = h.iter().rposition(|&c| c > 0).unwrap_or(0);
    (n, p50, max)
}

#[test]
fn tick_heap_allocations() {
    let ctx = match GpuContext::new_headless(&ContextOptions {
        timestamp_queries: true,
        ..ContextOptions::default()
    }) {
        Ok(c) => c,
        Err(CoreError::NoAdapter(msg)) => {
            if std::env::var("ZAI_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("ZAI_REQUIRE_GPU=1 but no adapter: {msg}");
            }
            eprintln!("SKIP: no GPU adapter ({msg})");
            return;
        }
        Err(e) => panic!("GPU context init failed: {e}"),
    };
    let (m, k, n) = (256u32, 128u32, 192u32);
    let mut g = Graph::new();
    let a = g.input(Shape::matrix(m, k).unwrap()).unwrap();
    let b = g.input(Shape::matrix(k, n).unwrap()).unwrap();
    let bias = g.input(Shape::new(&[n]).unwrap()).unwrap();
    let c = g.input(Shape::matrix(m, n).unwrap()).unwrap();
    let h = g.matmul_bias_relu(a, b, bias).unwrap();
    let o = g.add(h, c).unwrap();
    g.mark_output(o).unwrap();
    let mut eng = GpuEngine::new_with(
        ctx,
        RingConfig {
            frames_in_flight: 2,
            arena_bytes: 1 << 21,
            upload_bytes: 1 << 20,
            readback_bytes: 1 << 20,
            max_dispatches: 512,
        },
        EngineOptions {
            gpu_timing: true,
            ..EngineOptions::default()
        },
    )
    .unwrap();
    let plan = eng
        .prepare_sliced(
            &g,
            PlanOptions::default(),
            SliceOptions {
                max_elementwise_elems: 4096,
                max_matmul_macs: 1 << 16,
            },
        )
        .unwrap();
    assert_eq!(plan.fused_ops(), 1);
    let (xa, xb, xbias, xc) = (
        data((m * k) as usize, 1),
        data((k * n) as usize, 2),
        data(n as usize, 4),
        data((m * n) as usize, 3),
    );
    let inputs: [&[f32]; 4] = [&xa, &xb, &xbias, &xc];
    let mut out = vec![0.0f32; (m * n) as usize];
    let mut submit_allocs = [0u64; HIST];
    let mut wait_allocs = [0u64; HIST];
    let mut harvest_allocs = [0u64; HIST];
    let mut live_after = Vec::with_capacity(16);
    let jobs = 12;
    for job in 0..jobs {
        let t = eng.submit_budgeted(&plan, &inputs).unwrap();
        loop {
            let a0 = ALLOCS.load(Ordering::Relaxed);
            let r = eng.tick(Duration::from_micros(500)).unwrap();
            let d = ALLOCS.load(Ordering::Relaxed) - a0;
            if job > 0 {
                if r.dispatches > 0 {
                    record(&mut submit_allocs, d);
                } else {
                    record(&mut wait_allocs, d);
                }
            }
            if eng.poll_async(t).unwrap() {
                break;
            }
        }
        // The map already completed: this tick only collects the last slice
        // (timestamps, cost model, watchdog) and finds nothing to submit.
        let a0 = ALLOCS.load(Ordering::Relaxed);
        eng.tick(Duration::ZERO).unwrap();
        let d = ALLOCS.load(Ordering::Relaxed) - a0;
        if job > 0 {
            record(&mut harvest_allocs, d);
        }
        eng.read_async(&plan, t, &mut [&mut out]).unwrap();
        eng.tick(Duration::ZERO).unwrap();
        live_after.push(LIVE.load(Ordering::Relaxed));
    }
    // Watchdog firing: a plan prepared under a cost seed 1000x too fast has
    // one matmul dispatch far over its 5 us cap, so every job overruns.
    let mut wrong = eng.tick_cost_model();
    wrong.add_ns_per_elem = 1e-6;
    wrong.mul_ns_per_elem = 1e-6;
    wrong.matmul_naive_ns_per_mac = 1e-6;
    wrong.matmul_tiled_ns_per_mac = 1e-6;
    wrong.conservative_ns_per_unit = [1e-6; zephyr_ai_core::gpu::TICK_KERNELS];
    wrong.dispatch_overhead_ns = 0.0;
    eng.set_tick_cost_model(wrong).unwrap();
    let bad = eng
        .prepare_capped(&g, PlanOptions::default(), None, Duration::from_micros(5))
        .unwrap();
    let overruns0 = eng.cap_overruns();
    let mut watch_harvest_allocs = [0u64; HIST];
    for _ in 0..4 {
        let t = eng.submit_budgeted(&bad, &inputs).unwrap();
        while !eng.poll_async(t).unwrap() {
            eng.tick(Duration::from_micros(500)).unwrap();
        }
        let a0 = ALLOCS.load(Ordering::Relaxed);
        eng.tick(Duration::ZERO).unwrap();
        record(
            &mut watch_harvest_allocs,
            ALLOCS.load(Ordering::Relaxed) - a0,
        );
        eng.read_async(&bad, t, &mut [&mut out]).unwrap();
    }
    let overruns = eng.cap_overruns() - overruns0;
    // The cap queries are allocation-free too.
    let a0 = ALLOCS.load(Ordering::Relaxed);
    let within = eng.plan_within_cap(&bad);
    let est = eng.estimated_max_dispatch_ns(&bad);
    let _ = (
        eng.cap_overruns(),
        eng.worst_dispatch_ns(),
        eng.tick_cost_model(),
    );
    let query_allocs = ALLOCS.load(Ordering::Relaxed) - a0;

    let (sn, sp50, smax) = summary(&submit_allocs);
    let (wn, wp50, wmax) = summary(&wait_allocs);
    eprintln!(
        "tick allocs: submitting ticks n={sn} p50={sp50} max={smax}; waiting ticks n={wn} p50={wp50} max={wmax}"
    );
    eprintln!("tick allocs: live heap bytes after each job: {live_after:?}");
    let (hn, hp50, hmax) = summary(&harvest_allocs);
    let (wn2, wp502, wmax2) = summary(&watch_harvest_allocs);
    eprintln!(
        "tick allocs: harvest-only ticks (timestamps, cost model, watchdog): n={hn} p50={hp50} max={hmax}; with watchdog overruns: n={wn2} p50={wp502} max={wmax2}, overruns {overruns} (timing {}), plan_within_cap {within}, est {est:.0} ns; cap queries: {query_allocs}",
        eng.gpu_timing()
    );
    // wgpu sometimes allocates a few times to hand out the mapped
    // timestamp range; the engine's harvest and the watchdog add nothing,
    // overrun or not (a tick with an overrun and zero allocations shows the
    // watchdog path itself is allocation-free).
    let wmin2 = watch_harvest_allocs
        .iter()
        .position(|&c| c > 0)
        .unwrap_or(0);
    eprintln!("tick allocs: fewest allocations in a harvest tick with an overrun: {wmin2}");
    assert!(
        wmax2 <= hmax.max(wmax),
        "harvest tick with watchdog overrun allocated more than other harvest or waiting ticks"
    );
    assert_eq!(query_allocs, 0, "cap queries allocated");
    if eng.gpu_timing() {
        // Every job's matmul dispatch overruns; its add dispatch may too.
        assert!(
            overruns >= 4,
            "every job of the wrong-seed plan overruns: {overruns}"
        );
        assert!(!within);
    }
    // No growth: after warm-up, live heap after a job stays within 64 KiB
    // of where it was after job 2 (wgpu keeps small per-submission
    // bookkeeping that it trims on its own schedule).
    let base = live_after[2];
    for (i, &l) in live_after.iter().enumerate().skip(2) {
        assert!(
            (l - base).abs() <= 64 * 1024,
            "live heap after job {i}: {l} vs {base} after job 2"
        );
    }

    // The GPU thinker (the three ids on the GPU profile): its own code
    // allocates nothing per call; what remains is wgpu's per-submission
    // bookkeeping, the same as a `run` of any plan. Printed, and bounded by
    // what a plain run allocates.
    let brain =
        zephyr_ai_core::Brain::from_text(include_str!("../../../examples/sample_role.brain"))
            .unwrap();
    let rows = 512u32;
    let mut th = zephyr_ai_core::CpuThinker::new(&brain, rows, 0).unwrap();
    let mut gt = zephyr_ai_core::gpu::GpuThinker::new(&eng, &brain, rows).unwrap();
    let f = brain.feature_count() as usize;
    let feats: Vec<f32> = (0..rows as usize * f)
        .map(|i| (i % 11) as f32 * 0.1)
        .collect();
    let cands: Vec<zephyr_ai_core::NpcCandidates> = (0..rows)
        .map(|r| {
            let mut c = zephyr_ai_core::NpcCandidates {
                npc_id: r,
                interrupt: u32::from(r % 9 == 1),
                target_mask: 1,
                waypoint_mask: 1,
                legal_count: 4,
                ..zephyr_ai_core::NpcCandidates::default()
            };
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
            c
        })
        .collect();
    let mut dec = vec![zephyr_ai_core::Decision::default(); rows as usize];
    let plan_graph = brain.build_logits_graph(rows).unwrap();
    let plain = eng.prepare(&plan_graph).unwrap();
    let mut bound: [&[f32]; 16] = [&[]; 16];
    let n_in = brain
        .bind_logits_inputs(0, &feats, rows, &mut bound)
        .unwrap();
    let mut logits = vec![0.0f32; rows as usize * brain.action_count() as usize];
    let mut run_allocs = [0u64; HIST];
    let mut gpu_think_allocs = [0u64; HIST];
    for _ in 0..12 {
        let a0 = ALLOCS.load(Ordering::Relaxed);
        eng.run(&plain, &bound[..n_in], &mut [&mut logits]).unwrap();
        record(&mut run_allocs, ALLOCS.load(Ordering::Relaxed) - a0);
        let a0 = ALLOCS.load(Ordering::Relaxed);
        gt.think_batch(
            &mut eng, &brain, &mut th, 1, None, &feats, 0, &cands, &mut dec, rows,
        )
        .unwrap();
        record(&mut gpu_think_allocs, ALLOCS.load(Ordering::Relaxed) - a0);
    }
    let (_, rp50, rmax) = summary(&run_allocs);
    let (_, gp50, gmax) = summary(&gpu_think_allocs);
    eprintln!(
        "tick allocs: plain GPU run p50={rp50} max={rmax}; GpuThinker::think_batch (2 passes) p50={gp50} max={gmax}"
    );
    assert!(
        gmax <= 2 * rmax.max(1),
        "the GPU thinker allocates beyond its two plain runs: {gmax} vs {rmax}"
    );
}
