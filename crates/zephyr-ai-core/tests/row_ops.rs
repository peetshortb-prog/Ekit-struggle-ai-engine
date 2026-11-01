//! ReLU, softmax and reductions on the GPU against the CPU reference.
//!
//! Skips (prints `SKIP` and passes) without an adapter unless
//! `ZAI_REQUIRE_GPU=1`. Tests share one `GpuContext` and serialize engine
//! creation (see `tests/gpu.rs` for why).
//!
//! Hard checks: results match the CPU reference (ReLU and max exactly, sums
//! and softmax within float tolerance), split / sliced / capped / budgeted
//! plans match too, `-inf` entries of a softmax row give exactly 0, no GPU
//! object is created after init, and plans under a cap are estimated under
//! it. NaN results and measured timings are printed as data only: WGSL lets
//! implementations assume finite values, so NaN propagation is backend-
//! defined.

use std::sync::{Mutex, OnceLock};
use std::time::Duration;

use zephyr_ai_core::gpu::{
    ContextOptions, EngineOptions, GpuContext, GpuEngine, GpuPlan, PlanOptions, RingConfig,
    SliceOptions,
};
use zephyr_ai_core::graph::CpuExecutor;
use zephyr_ai_core::{CoreError, Graph, Op, Shape};

static SHARED: OnceLock<Result<GpuContext, CoreError>> = OnceLock::new();
static LOCK: Mutex<()> = Mutex::new(());

fn ctx() -> Option<GpuContext> {
    let r = SHARED.get_or_init(|| {
        GpuContext::new_headless(&ContextOptions {
            timestamp_queries: true,
            ..ContextOptions::default()
        })
    });
    match r {
        Ok(c) => Some(c.clone()),
        Err(CoreError::NoAdapter(msg)) => {
            if std::env::var("ZAI_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("ZAI_REQUIRE_GPU=1 but no adapter: {msg}");
            }
            eprintln!("SKIP: no GPU adapter ({msg})");
            None
        }
        Err(e) => panic!("GPU context init failed: {e}"),
    }
}

fn engine(cfg: RingConfig, opts: EngineOptions) -> Option<GpuEngine> {
    let c = ctx()?;
    Some(GpuEngine::new_with(c, cfg, opts).expect("engine init"))
}

fn big_ring() -> RingConfig {
    RingConfig {
        frames_in_flight: 2,
        arena_bytes: 32 << 20,
        upload_bytes: 16 << 20,
        readback_bytes: 16 << 20,
        max_dispatches: 4096,
    }
}

/// Deterministic pseudo-random data in [-scale, scale).
fn data(n: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            ((x as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
        })
        .collect()
}

const OPS: [Op; 6] = [
    Op::Relu,
    Op::Softmax,
    Op::SumLast,
    Op::MaxLast,
    Op::SumAll,
    Op::MaxAll,
];

/// x -> every row op, each a graph output (in `OPS` order).
fn all_ops(dims: &[u32]) -> Graph {
    let mut g = Graph::new();
    let x = g.input(Shape::new(dims).unwrap()).unwrap();
    for op in OPS {
        let v = g.unary(op, x).unwrap();
        g.mark_output(v).unwrap();
    }
    g
}

fn out_bufs(g: &Graph) -> Vec<Vec<f32>> {
    g.outputs()
        .iter()
        .map(|&v| vec![0.0; g.value_shape(v).unwrap().numel()])
        .collect()
}

fn cpu(g: &Graph, x: &[f32]) -> Vec<Vec<f32>> {
    let mut outs = out_bufs(g);
    let mut refs: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
    CpuExecutor::new(g)
        .unwrap()
        .run(g, &[x], &mut refs)
        .unwrap();
    outs
}

fn gpu_run(eng: &mut GpuEngine, plan: &GpuPlan, x: &[f32]) -> Vec<Vec<f32>> {
    let mut outs = out_bufs(plan.graph());
    let mut refs: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
    eng.run(plan, &[x], &mut refs).unwrap();
    outs
}

fn gpu_budgeted(eng: &mut GpuEngine, plan: &GpuPlan, x: &[f32], budget: Duration) -> Vec<Vec<f32>> {
    let t = eng.submit_budgeted(plan, &[x]).unwrap();
    let mut ticks = 0u32;
    loop {
        eng.tick(budget).unwrap();
        ticks += 1;
        assert!(ticks < 1_000_000, "budgeted job not done");
        if eng.poll_async(t).unwrap() {
            break;
        }
    }
    let mut outs = out_bufs(plan.graph());
    let mut refs: Vec<&mut [f32]> = outs.iter_mut().map(|v| v.as_mut_slice()).collect();
    eng.read_async(plan, t, &mut refs).unwrap();
    outs
}

/// Compare one op's GPU output with the CPU reference. `abs_sum`: per
/// output element, the sum of |x| it reduces (bounds a sum's rounding).
fn check_op(op: Op, dims: &[u32], x: &[f32], gpu: &[f32], cpu: &[f32], what: &str) {
    assert_eq!(gpu.len(), cpu.len());
    let last = *dims.last().unwrap() as usize;
    match op {
        Op::Relu | Op::MaxLast | Op::MaxAll => {
            assert_eq!(gpu, cpu, "{what}: {op:?} must be exact");
        }
        Op::SumLast | Op::SumAll => {
            let group = if op == Op::SumAll { x.len() } else { last };
            for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
                let abs: f32 = x[i * group..(i + 1) * group].iter().map(|v| v.abs()).sum();
                let tol = 2e-6 * abs + 1e-6;
                assert!(
                    (g - c).abs() <= tol,
                    "{what}: {op:?}[{i}] gpu {g} cpu {c} tol {tol}"
                );
            }
        }
        Op::Softmax => {
            for (r, (gr, cr)) in gpu.chunks(last).zip(cpu.chunks(last)).enumerate() {
                for (j, (g, c)) in gr.iter().zip(cr).enumerate() {
                    let tol = 1e-4 * c.abs() + 1e-7;
                    assert!(
                        (g - c).abs() <= tol,
                        "{what}: softmax[{r},{j}] gpu {g} cpu {c}"
                    );
                }
                let s: f64 = gr.iter().map(|&v| f64::from(v)).sum();
                assert!(
                    (s - 1.0).abs() < 1e-3,
                    "{what}: softmax row {r} sums to {s}"
                );
            }
        }
        _ => unreachable!(),
    }
}

fn check_all(dims: &[u32], x: &[f32], gpu: &[Vec<f32>], cpu: &[Vec<f32>], what: &str) {
    for ((op, g), c) in OPS.iter().zip(gpu).zip(cpu) {
        check_op(*op, dims, x, g, c, what);
    }
}

/// Edge sizes: 1, below / at / above the 64-wide workgroup, multi-row
/// blocks, rank 3, long rows (two-stage full reductions), and inputs offset
/// by +1000 (overflows exp without the max subtraction).
#[test]
fn row_ops_match_cpu_on_edge_sizes() {
    let _l = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let Some(mut eng) = engine(big_ring(), EngineOptions::default()) else {
        return;
    };
    let shapes: &[&[u32]] = &[
        &[1],
        &[1, 1],
        &[3, 1],
        &[5, 63],
        &[7, 64],
        &[2, 65],
        &[4, 1000],
        &[1, 4097],
        &[33, 129],
        &[2, 3, 70],
        &[300, 513],
        &[1, 100_003],
        &[1, 1_000_000],
        &[4096, 3],
    ];
    let mut runs = 0;
    for (si, dims) in shapes.iter().enumerate() {
        let g = all_ops(dims);
        let plan = eng.prepare(&g).unwrap();
        let n: usize = dims.iter().map(|&d| d as usize).product();
        for (scale, offset) in [(1.0f32, 0.0f32), (10.0, 0.0), (1.0, 1000.0)] {
            let x: Vec<f32> = data(n, si as u32 + 7, scale)
                .into_iter()
                .map(|v| v + offset)
                .collect();
            let c = cpu(&g, &x);
            let gout = gpu_run(&mut eng, &plan, &x);
            check_all(dims, &x, &gout, &c, &format!("{dims:?} x{scale}+{offset}"));
            runs += 1;
        }
        eprintln!("{dims:?}: {} dispatches", plan.dispatch_count());
    }
    eprintln!("row ops: {runs} shape/data cases matched the CPU reference");
}

/// Rows longer than a binding window (column slices that accumulate), small
/// slice caps, a tight dispatch cap and budgeted ticking all match the CPU
/// reference; ReLU and max stay bit-identical to the unsplit plan.
#[test]
fn split_sliced_capped_and_budgeted_match() {
    let _l = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let Some(c0) = ctx() else { return };
    let align = c0.limits().min_storage_buffer_offset_alignment;
    let window = (16 * u64::from(align)).max(4096);
    let Some(mut small) = engine(
        big_ring(),
        EngineOptions {
            max_binding_bytes: Some(window),
            ..EngineOptions::default()
        },
    ) else {
        return;
    };
    let Some(mut eng) = engine(big_ring(), EngineOptions::default()) else {
        return;
    };
    let room = (window - u64::from(align)) / 4;
    eprintln!("small window: {window} bytes ({room} elements usable)");
    let shapes: &[&[u32]] = &[&[3, 5000], &[1, 70_001], &[257, 65], &[9, 2049], &[1, 1]];
    for (si, dims) in shapes.iter().enumerate() {
        let g = all_ops(dims);
        let n: usize = dims.iter().map(|&d| d as usize).product();
        let x = data(n, 100 + si as u32, 4.0);
        let c = cpu(&g, &x);
        let base_plan = eng.prepare(&g).unwrap();
        let base = gpu_run(&mut eng, &base_plan, &x);
        check_all(dims, &x, &base, &c, "unsplit");

        let split_plan = small.prepare(&g).unwrap();
        let split = gpu_run(&mut small, &split_plan, &x);
        check_all(dims, &x, &split, &c, "window-split");

        for max_elems in [256u32, 1000, 1 << 16] {
            let slice = SliceOptions {
                max_elementwise_elems: max_elems,
                ..SliceOptions::default()
            };
            let p = eng
                .prepare_sliced(&g, PlanOptions::default(), slice)
                .unwrap();
            let sliced = gpu_run(&mut eng, &p, &x);
            check_all(dims, &x, &sliced, &c, &format!("sliced {max_elems}"));
            let budgeted = gpu_budgeted(&mut eng, &p, &x, Duration::from_micros(300));
            check_all(dims, &x, &budgeted, &c, &format!("budgeted {max_elems}"));
            for (k, op) in OPS.iter().enumerate() {
                if matches!(op, Op::Relu | Op::MaxLast | Op::MaxAll) {
                    assert_eq!(sliced[k], base[k], "{op:?} sliced == unsplit");
                    assert_eq!(budgeted[k], base[k], "{op:?} budgeted == unsplit");
                }
            }
            eprintln!(
                "{dims:?} max_elems {max_elems}: {} dispatches (unsplit {}, window-split {})",
                p.dispatch_count(),
                base_plan.dispatch_count(),
                split_plan.dispatch_count()
            );
        }
        let capped = eng
            .prepare_capped(&g, PlanOptions::default(), None, Duration::from_micros(250))
            .unwrap();
        assert!(eng.plan_within_cap(&capped));
        assert!(eng.estimated_max_dispatch_ns(&capped) <= 250_000.0 * (1.0 + 1e-9));
        let out = gpu_run(&mut eng, &capped, &x);
        check_all(dims, &x, &out, &c, "capped 250us");
    }
    // A row op cannot go below one row of 64 columns per dispatch: a cap
    // that small is a clean error.
    let g = all_ops(&[4, 4096]);
    match eng.prepare_capped(&g, PlanOptions::default(), None, Duration::from_nanos(1)) {
        Err(CoreError::CapacityExceeded(_)) => {}
        other => panic!("expected CapacityExceeded, got {other:?}"),
    }
    // Too many dispatches for the ring: clean error, not a panic.
    let tiny = RingConfig {
        max_dispatches: 8,
        ..big_ring()
    };
    let Some(t) = engine(tiny, EngineOptions::default()) else {
        return;
    };
    let slice = SliceOptions {
        max_elementwise_elems: 64,
        ..SliceOptions::default()
    };
    assert!(matches!(
        t.prepare_sliced(&g, PlanOptions::default(), slice),
        Err(CoreError::CapacityExceeded(_))
    ));
}

/// Masked softmax rows (-inf entries) give exactly 0 there and match the CPU
/// elsewhere; NaN / all -inf results are printed as data.
#[test]
fn softmax_neg_inf_and_nan_behaviour() {
    let _l = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let Some(mut eng) = engine(big_ring(), EngineOptions::default()) else {
        return;
    };
    let ninf = f32::NEG_INFINITY;
    let cols = 130u32;
    let mut x = data(3 * cols as usize, 5, 3.0);
    for j in (0..cols as usize).step_by(3) {
        x[j] = ninf; // row 0: every third entry masked
    }
    x[cols as usize + 7] = ninf; // row 1: one masked entry
    let mut g = Graph::new();
    let xi = g.input(Shape::matrix(3, cols).unwrap()).unwrap();
    let sm = g.softmax(xi).unwrap();
    let mx = g.max_last(xi).unwrap();
    g.mark_output(sm).unwrap();
    g.mark_output(mx).unwrap();
    let plan = eng.prepare(&g).unwrap();
    let c = cpu(&g, &x);
    let o = gpu_run(&mut eng, &plan, &x);
    for (i, (&xv, (&gv, &cv))) in x.iter().zip(o[0].iter().zip(&c[0])).enumerate() {
        if xv == ninf {
            assert_eq!(gv, 0.0, "softmax of -inf at {i} must be 0");
            assert_eq!(cv, 0.0);
        } else {
            assert!(
                (gv - cv).abs() <= 1e-4 * cv.abs() + 1e-7,
                "softmax[{i}] {gv} vs {cv}"
            );
        }
    }
    assert_eq!(o[1], c[1], "row max with -inf entries is exact");

    // Data only: NaN and all -inf rows (see the module docs).
    let mut y = vec![1.0f32, f32::NAN, 3.0, 2.0, ninf, ninf, ninf, ninf];
    y.extend([f32::NAN; 4]);
    let mut g = Graph::new();
    let yi = g.input(Shape::matrix(3, 4).unwrap()).unwrap();
    for op in [Op::Relu, Op::Softmax, Op::SumLast, Op::MaxLast] {
        let v = g.unary(op, yi).unwrap();
        g.mark_output(v).unwrap();
    }
    let plan = eng.prepare(&g).unwrap();
    let c = cpu(&g, &y);
    let o = gpu_run(&mut eng, &plan, &y);
    for (k, name) in ["relu", "softmax", "sum_last", "max_last"]
        .iter()
        .enumerate()
    {
        eprintln!("NaN/-inf rows {name}: gpu {:?} cpu {:?}", o[k], c[k]);
    }
}

/// No GPU object is created after init across sync, sliced and budgeted
/// row-op frames.
#[test]
fn row_ops_create_no_gpu_objects_after_init() {
    let _l = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let Some(mut eng) = engine(big_ring(), EngineOptions::default()) else {
        return;
    };
    let g = all_ops(&[64, 300]);
    let plan = eng.prepare(&g).unwrap();
    let slice = SliceOptions {
        max_elementwise_elems: 512,
        ..SliceOptions::default()
    };
    let sliced = eng
        .prepare_sliced(&g, PlanOptions::default(), slice)
        .unwrap();
    let x = data(64 * 300, 9, 2.0);
    let (b0, r0) = (eng.buffer_creations(), eng.resource_creations());
    for _ in 0..20 {
        gpu_run(&mut eng, &plan, &x);
        gpu_budgeted(&mut eng, &sliced, &x, Duration::from_micros(200));
    }
    assert_eq!(eng.buffer_creations(), b0);
    assert_eq!(eng.resource_creations(), r0);
    eprintln!(
        "40 row-op frames: {} buffers / {} other GPU objects, unchanged since init",
        b0, r0
    );
}

/// With GPU timing, the cost model calibrates the new kernels from
/// timestamps; measured per-frame GPU time of a softmax is printed as data.
#[test]
fn row_ops_calibrate_and_time() {
    let _l = LOCK.lock().unwrap_or_else(|p| p.into_inner());
    let Some(mut eng) = engine(
        big_ring(),
        EngineOptions {
            gpu_timing: true,
            ..EngineOptions::default()
        },
    ) else {
        return;
    };
    if !eng.gpu_timing() {
        // Not "SKIP": CI fails on that word (it means "no GPU"), and a
        // missing optional feature is not a failure. See tests/gpu.rs.
        eprintln!("row-op timing: unavailable, the adapter has no TIMESTAMP_QUERY");
        return;
    }
    let before = eng.tick_cost_model();
    let mut g = Graph::new();
    let x = g.input(Shape::matrix(256, 1024).unwrap()).unwrap();
    let s = g.softmax(x).unwrap();
    let t = g.sum_all(x).unwrap();
    g.mark_output(s).unwrap();
    g.mark_output(t).unwrap();
    let slice = SliceOptions {
        max_elementwise_elems: 1 << 14,
        ..SliceOptions::default()
    };
    let plan = eng
        .prepare_sliced(&g, PlanOptions::default(), slice)
        .unwrap();
    let xv = data(256 * 1024, 3, 2.0);
    for _ in 0..10 {
        gpu_budgeted(&mut eng, &plan, &xv, Duration::from_millis(1));
    }
    let after = eng.tick_cost_model();
    assert!(after.calibrations > before.calibrations);
    eprintln!(
        "cost model (ns/unit) before -> after {} slices: reduce_max {:.2} -> {:.2}, \
         exp_sum {:.2} -> {:.2}, norm {:.2} -> {:.2}, reduce_sum {:.2} -> {:.2}",
        after.calibrations - before.calibrations,
        before.reduce_max_ns_per_unit,
        after.reduce_max_ns_per_unit,
        before.softmax_exp_sum_ns_per_unit,
        after.softmax_exp_sum_ns_per_unit,
        before.softmax_norm_ns_per_unit,
        after.softmax_norm_ns_per_unit,
        before.reduce_sum_ns_per_unit,
        after.reduce_sum_ns_per_unit,
    );
    let unsliced = eng.prepare(&g).unwrap();
    let mut times = Vec::new();
    for _ in 0..10 {
        gpu_run(&mut eng, &unsliced, &xv);
        if let Some(ns) = eng.last_gpu_time_ns() {
            times.push(ns / 1e3);
        }
    }
    times.sort_by(f64::total_cmp);
    if let (Some(lo), Some(hi)) = (times.first(), times.last()) {
        eprintln!(
            "softmax+sum_all 256x1024 frame GPU time (us): min {lo:.1} p50 {:.1} max {hi:.1}",
            times[times.len() / 2]
        );
    }
}
