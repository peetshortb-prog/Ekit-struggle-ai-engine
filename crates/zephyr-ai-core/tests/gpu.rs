//! GPU integration tests. Each test skips (prints `SKIP` and passes) when no
//! adapter is available, unless `ZAI_REQUIRE_GPU=1` is set, in which case a
//! missing adapter is a failure.
//!
//! All tests share one `GpuContext` (one instance, adapter and device) instead
//! of creating a device per test thread. Creating devices and pipelines on
//! several devices at once crashed (SIGSEGV) inside the Vulkan loader's
//! `vkSetDebugUtilsObjectNameEXT` on lavapipe. Engine (pipeline) creation is
//! additionally serialized.
//!
//! Tests that assert device-wide wgpu-hal counters take `GPU_LOCK` exclusively
//! so no other test creates or frees GPU objects on the shared device while
//! they measure. Every other test holds it shared.
//!
//! The shared device requests `TIMESTAMP_QUERY` when the adapter has it, so
//! the GPU-timing tests can use it. Engines only record timestamps when
//! created with `gpu_timing: true`; every other test runs the default
//! (untimed) command stream.
//!
//! Engines on the shared device also share its compiled kernels (pipelines),
//! created by whichever test builds the first engine; see
//! `engines_on_one_device_share_pipelines`.

use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

use zephyr_ai_core::gpu::{
    AsyncTicket, ContextOptions, EngineOptions, GpuContext, GpuEngine, MatmulKernel, PlanOptions,
    RingConfig, SliceOptions, TickReport, WARMUP_GRAPHS,
};
use zephyr_ai_core::graph::CpuExecutor;
use zephyr_ai_core::{CoreError, Graph, Shape};

static SHARED: OnceLock<Result<GpuContext, CoreError>> = OnceLock::new();
static GPU_LOCK: RwLock<()> = RwLock::new(());
static ENGINE_INIT: Mutex<()> = Mutex::new(());

#[allow(dead_code)] // the guards are held only for their Drop.
enum Guard {
    Shared(RwLockReadGuard<'static, ()>),
    Exclusive(RwLockWriteGuard<'static, ()>),
}

/// An engine on the shared device plus the `GPU_LOCK` guard. The engine is
/// dropped (and the device polled so wgpu frees its buffers) before the guard
/// is released.
struct Gpu {
    eng: Option<GpuEngine>,
    _guard: Guard,
}

impl Deref for Gpu {
    type Target = GpuEngine;
    fn deref(&self) -> &GpuEngine {
        self.eng.as_ref().expect("engine present until drop")
    }
}

impl DerefMut for Gpu {
    fn deref_mut(&mut self) -> &mut GpuEngine {
        self.eng.as_mut().expect("engine present until drop")
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        if let Some(eng) = self.eng.take() {
            let device = eng.context().device().clone();
            drop(eng);
            let _ = device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
        }
    }
}

fn shared_context() -> Option<GpuContext> {
    let ctx = SHARED.get_or_init(|| {
        let r = GpuContext::new_headless(&ContextOptions {
            timestamp_queries: true,
            ..ContextOptions::default()
        });
        if let Ok(c) = &r {
            let info = c.adapter_info();
            eprintln!(
                "GPU adapter: {} ({:?}), timestamp_query: {}",
                info.name,
                info.backend,
                c.timestamp_queries()
            );
        }
        r
    });
    match ctx {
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

fn make(cfg: RingConfig, guard: Guard) -> Option<Gpu> {
    make_with(cfg, guard, EngineOptions::default())
}

fn make_with(cfg: RingConfig, guard: Guard, opts: EngineOptions) -> Option<Gpu> {
    let ctx = shared_context()?;
    let eng = {
        let _init = ENGINE_INIT.lock().unwrap_or_else(|p| p.into_inner());
        let t = std::time::Instant::now();
        let eng = GpuEngine::new_with(ctx, cfg, opts)
            .unwrap_or_else(|e| panic!("engine init failed: {e}"));
        // Pipeline creation dominates on some backends (FXC on DX12); CI
        // greps these lines to see where test time goes.
        eprintln!(
            "engine init: {:.1} ms ({})",
            t.elapsed().as_secs_f64() * 1e3,
            std::thread::current().name().unwrap_or("?")
        );
        eng
    };
    Some(Gpu {
        eng: Some(eng),
        _guard: guard,
    })
}

/// Engine on the shared device; other tests may run concurrently.
fn engine(cfg: RingConfig) -> Option<Gpu> {
    let g = GPU_LOCK.read().unwrap_or_else(|p| p.into_inner());
    make(cfg, Guard::Shared(g))
}

/// Engine on the shared device with no other GPU test running, for tests
/// that compare device-wide wgpu-hal counters.
fn engine_exclusive(cfg: RingConfig) -> Option<Gpu> {
    let g = GPU_LOCK.write().unwrap_or_else(|p| p.into_inner());
    make(cfg, Guard::Exclusive(g))
}

/// Deterministic pseudo-random data in [-1, 1).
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

fn assert_close(gpu: &[f32], cpu: &[f32], tol: f32) {
    assert_eq!(gpu.len(), cpu.len());
    for (i, (g, c)) in gpu.iter().zip(cpu).enumerate() {
        assert!(
            (g - c).abs() <= tol * (1.0 + c.abs()),
            "mismatch at {i}: gpu={g} cpu={c}"
        );
    }
}

/// out0 = (a @ b) * c + c ; out1 = a @ b
fn chain_graph(m: u32, k: u32, n: u32) -> Graph {
    let mut g = Graph::new();
    let a = g.input(Shape::matrix(m, k).unwrap()).unwrap();
    let b = g.input(Shape::matrix(k, n).unwrap()).unwrap();
    let c = g.input(Shape::matrix(m, n).unwrap()).unwrap();
    let ab = g.matmul(a, b).unwrap();
    let abc = g.mul(ab, c).unwrap();
    let out = g.add(abc, c).unwrap();
    g.mark_output(out).unwrap();
    g.mark_output(ab).unwrap();
    g
}

#[test]
fn gpu_matches_cpu_reference() {
    let Some(mut eng) = engine(RingConfig::default()) else {
        return;
    };
    // Odd sizes exercise the bounds checks in every kernel.
    let (m, k, n) = (37u32, 53u32, 19u32);
    let g = chain_graph(m, k, n);
    let a = data((m * k) as usize, 1);
    let b = data((k * n) as usize, 2);
    let c = data((m * n) as usize, 3);
    let inputs: [&[f32]; 3] = [&a, &b, &c];

    let mut cpu0 = vec![0.0; (m * n) as usize];
    let mut cpu1 = vec![0.0; (m * n) as usize];
    CpuExecutor::new(&g)
        .unwrap()
        .run(&g, &inputs, &mut [&mut cpu0, &mut cpu1])
        .unwrap();

    let plan = eng.prepare(&g).unwrap();
    let mut gpu0 = vec![0.0; (m * n) as usize];
    let mut gpu1 = vec![0.0; (m * n) as usize];
    eng.run(&plan, &inputs, &mut [&mut gpu0, &mut gpu1])
        .unwrap();
    assert_close(&gpu1, &cpu1, 1e-4);
    assert_close(&gpu0, &cpu0, 1e-4);
}

#[test]
fn gpu_elementwise_large() {
    let Some(mut eng) = engine(RingConfig::default()) else {
        return;
    };
    let len = 100_003u32;
    let mut g = Graph::new();
    let a = g.input(Shape::new(&[len]).unwrap()).unwrap();
    let b = g.input(Shape::new(&[len]).unwrap()).unwrap();
    let s = g.add(a, b).unwrap();
    let p = g.mul(s, b).unwrap();
    g.mark_output(p).unwrap();
    let av = data(len as usize, 7);
    let bv = data(len as usize, 8);
    let expect: Vec<f32> = av.iter().zip(&bv).map(|(x, y)| (x + y) * y).collect();
    let plan = eng.prepare(&g).unwrap();
    let mut out = vec![0.0; len as usize];
    eng.run(&plan, &[&av, &bv], &mut [&mut out]).unwrap();
    assert_close(&out, &expect, 1e-6);
}

#[test]
fn ring_has_zero_allocations_after_init() {
    let Some(mut eng) = engine_exclusive(RingConfig::default()) else {
        return;
    };
    let g = chain_graph(16, 24, 8);
    let plan = eng.prepare(&g).unwrap();
    let a = data(16 * 24, 11);
    let b = data(24 * 8, 12);
    let c = data(16 * 8, 13);
    let inputs: [&[f32]; 3] = [&a, &b, &c];
    let mut o0 = vec![0.0; 16 * 8];
    let mut o1 = vec![0.0; 16 * 8];
    let mut first0 = vec![0.0; 16 * 8];
    let mut first1 = vec![0.0; 16 * 8];

    // Warm-up frame so lazily initialised driver state is not counted.
    eng.run(&plan, &inputs, &mut [&mut first0, &mut first1])
        .unwrap();

    let buffers = eng.buffer_creations();
    let resources = eng.resource_creations();
    let hal0 = eng.context().device().get_internal_counters().hal;
    let frames0 = eng.ring_stats().frames;

    const FRAMES: u64 = 300;
    for i in 0..FRAMES {
        if i % 3 == 0 {
            // Two frames in flight at once: exercises both ring slots.
            let t0 = eng.submit(&plan, &inputs).unwrap();
            let t1 = eng.submit(&plan, &inputs).unwrap();
            eng.readback(&plan, t0, &mut [&mut o0, &mut o1]).unwrap();
            assert_eq!(o0, first0);
            eng.readback(&plan, t1, &mut [&mut o0, &mut o1]).unwrap();
        } else {
            eng.run(&plan, &inputs, &mut [&mut o0, &mut o1]).unwrap();
        }
        assert_eq!(o0, first0, "frame {i} diverged");
        assert_eq!(o1, first1, "frame {i} diverged");
    }

    let hal1 = eng.context().device().get_internal_counters().hal;
    assert_eq!(
        eng.buffer_creations(),
        buffers,
        "engine created buffers in the hot loop"
    );
    assert_eq!(eng.resource_creations(), resources);
    assert_eq!(
        hal1.buffers.read(),
        hal0.buffers.read(),
        "wgpu-hal live buffer count changed"
    );
    assert_eq!(
        hal1.buffer_memory.read(),
        hal0.buffer_memory.read(),
        "wgpu-hal buffer memory changed"
    );
    assert_eq!(hal1.bind_groups.read(), hal0.bind_groups.read());
    assert_eq!(hal1.compute_pipelines.read(), hal0.compute_pipelines.read());
    assert!(eng.ring_stats().frames >= frames0 + FRAMES);
    eprintln!(
        "ring: {} buffers created at init, hal live buffers {} -> {}, buffer memory {} -> {} bytes",
        buffers,
        hal0.buffers.read(),
        hal1.buffers.read(),
        hal0.buffer_memory.read(),
        hal1.buffer_memory.read()
    );
}

#[test]
fn stale_ticket_is_an_error_not_ub() {
    let cfg = RingConfig {
        frames_in_flight: 1,
        ..RingConfig::default()
    };
    let Some(mut eng) = engine(cfg) else { return };
    let g = chain_graph(4, 4, 4);
    let plan = eng.prepare(&g).unwrap();
    let a = data(16, 1);
    let inputs: [&[f32]; 3] = [&a, &a, &a];
    let t1 = eng.submit(&plan, &inputs).unwrap();
    let t2 = eng.submit(&plan, &inputs).unwrap();
    let mut o0 = vec![0.0; 16];
    let mut o1 = vec![0.0; 16];
    assert_eq!(
        eng.readback(&plan, t1, &mut [&mut o0, &mut o1]),
        Err(CoreError::StaleTicket)
    );
    eng.readback(&plan, t2, &mut [&mut o0, &mut o1]).unwrap();
}

#[test]
fn oversized_graph_and_bad_bindings_are_errors() {
    let cfg = RingConfig {
        arena_bytes: 1024,
        upload_bytes: 1024,
        readback_bytes: 1024,
        ..RingConfig::default()
    };
    let Some(mut eng) = engine(cfg) else { return };
    let mut g = Graph::new();
    let a = g.input(Shape::new(&[1024]).unwrap()).unwrap();
    let s = g.add(a, a).unwrap();
    g.mark_output(s).unwrap();
    assert!(matches!(
        eng.prepare(&g),
        Err(CoreError::CapacityExceeded(_))
    ));

    let mut g = Graph::new();
    let a = g.input(Shape::new(&[8]).unwrap()).unwrap();
    let s = g.add(a, a).unwrap();
    g.mark_output(s).unwrap();
    let plan = eng.prepare(&g).unwrap();
    let mut out = [0.0f32; 8];
    assert!(eng.run(&plan, &[&[1.0; 7]], &mut [&mut out]).is_err());
    assert!(eng.run(&plan, &[], &mut [&mut out]).is_err());
    eng.run(&plan, &[&[1.5; 8]], &mut [&mut out]).unwrap();
    assert_eq!(out, [3.0; 8]);
}

#[test]
fn no_backends_reports_no_adapter_without_panicking() {
    let opts = ContextOptions {
        backends: Some(wgpu::Backends::empty()),
        ..ContextOptions::default()
    };
    match GpuEngine::new_headless(&opts, RingConfig::default()) {
        Err(CoreError::NoAdapter(_)) => {}
        other => panic!("expected NoAdapter, got {other:?}"),
    }
}

const NAIVE: PlanOptions = PlanOptions {
    matmul: MatmulKernel::Naive,
};
const TILED: PlanOptions = PlanOptions {
    matmul: MatmulKernel::Tiled,
};

fn matmul_graph(m: u32, k: u32, n: u32) -> Graph {
    let mut g = Graph::new();
    let a = g.input(Shape::matrix(m, k).unwrap()).unwrap();
    let b = g.input(Shape::matrix(k, n).unwrap()).unwrap();
    let ab = g.matmul(a, b).unwrap();
    g.mark_output(ab).unwrap();
    g
}

/// Runs `a @ b` with `opts` and returns the result.
fn gpu_matmul(
    eng: &mut GpuEngine,
    opts: PlanOptions,
    m: u32,
    k: u32,
    n: u32,
    a: &[f32],
    b: &[f32],
) -> Vec<f32> {
    let g = matmul_graph(m, k, n);
    let plan = eng.prepare_with(&g, opts).unwrap();
    let mut out = vec![f32::NAN; (m * n) as usize];
    eng.run(&plan, &[a, b], &mut [&mut out]).unwrap();
    out
}

fn cpu_matmul(m: u32, k: u32, n: u32, a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0; (m * n) as usize];
    zephyr_ai_core::cpu::matmul(a, b, &mut out, m as usize, k as usize, n as usize).unwrap();
    out
}

/// Odd, edge-straddling, tall/skinny and K=1 shapes, both kernels, vs the CPU
/// reference. Inputs are in [-1, 1); f32 sums of up to 129 products differ
/// from the sequential CPU sum by far less than 1e-4 * (1 + |ref|).
#[test]
fn matmul_kernels_match_cpu_on_odd_shapes() {
    let Some(mut eng) = engine(RingConfig::default()) else {
        return;
    };
    let shapes: [(u32, u32, u32); 9] = [
        (1, 1, 1),
        (17, 33, 9),
        (64, 64, 64),
        (65, 64, 63),
        (127, 65, 129),
        (1000, 3, 2), // tall / skinny output
        (2, 3, 1000), // short / wide output
        (513, 1, 7),  // K = 1
        (40, 1, 70),  // K = 1, both edges partial
    ];
    for (idx, &(m, k, n)) in shapes.iter().enumerate() {
        let a = data((m * k) as usize, 100 + idx as u32);
        let b = data((k * n) as usize, 200 + idx as u32);
        let want = cpu_matmul(m, k, n, &a, &b);
        for opts in [NAIVE, TILED] {
            let got = gpu_matmul(&mut eng, opts, m, k, n, &a, &b);
            let max_err = got
                .iter()
                .zip(&want)
                .map(|(g, c)| (g - c).abs())
                .fold(0.0f32, f32::max);
            eprintln!("{m}x{k}x{n} {:?}: max abs err {max_err:e}", opts.matmul);
            assert_close(&got, &want, 1e-4);
        }
    }
}

/// A matmul whose naive grid (n / 8 workgroups) exceeds 65535 is rejected
/// cleanly; the tiled kernel (n / 64) fits and is correct. A width beyond
/// 65535 * 64 is rejected for the tiled kernel too.
#[test]
fn matmul_dispatch_grid_limit_is_enforced() {
    let wide = RingConfig {
        frames_in_flight: 1,
        arena_bytes: 40 << 20,
        upload_bytes: 20 << 20,
        readback_bytes: 20 << 20,
        ..RingConfig::default()
    };
    let Some(mut eng) = engine(wide) else { return };
    let max = eng.context().limits().max_compute_workgroups_per_dimension;
    assert!(max >= 65535);
    let grid_err =
        CoreError::CapacityExceeded("dispatch exceeds max_compute_workgroups_per_dimension");

    // Naive: 8 columns per workgroup.
    let n = (max + 1) * 8;
    let g = matmul_graph(1, 1, n);
    assert_eq!(eng.prepare_with(&g, NAIVE).unwrap_err(), grid_err);
    let plan = eng.prepare_with(&g, TILED).unwrap();
    assert_eq!(plan.dispatch_grid()[0], [n.div_ceil(64), 1, 1]);
    let a = data(1, 5);
    let b = data(n as usize, 6);
    let mut out = vec![f32::NAN; n as usize];
    eng.run(&plan, &[&a, &b], &mut [&mut out]).unwrap();
    assert_close(&out, &cpu_matmul(1, 1, n, &a, &b), 1e-6);

    // Tiled: 64 columns per workgroup.
    let n = max * 64 + 1;
    let g = matmul_graph(1, 1, n);
    assert_eq!(eng.prepare_with(&g, TILED).unwrap_err(), grid_err);
    // Same along y (rows).
    let g = matmul_graph(n, 1, 1);
    assert_eq!(eng.prepare_with(&g, TILED).unwrap_err(), grid_err);
}

/// Alternating naive and tiled plans in the hot loop creates no GPU objects.
#[test]
fn ring_zero_allocations_with_both_matmul_kernels() {
    let Some(mut eng) = engine_exclusive(RingConfig::default()) else {
        return;
    };
    let (m, k, n) = (70u32, 33u32, 65u32);
    let g = matmul_graph(m, k, n);
    let naive = eng.prepare_with(&g, NAIVE).unwrap();
    let tiled = eng.prepare_with(&g, TILED).unwrap();
    let a = data((m * k) as usize, 21);
    let b = data((k * n) as usize, 22);
    let want = cpu_matmul(m, k, n, &a, &b);
    let mut out = vec![0.0; (m * n) as usize];
    eng.run(&tiled, &[&a, &b], &mut [&mut out]).unwrap();

    let buffers = eng.buffer_creations();
    let resources = eng.resource_creations();
    let hal0 = eng.context().device().get_internal_counters().hal;
    for i in 0..200 {
        let plan = if i % 2 == 0 { &naive } else { &tiled };
        eng.run(plan, &[&a, &b], &mut [&mut out]).unwrap();
        assert_close(&out, &want, 1e-4);
    }
    let hal1 = eng.context().device().get_internal_counters().hal;
    assert_eq!(eng.buffer_creations(), buffers);
    assert_eq!(eng.resource_creations(), resources);
    assert_eq!(hal1.buffers.read(), hal0.buffers.read());
    assert_eq!(hal1.buffer_memory.read(), hal0.buffer_memory.read());
    assert_eq!(hal1.bind_groups.read(), hal0.bind_groups.read());
    assert_eq!(hal1.compute_pipelines.read(), hal0.compute_pipelines.read());
}

/// Add and mul across the 2D element-wise grid: sizes around one workgroup,
/// exactly the old 1D limit (65535 * 64), one past it (grid y = 2), and the
/// largest odd size whose three tensors fit one 128 MiB storage binding (the
/// WebGPU default `max_storage_buffer_binding_size`), which needs y = 3.
#[test]
fn elementwise_any_size_matches_cpu() {
    const BIG: u32 = 11_184_809; // 3 * BIG * 4 bytes <= 128 MiB
    let cfg = RingConfig {
        frames_in_flight: 1,
        arena_bytes: 3 * u64::from(BIG) * 4,
        upload_bytes: 2 * u64::from(BIG) * 4,
        readback_bytes: u64::from(BIG) * 4,
        ..RingConfig::default()
    };
    let Some(mut eng) = engine(cfg) else { return };
    let max = eng.context().limits().max_compute_workgroups_per_dimension;
    assert_eq!(
        max, 65535,
        "grid expectations below assume the default limit"
    );
    let cases: [(u32, [u32; 3]); 7] = [
        (1, [1, 1, 1]),
        (63, [1, 1, 1]),
        (64, [1, 1, 1]),
        (65, [2, 1, 1]),
        (65535 * 64, [65535, 1, 1]),
        (65535 * 64 + 1, [65535, 2, 1]),
        (BIG, [65535, 3, 1]),
    ];
    for (idx, &(len, grid)) in cases.iter().enumerate() {
        let a = data(len as usize, 300 + idx as u32);
        let b = data(len as usize, 400 + idx as u32);
        for mul in [false, true] {
            let mut g = Graph::new();
            let x = g.input(Shape::new(&[len]).unwrap()).unwrap();
            let y = g.input(Shape::new(&[len]).unwrap()).unwrap();
            let o = if mul { g.mul(x, y) } else { g.add(x, y) }.unwrap();
            g.mark_output(o).unwrap();
            let plan = eng.prepare(&g).unwrap();
            assert_eq!(plan.dispatch_grid()[0], grid, "len {len}");
            let mut out = vec![f32::NAN; len as usize];
            eng.run(&plan, &[&a, &b], &mut [&mut out]).unwrap();
            let want: Vec<f32> = if mul {
                a.iter().zip(&b).map(|(p, q)| p * q).collect()
            } else {
                a.iter().zip(&b).map(|(p, q)| p + q).collect()
            };
            assert_close(&out, &want, 1e-6);
        }
    }
}

/// Four distinct input sets for `chain_graph(16, 24, 8)` and the outputs the
/// synchronous path produces for each.
#[allow(clippy::type_complexity)]
fn async_fixture(
    eng: &mut GpuEngine,
    plan: &zephyr_ai_core::gpu::GpuPlan,
) -> Vec<([Vec<f32>; 3], [Vec<f32>; 2])> {
    (0..4u32)
        .map(|s| {
            let ins = [
                data(16 * 24, 100 + s),
                data(24 * 8, 200 + s),
                data(16 * 8, 300 + s),
            ];
            let mut o0 = vec![0.0; 16 * 8];
            let mut o1 = vec![0.0; 16 * 8];
            eng.run(plan, &[&ins[0], &ins[1], &ins[2]], &mut [&mut o0, &mut o1])
                .unwrap();
            (ins, [o0, o1])
        })
        .collect()
}

#[test]
fn async_frames_zero_allocations_and_match_sync() {
    let Some(mut eng) = engine_exclusive(RingConfig::default()) else {
        return;
    };
    let g = chain_graph(16, 24, 8);
    let plan = eng.prepare(&g).unwrap();
    let fx = async_fixture(&mut eng, &plan);
    let mut o0 = vec![0.0; 16 * 8];
    let mut o1 = vec![0.0; 16 * 8];

    let buffers = eng.buffer_creations();
    let resources = eng.resource_creations();
    let hal0 = eng.context().device().get_internal_counters().hal;

    // Keep two frames in flight: submit i+1 before reading i.
    const FRAMES: usize = 200;
    let inputs = |i: usize| -> [&[f32]; 3] {
        let f = &fx[i % fx.len()].0;
        [&f[0], &f[1], &f[2]]
    };
    let mut prev: Option<(usize, AsyncTicket)> = None;
    let mut released = 0;
    let mut busy_retries = 0u64;
    for i in 0..FRAMES {
        // A released frame keeps its slot until the GPU finishes it, so the
        // submit that needs that slot may be Busy; each retry polls the
        // device without blocking.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        let t = loop {
            match eng.submit_async(&plan, &inputs(i)) {
                Err(CoreError::Busy) if std::time::Instant::now() < deadline => {
                    busy_retries += 1;
                    std::thread::yield_now();
                }
                r => break r.unwrap(),
            }
        };
        if let Some((j, pt)) = prev.take() {
            if j % 17 == 5 {
                eng.release_async(pt).unwrap();
                released += 1;
            } else {
                while !eng.poll_async(pt).unwrap() {
                    std::hint::spin_loop();
                }
                eng.read_async(&plan, pt, &mut [&mut o0, &mut o1]).unwrap();
                let want = &fx[j % fx.len()].1;
                assert_eq!(o0, want[0], "frame {j} out0 != sync");
                assert_eq!(o1, want[1], "frame {j} out1 != sync");
            }
        }
        prev = Some((i, t));
    }
    let (j, pt) = prev.unwrap();
    assert!(eng.wait_async(pt, None).unwrap());
    eng.read_async(&plan, pt, &mut [&mut o0, &mut o1]).unwrap();
    assert_eq!(o0, fx[j % fx.len()].1[0]);
    // Released slots drain on the next submit that needs them.
    eng.run(&plan, &inputs(0), &mut [&mut o0, &mut o1]).unwrap();
    eng.run(&plan, &inputs(1), &mut [&mut o0, &mut o1]).unwrap();
    assert_eq!(eng.async_in_flight(), 0);

    let hal1 = eng.context().device().get_internal_counters().hal;
    assert_eq!(
        eng.buffer_creations(),
        buffers,
        "async path created buffers"
    );
    assert_eq!(eng.resource_creations(), resources);
    assert_eq!(hal1.buffers.read(), hal0.buffers.read());
    assert_eq!(hal1.buffer_memory.read(), hal0.buffer_memory.read());
    assert_eq!(hal1.bind_groups.read(), hal0.bind_groups.read());
    assert_eq!(hal1.compute_pipelines.read(), hal0.compute_pipelines.read());
    eprintln!(
        "async: {FRAMES} frames ({released} released unread, {busy_retries} busy retries), {buffers} buffers at init, hal live buffers {} -> {}",
        hal0.buffers.read(),
        hal1.buffers.read()
    );
}

#[test]
fn async_ticket_rules() {
    let Some(mut eng) = engine(RingConfig::default()) else {
        return;
    };
    let g = chain_graph(16, 24, 8);
    let plan = eng.prepare(&g).unwrap();
    let other_plan = eng.prepare(&chain_graph(16, 24, 8)).unwrap();
    let fx = async_fixture(&mut eng, &plan);
    let ins = |k: usize| -> [&[f32]; 3] { [&fx[k].0[0], &fx[k].0[1], &fx[k].0[2]] };
    let mut o0 = vec![0.0; 16 * 8];
    let mut o1 = vec![0.0; 16 * 8];

    // Two frames in flight; a third submit (async or sync) is Busy.
    let t0 = eng.submit_async(&plan, &ins(0)).unwrap();
    let t1 = eng.submit_async(&plan, &ins(1)).unwrap();
    assert_ne!(t0, t1);
    assert_eq!(eng.async_in_flight(), 2);
    assert_eq!(eng.submit_async(&plan, &ins(2)), Err(CoreError::Busy));
    assert_eq!(
        eng.run(&plan, &ins(2), &mut [&mut o0, &mut o1]),
        Err(CoreError::Busy)
    );
    assert_eq!(eng.submit(&plan, &ins(2)).err(), Some(CoreError::Busy));

    // Wrong plan, wrong output shape: rejected, ticket stays valid.
    assert!(matches!(
        eng.read_async(&other_plan, t0, &mut [&mut o0, &mut o1]),
        Err(CoreError::InvalidId(_))
    ));
    let mut short = vec![0.0; 3];
    assert!(eng
        .read_async(&plan, t0, &mut [&mut short, &mut o1])
        .is_err());

    // Forged / foreign tickets.
    let forged = AsyncTicket {
        generation: t0.generation + 7,
        ..t0
    };
    assert_eq!(eng.poll_async(forged), Err(CoreError::StaleTicket));
    let bad_slot = AsyncTicket { slot: 99, ..t0 };
    assert_eq!(eng.release_async(bad_slot), Err(CoreError::StaleTicket));
    let foreign = AsyncTicket {
        engine_id: t0.engine_id.wrapping_add(1_000_000),
        ..t0
    };
    assert_eq!(
        eng.read_async(&plan, foreign, &mut [&mut o0, &mut o1]),
        Err(CoreError::StaleTicket)
    );

    // Read out of order; results match the sync path.
    assert!(eng.wait_async(t1, None).unwrap());
    eng.read_async(&plan, t1, &mut [&mut o0, &mut o1]).unwrap();
    assert_eq!(o0, fx[1].1[0]);
    assert_eq!(o1, fx[1].1[1]);
    // Double read / reuse of a consumed ticket.
    assert_eq!(
        eng.read_async(&plan, t1, &mut [&mut o0, &mut o1]),
        Err(CoreError::StaleTicket)
    );
    assert_eq!(eng.poll_async(t1), Err(CoreError::StaleTicket));
    assert_eq!(eng.wait_async(t1, None), Err(CoreError::StaleTicket));
    assert_eq!(eng.release_async(t1), Err(CoreError::StaleTicket));
    // Slot 0 (t0) is still owned, and it is the next slot: still Busy.
    assert_eq!(eng.submit_async(&plan, &ins(2)), Err(CoreError::Busy));
    assert!(eng
        .wait_async(t0, Some(std::time::Duration::from_secs(30)))
        .unwrap());
    eng.read_async(&plan, t0, &mut [&mut o0, &mut o1]).unwrap();
    assert_eq!(o0, fx[0].1[0]);
    assert_eq!(o1, fx[0].1[1]);

    // Release before completion, then the slot comes back.
    let t2 = eng.submit_async(&plan, &ins(2)).unwrap();
    eng.release_async(t2).unwrap();
    assert_eq!(eng.release_async(t2), Err(CoreError::StaleTicket));
    let t3 = eng.submit_async(&plan, &ins(3)).unwrap();
    // Next slot is t2's (released, maybe draining): sync run waits for it.
    eng.run(&plan, &ins(0), &mut [&mut o0, &mut o1]).unwrap();
    assert_eq!(o0, fx[0].1[0]);
    assert!(eng.wait_async(t3, None).unwrap());
    eng.read_async(&plan, t3, &mut [&mut o0, &mut o1]).unwrap();
    assert_eq!(o0, fx[3].1[0]);
    assert_eq!(eng.async_in_flight(), 0);

    // A sync FrameTicket cannot be confused with an async one and vice versa:
    // tickets from a second engine are rejected.
    let ctx = eng.context().clone();
    let mut eng2 = {
        let _init = ENGINE_INIT.lock().unwrap_or_else(|p| p.into_inner());
        GpuEngine::new(ctx, RingConfig::default()).unwrap()
    };
    let plan2 = eng2.prepare(&g).unwrap();
    let u = eng2.submit_async(&plan2, &ins(0)).unwrap();
    assert_ne!(u.engine_id, t0.engine_id);
    assert_eq!(eng.poll_async(u), Err(CoreError::StaleTicket));
    eng2.wait_async(u, None).unwrap();
    eng2.read_async(&plan2, u, &mut [&mut o0, &mut o1]).unwrap();
    assert_eq!(o0, fx[0].1[0]);
}

#[test]
fn async_two_large_frames_in_flight() {
    // Two 1024^3 matmuls in flight, read back in order. Timings are printed,
    // not asserted: on lavapipe the driver's vkQueueSubmit itself blocks
    // until the previous submission finishes (seen in a gdb backtrace:
    // ash::Device::queue_submit -> pthread_cond_wait), so whether the second
    // submit returns early depends on the driver, not on the engine.
    let cfg = RingConfig {
        arena_bytes: 16 << 20,
        upload_bytes: 12 << 20,
        readback_bytes: 8 << 20,
        ..RingConfig::default()
    };
    let Some(mut eng) = engine(cfg) else { return };
    let n = 1024u32;
    let g = matmul_graph(n, n, n);
    let plan = eng.prepare(&g).unwrap();
    let a = data((n * n) as usize, 41);
    let b = data((n * n) as usize, 42);
    let b2: Vec<f32> = b.iter().map(|x| x * 0.5).collect();
    let mut want0 = vec![0.0; (n * n) as usize];
    let mut want1 = vec![0.0; (n * n) as usize];
    eng.run(&plan, &[&a, &b], &mut [&mut want0]).unwrap();
    eng.run(&plan, &[&a, &b2], &mut [&mut want1]).unwrap();

    let start = std::time::Instant::now();
    let t0 = eng.submit_async(&plan, &[&a, &b]).unwrap();
    let s0 = start.elapsed();
    let t1 = eng.submit_async(&plan, &[&a, &b2]).unwrap();
    let s1 = start.elapsed();
    let ready0 = eng.poll_async(t0).unwrap();
    assert!(eng.wait_async(t0, None).unwrap());
    let w0 = start.elapsed();
    let mut out = vec![0.0; (n * n) as usize];
    eng.read_async(&plan, t0, &mut [&mut out]).unwrap();
    assert_eq!(out, want0);
    assert!(eng.wait_async(t1, None).unwrap());
    let w1 = start.elapsed();
    eng.read_async(&plan, t1, &mut [&mut out]).unwrap();
    assert_eq!(out, want1);
    eprintln!(
        "async 1024^3 x2: submit0 {s0:?}, submit1 {s1:?}, frame0 ready after submit1: {ready0}, frame0 done {w0:?}, frame1 done {w1:?}"
    );
}

// ---------------------------------------------------------------- GPU timing

#[test]
fn gpu_timing_is_off_by_default() {
    let Some(mut eng) = engine(RingConfig::default()) else {
        return;
    };
    assert!(!eng.gpu_timing());
    let plan = eng.prepare(&matmul_graph(8, 8, 8)).unwrap();
    let a = data(64, 1);
    let mut out = vec![0.0; 64];
    eng.run(&plan, &[&a, &a], &mut [&mut out]).unwrap();
    assert_eq!(eng.last_gpu_time_ns(), None);
    // Default ring: uniforms + (arena + upload + readback) per slot.
    let frames = u64::from(RingConfig::default().frames_in_flight);
    assert_eq!(eng.buffer_creations(), 1 + 3 * frames);
}

/// GPU time of a frame must be finite, non-negative and no longer than the
/// CPU wall time around the same `run` (which contains it), plus a margin
/// for the two clocks not being the same clock.
fn assert_plausible(ns: f64, wall: std::time::Duration, what: &str) {
    assert!(ns.is_finite() && ns >= 0.0, "{what}: gpu time {ns} ns");
    let wall_ns = wall.as_nanos() as f64;
    assert!(
        ns <= wall_ns * 1.25 + 1e6,
        "{what}: gpu time {ns} ns exceeds wall time {wall_ns} ns"
    );
}

#[test]
fn gpu_timing_plausible_and_zero_allocations() {
    let cfg = RingConfig {
        frames_in_flight: 2,
        arena_bytes: 3 * 128 * 128 * 4,
        upload_bytes: 2 * 128 * 128 * 4,
        readback_bytes: 128 * 128 * 4,
        max_dispatches: 4,
    };
    let Some(mut eng) = make_with(
        cfg,
        Guard::Exclusive(GPU_LOCK.write().unwrap_or_else(|p| p.into_inner())),
        EngineOptions {
            gpu_timing: true,
            ..EngineOptions::default()
        },
    ) else {
        return;
    };
    if !eng.context().timestamp_queries() {
        let info = eng.context().adapter_info();
        eprintln!(
            // Not "SKIP": CI fails on that word, and a missing optional
            // feature is not a failure. This line is what CI logs show.
            "GPU timing: unavailable, adapter {} ({:?}) has no TIMESTAMP_QUERY",
            info.name, info.backend
        );
        assert!(!eng.gpu_timing());
        return;
    }
    assert!(eng.gpu_timing());
    eprintln!(
        "GPU timing: available, timestamp period {} ns/tick",
        eng.context().timestamp_period()
    );
    // One query set + one resolve buffer on top of the default ring.
    assert_eq!(eng.buffer_creations(), 1 + 3 * 2 + 1);

    let small = eng.prepare(&matmul_graph(8, 8, 8)).unwrap();
    let big = eng
        .prepare_with(
            &matmul_graph(128, 128, 128),
            PlanOptions {
                matmul: MatmulKernel::Naive,
            },
        )
        .unwrap();
    let a8 = data(64, 1);
    let a128 = data(128 * 128, 2);
    let b128 = data(128 * 128, 3);
    let mut o8 = vec![0.0; 64];
    let mut o128 = vec![0.0; 128 * 128];
    let expect = cpu_matmul(128, 128, 128, &a128, &b128);

    // Warm-up (lazy driver state).
    eng.run(&small, &[&a8, &a8], &mut [&mut o8]).unwrap();
    eng.run(&big, &[&a128, &b128], &mut [&mut o128]).unwrap();
    assert_close(&o128, &expect, 1e-4);

    let buffers = eng.buffer_creations();
    let resources = eng.resource_creations();
    let hal0 = eng.context().device().get_internal_counters().hal;
    let invalid0 = eng.invalid_timestamp_frames();

    let mut small_sum = 0.0f64;
    let mut big_sum = 0.0f64;
    let mut valid = 0u32;
    const FRAMES: u32 = 60;
    for i in 0..FRAMES {
        let t = std::time::Instant::now();
        eng.run(&big, &[&a128, &b128], &mut [&mut o128]).unwrap();
        let wall = t.elapsed();
        if let Some(ns) = eng.last_gpu_time_ns() {
            assert_plausible(ns, wall, "big frame");
            big_sum += ns;
            valid += 1;
        }
        assert_eq!(o128.len(), expect.len());

        let t = std::time::Instant::now();
        eng.run(&small, &[&a8, &a8], &mut [&mut o8]).unwrap();
        let wall = t.elapsed();
        if let Some(ns) = eng.last_gpu_time_ns() {
            assert_plausible(ns, wall, "small frame");
            small_sum += ns;
        }

        // Two frames in flight, each read separately: the timestamps of
        // slot 0 and slot 1 must not mix (each readback reports its own).
        if i % 4 == 0 {
            let t0 = eng.submit(&big, &[&a128, &b128]).unwrap();
            let t1 = eng.submit(&small, &[&a8, &a8]).unwrap();
            eng.readback(&big, t0, &mut [&mut o128]).unwrap();
            let g0 = eng.last_gpu_time_ns();
            eng.readback(&small, t1, &mut [&mut o8]).unwrap();
            let g1 = eng.last_gpu_time_ns();
            for g in [g0, g1].into_iter().flatten() {
                assert!(g.is_finite() && g >= 0.0);
            }
        }

        // Async path reports timing too.
        if i % 4 == 2 {
            let tk = eng.submit_async(&big, &[&a128, &b128]).unwrap();
            assert!(eng.wait_async(tk, None).unwrap());
            eng.read_async(&big, tk, &mut [&mut o128]).unwrap();
            if let Some(ns) = eng.last_gpu_time_ns() {
                assert!(ns.is_finite() && ns >= 0.0);
            }
        }
    }
    assert_close(&o128, &expect, 1e-4);

    let hal1 = eng.context().device().get_internal_counters().hal;
    assert_eq!(eng.buffer_creations(), buffers, "buffers created in loop");
    assert_eq!(eng.resource_creations(), resources);
    assert_eq!(hal1.buffers.read(), hal0.buffers.read());
    assert_eq!(hal1.buffer_memory.read(), hal0.buffer_memory.read());
    assert_eq!(hal1.query_sets.read(), hal0.query_sets.read());

    let invalid = eng.invalid_timestamp_frames() - invalid0;
    eprintln!(
        "GPU timing: {valid}/{FRAMES} valid big frames, mean big {:.1} us, mean small {:.1} us, \
         {invalid} invalid frames",
        big_sum / f64::from(valid.max(1)) / 1e3,
        small_sum / f64::from(FRAMES) / 1e3,
    );
    assert!(
        valid > FRAMES / 2,
        "most timed frames should give a usable timestamp pair ({valid}/{FRAMES})"
    );
}

// ------------------------------------------------- ops split across bindings

/// A small binding window (a few alignment units) so chunking is exercised
/// quickly on every adapter, whatever its real binding limit.
fn small_window(ctx_align: u32) -> u64 {
    (16 * u64::from(ctx_align)).max(4096)
}

fn chunk_engine(arena: u64, guard: Guard, gpu_timing: bool) -> Option<(Gpu, u64, u64)> {
    let align = shared_context()?
        .limits()
        .min_storage_buffer_offset_alignment;
    let window = small_window(align);
    let cfg = RingConfig {
        frames_in_flight: 2,
        arena_bytes: arena,
        upload_bytes: arena,
        readback_bytes: arena,
        max_dispatches: 2048,
    };
    let eng = make_with(
        cfg,
        guard,
        EngineOptions {
            gpu_timing,
            max_binding_bytes: Some(window),
        },
    )?;
    assert_eq!(eng.binding_window_bytes(), window);
    Some((eng, window, u64::from(align)))
}

/// out = (a + b) * a, optionally after a 3-element input that shifts every
/// tensor off the storage-offset alignment.
fn ew_chain(len: u32, pad: bool) -> Graph {
    let mut g = Graph::new();
    if pad {
        g.input(Shape::new(&[3]).unwrap()).unwrap();
    }
    let a = g.input(Shape::new(&[len]).unwrap()).unwrap();
    let b = g.input(Shape::new(&[len]).unwrap()).unwrap();
    let s = g.add(a, b).unwrap();
    let o = g.mul(s, a).unwrap();
    g.mark_output(o).unwrap();
    g
}

#[test]
fn chunked_elementwise_matches_cpu() {
    let Some((mut eng, window, align)) = chunk_engine(
        4 << 20,
        Guard::Shared(GPU_LOCK.read().unwrap_or_else(|p| p.into_inner())),
        false,
    ) else {
        return;
    };
    let wl = (window / 4) as u32; // elements in one window
    let ce = ((window - align) / 4) as u32; // elements per chunk
    eprintln!("chunk test: window {window} B, align {align} B, chunk {ce} elements");
    for len in [
        1,
        ce - 1,
        ce,
        ce + 1,
        wl - 1,
        wl,
        wl + 1,
        2 * ce,
        3 * ce + 1,
        7 * ce + 13,
        50_000,
    ] {
        for pad in [false, true] {
            let g = ew_chain(len, pad);
            let plan = eng.prepare(&g).unwrap();
            if u64::from(len) * 4 > window {
                assert!(plan.dispatch_count() > 2, "len {len} must be chunked");
            }
            if u64::from(len) * 4 <= window - align {
                assert_eq!(plan.dispatch_count(), 2, "len {len} fits one window");
            }
            let a = data(len as usize, 7 + len);
            let b = data(len as usize, 9 + len);
            let p3 = [0.5f32; 3];
            let want: Vec<f32> = a.iter().zip(&b).map(|(x, y)| (x + y) * x).collect();
            let mut out = vec![f32::NAN; len as usize];
            if pad {
                eng.run(&plan, &[&p3, &a, &b], &mut [&mut out]).unwrap();
            } else {
                eng.run(&plan, &[&a, &b], &mut [&mut out]).unwrap();
            }
            assert_close(&out, &want, 1e-6);
        }
    }
}

#[test]
fn chunked_matmul_matches_cpu_and_rejects_cleanly() {
    let Some((mut eng, window, _)) = chunk_engine(
        4 << 20,
        Guard::Shared(GPU_LOCK.read().unwrap_or_else(|p| p.into_inner())),
        false,
    ) else {
        return;
    };
    // (m, k, n): B fits the window, A and/or C don't -> row chunks.
    for (m, k, n) in [
        (300u32, 20u32, 30u32),
        (129, 7, 33),
        (1000, 3, 5),
        (77, 1, 9),
        (8, 8, 8),
    ] {
        let a = data((m * k) as usize, m + 1);
        let b = data((k * n) as usize, n + 2);
        let want = cpu_matmul(m, k, n, &a, &b);
        for matmul in [MatmulKernel::Naive, MatmulKernel::Tiled] {
            let g = matmul_graph(m, k, n);
            let plan = eng.prepare_with(&g, PlanOptions { matmul }).unwrap();
            let big = u64::from(m) * u64::from(k.max(n)) * 4 > window;
            if big {
                assert!(plan.dispatch_count() > 1, "{m}x{k}x{n} must be chunked");
            }
            let mut out = vec![f32::NAN; (m * n) as usize];
            eng.run(&plan, &[&a, &b], &mut [&mut out]).unwrap();
            assert_close(&out, &want, 1e-4);
        }
    }
    // B larger than a window: rejected at prepare, not at dispatch.
    let side = ((window / 4) as f64).sqrt() as u32 + 2;
    assert_eq!(
        eng.prepare(&matmul_graph(4, side, side)).err(),
        Some(CoreError::CapacityExceeded(
            "matmul operand B exceeds one storage binding window"
        ))
    );
    // One output row larger than a window (B = 1 x n fits only if aligned,
    // so just require a clean CapacityExceeded either way).
    let n = (window / 4) as u32;
    assert!(matches!(
        eng.prepare(&matmul_graph(2, 1, n)),
        Err(CoreError::CapacityExceeded(_))
    ));
}

#[test]
fn chunked_plans_zero_allocations_and_gpu_timing() {
    let Some((mut eng, _window, _)) = chunk_engine(
        4 << 20,
        Guard::Exclusive(GPU_LOCK.write().unwrap_or_else(|p| p.into_inner())),
        true,
    ) else {
        return;
    };
    let len = 20_000u32;
    let ew = eng.prepare(&ew_chain(len, true)).unwrap();
    let mm = eng
        .prepare_with(
            &matmul_graph(300, 20, 30),
            PlanOptions {
                matmul: MatmulKernel::Tiled,
            },
        )
        .unwrap();
    assert!(ew.dispatch_count() > 2 && mm.dispatch_count() > 1);
    let p3 = [0.25f32; 3];
    let a = data(len as usize, 1);
    let b = data(len as usize, 2);
    let ma = data(300 * 20, 3);
    let mb = data(20 * 30, 4);
    let mut o_ew = vec![0.0; len as usize];
    let mut o_mm = vec![0.0; 300 * 30];
    eng.run(&ew, &[&p3, &a, &b], &mut [&mut o_ew]).unwrap();
    eng.run(&mm, &[&ma, &mb], &mut [&mut o_mm]).unwrap();
    let (first_ew, first_mm) = (o_ew.clone(), o_mm.clone());
    assert_close(&o_mm, &cpu_matmul(300, 20, 30, &ma, &mb), 1e-4);

    let buffers = eng.buffer_creations();
    let resources = eng.resource_creations();
    let hal0 = eng.context().device().get_internal_counters().hal;
    let mut timed = 0u32;
    const FRAMES: u32 = 50;
    for i in 0..FRAMES {
        eng.run(&ew, &[&p3, &a, &b], &mut [&mut o_ew]).unwrap();
        if let Some(ns) = eng.last_gpu_time_ns() {
            assert!(ns.is_finite() && ns >= 0.0);
            timed += 1;
        }
        if i % 2 == 0 {
            // Both slots in flight with chunked plans.
            let t0 = eng.submit(&mm, &[&ma, &mb]).unwrap();
            let t1 = eng.submit(&ew, &[&p3, &a, &b]).unwrap();
            eng.readback(&mm, t0, &mut [&mut o_mm]).unwrap();
            eng.readback(&ew, t1, &mut [&mut o_ew]).unwrap();
        } else {
            let t = eng.submit_async(&mm, &[&ma, &mb]).unwrap();
            assert!(eng.wait_async(t, None).unwrap());
            eng.read_async(&mm, t, &mut [&mut o_mm]).unwrap();
        }
        assert_eq!(o_ew, first_ew, "frame {i}");
        assert_eq!(o_mm, first_mm, "frame {i}");
    }
    let hal1 = eng.context().device().get_internal_counters().hal;
    assert_eq!(eng.buffer_creations(), buffers);
    assert_eq!(eng.resource_creations(), resources);
    assert_eq!(hal1.buffers.read(), hal0.buffers.read());
    assert_eq!(hal1.buffer_memory.read(), hal0.buffer_memory.read());
    assert_eq!(hal1.bind_groups.read(), hal0.bind_groups.read());
    if eng.gpu_timing() {
        assert!(
            timed > FRAMES / 2,
            "GPU timing across chunks: {timed}/{FRAMES}"
        );
        eprintln!(
            "chunked: {} + {} dispatches per frame, GPU timing valid {timed}/{FRAMES}",
            ew.dispatch_count(),
            mm.dispatch_count()
        );
    } else {
        eprintln!("chunked: GPU timing unavailable on this adapter; allocation checks only");
    }
}

/// c = a + b with each tensor 1M elements larger than the WebGPU default
/// binding (128 MiB), so on adapters reporting that limit (lavapipe) the op
/// really is split across bindings; elsewhere it runs as one big binding.
/// Needs ~415 MiB of arena; reports and returns if the device can't hold it.
#[test]
fn elementwise_larger_than_default_binding() {
    let Some(ctx) = shared_context() else { return };
    let len: u32 = (128 << 20) / 4 + 1_000_000;
    let bytes = u64::from(len) * 4;
    let limits = ctx.limits();
    if 3 * bytes > limits.max_buffer_size {
        eprintln!(
            "big binding test: not run, needs {} B arena > max_buffer_size {}",
            3 * bytes,
            limits.max_buffer_size
        );
        return;
    }
    let cfg = RingConfig {
        frames_in_flight: 1,
        arena_bytes: 3 * bytes,
        upload_bytes: 2 * bytes,
        readback_bytes: bytes,
        max_dispatches: 16,
    };
    let Some(mut eng) = make_with(
        cfg,
        Guard::Exclusive(GPU_LOCK.write().unwrap_or_else(|p| p.into_inner())),
        EngineOptions::default(),
    ) else {
        return;
    };
    let mut g = Graph::new();
    let a = g.input(Shape::new(&[len]).unwrap()).unwrap();
    let b = g.input(Shape::new(&[len]).unwrap()).unwrap();
    let c = g.add(a, b).unwrap();
    g.mark_output(c).unwrap();
    let plan = eng.prepare(&g).unwrap();
    eprintln!(
        "big binding test: {len} elements ({bytes} B per tensor), window {} B, {} dispatch(es)",
        eng.binding_window_bytes(),
        plan.dispatch_count()
    );
    if eng.binding_window_bytes() < bytes {
        assert!(plan.dispatch_count() > 1);
    }
    let av: Vec<f32> = (0..len).map(|i| (i % 1000) as f32).collect();
    let bv: Vec<f32> = (0..len).map(|i| (i % 7) as f32 * 0.5).collect();
    let mut out = vec![f32::NAN; len as usize];
    eng.run(&plan, &[&av, &bv], &mut [&mut out]).unwrap();
    for (i, ((&o, &x), &y)) in out.iter().zip(&av).zip(&bv).enumerate() {
        assert_eq!(o, x + y, "element {i}");
    }
}

/// A second engine on the same device, with a different ring and binding
/// window, reuses the device's pipelines: no compute pipeline, shader module
/// or pipeline layout is created, it counts only its own bind groups, and it
/// still matches the CPU with both matmul kernels.
#[test]
fn engines_on_one_device_share_pipelines() {
    let Some(first) = engine_exclusive(RingConfig::default()) else {
        return;
    };
    let ctx = first.context().clone();
    let hal0 = ctx.device().get_internal_counters().hal;
    let frames = 3u32;
    let cfg = RingConfig {
        frames_in_flight: frames,
        arena_bytes: 1 << 20,
        upload_bytes: 1 << 20,
        readback_bytes: 1 << 20,
        max_dispatches: 256,
    };
    let mut second = {
        let _init = ENGINE_INIT.lock().unwrap_or_else(|p| p.into_inner());
        GpuEngine::new_with(
            ctx.clone(),
            cfg,
            EngineOptions {
                max_binding_bytes: Some(4096),
                ..EngineOptions::default()
            },
        )
        .unwrap()
    };
    let hal1 = ctx.device().get_internal_counters().hal;
    assert_eq!(hal1.compute_pipelines.read(), hal0.compute_pipelines.read());
    assert_eq!(hal1.shader_modules.read(), hal0.shader_modules.read());
    assert_eq!(hal1.pipeline_layouts.read(), hal0.pipeline_layouts.read());
    assert_eq!(
        hal1.bind_groups.read(),
        hal0.bind_groups.read() + frames as isize
    );
    assert_eq!(second.resource_creations(), u64::from(frames));
    assert_ne!(
        second.binding_window_bytes(),
        first.binding_window_bytes(),
        "the two engines should use different windows"
    );
    let (m, k, n) = (300u32, 20u32, 30u32);
    let a = data((m * k) as usize, 11);
    let b = data((k * n) as usize, 12);
    let want = cpu_matmul(m, k, n, &a, &b);
    for matmul in [MatmulKernel::Naive, MatmulKernel::Tiled] {
        let got = gpu_matmul(&mut second, PlanOptions { matmul }, m, k, n, &a, &b);
        assert_close(&got, &want, 1e-4);
    }
    drop(second);
    drop(first);
}

// ------------------------------------------------------------ budgeted ticks

/// Per-tick observations of one budgeted job.
#[derive(Default)]
struct TickLog {
    ticks: u32,
    submit_ticks: u32,
    dispatches: u32,
    /// (measured GPU ns, dispatches, estimated ns) of each finished slice.
    slices: Vec<(f64, u32, f64)>,
    /// Wall time of ticks that submitted a slice / that only polled.
    submit_wall_us: Vec<f64>,
    wait_wall_us: Vec<f64>,
}

/// Tick `ticket` until it is readable, like a game loop would (one tick,
/// then "the rest of the frame"). Panics after `max_ticks`.
fn tick_job(eng: &mut GpuEngine, ticket: AsyncTicket, budget: Duration, max_ticks: u32) -> TickLog {
    let mut log = TickLog {
        slices: Vec::with_capacity(4096),
        submit_wall_us: Vec::with_capacity(max_ticks as usize),
        wait_wall_us: Vec::with_capacity(max_ticks as usize),
        ..TickLog::default()
    };
    let mut est = 0.0;
    loop {
        assert!(
            log.ticks < max_ticks,
            "job not done after {max_ticks} ticks"
        );
        let t0 = Instant::now();
        let r: TickReport = eng.tick(budget).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6;
        log.ticks += 1;
        if let Some(ns) = r.previous_slice_gpu_ns {
            log.slices.push((ns, r.previous_slice_dispatches, est));
        }
        if r.dispatches > 0 {
            log.submit_ticks += 1;
            log.dispatches += r.dispatches;
            log.submit_wall_us.push(us);
            est = r.estimated_gpu_ns;
        } else {
            log.wait_wall_us.push(us);
        }
        if eng.poll_async(ticket).unwrap() {
            // Collect the last slice's time too (as the next frame's tick would).
            let r = eng.tick(budget).unwrap();
            if let Some(ns) = r.previous_slice_gpu_ns {
                log.slices.push((ns, r.previous_slice_dispatches, est));
            }
            return log;
        }
        // The rest of the game frame.
        std::thread::sleep(Duration::from_micros(200));
    }
}

fn pct(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return f64::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    s[(((s.len() - 1) as f64) * p).round() as usize]
}

fn stats(v: &[f64]) -> String {
    format!(
        "n={} p50={:.1} p95={:.1} max={:.1}",
        v.len(),
        pct(v, 0.5),
        pct(v, 0.95),
        pct(v, 1.0)
    )
}

const SLICES: SliceOptions = SliceOptions {
    max_elementwise_elems: 16384,
    max_matmul_macs: 65536,
};

/// A big plan run with a small per-tick budget is spread over many ticks and
/// gives bit-identical results to a synchronous run of the unsliced plan
/// (same kernels, same per-element summation order), and matches the CPU.
/// Reports the per-slice GPU time distribution after calibration and the
/// wall time of `tick()` itself, and checks that ticking creates no GPU
/// resources.
#[test]
fn budgeted_ticks_spread_work_and_match_sync() {
    let (m, k, n) = (512u32, 256u32, 384u32);
    let mn = (m * n) as usize;
    let cfg = RingConfig {
        frames_in_flight: 2,
        arena_bytes: ((m * k + k * n + 4 * m * n) * 4) as u64 + (1 << 16),
        upload_bytes: ((m * k + k * n + m * n) * 4) as u64,
        readback_bytes: (2 * m * n * 4) as u64,
        max_dispatches: 1024,
    };
    let Some(mut eng) = make_with(
        cfg,
        Guard::Exclusive(GPU_LOCK.write().unwrap_or_else(|p| p.into_inner())),
        EngineOptions {
            gpu_timing: true,
            ..EngineOptions::default()
        },
    ) else {
        return;
    };
    let timed = eng.gpu_timing();
    let g = chain_graph(m, k, n);
    let a = data((m * k) as usize, 21);
    let b = data((k * n) as usize, 22);
    let c = data(mn, 23);
    let inputs: [&[f32]; 3] = [&a, &b, &c];
    let mut cpu0 = vec![0.0; mn];
    let mut cpu1 = vec![0.0; mn];
    CpuExecutor::new(&g)
        .unwrap()
        .run(&g, &inputs, &mut [&mut cpu0, &mut cpu1])
        .unwrap();

    let whole = eng.prepare_with(&g, NAIVE).unwrap();
    let sliced = eng.prepare_sliced(&g, NAIVE, SLICES).unwrap();
    assert!(
        sliced.dispatch_count() >= 700,
        "{} dispatches",
        sliced.dispatch_count()
    );
    // Sync reference; also compiles (on WARP: JITs) every pipeline used.
    let mut want0 = vec![f32::NAN; mn];
    let mut want1 = vec![f32::NAN; mn];
    eng.run(&whole, &inputs, &mut [&mut want0, &mut want1])
        .unwrap();
    assert_close(&want0, &cpu0, 1e-4);
    assert_close(&want1, &cpu1, 1e-4);

    let budget = Duration::from_millis(1);
    let hal0 = eng.context().device().get_internal_counters().hal;
    let creations0 = eng.resource_creations();
    let mut logs = Vec::new();
    for job in 0..3 {
        let t = eng.submit_budgeted(&sliced, &inputs).unwrap();
        assert!(!eng.poll_async(t).unwrap());
        let log = tick_job(&mut eng, t, budget, 20_000);
        let mut got0 = vec![f32::NAN; mn];
        let mut got1 = vec![f32::NAN; mn];
        eng.read_async(&sliced, t, &mut [&mut got0, &mut got1])
            .unwrap();
        assert_eq!(got0, want0, "job {job}: out0 differs from the sync run");
        assert_eq!(got1, want1, "job {job}: out1 differs from the sync run");
        assert_eq!(log.dispatches as usize, sliced.dispatch_count());
        assert!(log.submit_ticks >= 2, "job {job}: one tick did everything");
        if timed {
            assert_eq!(log.slices.len() as u32, log.submit_ticks);
            let sum: f64 = log.slices.iter().map(|s| s.0).sum();
            let job_ns = eng.last_gpu_time_ns().expect("all slices measured");
            assert!((job_ns - sum).abs() <= 1e-6 * sum.max(1.0));
        } else {
            assert_eq!(eng.last_gpu_time_ns(), None);
        }
        logs.push(log);
    }
    let hal1 = eng.context().device().get_internal_counters().hal;
    assert_eq!(eng.resource_creations(), creations0);
    assert_eq!(hal1.buffers.read(), hal0.buffers.read());
    assert_eq!(hal1.buffer_memory.read(), hal0.buffer_memory.read());
    assert_eq!(hal1.bind_groups.read(), hal0.bind_groups.read());
    assert_eq!(hal1.query_sets.read(), hal0.query_sets.read());
    assert_eq!(hal1.compute_pipelines.read(), hal0.compute_pipelines.read());

    let model = eng.tick_cost_model();
    eprintln!(
        "tick budget: {} dispatches, budget {:.2} ms, gpu_timing {timed}, model {model:?}",
        sliced.dispatch_count(),
        budget.as_secs_f64() * 1e3
    );
    for (i, log) in logs.iter().enumerate() {
        let gpu_ms: Vec<f64> = log.slices.iter().map(|s| s.0 / 1e6).collect();
        let multi_ms: Vec<f64> = log
            .slices
            .iter()
            .filter(|s| s.1 > 1)
            .map(|s| s.0 / 1e6)
            .collect();
        let per_dispatch_us: Vec<f64> = log
            .slices
            .iter()
            .map(|s| s.0 / 1e3 / f64::from(s.1))
            .collect();
        let est_err: Vec<f64> = log
            .slices
            .iter()
            .filter(|s| s.2 > 0.0)
            .map(|s| s.0 / s.2)
            .collect();
        eprintln!(
            "tick budget job {i}: ticks {} (submitting {}, waiting {}), dispatches/slice avg {:.1}",
            log.ticks,
            log.submit_ticks,
            log.ticks - log.submit_ticks,
            f64::from(log.dispatches) / f64::from(log.submit_ticks)
        );
        eprintln!("tick budget job {i}: slice GPU ms: {}", stats(&gpu_ms));
        eprintln!(
            "tick budget job {i}: multi-dispatch slice GPU ms: {}",
            stats(&multi_ms)
        );
        eprintln!(
            "tick budget job {i}: GPU us per dispatch: {}",
            stats(&per_dispatch_us)
        );
        eprintln!(
            "tick budget job {i}: measured/estimated: {}",
            stats(&est_err)
        );
        eprintln!(
            "tick budget job {i}: tick wall us submitting: {}",
            stats(&log.submit_wall_us)
        );
        eprintln!(
            "tick budget job {i}: tick wall us waiting: {}",
            stats(&log.wait_wall_us)
        );
    }
    // Loose sanity bounds only; CI logs carry the real distribution.
    // tick() never waits for the GPU: even a submitting tick only encodes a
    // pass and submits it.
    let last = logs.last().unwrap();
    let all_wall: Vec<f64> = last
        .submit_wall_us
        .iter()
        .chain(&last.wait_wall_us)
        .copied()
        .collect();
    assert!(
        pct(&all_wall, 0.5) < 5_000.0,
        "median tick wall time {} us",
        pct(&all_wall, 0.5)
    );
    if timed {
        // After calibration, multi-dispatch slices are sized to the budget.
        let multi: Vec<f64> = last
            .slices
            .iter()
            .filter(|s| s.1 > 1)
            .map(|s| s.0)
            .collect();
        if !multi.is_empty() {
            let med = pct(&multi, 0.5);
            assert!(
                med <= 2.0 * budget.as_nanos() as f64,
                "median multi-dispatch slice {med} ns vs budget {budget:?}"
            );
        }
        assert!(model.calibrations > 0);
    }
}

/// Column-blocked tiled matmul (B and out with a row stride wider than the
/// block) and both kernels: budgeted results equal the unsliced sync run
/// bit for bit, including with a zero budget (one dispatch per tick). When
/// the matmul is K-split (partial sums accumulated in the output; always
/// with the small work cap), results match to a tolerance instead.
#[test]
fn budgeted_sliced_plans_match_unsliced_exactly() {
    let Some(mut eng) = engine(RingConfig {
        frames_in_flight: 2,
        arena_bytes: 1 << 21,
        upload_bytes: 1 << 20,
        readback_bytes: 1 << 20,
        max_dispatches: 4096,
    }) else {
        return;
    };
    let (m, k, n) = (200u32, 96u32, 150u32);
    let mn = (m * n) as usize;
    let g = chain_graph(m, k, n);
    let a = data((m * k) as usize, 31);
    let b = data((k * n) as usize, 32);
    let c = data(mn, 33);
    let inputs: [&[f32]; 3] = [&a, &b, &c];
    let mut cpu0 = vec![0.0; mn];
    let mut cpu1 = vec![0.0; mn];
    CpuExecutor::new(&g)
        .unwrap()
        .run(&g, &inputs, &mut [&mut cpu0, &mut cpu1])
        .unwrap();
    for opts in [NAIVE, TILED] {
        let whole = eng.prepare_with(&g, opts).unwrap();
        let mut want0 = vec![f32::NAN; mn];
        let mut want1 = vec![f32::NAN; mn];
        eng.run(&whole, &inputs, &mut [&mut want0, &mut want1])
            .unwrap();
        assert_close(&want0, &cpu0, 1e-4);
        // Caps below one row of tiles force column blocks for the tiled
        // kernel (64x64 tiles: one tile row = 64*150*96 MACs).
        for slices in [
            SliceOptions {
                max_elementwise_elems: 1000,
                max_matmul_macs: 64 * 64 * 96,
            },
            // 8x8 naive blocks or one 64x64 tiled tile, 16 deep: K-split.
            SliceOptions {
                max_elementwise_elems: 64,
                max_matmul_macs: 1024,
            },
        ] {
            let plan = eng.prepare_sliced(&g, opts, slices).unwrap();
            assert!(plan.dispatch_count() > whole.dispatch_count());
            // The small work cap always K-splits; the other one may too,
            // when the default dispatch cap requires it.
            let exact = plan.k_split_ops() == 0;
            if slices.max_matmul_macs == 1024 {
                assert!(!exact, "{opts:?} {slices:?}");
            }
            let same = |got: &[f32], want: &[f32], what: &str| {
                if exact {
                    assert_eq!(got, want, "{opts:?} {slices:?} {what}");
                } else {
                    assert_close(got, want, 1e-4);
                }
            };
            // A sliced plan also runs synchronously.
            let mut s0 = vec![f32::NAN; mn];
            let mut s1 = vec![f32::NAN; mn];
            eng.run(&plan, &inputs, &mut [&mut s0, &mut s1]).unwrap();
            same(&s0, &want0, "sync");
            same(&s1, &want1, "sync");
            for budget in [Duration::ZERO, Duration::from_micros(300)] {
                let t = eng.submit_budgeted(&plan, &inputs).unwrap();
                let log = tick_job(&mut eng, t, budget, 50_000);
                if budget.is_zero() {
                    assert_eq!(log.submit_ticks as usize, plan.dispatch_count());
                }
                let mut got0 = vec![f32::NAN; mn];
                let mut got1 = vec![f32::NAN; mn];
                eng.read_async(&plan, t, &mut [&mut got0, &mut got1])
                    .unwrap();
                same(&got0, &want0, "budgeted");
                same(&got1, &want1, "budgeted");
                if !exact {
                    // Same dispatches, same order: K-split budgeted results
                    // equal the K-split sync run bit for bit.
                    assert_eq!(got0, s0, "{opts:?} {slices:?} {budget:?}");
                }
            }
        }
    }
}

/// Ring-slot rules while budgeted jobs are in progress.
#[test]
fn budgeted_jobs_reserve_their_slot() {
    let cfg = RingConfig {
        frames_in_flight: 2,
        arena_bytes: 1 << 20,
        upload_bytes: 1 << 20,
        readback_bytes: 1 << 20,
        max_dispatches: 256,
    };
    let Some(mut eng) = engine(cfg) else {
        return;
    };
    let (m, k, n) = (64u32, 48u32, 40u32);
    let mn = (m * n) as usize;
    let g = chain_graph(m, k, n);
    let a = data((m * k) as usize, 41);
    let b = data((k * n) as usize, 42);
    let c = data(mn, 43);
    let inputs: [&[f32]; 3] = [&a, &b, &c];
    let plan = eng
        .prepare_sliced(
            &g,
            NAIVE,
            SliceOptions {
                max_elementwise_elems: 256,
                max_matmul_macs: 4096,
            },
        )
        .unwrap();
    assert!(plan.dispatch_count() >= 20);
    let mut want0 = vec![f32::NAN; mn];
    let mut want1 = vec![f32::NAN; mn];
    eng.run(&plan, &inputs, &mut [&mut want0, &mut want1])
        .unwrap();
    // A small, different frame to run beside the job.
    let small = ew_chain(1000, false);
    let sp = eng.prepare(&small).unwrap();
    let x = data(1000, 44);
    let y = data(1000, 45);
    let small_want: Vec<f32> = x.iter().zip(&y).map(|(x, y)| (x + y) * x).collect();
    let mut o0 = vec![0.0; mn];
    let mut o1 = vec![0.0; mn];
    let mut so = vec![0.0f32; 1000];

    let t = eng.submit_budgeted(&plan, &inputs).unwrap();
    assert_eq!(eng.budgeted_jobs_pending(), 1);
    assert!(!eng.poll_async(t).unwrap());
    assert!(!eng.wait_async(t, Some(Duration::from_millis(1))).unwrap());
    assert!(matches!(
        eng.read_async(&plan, t, &mut [&mut o0, &mut o1]),
        Err(CoreError::NotReady)
    ));
    let r = eng.tick(Duration::ZERO).unwrap();
    assert_eq!(r.dispatches, 1);
    assert!(!r.finished_submitting);
    assert_eq!(r.jobs_pending, 1);

    // Sync frames keep running on the other slot, interleaved with ticks.
    for i in 0..10 {
        eng.run(&sp, &[&x, &y], &mut [&mut so]).unwrap();
        assert_close(&so, &small_want, 1e-6);
        if i % 2 == 0 {
            eng.tick(Duration::ZERO).unwrap();
        }
    }
    // Async: the free slot takes one ticket, then everything is Busy.
    let at = eng.submit_async(&sp, &[&x, &y]).unwrap();
    assert!(matches!(
        eng.submit_async(&sp, &[&x, &y]),
        Err(CoreError::Busy)
    ));
    assert!(matches!(
        eng.run(&sp, &[&x, &y], &mut [&mut so]),
        Err(CoreError::Busy)
    ));
    assert!(matches!(
        eng.submit_budgeted(&plan, &inputs),
        Err(CoreError::Busy)
    ));
    assert!(eng.wait_async(at, None).unwrap());
    eng.read_async(&sp, at, &mut [&mut so]).unwrap();
    assert_close(&so, &small_want, 1e-6);

    // Finish the job; the ticket then works like any async ticket.
    let log = tick_job(&mut eng, t, Duration::ZERO, 10_000);
    assert!(log.submit_ticks >= 1);
    assert_eq!(eng.budgeted_jobs_pending(), 0);
    // Finished but unread: the slot is still reserved, other frames use
    // the other slot.
    for _ in 0..3 {
        eng.run(&sp, &[&x, &y], &mut [&mut so]).unwrap();
        assert_close(&so, &small_want, 1e-6);
    }
    let at = eng.submit_async(&sp, &[&x, &y]).unwrap();
    assert!(matches!(
        eng.submit_async(&sp, &[&x, &y]),
        Err(CoreError::Busy)
    ));
    // Read it (releasing could leave its slot draining, and the next
    // budgeted submit would then correctly report Busy).
    assert!(eng.wait_async(at, None).unwrap());
    eng.read_async(&sp, at, &mut [&mut so]).unwrap();
    assert_close(&so, &small_want, 1e-6);
    eng.read_async(&plan, t, &mut [&mut o0, &mut o1]).unwrap();
    assert_eq!(o0, want0);
    assert_eq!(o1, want1);
    assert!(matches!(eng.poll_async(t), Err(CoreError::StaleTicket)));
    assert!(matches!(
        eng.read_async(&plan, t, &mut [&mut o0, &mut o1]),
        Err(CoreError::StaleTicket)
    ));
    // Nothing left: tick is a no-op.
    let r = eng.tick(Duration::ZERO).unwrap();
    assert_eq!(
        (r.dispatches, r.jobs_pending, r.waiting_for_gpu),
        (0, 0, false)
    );

    // Release mid-job (with a slice in flight, and with none submitted yet).
    for ticks in [3u32, 0] {
        let t = eng.submit_budgeted(&plan, &inputs).unwrap();
        for _ in 0..ticks {
            eng.tick(Duration::ZERO).unwrap();
        }
        eng.release_async(t).unwrap();
        assert_eq!(eng.budgeted_jobs_pending(), 0);
        assert!(matches!(eng.poll_async(t), Err(CoreError::StaleTicket)));
        assert!(matches!(eng.release_async(t), Err(CoreError::StaleTicket)));
        let r = eng.tick(Duration::ZERO).unwrap();
        assert_eq!(r.dispatches, 0);
        // Both slots are usable again (the released one once it drains).
        for _ in 0..4 {
            eng.run(&sp, &[&x, &y], &mut [&mut so]).unwrap();
            assert_close(&so, &small_want, 1e-6);
        }
        assert_eq!(eng.async_in_flight(), 0);
    }

    // Two jobs at once: served oldest first, both correct.
    let t1 = eng.submit_budgeted(&plan, &inputs).unwrap();
    let t2 = eng.submit_budgeted(&plan, &inputs).unwrap();
    assert!(matches!(
        eng.submit_budgeted(&plan, &inputs),
        Err(CoreError::Busy)
    ));
    assert_eq!(eng.budgeted_jobs_pending(), 2);
    tick_job(&mut eng, t1, Duration::from_micros(100), 10_000);
    assert!(!eng.poll_async(t2).unwrap(), "second job started too early");
    tick_job(&mut eng, t2, Duration::from_micros(100), 10_000);
    for t in [t2, t1] {
        eng.read_async(&plan, t, &mut [&mut o0, &mut o1]).unwrap();
        assert_eq!(o0, want0);
        assert_eq!(o1, want1);
    }
}

/// With a single ring slot, a budgeted job blocks every other frame (Busy,
/// never a wait or a hang) until it is read.
#[test]
fn budgeted_job_on_single_slot_ring() {
    let Some(mut eng) = engine(RingConfig {
        frames_in_flight: 1,
        arena_bytes: 1 << 20,
        upload_bytes: 1 << 20,
        readback_bytes: 1 << 20,
        max_dispatches: 256,
    }) else {
        return;
    };
    let g = ew_chain(5000, true);
    let plan = eng
        .prepare_sliced(
            &g,
            NAIVE,
            SliceOptions {
                max_elementwise_elems: 512,
                ..SliceOptions::default()
            },
        )
        .unwrap();
    let p = data(3, 50);
    let x = data(5000, 51);
    let y = data(5000, 52);
    let want: Vec<f32> = x.iter().zip(&y).map(|(x, y)| (x + y) * x).collect();
    let mut out = vec![0.0f32; 5000];
    let t = eng.submit_budgeted(&plan, &[&p, &x, &y]).unwrap();
    assert!(matches!(
        eng.run(&plan, &[&p, &x, &y], &mut [&mut out]),
        Err(CoreError::Busy)
    ));
    assert!(matches!(
        eng.submit_async(&plan, &[&p, &x, &y]),
        Err(CoreError::Busy)
    ));
    assert!(matches!(
        eng.submit(&plan, &[&p, &x, &y]),
        Err(CoreError::Busy)
    ));
    tick_job(&mut eng, t, Duration::from_micros(50), 10_000);
    eng.read_async(&plan, t, &mut [&mut out]).unwrap();
    assert_close(&out, &want, 1e-6);
    eng.run(&plan, &[&p, &x, &y], &mut [&mut out]).unwrap();
    assert_close(&out, &want, 1e-6);
}

/// Per output element: (f64 reference, sum of |a_ik * b_kj|).
fn matmul_ref64(a: &[f32], b: &[f32], (m, k, n): (usize, usize, usize)) -> Vec<(f64, f64)> {
    let mut out = vec![(0.0, 0.0); m * n];
    for i in 0..m {
        for t in 0..k {
            let av = f64::from(a[i * k + t]);
            for j in 0..n {
                let p = av * f64::from(b[t * n + j]);
                let o = &mut out[i * n + j];
                o.0 += p;
                o.1 += p.abs();
            }
        }
    }
    out
}

/// Max |x - ref| / sum|a*b| (error relative to the magnitude of the terms).
fn rel_err(x: &[f32], r: &[(f64, f64)]) -> f64 {
    x.iter()
        .zip(r)
        .map(|(&v, &(want, scale))| (f64::from(v) - want).abs() / scale.max(1e-30))
        .fold(0.0, f64::max)
}

/// K-split matmuls (partial sums accumulated into the output across
/// dispatches) agree with an f64 reference, the CPU executor and the unsplit
/// GPU kernel for odd shapes and a huge K. Reruns of the same plan on reused
/// ring slots (output already holding old results) give the same bits, so
/// the first K slice initialises the output.
#[test]
fn k_split_matmul_matches_cpu_and_unsplit() {
    // (m, k, n, also tiled): the tiled kernel pads m and n to 64, so the
    // huge-K case would be ~1e9 padded MACs; it runs naive only.
    let shapes = [
        (37u32, 4099u32, 19u32, true),
        (65, 1031, 130, true),
        (3, 7, 5, true),
        (2, 262_147, 3, false),
    ];
    let bytes = shapes
        .iter()
        .map(|&(m, k, n, _)| u64::from(m * k + k * n + m * n) * 4)
        .max()
        .unwrap();
    let Some(mut eng) = engine(RingConfig {
        frames_in_flight: 2,
        arena_bytes: bytes + (1 << 16),
        upload_bytes: bytes,
        readback_bytes: 1 << 20,
        max_dispatches: 8192,
    }) else {
        return;
    };
    for (si, &(m, k, n, tiled_ok)) in shapes.iter().enumerate() {
        let g = matmul_graph(m, k, n);
        let a = data((m * k) as usize, 300 + si as u32);
        let b = data((k * n) as usize, 400 + si as u32);
        let inputs: [&[f32]; 2] = [&a, &b];
        let mn = (m * n) as usize;
        let r64 = matmul_ref64(&a, &b, (m as usize, k as usize, n as usize));
        let mut cpu = vec![0.0; mn];
        CpuExecutor::new(&g)
            .unwrap()
            .run(&g, &inputs, &mut [&mut cpu])
            .unwrap();
        let opts_list: &[PlanOptions] = if tiled_ok { &[NAIVE, TILED] } else { &[NAIVE] };
        for &opts in opts_list {
            let tiled = opts.matmul == MatmulKernel::Tiled;
            // About four K slices per output block.
            let quarter = u64::from(k.div_ceil(4));
            let macs = if tiled {
                64 * 64 * quarter.div_ceil(16) * 16
            } else {
                8 * 8 * quarter
            };
            let whole = eng.prepare_with(&g, opts).unwrap();
            let split = eng
                .prepare_capped(
                    &g,
                    opts,
                    Some(SliceOptions {
                        max_elementwise_elems: 1 << 16,
                        max_matmul_macs: macs,
                    }),
                    zephyr_ai_core::gpu::DEFAULT_DISPATCH_CAP,
                )
                .unwrap();
            assert_eq!(split.tiled_fallbacks(), 0);
            if !tiled || k > 16 {
                assert_eq!(split.k_split_ops(), 1, "{opts:?} {m}x{k}x{n}");
            }
            let mut unsplit = vec![f32::NAN; mn];
            eng.run(&whole, &inputs, &mut [&mut unsplit]).unwrap();
            let mut got = vec![f32::NAN; mn];
            eng.run(&split, &inputs, &mut [&mut got]).unwrap();
            // Reuse both ring slots with stale outputs in them.
            for _ in 0..3 {
                let mut again = vec![f32::NAN; mn];
                eng.run(&split, &inputs, &mut [&mut again]).unwrap();
                assert_eq!(again, got, "{opts:?} {m}x{k}x{n}: rerun differs");
            }
            let (e_split, e_whole, e_cpu) = (
                rel_err(&got, &r64),
                rel_err(&unsplit, &r64),
                rel_err(&cpu, &r64),
            );
            let max_abs = got
                .iter()
                .zip(&unsplit)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            let max_abs_cpu = got
                .iter()
                .zip(&cpu)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "k-split numerics {:?} {m}x{k}x{n}: {} dispatches (unsplit {}); max err / sum|a*b| vs f64: split {e_split:.3e}, unsplit {e_whole:.3e}, cpu {e_cpu:.3e}; max |split - unsplit| = {max_abs:.3e}, max |split - cpu| = {max_abs_cpu:.3e}",
                opts.matmul,
                split.dispatch_count(),
                whole.dispatch_count()
            );
            assert!(
                e_split <= 1e-5,
                "{opts:?} {m}x{k}x{n}: split error {e_split}"
            );
            assert_close(&got, &cpu, 1e-3);
        }
    }
}

/// Engine with GPU timing, alone on the device (timing tests).
fn timed_exclusive(cfg: RingConfig) -> Option<Gpu> {
    make_with(
        cfg,
        Guard::Exclusive(GPU_LOCK.write().unwrap_or_else(|p| p.into_inner())),
        EngineOptions {
            gpu_timing: true,
            ..EngineOptions::default()
        },
    )
}

/// Run a budgeted job with a zero budget (one dispatch per tick, so every
/// timed slice is exactly one dispatch). Returns per-dispatch GPU times (ns)
/// and the last tick report.
fn run_one_dispatch_per_tick(
    eng: &mut GpuEngine,
    plan: &zephyr_ai_core::gpu::GpuPlan,
    inputs: &[&[f32]],
    outputs: &mut [&mut [f32]],
) -> (Vec<f64>, TickReport) {
    let t = eng.submit_budgeted(plan, inputs).unwrap();
    let mut times = Vec::with_capacity(plan.dispatch_count() + 1);
    let mut ticks = 0u32;
    let last = loop {
        ticks += 1;
        assert!(ticks < 200_000, "job not done");
        let r = eng.tick(Duration::ZERO).unwrap();
        if let Some(ns) = r.previous_slice_gpu_ns {
            assert_eq!(r.previous_slice_dispatches, 1);
            // One dispatch: the attributed time is the measured time.
            assert_eq!(r.previous_slice_max_dispatch_ns, Some(ns));
            times.push(ns);
        }
        if eng.poll_async(t).unwrap() {
            let r2 = eng.tick(Duration::ZERO).unwrap();
            if let Some(ns) = r2.previous_slice_gpu_ns {
                times.push(ns);
                break r2;
            }
            break r;
        }
        // The rest of the game frame.
        std::thread::sleep(Duration::from_micros(200));
    };
    eng.read_async(plan, t, outputs).unwrap();
    (times, last)
}

/// With a tiny cap (250 us), every dispatch of a capped plan is estimated
/// under the cap (asserted, for every plan), results stay correct, and the
/// measured per-dispatch GPU time (one dispatch per tick, so the slice time
/// is the dispatch time) is printed as a distribution (p50/p95/p99/max,
/// count over the cap) per round. Covers matmul splitting (including the
/// tiled -> naive fallback where one tiled block cannot fit) and
/// element-wise chunking. If the watchdog counts an overrun or the plan
/// drifts out of the cap, it is re-prepared (at most 4 times), as an
/// application would. Timing is only gated by a 50 ms safety bound: the cap
/// is an estimate, and shared CI runners are noisy.
#[test]
fn dispatch_cap_bounds_measured_dispatch_time() {
    let (m, k, n) = (192u32, 160u32, 128u32);
    let mn = (m * n) as usize;
    let Some(mut eng) = timed_exclusive(RingConfig {
        frames_in_flight: 2,
        arena_bytes: ((m * k + k * n + 4 * m * n) * 4) as u64 + (1 << 16),
        upload_bytes: ((m * k + k * n + m * n) * 4) as u64,
        readback_bytes: (2 * m * n * 4) as u64,
        max_dispatches: 4096,
    }) else {
        return;
    };
    let timed = eng.gpu_timing();
    let g = chain_graph(m, k, n);
    let a = data((m * k) as usize, 51);
    let b = data((k * n) as usize, 52);
    let c = data(mn, 53);
    let inputs: [&[f32]; 3] = [&a, &b, &c];
    let mut cpu0 = vec![0.0; mn];
    let mut cpu1 = vec![0.0; mn];
    CpuExecutor::new(&g)
        .unwrap()
        .run(&g, &inputs, &mut [&mut cpu0, &mut cpu1])
        .unwrap();
    // Calibrate every kernel with ordinary budgeted jobs first.
    for opts in [NAIVE, TILED] {
        let cal = eng.prepare_sliced(&g, opts, SLICES).unwrap();
        for _ in 0..2 {
            let t = eng.submit_budgeted(&cal, &inputs).unwrap();
            tick_job(&mut eng, t, Duration::from_millis(1), 50_000);
            let mut o0 = vec![0.0; mn];
            let mut o1 = vec![0.0; mn];
            eng.read_async(&cal, t, &mut [&mut o0, &mut o1]).unwrap();
        }
    }
    let model = eng.tick_cost_model();
    eprintln!("dispatch cap: cost model after calibration: {model:?}");
    let cap = Duration::from_micros(250);
    let overruns0 = eng.cap_overruns();
    for opts in [NAIVE, TILED] {
        // The documented loop: run the capped plan; if the watchdog counted
        // an overrun or the plan is no longer estimated within the cap
        // (watchdog raise or calibration drift), re-prepare outside the hot
        // loop and run again. Every round is reported.
        const ROUNDS: u32 = 5;
        // 50 ms, 1/40 of the ~2 s Windows TDR, on a real GPU. A software
        // adapter (WARP, llvmpipe) runs on the shared CI CPU and has no TDR
        // to stay under; one scheduler hiccup there can pass 50 ms.
        let (adapter, software) = {
            let info = eng.context().adapter_info();
            let soft = info.device_type == wgpu::DeviceType::Cpu
                || info.name.contains("Basic Render Driver");
            (info.name.clone(), soft)
        };
        let safety_bound_ns: f64 = if software { 500e6 } else { 50e6 };
        // On a software adapter the calibrated model can say one dispatch of
        // this graph is slower than the cap allows within max_dispatches
        // (CapacityExceeded, seen on WARP and llvmpipe). That is the correct
        // answer for that machine, not a bug: a game would pick a larger cap,
        // and so does this test, doubling until the plan fits.
        let mut cap = cap;
        for round in 0..ROUNDS {
            let round_overruns0 = eng.cap_overruns();
            let plan = loop {
                match eng.prepare_capped(&g, opts, None, cap) {
                    Ok(p) => break p,
                    Err(CoreError::CapacityExceeded(_))
                        if software && cap < Duration::from_millis(64) =>
                    {
                        cap *= 2;
                        eprintln!("dispatch cap: {opts:?} round {round}: cap raised to {cap:?} on {adapter}");
                    }
                    Err(e) => panic!("{opts:?} round {round}: prepare_capped: {e}"),
                }
            };
            let cap_ns = cap.as_nanos() as f64;
            assert_eq!(plan.dispatch_cap(), Some(cap));
            let est_max = eng.estimated_max_dispatch_ns(&plan);
            assert!(
                est_max <= cap_ns * (1.0 + 1e-9),
                "estimate {est_max} ns over the cap"
            );
            let mut got0 = vec![f32::NAN; mn];
            let mut got1 = vec![f32::NAN; mn];
            let (times, last) =
                run_one_dispatch_per_tick(&mut eng, &plan, &inputs, &mut [&mut got0, &mut got1]);
            assert_close(&got0, &cpu0, 1e-4);
            assert_close(&got1, &cpu1, 1e-4);
            assert_eq!(last.cap_overruns, eng.cap_overruns());
            if !timed {
                eprintln!(
                    "dispatch cap {:?}: cap {cap:?}, {} dispatches, tiled fallbacks {}, K-split ops {}, est max {:.1} us; adapter has no timestamp queries, per-dispatch GPU time not measurable",
                    opts.matmul,
                    plan.dispatch_count(),
                    plan.tiled_fallbacks(),
                    plan.k_split_ops(),
                    est_max / 1e3
                );
                break;
            }
            assert_eq!(times.len(), plan.dispatch_count());
            let us: Vec<f64> = times.iter().map(|t| t / 1e3).collect();
            let over = times.iter().filter(|&&t| t > cap_ns).count();
            let (p99, max) = (pct(&times, 0.99), pct(&times, 1.0));
            let round_overruns = eng.cap_overruns() - round_overruns0;
            let within = eng.plan_within_cap(&plan);
            let refit = round + 1 < ROUNDS && (round_overruns > 0 || !within);
            eprintln!(
                "dispatch cap {:?} round {round}: cap {cap:?}, overhead {:.1} us, {} dispatches, tiled fallbacks {}, K-split ops {}, est max {:.1} us; measured per-dispatch GPU us: {}; over cap: {over}/{}; p99 {:.1} us; max / cap = {:.2}; watchdog overruns {} (this round {round_overruns}); plan within cap now: {within}; {}",
                opts.matmul,
                eng.tick_cost_model().dispatch_overhead_ns / 1e3,
                plan.dispatch_count(),
                plan.tiled_fallbacks(),
                plan.k_split_ops(),
                est_max / 1e3,
                stats(&us),
                times.len(),
                p99 / 1e3,
                max / cap_ns,
                eng.cap_overruns() - overruns0,
                if refit {
                    "re-preparing"
                } else {
                    "final"
                }
            );
            // Measured times are data (printed above), not a gate: on
            // shared CI runners (software rasterizers) a scheduler hiccup can
            // take one dispatch past the cap, and the cap is an estimate, not
            // preemption. The only timing assertion is a generous safety
            // bound far below the ~2 s Windows TDR.
            assert!(
                max <= safety_bound_ns,
                "round {round}: a dispatch took {max} ns (> {safety_bound_ns} ns, {})",
                adapter
            );
            if refit {
                continue;
            }
            break;
        }
    }
}

/// A deliberately wrong cost seed (1000x too fast) makes `prepare_capped`
/// build a dispatch far over the cap. The watchdog sees the measured time,
/// counts the overrun (tick report and engine), raises the kernel's
/// conservative rate, marks the plan as no longer within the cap, and a
/// re-prepared plan is cut finer. Works for tick slices and sync frames.
#[test]
fn watchdog_reacts_to_underestimated_cost() {
    let (m, k, n) = (160u32, 160u32, 160u32);
    let mn = (m * n) as usize;
    let Some(mut eng) = timed_exclusive(RingConfig {
        frames_in_flight: 2,
        arena_bytes: ((m * k + k * n + m * n) * 4) as u64 + (1 << 16),
        upload_bytes: ((m * k + k * n) * 4) as u64,
        readback_bytes: (m * n * 4) as u64,
        max_dispatches: 4096,
    }) else {
        return;
    };
    let g = matmul_graph(m, k, n);
    let a = data((m * k) as usize, 61);
    let b = data((k * n) as usize, 62);
    let inputs: [&[f32]; 2] = [&a, &b];
    let mut cpu = vec![0.0; mn];
    CpuExecutor::new(&g)
        .unwrap()
        .run(&g, &inputs, &mut [&mut cpu])
        .unwrap();
    let uncapped = eng.prepare_with(&g, NAIVE).unwrap();
    let mut probe_out = vec![0.0; mn];
    eng.run(&uncapped, &inputs, &mut [&mut probe_out]).unwrap();
    let cap = match eng.last_gpu_time_ns() {
        Some(ns) if ns > 0.0 => Duration::from_nanos(((ns * 0.4) as u64).max(1_000)),
        _ => Duration::from_millis(1),
    };
    let cap_ns = cap.as_nanos() as f64;
    let mut wrong = eng.tick_cost_model();
    wrong.add_ns_per_elem = 1e-6;
    wrong.mul_ns_per_elem = 1e-6;
    wrong.matmul_naive_ns_per_mac = 1e-6;
    wrong.matmul_tiled_ns_per_mac = 1e-6;
    wrong.conservative_ns_per_unit = [1e-6; zephyr_ai_core::gpu::TICK_KERNELS];
    wrong.dispatch_overhead_ns = 0.0;
    eng.set_tick_cost_model(wrong).unwrap();
    let bad = eng.prepare_capped(&g, NAIVE, None, cap).unwrap();
    assert_eq!(bad.dispatch_count(), 1, "wrong seed: one big dispatch");
    assert!(eng.plan_within_cap(&bad));
    let mut out = vec![f32::NAN; mn];
    let (times, last) = run_one_dispatch_per_tick(&mut eng, &bad, &inputs, &mut [&mut out]);
    assert_close(&out, &cpu, 1e-4);
    if !eng.gpu_timing() {
        assert_eq!(eng.cap_overruns(), 0);
        eprintln!(
            "watchdog: adapter has no timestamp queries; the watchdog is inactive (cap_overruns stays 0), prepare-time estimates are the only bound"
        );
        return;
    }
    let measured = times[0];
    assert!(
        measured > cap_ns,
        "test premise: the {m}x{k}x{n} naive matmul takes {measured} ns, not over {cap_ns}"
    );
    assert_eq!(last.cap_overruns, 1);
    assert_eq!(eng.cap_overruns(), 1);
    assert_eq!(last.worst_dispatch_ns, Some(measured));
    assert!(!eng.plan_within_cap(&bad), "overrun marks the plan");
    let raised = eng.tick_cost_model();
    let units = f64::from(m * k * n); // 160 is a multiple of the naive tile
    assert!(
        raised.conservative_ns_per_unit[2] >= measured / units,
        "conservative naive rate {} below measured {}",
        raised.conservative_ns_per_unit[2],
        measured / units
    );
    let good = eng.prepare_capped(&g, NAIVE, None, cap).unwrap();
    assert!(good.dispatch_count() > 1);
    assert!(eng.plan_within_cap(&good));
    let before = eng.cap_overruns();
    let mut out2 = vec![f32::NAN; mn];
    let (times2, _) = run_one_dispatch_per_tick(&mut eng, &good, &inputs, &mut [&mut out2]);
    assert_close(&out2, &cpu, 1e-4);
    let us: Vec<f64> = times2.iter().map(|t| t / 1e3).collect();
    eprintln!(
        "watchdog tick: wrong seed 1e-3 ns/MAC -> 1 dispatch measured {:.1} us vs cap {cap:?}; overruns 1; conservative naive rate raised to {:.3} ns/MAC (measured {:.3}); re-prepared: {} dispatches, per-dispatch GPU us {}, further overruns {}",
        measured / 1e3,
        raised.conservative_ns_per_unit[2],
        measured / units,
        good.dispatch_count(),
        stats(&us),
        eng.cap_overruns() - before
    );
    // Sync path: same reaction on a timed `run` of a capped plan.
    eng.set_tick_cost_model(wrong).unwrap();
    let bad2 = eng.prepare_capped(&g, NAIVE, None, cap).unwrap();
    assert_eq!(bad2.dispatch_count(), 1);
    let before = eng.cap_overruns();
    let mut out3 = vec![f32::NAN; mn];
    eng.run(&bad2, &inputs, &mut [&mut out3]).unwrap();
    assert_close(&out3, &cpu, 1e-4);
    assert_eq!(eng.cap_overruns(), before + 1, "sync frame overrun counted");
    assert!(!eng.plan_within_cap(&bad2));
    eprintln!(
        "watchdog sync: frame {:.1} us vs cap {cap:?}; overruns {} -> {}",
        eng.last_gpu_time_ns().unwrap_or(f64::NAN) / 1e3,
        before,
        eng.cap_overruns()
    );
}

/// Cap validation and clean rejection of what cannot fit.
#[test]
fn dispatch_cap_rejects_invalid_and_unsplittable() {
    let Some(mut eng) = engine(RingConfig {
        frames_in_flight: 2,
        arena_bytes: 1 << 20,
        upload_bytes: 1 << 20,
        readback_bytes: 1 << 20,
        max_dispatches: 64,
    }) else {
        return;
    };
    let g = chain_graph(16, 16, 16);
    for bad in [Duration::ZERO, Duration::from_millis(101)] {
        assert!(matches!(
            eng.prepare_capped(&g, NAIVE, None, bad),
            Err(CoreError::InvalidId(_))
        ));
    }
    assert!(eng
        .prepare_capped(&g, NAIVE, None, zephyr_ai_core::gpu::MAX_DISPATCH_CAP)
        .is_ok());
    // 1 ns cannot fit even one 8x8x1 naive block or 64 elements.
    assert_eq!(
        eng.prepare_capped(&g, TILED, None, Duration::from_nanos(1))
            .unwrap_err(),
        CoreError::CapacityExceeded("matmul cannot be split under the dispatch cap")
    );
    let mut ew = Graph::new();
    let x = ew.input(Shape::matrix(4, 4).unwrap()).unwrap();
    let y = ew.add(x, x).unwrap();
    ew.mark_output(y).unwrap();
    assert_eq!(
        eng.prepare_capped(&ew, NAIVE, None, Duration::from_nanos(1))
            .unwrap_err(),
        CoreError::CapacityExceeded("element-wise op cannot be split under the dispatch cap")
    );
    // Too many dispatches for max_dispatches under a small cap: clean error.
    let big = chain_graph(64, 64, 64);
    assert!(matches!(
        eng.prepare_capped(&big, NAIVE, None, Duration::from_micros(2)),
        Err(CoreError::CapacityExceeded(_))
    ));
    // A capped plan with the tiled kernel falls back to naive when one tiled
    // block (64x64x16 = 65536 padded MACs, prior 10 ns) cannot fit 300 us.
    let mut model = eng.tick_cost_model();
    model.calibrations = 0;
    eng.set_tick_cost_model(model).unwrap();
    let p = eng
        .prepare_capped(
            &chain_graph(16, 16, 16),
            TILED,
            None,
            Duration::from_micros(300),
        )
        .unwrap();
    assert_eq!(p.tiled_fallbacks(), 1);
    // Non-finite / non-positive cost models are rejected.
    let mut bad = eng.tick_cost_model();
    bad.matmul_tiled_ns_per_mac = f64::NAN;
    assert!(eng.set_tick_cost_model(bad).is_err());
    bad.matmul_tiled_ns_per_mac = 0.0;
    assert!(eng.set_tick_cost_model(bad).is_err());
    let mut bad_cons = eng.tick_cost_model();
    bad_cons.conservative_ns_per_unit[0] = f64::NAN;
    assert!(eng.set_tick_cost_model(bad_cons).is_err());
    bad_cons.conservative_ns_per_unit[0] = 0.0;
    assert!(eng.set_tick_cost_model(bad_cons).is_err());
}

/// Last-axis broadcast `add` / `add_bias` (`[.., n] + [n]` or `[1, .., n]`)
/// matches `cpu::add_bias` and `CpuExecutor` across rank 2/3/4 shapes, odd row
/// widths, long rows that must be column-sliced across a 4 KiB binding window,
/// sliced plans, and budgeted ticks.
#[test]
fn broadcast_add_bias_matches_cpu_across_shapes_windows_and_slices() {
    let cfg = RingConfig {
        frames_in_flight: 2,
        arena_bytes: 1 << 20,
        upload_bytes: 1 << 20,
        readback_bytes: 1 << 20,
        max_dispatches: 512,
    };
    let Some(mut eng) = make_with(
        cfg,
        Guard::Shared(GPU_LOCK.read().unwrap_or_else(|p| p.into_inner())),
        EngineOptions {
            max_binding_bytes: Some(4096),
            ..EngineOptions::default()
        },
    ) else {
        return;
    };
    for (a_dims, b_dims) in [
        (&[1u32, 1][..], &[1u32][..]),
        (&[7, 13], &[13]),
        (&[65, 63], &[1, 63]),
        (&[4, 17, 64], &[64]),
        (&[2, 3, 5, 37], &[1, 1, 37]),
        // 1500 cols = 6000 B > 4096 B window: forces column slicing of both A and bias.
        (&[3, 1500], &[1500]),
    ] {
        let sa = Shape::new(a_dims).unwrap();
        let sb = Shape::new(b_dims).unwrap();
        let mut g = Graph::new();
        let va = g.input(sa).unwrap();
        let vb = g.input(sb).unwrap();
        let vo = g.add_bias(va, vb).unwrap();
        g.mark_output(vo).unwrap();

        let a = data(sa.numel(), 700 + sa.numel() as u32);
        let b = data(sb.numel(), 800 + sb.numel() as u32);
        let mut want = vec![0.0f32; sa.numel()];
        zephyr_ai_core::cpu::add_bias(&a, &b, &mut want).unwrap();
        let mut cpu_out = vec![0.0f32; sa.numel()];
        CpuExecutor::new(&g)
            .unwrap()
            .run(&g, &[&a, &b], &mut [&mut cpu_out])
            .unwrap();
        assert_eq!(want, cpu_out);

        let plan = eng.prepare(&g).unwrap();
        assert_eq!(plan.fused_ops(), 0);
        let mut got = vec![f32::NAN; sa.numel()];
        eng.run(&plan, &[&a, &b], &mut [&mut got]).unwrap();
        assert_close(&got, &want, 1e-6);

        let sliced = eng
            .prepare_sliced(
                &g,
                NAIVE,
                SliceOptions {
                    max_elementwise_elems: 128,
                    max_matmul_macs: 4096,
                },
            )
            .unwrap();
        let t = eng.submit_budgeted(&sliced, &[&a, &b]).unwrap();
        tick_job(&mut eng, t, Duration::from_micros(50), 10_000);
        let mut bgot = vec![f32::NAN; sa.numel()];
        eng.read_async(&sliced, t, &mut [&mut bgot]).unwrap();
        assert_eq!(bgot, got, "a_dims={a_dims:?} b_dims={b_dims:?}");
    }
}

/// Fused `MatMul + Bias + ReLU` (`matmul -> add_bias -> relu`):
/// - collapses the 3-node subgraph into 1 matmul dispatch (`plan.fused_ops() == 1`)
///   when intermediate values have a single consumer and are not graph outputs;
/// - elides both intermediate `[m, n]` tensors from the arena;
/// - leaves the subgraph unfused (`plan.fused_ops() == 0`) when either
///   intermediate is a graph output or has another consumer;
/// - matches `cpu::matmul_bias_relu`, `CpuExecutor`, and unfused GPU execution
///   across Naive and Tiled kernels, 4 KiB binding windows, K-split dispatches,
///   and budgeted ticks.
#[test]
fn fused_matmul_bias_relu_elides_intermediates_and_matches_cpu_and_unfused() {
    let cfg = RingConfig {
        frames_in_flight: 2,
        arena_bytes: 8 << 20,
        upload_bytes: 4 << 20,
        readback_bytes: 4 << 20,
        max_dispatches: 2048,
    };
    let Some(mut eng) = timed_exclusive(cfg) else {
        return;
    };
    for &(m, k, n) in &[
        (1u32, 1u32, 1u32),
        (13, 19, 7),
        (64, 64, 64),
        (65, 96, 130),
        (130, 70, 90),
    ] {
        let (mu, ku, nu) = (m as usize, k as usize, n as usize);
        let a = data(mu * ku, 900 + m);
        let b = data(ku * nu, 950 + k);
        let bias = data(nu, 990 + n);
        let mut cpu_ref = vec![0.0f32; mu * nu];
        zephyr_ai_core::cpu::matmul_bias_relu(&a, &b, &bias, &mut cpu_ref, mu, ku, nu).unwrap();

        // Graph 1: fused via `matmul_bias_relu` helper.
        let mut gf = Graph::new();
        let va = gf.input(Shape::matrix(m, k).unwrap()).unwrap();
        let vb = gf.input(Shape::matrix(k, n).unwrap()).unwrap();
        let vbias = gf.input(Shape::new(&[n]).unwrap()).unwrap();
        let vout = gf.matmul_bias_relu(va, vb, vbias).unwrap();
        gf.mark_output(vout).unwrap();

        // Graph 2: unfused because the pre-ReLU sum is also marked as an output.
        let mut gu = Graph::new();
        let ua = gu.input(Shape::matrix(m, k).unwrap()).unwrap();
        let ub = gu.input(Shape::matrix(k, n).unwrap()).unwrap();
        let ubias = gu.input(Shape::matrix(1, n).unwrap()).unwrap();
        let umm = gu.matmul(ua, ub).unwrap();
        let uadd = gu.add(umm, ubias).unwrap();
        let uout = gu.relu(uadd).unwrap();
        gu.mark_output(uout).unwrap();
        gu.mark_output(uadd).unwrap();

        let inputs: [&[f32]; 3] = [&a, &b, &bias];
        for opts in [NAIVE, TILED] {
            let pf = eng.prepare_with(&gf, opts).unwrap();
            let pu = eng.prepare_with(&gu, opts).unwrap();
            assert_eq!(pf.fused_ops(), 1, "{opts:?} {m}x{k}x{n}");
            assert_eq!(pf.dispatch_count(), 1, "{opts:?} {m}x{k}x{n}");
            assert_eq!(pu.fused_ops(), 0, "{opts:?} {m}x{k}x{n}");
            assert_eq!(pu.dispatch_count(), 3, "{opts:?} {m}x{k}x{n}");

            let mut out_f = vec![f32::NAN; mu * nu];
            eng.run(&pf, &inputs, &mut [&mut out_f]).unwrap();
            let mut out_u = vec![f32::NAN; mu * nu];
            let mut out_uadd = vec![f32::NAN; mu * nu];
            eng.run(&pu, &inputs, &mut [&mut out_u, &mut out_uadd])
                .unwrap();

            // Unsliced fused vs unfused GPU execute identical arithmetic per cell.
            assert_eq!(out_f, out_u, "{opts:?} {m}x{k}x{n}: fused != unfused");
            assert_close(&out_f, &cpu_ref, 1e-4);

            // Force K-split on the fused plan: bias + ReLU must only run on the
            // final K slice, never on partial sums.
            let k_split = eng
                .prepare_sliced(
                    &gf,
                    opts,
                    SliceOptions {
                        max_elementwise_elems: 64,
                        max_matmul_macs: 1024,
                    },
                )
                .unwrap();
            assert_eq!(k_split.fused_ops(), 1);
            if k > 16 {
                assert_eq!(k_split.k_split_ops(), 1, "{opts:?} {m}x{k}x{n}");
            }
            let mut out_ks = vec![f32::NAN; mu * nu];
            eng.run(&k_split, &inputs, &mut [&mut out_ks]).unwrap();
            assert_close(&out_ks, &cpu_ref, 1e-4);

            let t = eng.submit_budgeted(&k_split, &inputs).unwrap();
            tick_job(&mut eng, t, Duration::from_micros(100), 20_000);
            let mut out_budget = vec![f32::NAN; mu * nu];
            eng.read_async(&k_split, t, &mut [&mut out_budget]).unwrap();
            assert_eq!(out_budget, out_ks);
        }
    }

    // Benchmark 512x512x512 fused (1 dispatch) vs unfused (3 dispatches: MatMul + Add + ReLU).
    let (m, k, n) = (512u32, 512u32, 512u32);
    let (mu, ku, nu) = (m as usize, k as usize, n as usize);
    let a = data(mu * ku, 1001);
    let b = data(ku * nu, 1002);
    let bias = data(nu, 1003);
    let inputs: [&[f32]; 3] = [&a, &b, &bias];
    let mut gf = Graph::new();
    let va = gf.input(Shape::matrix(m, k).unwrap()).unwrap();
    let vb = gf.input(Shape::matrix(k, n).unwrap()).unwrap();
    let vbias = gf.input(Shape::new(&[n]).unwrap()).unwrap();
    let vout = gf.matmul_bias_relu(va, vb, vbias).unwrap();
    gf.mark_output(vout).unwrap();

    let mut gu = Graph::new();
    let ua = gu.input(Shape::matrix(m, k).unwrap()).unwrap();
    let ub = gu.input(Shape::matrix(k, n).unwrap()).unwrap();
    let ubias = gu.input(Shape::new(&[n]).unwrap()).unwrap();
    let umm = gu.matmul(ua, ub).unwrap();
    let uadd = gu.add_bias(umm, ubias).unwrap();
    let uout = gu.relu(uadd).unwrap();
    gu.mark_output(uout).unwrap();
    // Second consumer of `umm` prevents fusion while keeping 1 output copy.
    let ukeep = gu.relu(umm).unwrap();
    let _ = ukeep;

    let pf = eng.prepare_with(&gf, TILED).unwrap();
    let pu = eng.prepare_with(&gu, TILED).unwrap();
    assert_eq!((pf.fused_ops(), pf.dispatch_count()), (1, 1));
    assert_eq!((pu.fused_ops(), pu.dispatch_count()), (0, 4));

    // Also compare against a 3-dispatch unfused plan (mark `uadd` output vs elided).
    let mut gu3 = Graph::new();
    let ua3 = gu3.input(Shape::matrix(m, k).unwrap()).unwrap();
    let ub3 = gu3.input(Shape::matrix(k, n).unwrap()).unwrap();
    let ubias3 = gu3.input(Shape::new(&[n]).unwrap()).unwrap();
    let umm3 = gu3.matmul(ua3, ub3).unwrap();
    let uadd3 = gu3.add_bias(umm3, ubias3).unwrap();
    let uout3 = gu3.relu(uadd3).unwrap();
    gu3.mark_output(uout3).unwrap();
    gu3.mark_output(uadd3).unwrap();
    let pu3 = eng.prepare_with(&gu3, TILED).unwrap();
    assert_eq!((pu3.fused_ops(), pu3.dispatch_count()), (0, 3));

    let mut out_f = vec![0.0f32; mu * nu];
    let mut out_u = vec![0.0f32; mu * nu];
    let mut out_u2 = vec![0.0f32; mu * nu];
    for _ in 0..3 {
        eng.run(&pf, &inputs, &mut [&mut out_f]).unwrap();
        eng.run(&pu3, &inputs, &mut [&mut out_u, &mut out_u2])
            .unwrap();
    }
    assert_eq!(out_f, out_u);
    if eng.gpu_timing() {
        let mut f_us = Vec::with_capacity(15);
        let mut u_us = Vec::with_capacity(15);
        for _ in 0..15 {
            eng.run(&pf, &inputs, &mut [&mut out_f]).unwrap();
            if let Some(ns) = eng.last_gpu_time_ns() {
                f_us.push(ns / 1e3);
            }
            eng.run(&pu3, &inputs, &mut [&mut out_u, &mut out_u2])
                .unwrap();
            if let Some(ns) = eng.last_gpu_time_ns() {
                u_us.push(ns / 1e3);
            }
        }
        eprintln!(
            "fused vs unfused 512x512x512 tiled: fused (1 dispatch) GPU us [{}], unfused (3 dispatches) GPU us [{}], p50 speedup {:.2}x",
            stats(&f_us),
            stats(&u_us),
            pct(&u_us, 0.50) / pct(&f_us, 0.50).max(1e-9),
        );
    }
    drop(eng);

    // Arena elision proof + 4 KiB binding window test:
    // Inputs: A (32x32 = 4096 B), B (32x32 = 4096 B), bias (32 = 128 B) -> 8320 B.
    // Fused output: 32x32 = 4096 B. Total with elision = 12,416 B (fits in 16 KiB arena).
    // Without elision (2 extra 32x32 intermediates = +8192 B) -> 20,608 B (> 16 KiB arena).
    let tight_cfg = RingConfig {
        frames_in_flight: 1,
        arena_bytes: 16 * 1024,
        upload_bytes: 16 * 1024,
        readback_bytes: 16 * 1024,
        max_dispatches: 64,
    };
    let Some(mut tight_eng) = make_with(
        tight_cfg,
        Guard::Shared(GPU_LOCK.read().unwrap_or_else(|p| p.into_inner())),
        EngineOptions {
            max_binding_bytes: Some(4096),
            ..EngineOptions::default()
        },
    ) else {
        return;
    };
    let mut g_tight = Graph::new();
    let ta = g_tight.input(Shape::matrix(32, 32).unwrap()).unwrap();
    let tb = g_tight.input(Shape::matrix(32, 32).unwrap()).unwrap();
    let tbias = g_tight.input(Shape::new(&[32]).unwrap()).unwrap();
    let tout = g_tight.matmul_bias_relu(ta, tb, tbias).unwrap();
    g_tight.mark_output(tout).unwrap();
    let p_tight = tight_eng.prepare_with(&g_tight, NAIVE).unwrap();
    assert_eq!(p_tight.fused_ops(), 1);
    let xa = data(32 * 32, 1101);
    let xb = data(32 * 32, 1102);
    let xbias = data(32, 1103);
    let mut got_tight = vec![0.0f32; 32 * 32];
    let mut want_tight = vec![0.0f32; 32 * 32];
    zephyr_ai_core::cpu::matmul_bias_relu(&xa, &xb, &xbias, &mut want_tight, 32, 32, 32).unwrap();
    tight_eng
        .run(&p_tight, &[&xa, &xb, &xbias], &mut [&mut got_tight])
        .unwrap();
    assert_close(&got_tight, &want_tight, 1e-5);

    // Same graph with intermediate marked as output cannot elide -> exceeds 16 KiB arena.
    let mut g_unelided = Graph::new();
    let ua = g_unelided.input(Shape::matrix(32, 32).unwrap()).unwrap();
    let ub = g_unelided.input(Shape::matrix(32, 32).unwrap()).unwrap();
    let ubias = g_unelided.input(Shape::new(&[32]).unwrap()).unwrap();
    let umm = g_unelided.matmul(ua, ub).unwrap();
    let uadd = g_unelided.add_bias(umm, ubias).unwrap();
    let uout = g_unelided.relu(uadd).unwrap();
    g_unelided.mark_output(uout).unwrap();
    g_unelided.mark_output(umm).unwrap();
    assert_eq!(
        tight_eng.prepare_with(&g_unelided, NAIVE).unwrap_err(),
        CoreError::CapacityExceeded("graph does not fit in one arena segment")
    );
}

#[test]
fn brain_batch_and_max_batch_gpu() {
    // 3-layer brain: 4 features -> 8 hidden -> 6 hidden -> 3 actions
    let weights_len = (4 * 8 + 8) + (8 * 6 + 6) + (6 * 3 + 3);
    let mut weights = data(weights_len, 3001);
    // Give action 1 on the final layer a huge bias (+20.0) so its raw score is ~1.0
    // before masking, proving `mask == 0` never wins on GPU even when raw score is highest.
    let last_b_off = weights_len - 3;
    weights[last_b_off] = 0.0;
    weights[last_b_off + 1] = 20.0;
    weights[last_b_off + 2] = 0.25;

    let brain = zephyr_ai_core::Brain::new(
        1,
        1,
        zephyr_ai_core::brain::BRAIN_MAX_ABI_VERSION,
        vec!["hp".into(), "ammo".into(), "cover".into(), "threat".into()],
        vec!["safe_hold".into(), "masked_ult".into(), "flank".into()],
        &[8, 6],
        weights,
        1,
        0.55,
        0,
    )
    .unwrap();
    let brain = zephyr_ai_core::Brain::from_bytes(&brain.to_bytes()).unwrap();

    let cfg = RingConfig {
        frames_in_flight: 2,
        arena_bytes: 16 * 1024,
        upload_bytes: 8 * 1024,
        readback_bytes: 4 * 1024,
        max_dispatches: 64,
    };
    let max_b = brain.max_batch(&cfg);
    assert!(max_b >= 8, "expected reasonable max_batch, got {max_b}");

    let Some(mut eng) = engine(cfg) else {
        return;
    };
    let before_bufs = eng.buffer_creations();
    let before_cfg = eng.ring_config();

    // 1. `max_b + 1` must fail with `CapacityExceeded` and leave ring size & buffers unchanged.
    let g_over = brain.build_graph(max_b + 1).unwrap();
    assert!(matches!(
        eng.prepare(&g_over),
        Err(CoreError::CapacityExceeded(_))
    ));
    assert_eq!(eng.ring_config(), before_cfg);
    assert_eq!(eng.buffer_creations(), before_bufs);

    // 2. `max_b` must succeed in `prepare`, fuse both hidden layers, and run identically
    // via `run` and via budgeted `tick` matching `Brain::eval_cpu`.
    let g_ok = brain.build_graph(max_b).unwrap();
    let plan = eng.prepare(&g_ok).unwrap();
    assert_eq!(
        plan.fused_ops(),
        2,
        "both hidden layers must fuse matmul+bias+relu"
    );

    let features = data((max_b * brain.feature_count()) as usize, 3002);
    let mut mask = vec![1.0f32; (max_b * brain.action_count()) as usize];
    for r in 0..max_b as usize {
        // Mask out action 1 (which has the +20.0 bias) on every even row;
        // on row 2, also mask out action 0 (safe) so only action 2 is legal.
        if r % 2 == 0 {
            mask[r * 3 + 1] = 0.0;
        }
        if r == 2 {
            mask[r * 3] = 0.0;
        }
    }

    let mut cpu_scores = vec![0.0f32; (max_b * brain.action_count()) as usize];
    let mut cpu_actions = vec![0u32; max_b as usize];
    brain
        .eval_cpu(&features, &mask, &mut cpu_scores, &mut cpu_actions, max_b)
        .unwrap();

    let mut bound: [&[f32]; 16] = [&[]; 16];
    let n_in = brain
        .bind_inputs(&features, &mask, max_b, &mut bound)
        .unwrap();

    // Synchronous run:
    let mut gpu_scores = vec![0.0f32; (max_b * brain.action_count()) as usize];
    let mut gpu_actions = vec![99u32; max_b as usize];
    eng.run(&plan, &bound[..n_in], &mut [&mut gpu_scores])
        .unwrap();
    brain
        .select_actions(&mask, &mut gpu_scores, &mut gpu_actions, max_b)
        .unwrap();
    assert_close(&gpu_scores, &cpu_scores, 1e-5);
    assert_eq!(gpu_actions, cpu_actions);

    // Budgeted `tick` run:
    let mut tick_scores = vec![0.0f32; (max_b * brain.action_count()) as usize];
    let mut tick_actions = vec![99u32; max_b as usize];
    let t = eng.submit_budgeted(&plan, &bound[..n_in]).unwrap();
    // The tick limit only catches a hang: on a software adapter (WARP) the
    // slices are slow and the job is polled many times while it waits.
    tick_job(&mut eng, t, Duration::from_micros(200), 50_000);
    eng.read_async(&plan, t, &mut [&mut tick_scores]).unwrap();
    brain
        .select_actions(&mask, &mut tick_scores, &mut tick_actions, max_b)
        .unwrap();
    assert_close(&tick_scores, &cpu_scores, 1e-5);
    assert_eq!(tick_actions, cpu_actions);

    // Verify mask-0 never won on any even row (where action 1 was masked out),
    // and row 2 picked action 2 (the only legal action).
    for r in (0..max_b as usize).step_by(2) {
        assert_eq!(tick_scores[r * 3 + 1], 0.0);
        assert_ne!(tick_actions[r], 1, "masked action 1 must never win");
    }
    assert_eq!(tick_actions[2], 2);
    assert_eq!(eng.buffer_creations(), before_bufs);
}

// ------------------------------------------------------------- warmup (step 5)

/// `warmup` runs every kernel pipeline (both matmul kernels, the row ops and
/// the three softmax passes) on a fresh engine, creates no GPU buffers,
/// leaves the ring empty, and the first real plan afterwards runs correctly.
/// The first/second-run times are printed as data: on a real driver the first
/// run of a pipeline is where the compile hitch lands.
#[test]
fn warmup_runs_every_kernel_once_and_creates_nothing() {
    let Some(mut eng) = engine_exclusive(RingConfig::default()) else {
        return;
    };
    let buffers0 = eng.buffer_creations();
    let hal0 = eng.context().device().get_internal_counters().hal;
    let frames0 = eng.ring_stats().frames;
    let rep = eng.warmup().unwrap();
    assert_eq!(rep.graphs as usize, WARMUP_GRAPHS);
    // add, mul, matmul x2, relu, row sum = 1 dispatch each; softmax = 3; twice.
    assert_eq!(rep.dispatches, 2 * (6 + 3));
    assert!(rep.wall_ns > 0);
    for g in 0..WARMUP_GRAPHS {
        assert!(
            rep.first_run_ns[g] > 0 && rep.second_run_ns[g] > 0,
            "{rep:?}"
        );
    }
    assert_eq!(&rep.first_run_ns[WARMUP_GRAPHS..], &[0; 8 - WARMUP_GRAPHS]);
    assert_eq!(
        eng.buffer_creations(),
        buffers0,
        "warmup created GPU buffers"
    );
    let hal1 = eng.context().device().get_internal_counters().hal;
    assert_eq!(hal1.compute_pipelines.read(), hal0.compute_pipelines.read());
    assert_eq!(hal1.shader_modules.read(), hal0.shader_modules.read());
    assert_eq!(eng.ring_stats().frames, frames0 + 2 * WARMUP_GRAPHS as u64);
    let names = [
        "add",
        "mul",
        "matmul naive",
        "matmul tiled",
        "relu",
        "row sum",
        "softmax",
    ];
    for (g, name) in names.iter().enumerate() {
        eprintln!(
            "warmup {name:<13}: first run {:8.1} us, second {:8.1} us",
            rep.first_run_ns[g] as f64 / 1e3,
            rep.second_run_ns[g] as f64 / 1e3
        );
    }
    // Play after the warmup: a real plan still matches the CPU.
    let g = chain_graph(16, 24, 8);
    let plan = eng.prepare(&g).unwrap();
    let (a, b, c) = (data(16 * 24, 11), data(24 * 8, 12), data(16 * 8, 13));
    let mut o0 = vec![0.0; 16 * 8];
    let mut o1 = vec![0.0; 16 * 8];
    eng.run(&plan, &[&a, &b, &c], &mut [&mut o0, &mut o1])
        .unwrap();
    let mut w0 = vec![0.0; 16 * 8];
    let mut w1 = vec![0.0; 16 * 8];
    CpuExecutor::new(&g)
        .unwrap()
        .run(&g, &[&a, &b, &c], &mut [&mut w0, &mut w1])
        .unwrap();
    assert_close(&o0, &w0, 1e-4);
    assert_close(&o1, &w1, 1e-4);
    // A second warmup is harmless (same counts, nothing created).
    let rep2 = eng.warmup().unwrap();
    assert_eq!(rep2.dispatches, rep.dispatches);
    assert_eq!(eng.buffer_creations(), buffers0);
}

#[test]
fn measured_cutoff_is_consistent_and_set_on_the_thinker() {
    let Some(mut eng) = engine(RingConfig::default()) else {
        return;
    };
    let brain =
        zephyr_ai_core::Brain::from_text(include_str!("../../../examples/sample_role.brain"))
            .unwrap();
    let mut th = zephyr_ai_core::CpuThinker::new(&brain, 4096, 0).unwrap();
    assert_eq!(th.gpu_cutoff_rows(), u32::MAX);
    let rep = eng.measure_cutoff(&brain, &mut th, 2048, 3).unwrap();
    assert_eq!(rep.runs, 3);
    assert!(rep.gpu_max_batch >= 2048, "{rep:?}");
    // 64, 128, ..., 2048 = 6 sizes.
    assert_eq!(rep.sizes_measured, 6, "{rep:?}");
    let n = rep.sizes_measured as usize;
    for i in 0..n {
        assert_eq!(rep.rows[i], 64 << i);
        assert!(rep.cpu_ns[i] > 0 && rep.gpu_ns[i] > 0, "{rep:?}");
    }
    assert_eq!(&rep.rows[n..], &[0; zephyr_ai_core::gpu::CUTOFF_SIZES - 6]);
    // The cutoff is a measured size (or never), the GPU wins from it on, and
    // the thinker has it.
    assert_eq!(th.gpu_cutoff_rows(), rep.cutoff_rows);
    if rep.cutoff_rows != u32::MAX {
        let i = rep.rows[..n]
            .iter()
            .position(|&r| r == rep.cutoff_rows)
            .expect("the cutoff is one of the measured sizes");
        assert!((i..n).all(|j| rep.gpu_ns[j] < rep.cpu_ns[j]), "{rep:?}");
        assert!(i == 0 || rep.gpu_ns[i - 1] >= rep.cpu_ns[i - 1], "{rep:?}");
        assert!(th.should_use_gpu(rep.cutoff_rows));
        assert!(!th.should_use_gpu(rep.cutoff_rows - 1));
    } else {
        assert!(!th.should_use_gpu(4096));
    }
    println!(
        "cutoff: {} (rows {:?} cpu {:?} gpu {:?})",
        rep.cutoff_rows,
        &rep.rows[..n],
        &rep.cpu_ns[..n],
        &rep.gpu_ns[..n]
    );
    // A thinker too small for 64 rows, or a ring too small: nothing measured.
    let mut tiny = zephyr_ai_core::CpuThinker::new(&brain, 32, 0).unwrap();
    let rep = eng.measure_cutoff(&brain, &mut tiny, 4096, 1).unwrap();
    assert_eq!((rep.sizes_measured, rep.cutoff_rows), (0, u32::MAX));
    assert_eq!(tiny.gpu_cutoff_rows(), u32::MAX);
}

#[test]
fn styled_binding_runs_each_style_slice_on_the_gpu() {
    // Step 7 on the GPU profile: the same graph scores a style group with that
    // style's weight slice, matching the CPU thinker's style scoring.
    let Some(mut eng) = engine(RingConfig::default()) else {
        return;
    };
    let text = "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.1\n\
        switch_cost = 0.0\nsafe_action = hold\nsurvive_action = flee\nfeatures = hp, threat\n\
        styles = calm, aggressive\n\naction hold\n  bias 0.5\n\
        action advance\n  feature hp 1.0\n  feature threat -2.0\naction flee\n  feature threat 1.0\n\n\
        style aggressive\n  advance feature threat 0.5\n  advance bias 1.0\n";
    let brain = zephyr_ai_core::Brain::from_text(text).unwrap();
    let rows = 64u32;
    let features: Vec<f32> = (0..rows as usize)
        .flat_map(|r| [(r % 10) as f32 * 0.1, (r % 7) as f32 * 0.25])
        .collect();
    let mask = vec![1.0f32; rows as usize * 3];
    let graph = brain.build_graph(rows).unwrap();
    let plan = eng.prepare(&graph).unwrap();
    let mut by_style = Vec::new();
    for style in 0..2u32 {
        let mut bound: [&[f32]; 16] = [&[]; 16];
        let n = brain
            .bind_inputs_styled(style, &features, &mask, rows, &mut bound)
            .unwrap();
        let mut scores = vec![0.0f32; rows as usize * 3];
        eng.run(&plan, &bound[..n], &mut [&mut scores]).unwrap();
        let mut actions = vec![0u32; rows as usize];
        brain
            .select_actions(&mask, &mut scores, &mut actions, rows)
            .unwrap();
        by_style.push(actions);
    }
    assert_ne!(
        by_style[0], by_style[1],
        "the aggressive slice decides differently"
    );
    // The CPU thinker with style_id set agrees row for row.
    let mut th = zephyr_ai_core::CpuThinker::new(&brain, rows, 0).unwrap();
    for style in 0..2u32 {
        let cands: Vec<zephyr_ai_core::NpcCandidates> = (0..rows)
            .map(|r| {
                let mut c = zephyr_ai_core::NpcCandidates {
                    npc_id: r,
                    style_id: style,
                    legal_count: 3,
                    target_mask: 1,
                    ..zephyr_ai_core::NpcCandidates::default()
                };
                c.legal_verbs[..3].copy_from_slice(&[0, 1, 2]);
                c
            })
            .collect();
        let mut dec = vec![zephyr_ai_core::Decision::default(); rows as usize];
        th.think_batch(&brain, 1, None, &features, 0, &cands, &mut dec, rows)
            .unwrap();
        let cpu: Vec<u32> = dec.iter().map(|d| d.action_id).collect();
        assert_eq!(cpu, by_style[style as usize], "style {style}");
    }
    let mut bound: [&[f32]; 16] = [&[]; 16];
    assert!(matches!(
        brain.bind_inputs_styled(2, &features, &mask, rows, &mut bound),
        Err(CoreError::InvalidId(_))
    ));
}

/// The GPU profile returns the same three ids (rules). The layers run on the
/// GPU, the decision on the CPU with the CPU thinker's code, so verb, target
/// and waypoint are the CPU thinker's for every row whose top two verbs are
/// not within the GPU's floating-point noise; those rows are counted.
#[test]
fn gpu_thinker_returns_the_cpu_thinkers_three_ids() {
    use zephyr_ai_core::gpu::GpuThinker;
    use zephyr_ai_core::{Brain, CpuThinker, Decision, NpcCandidates, ObservationAdapter, NO_ID};
    let Some(mut eng) = engine(RingConfig::default()) else {
        return;
    };
    // A generated text role (one layer) and, below, a programmatic brain with
    // two hidden layers, so the fused matmul+bias+ReLU layers run too.
    fn role(f: usize, a: usize) -> (String, String) {
        let feats: Vec<String> = (0..f).map(|i| format!("f{i}")).collect();
        let mut b = format!(
            "brain_version = 1\nschema_version = 1\nconfidence_threshold = 0.2\nswitch_cost = 0.5\n\
             safe_action = act0\nsurvive_action = act1\nfeatures = {}\ntarget_features = d0, d1, d2, d3\n\
             styles = base, hot\n\n",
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
        b.push_str("\nstyle hot\n  act1 bias 0.7\n  act2 feature f1 1.5\n");
        let mut ad = String::from("schema_version = 1\n");
        for name in &feats {
            ad.push_str(&format!(
                "map raw_{name} -> {name} scale=0.01 bias=0.0 default=0.5\n"
            ));
        }
        (b, ad)
    }
    let sample = (
        include_str!("../../../examples/sample_role.brain").to_owned(),
        include_str!("../../../examples/sample_role.adapter").to_owned(),
    );
    // The sample role with response curves: the GPU path scores the curve
    // columns the thinker fills, the same as the CPU path.
    let curved = (
        sample
            .0
            .replacen(
                "  feature threat_level 1.5\n",
                "  feature threat_level 8.0 curve logistic mid=1.8 k=12\n  feature cover_dist 1.0 curve points 0.0:0.0 0.5:0.1 1.0:1.0\n",
                1,
            )
            .replacen(
                "  feature cover_dist -1.0\n",
                "  feature cover_dist -1.0 curve clamp lo=0.0 hi=0.6\n",
                1,
            ),
        sample.1.clone(),
    );
    let mut total_rows = 0usize;
    let mut total_ties = 0usize;
    for (name, (bt, at), rows) in [
        ("sample role", sample, 1024u32),
        ("sample role with curves", curved, 1024u32),
        ("role 32f x 16a", role(32, 16), 4096u32),
    ] {
        let brain = Brain::from_text(&bt).unwrap();
        let adapter = ObservationAdapter::from_text(&at, &brain).unwrap();
        let f = adapter.num_fields() as usize;
        let a = brain.action_count() as usize;
        let b = rows as usize;
        let raw: Vec<f32> = (0..b * f)
            .map(|i| {
                if i % 97 == 5 {
                    f32::INFINITY // a corrupt field: the row fails on both paths
                } else {
                    ((i * 37) % 101) as f32 * 0.7
                }
            })
            .collect();
        let cands: Vec<NpcCandidates> = (0..b)
            .map(|r| {
                let mut c = NpcCandidates {
                    npc_id: r as u32,
                    interrupt: u32::from(r % 17 == 3),
                    trace_sample: u32::from(r % 4 == 0),
                    style_id: (r % 3 == 0) as u32,
                    last_verb_id: if r % 5 == 0 { NO_ID } else { (r % a) as u32 },
                    target_mask: if r % 23 == 7 { 0 } else { 0b111 },
                    waypoint_mask: 0b11,
                    ..NpcCandidates::default()
                };
                c.target_ids[..3].copy_from_slice(&[70, 80, 90]);
                c.target_scores[..3].copy_from_slice(&[0.1, (r % 3) as f32 * 0.4, 0.5]);
                c.waypoint_ids = [50, 51, 0, 0, 0, 0, 0, 0];
                c.waypoint_costs = [(r % 2) as f32, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
                // Legal list: every verb except one, reversed; row 11 mod 29: nothing legal.
                let legal: Vec<u32> = (0..a)
                    .rev()
                    .filter(|&v| v != (r % a) || r % 2 == 0)
                    .map(|v| v as u32)
                    .collect();
                c.legal_count = if r % 29 == 11 { 0 } else { legal.len() as u32 };
                c.legal_verbs[..legal.len()].copy_from_slice(&legal);
                for (k, x) in c.target_features.iter_mut().enumerate() {
                    *x = ((r + k) % 7) as f32 * 0.5;
                }
                c
            })
            .collect();
        let prev = Decision {
            verb_id: 1,
            action_id: 1,
            target_id: 3,
            waypoint_id: 4,
            score: 0.25,
        };
        let mut th = CpuThinker::new(&brain, rows, rows).unwrap();
        let mut cpu = vec![prev; b];
        let rc = th
            .think_batch(&brain, 9, Some(&adapter), &raw, f, &cands, &mut cpu, rows)
            .unwrap();
        // The CPU's margin between its two best legal verbs, per row.
        let mut margin = vec![f32::INFINITY; b];
        for r in 0..b {
            if let Some(sc) = th.row_scores(r as u32) {
                let mut best = f32::NEG_INFINITY;
                let mut second = f32::NEG_INFINITY;
                let lc = cands[r].legal_count as usize;
                for &v in &cands[r].legal_verbs[..lc] {
                    let p = sc[v as usize];
                    if p > best {
                        second = best;
                        best = p;
                    } else if p > second {
                        second = p;
                    }
                }
                margin[r] = best - second;
            }
        }
        let cpu_traces = th.traces().to_vec();
        assert!(rc.rows_failed > 0 && rc.rows_no_legal > 0, "{rc:?}");

        let mut gt = GpuThinker::new(&eng, &brain, rows).unwrap();
        let mut gpu = vec![prev; b];
        let rg = gt
            .think_batch(
                &mut eng,
                &brain,
                &mut th,
                9,
                Some(&adapter),
                &raw,
                f,
                &cands,
                &mut gpu,
                rows,
            )
            .unwrap();
        assert_eq!(rg.used_gpu, 1);
        assert_eq!(gt.passes(), 2, "two styles present: two GPU passes");
        assert_eq!(
            (
                rg.rows_processed,
                rg.rows_failed,
                rg.rows_no_legal,
                rg.state_version
            ),
            (rc.rows_processed, rc.rows_failed, rc.rows_no_legal, 9)
        );
        let mut ties = 0usize;
        for r in 0..b {
            let (c, g) = (cpu[r], gpu[r]);
            let same = (c.verb_id, c.action_id, c.target_id, c.waypoint_id)
                == (g.verb_id, g.action_id, g.target_id, g.waypoint_id);
            if !same {
                assert!(
                    margin[r] < 1e-3,
                    "{name} row {r}: ids differ with a CPU margin of {}: cpu {c:?} gpu {g:?}",
                    margin[r]
                );
                ties += 1;
            } else {
                assert!(
                    (c.score - g.score).abs() < 1e-3,
                    "{name} row {r}: {c:?} vs {g:?}"
                );
            }
        }
        // Traces carry the same ids too (same rows sampled, same reasons).
        let gpu_traces = th.traces();
        assert_eq!(gpu_traces.len(), cpu_traces.len());
        for (t, u) in gpu_traces.iter().zip(&cpu_traces) {
            assert_eq!((t.npc_id, t.style_id), (u.npc_id, u.style_id));
            if margin[t.npc_id as usize] >= 1e-3 {
                assert_eq!(
                    (
                        t.action_id,
                        t.target_id,
                        t.waypoint_id,
                        t.reason,
                        t.top_feature_id
                    ),
                    (
                        u.action_id,
                        u.target_id,
                        u.waypoint_id,
                        u.reason,
                        u.top_feature_id
                    )
                );
            }
        }
        println!(
            "gpu thinker, {name}: {b} rows, {} GPU passes, {ties} rows differ (all CPU near-ties), gpu {:.3} ms vs cpu {:.3} ms",
            gt.passes(),
            rg.measured_cpu_ns as f64 / 1e6,
            rc.measured_cpu_ns as f64 / 1e6
        );
        assert!(ties * 1000 <= b, "{name}: {ties} of {b} rows differ");
        total_rows += b;
        total_ties += ties;

        // A smaller batch pads the plan; a bigger one is refused; a wrong brain too.
        let mut small = vec![prev; 7];
        gt.think_batch(
            &mut eng,
            &brain,
            &mut th,
            1,
            Some(&adapter),
            &raw[..7 * f],
            f,
            &cands[..7],
            &mut small,
            7,
        )
        .unwrap();
        for r in 0..7 {
            if margin[r] >= 1e-3 {
                assert_eq!(
                    (small[r].action_id, small[r].target_id),
                    (cpu[r].action_id, cpu[r].target_id)
                );
            }
        }
        let mut gt_small = GpuThinker::new(&eng, &brain, 8).unwrap();
        assert!(matches!(
            gt_small.think_batch(
                &mut eng,
                &brain,
                &mut th,
                1,
                Some(&adapter),
                &raw[..9 * f],
                f,
                &cands[..9],
                &mut gpu[..9],
                9
            ),
            Err(zephyr_ai_core::CoreError::CapacityExceeded(_))
        ));
        assert!(GpuThinker::new(&eng, &brain, 0).is_err());
    }
    println!("gpu thinker: {total_ties} of {total_rows} rows differ from the CPU thinker, all CPU near-ties");

    // Hidden layers: 6 features -> 16 -> 9 -> 5 actions (ReLU layers on the GPU).
    let wl = (6 * 16 + 16) + (16 * 9 + 9) + (9 * 5 + 5);
    let weights: Vec<f32> = (0..wl)
        .map(|i| ((i * 31) % 17) as f32 / 8.0 - 1.0)
        .collect();
    let deep = Brain::new(
        1,
        1,
        zephyr_ai_core::brain::BRAIN_MAX_ABI_VERSION,
        (0..6).map(|i| format!("f{i}")).collect(),
        (0..5).map(|i| format!("a{i}")).collect(),
        &[16, 9],
        weights,
        1,
        0.2,
        0,
    )
    .unwrap();
    let rows = 512u32;
    let b = rows as usize;
    let feats: Vec<f32> = (0..b * 6)
        .map(|i| ((i * 13) % 23) as f32 * 0.1 - 1.0)
        .collect();
    let cands: Vec<NpcCandidates> = (0..b)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                last_verb_id: (r % 5) as u32,
                target_mask: 1,
                waypoint_mask: 1,
                legal_count: 5,
                ..NpcCandidates::default()
            };
            c.legal_verbs[..5].copy_from_slice(&[0, 1, 2, 3, 4]);
            c
        })
        .collect();
    let mut th = CpuThinker::new(&deep, rows, 0).unwrap();
    let mut cpu = vec![Decision::default(); b];
    let mut gpu = vec![Decision::default(); b];
    th.think_batch(&deep, 1, None, &feats, 0, &cands, &mut cpu, rows)
        .unwrap();
    let mut margin = vec![f32::INFINITY; b];
    for (r, m) in margin.iter_mut().enumerate() {
        if let Some(sc) = th.row_scores(r as u32) {
            let mut v: Vec<f32> = sc.to_vec();
            v.sort_by(|x, y| y.partial_cmp(x).unwrap());
            *m = v[0] - v[1];
        }
    }
    let mut gt = GpuThinker::new(&eng, &deep, rows).unwrap();
    gt.think_batch(
        &mut eng, &deep, &mut th, 1, None, &feats, 0, &cands, &mut gpu, rows,
    )
    .unwrap();
    let mut ties = 0;
    for r in 0..b {
        if (cpu[r].action_id, cpu[r].target_id) != (gpu[r].action_id, gpu[r].target_id) {
            assert!(
                margin[r] < 1e-3,
                "deep row {r}: {:?} vs {:?}",
                cpu[r],
                gpu[r]
            );
            ties += 1;
        }
    }
    println!("gpu thinker, 6->16->9->5 brain: {b} rows, {ties} rows differ (CPU near-ties)");
    assert!(ties * 100 <= b);
    // A brain of the same feature/action/style counts but other hidden layers
    // is refused before anything runs.
    let other = Brain::new(
        1,
        1,
        zephyr_ai_core::brain::BRAIN_MAX_ABI_VERSION,
        (0..6).map(|i| format!("f{i}")).collect(),
        (0..5).map(|i| format!("a{i}")).collect(),
        &[12],
        vec![0.1; (6 * 12 + 12) + (12 * 5 + 5)],
        1,
        0.2,
        0,
    )
    .unwrap();
    assert!(matches!(
        gt.think_batch(&mut eng, &other, &mut th, 1, None, &feats, 0, &cands, &mut gpu, rows),
        Err(zephyr_ai_core::CoreError::ShapeMismatch(_))
    ));
}

/// Hot-swap on the GPU profile: the GPU thinker uploads the live brain's
/// weights on every call, so a staged pair goes live at `flip` with no
/// re-preparation, and the GPU decides as the CPU does before and after.
/// (The handoff's "no GPU profile for hot-swap" limit, lifted.)
#[test]
fn gpu_thinker_follows_a_hot_swap() {
    use zephyr_ai_core::gpu::GpuThinker;
    use zephyr_ai_core::{
        Brain, BrainSlots, CpuThinker, Decision, NpcCandidates, ObservationAdapter,
    };
    let Some(mut eng) = engine(RingConfig::default()) else {
        return;
    };
    let brain_txt = include_str!("../../../examples/sample_role.brain");
    let adapter_txt = include_str!("../../../examples/sample_role.adapter");
    let brain = Brain::from_text(brain_txt).unwrap();
    let adapter = ObservationAdapter::from_text(adapter_txt, &brain).unwrap();
    let f = adapter.num_fields() as usize;
    let rows = 256u32;
    let b = rows as usize;
    // Plausible rows: health %, rounds, cover m, danger 0..1, objective 0..1.
    let raw: Vec<f32> = (0..b * f)
        .map(|i| {
            let (r, k) = (i / f, i % f);
            match k {
                0 => ((r * 7) % 101) as f32,
                1 => ((r * 3) % 11) as f32,
                2 => (r % 6) as f32,
                3 => (r % 7) as f32 * 0.15,
                _ => (r % 4) as f32 * 0.25,
            }
        })
        .collect();
    let cands: Vec<NpcCandidates> = (0..b)
        .map(|r| {
            let mut c = NpcCandidates {
                npc_id: r as u32,
                last_verb_id: (r % 4) as u32,
                target_mask: 0b11,
                waypoint_mask: 1,
                legal_count: 4,
                ..NpcCandidates::default()
            };
            c.target_ids[..2].copy_from_slice(&[70, 80]);
            c.target_scores[1] = 0.6;
            c.legal_verbs[..4].copy_from_slice(&[0, 1, 2, 3]);
            c.target_features[4] = (r % 5) as f32;
            c
        })
        .collect();
    let mut slots = BrainSlots::new(
        brain.clone(),
        adapter.clone(),
        &raw[..4 * f],
        f,
        &cands[..4],
    )
    .unwrap();
    let mut th = CpuThinker::new(&brain, rows, 0).unwrap();
    let mut gt = GpuThinker::new(&eng, &brain, rows).unwrap();
    let same_as_cpu = |eng: &mut zephyr_ai_core::gpu::GpuEngine,
                       gt: &mut GpuThinker,
                       th: &mut CpuThinker,
                       s: &BrainSlots|
     -> Vec<Decision> {
        let mut cpu = vec![Decision::default(); b];
        let mut gpu = vec![Decision::default(); b];
        th.think_batch(
            s.live_brain(),
            1,
            Some(s.live_adapter()),
            &raw,
            f,
            &cands,
            &mut cpu,
            rows,
        )
        .unwrap();
        gt.think_batch(
            eng,
            s.live_brain(),
            th,
            1,
            Some(s.live_adapter()),
            &raw,
            f,
            &cands,
            &mut gpu,
            rows,
        )
        .unwrap();
        let differ = cpu
            .iter()
            .zip(&gpu)
            .filter(|(c, g)| (c.action_id, c.target_id) != (g.action_id, g.target_id))
            .count();
        assert!(
            differ * 100 <= b,
            "{differ} of {b} rows differ from the CPU"
        );
        gpu
    };
    let before = same_as_cpu(&mut eng, &mut gt, &mut th, &slots);
    // Stage a brain that favours advancing, flip, decide again on the GPU:
    // the same plan, the new weights, decisions changed with the CPU's.
    // Flank gets a huge ammo weight: a row with ammo now flanks instead.
    let edited = brain_txt.replacen(
        "  feature ammo_ratio 1.0\n",
        "  feature ammo_ratio 9.0\n",
        1,
    );
    assert_ne!(edited, brain_txt);
    let rep = slots.stage_text(&edited, adapter_txt).unwrap();
    assert!(slots.flip());
    let after = same_as_cpu(&mut eng, &mut gt, &mut th, &slots);
    let changed = before
        .iter()
        .zip(&after)
        .filter(|(x, y)| x.action_id != y.action_id)
        .count();
    println!(
        "gpu hot-swap: stage replayed {} rows ({} changed), flip changed {changed} of {b} GPU decisions",
        rep.replay_rows, rep.changed_rows
    );
    assert!(
        changed > 0,
        "the new weights must show in the GPU's decisions"
    );
    // A pair with other layer shapes is refused by the stage, so the GPU plan
    // can never meet a brain it was not built for through a swap.
    let other = edited.replacen(
        "features = hp_ratio, ammo_ratio, cover_dist, threat_level, goal_progress",
        "features = hp_ratio, ammo_ratio, cover_dist, threat_level",
        1,
    );
    assert!(slots.stage_text(&other, adapter_txt).is_err());
}
