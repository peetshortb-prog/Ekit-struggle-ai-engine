//! GPU integration tests. Each test skips (prints `SKIP` and passes) when no
//! adapter is available, unless `UAE_REQUIRE_GPU=1` is set, in which case a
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

use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use uae_core::gpu::{ContextOptions, GpuContext, GpuEngine, MatmulKernel, PlanOptions, RingConfig};
use uae_core::graph::CpuExecutor;
use uae_core::{CoreError, Graph, Shape};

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
        let r = GpuContext::new_headless(&ContextOptions::default());
        if let Ok(c) = &r {
            let info = c.adapter_info();
            eprintln!("GPU adapter: {} ({:?})", info.name, info.backend);
        }
        r
    });
    match ctx {
        Ok(c) => Some(c.clone()),
        Err(CoreError::NoAdapter(msg)) => {
            if std::env::var("UAE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("UAE_REQUIRE_GPU=1 but no adapter: {msg}");
            }
            eprintln!("SKIP: no GPU adapter ({msg})");
            None
        }
        Err(e) => panic!("GPU context init failed: {e}"),
    }
}

fn make(cfg: RingConfig, guard: Guard) -> Option<Gpu> {
    let ctx = shared_context()?;
    let eng = {
        let _init = ENGINE_INIT.lock().unwrap_or_else(|p| p.into_inner());
        GpuEngine::new(ctx, cfg).unwrap_or_else(|e| panic!("engine init failed: {e}"))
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
    uae_core::cpu::matmul(a, b, &mut out, m as usize, k as usize, n as usize).unwrap();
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
