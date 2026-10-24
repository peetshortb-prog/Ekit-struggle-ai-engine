//! Heap allocations made by `GpuEngine::tick`, measured with a counting
//! global allocator (own test binary, so the allocator is process-wide and
//! only this test runs in it).
//!
//! The engine's own tick code allocates nothing; wgpu allocates internally
//! when it encodes and submits a command buffer and registers a map callback.
//! This test reports those numbers and checks that ticking does not grow the
//! heap: live bytes after many jobs return to the same level.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::time::Duration;

use uae_core::gpu::{
    ContextOptions, EngineOptions, GpuContext, GpuEngine, PlanOptions, RingConfig, SliceOptions,
};
use uae_core::{CoreError, Graph, Shape};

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
            if std::env::var("UAE_REQUIRE_GPU").as_deref() == Ok("1") {
                panic!("UAE_REQUIRE_GPU=1 but no adapter: {msg}");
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
    let c = g.input(Shape::matrix(m, n).unwrap()).unwrap();
    let ab = g.matmul(a, b).unwrap();
    let o = g.add(ab, c).unwrap();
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
    let (xa, xb, xc) = (
        data((m * k) as usize, 1),
        data((k * n) as usize, 2),
        data((m * n) as usize, 3),
    );
    let inputs: [&[f32]; 3] = [&xa, &xb, &xc];
    let mut out = vec![0.0f32; (m * n) as usize];
    let mut submit_allocs = [0u64; HIST];
    let mut wait_allocs = [0u64; HIST];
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
        eng.read_async(&plan, t, &mut [&mut out]).unwrap();
        eng.tick(Duration::ZERO).unwrap();
        live_after.push(LIVE.load(Ordering::Relaxed));
    }
    let (sn, sp50, smax) = summary(&submit_allocs);
    let (wn, wp50, wmax) = summary(&wait_allocs);
    eprintln!(
        "tick allocs: submitting ticks n={sn} p50={sp50} max={smax}; waiting ticks n={wn} p50={wp50} max={wmax}"
    );
    eprintln!("tick allocs: live heap bytes after each job: {live_after:?}");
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
}
