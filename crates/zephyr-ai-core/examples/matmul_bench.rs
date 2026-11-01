//! Naive vs tiled matmul (plus elementwise add/mul) timing on square matrices.
//!
//! ```sh
//! cargo run --release -p zephyr-ai-core --example matmul_bench [--min-ms N] [sizes...]
//! ```
//!
//! Two times are reported per row:
//!
//! * `e2e ms`: one full `GpuEngine::run` (upload of the inputs through the
//!   ring, the dispatch, readback of the output), wall clock on the CPU.
//! * `gpu ms`: GPU-only time of the frame's compute pass from timestamp
//!   queries (`ComputePassTimestampWrites` at pass begin/end, resolved and
//!   scaled by `Queue::get_timestamp_period`). Mean over the timed
//!   iterations, with the median in brackets. Printed as `n/a` when the
//!   adapter has no `TIMESTAMP_QUERY`.
//!
//! Each row repeats until at least `--min-ms` (default 1000) and 3 iterations.
//! On Mesa's lavapipe or WARP (CPU rasterizers) the numbers say nothing
//! about real GPUs.

use std::time::{Duration, Instant};

use zephyr_ai_core::gpu::{
    ContextOptions, EngineOptions, GpuEngine, GpuPlan, MatmulKernel, PlanOptions, RingConfig,
};
use zephyr_ai_core::{Graph, Shape};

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

struct Row {
    iters: u32,
    e2e: Duration,
    /// (mean, median) GPU ns over the iterations that had a valid sample.
    gpu: Option<(f64, f64)>,
    gpu_samples: usize,
}

/// Run `plan` repeatedly. `samples` is reused across rows (cleared, never
/// shrunk); its capacity is reserved by the caller.
fn time_plan(
    eng: &mut GpuEngine,
    plan: &GpuPlan,
    inputs: &[&[f32]],
    out: &mut [f32],
    min: Duration,
    samples: &mut Vec<f64>,
) -> Result<Row, Box<dyn std::error::Error>> {
    eng.run(plan, inputs, &mut [&mut *out])?; // warm-up
    samples.clear();
    let mut iters = 0u32;
    let start = Instant::now();
    while iters < 3 || start.elapsed() < min {
        eng.run(plan, inputs, &mut [&mut *out])?;
        if let Some(ns) = eng.last_gpu_time_ns() {
            samples.push(ns);
        }
        iters += 1;
    }
    let e2e = start.elapsed() / iters;
    let gpu = if samples.is_empty() {
        None
    } else {
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        samples.sort_by(f64::total_cmp);
        let mid = samples.len() / 2;
        let median = if samples.len().is_multiple_of(2) {
            (samples[mid - 1] + samples[mid]) / 2.0
        } else {
            samples[mid]
        };
        Some((mean, median))
    };
    Ok(Row {
        iters,
        e2e,
        gpu,
        gpu_samples: samples.len(),
    })
}

fn print_row(s: u32, name: &str, r: &Row, flops: f64, speedup: &str) {
    let gpu = match r.gpu {
        Some((mean, median)) => format!("{:.3} [{:.3}]", mean / 1e6, median / 1e6),
        None => "n/a".into(),
    };
    let gflops = match r.gpu {
        Some((mean, _)) if mean > 0.0 => format!("{:.2}", flops / mean),
        _ => "-".into(),
    };
    println!(
        "{:>6} {:>7} {:>6} {:>10.3} {:>20} {:>8} {:>10} {:>8}",
        s,
        name,
        r.iters,
        r.e2e.as_secs_f64() * 1e3,
        gpu,
        r.gpu_samples,
        gflops,
        speedup
    );
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut min = Duration::from_secs(1);
    let mut sizes: Vec<u32> = Vec::new();
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--min-ms" {
            let v: u64 = args.next().ok_or("--min-ms needs a value")?.parse()?;
            min = Duration::from_millis(v);
        } else {
            sizes.push(a.parse()?);
        }
    }
    if sizes.is_empty() {
        sizes = vec![256, 512, 1024];
    }
    let max = u64::from(*sizes.iter().max().unwrap_or(&1));
    let mat = max * max * 4;
    let cfg = RingConfig {
        frames_in_flight: 2,
        arena_bytes: 3 * mat,
        upload_bytes: 2 * mat,
        readback_bytes: mat,
        max_dispatches: 4,
    };
    let ctx_opts = ContextOptions {
        timestamp_queries: true,
        ..ContextOptions::default()
    };
    let mut eng = GpuEngine::new_headless_with(
        &ctx_opts,
        cfg,
        EngineOptions {
            gpu_timing: true,
            ..EngineOptions::default()
        },
    )?;
    let ctx = eng.context();
    let info = ctx.adapter_info();
    println!(
        "adapter: {} ({:?}, {:?}), driver: {} {}",
        info.name, info.backend, info.device_type, info.driver, info.driver_info
    );
    if eng.gpu_timing() {
        println!(
            "gpu timing: available (TIMESTAMP_QUERY, period {} ns/tick)",
            ctx.timestamp_period()
        );
    } else {
        println!(
            "gpu timing: UNAVAILABLE (adapter lacks TIMESTAMP_QUERY); reporting end-to-end only"
        );
    }
    println!(
        "{:>6} {:>7} {:>6} {:>10} {:>20} {:>8} {:>10} {:>8}",
        "size", "op", "iters", "e2e ms", "gpu ms mean [median]", "samples", "gpuGFLOPs", "speedup"
    );

    // Sized up front so the timed loops don't grow it (reused across rows).
    let mut samples: Vec<f64> = Vec::with_capacity(1 << 16);
    for &s in &sizes {
        let n = (s * s) as usize;
        let av = data(n, 1);
        let bv = data(n, 2);
        let mut out = vec![0.0f32; n];

        let mut g = Graph::new();
        let a = g.input(Shape::matrix(s, s)?)?;
        let b = g.input(Shape::matrix(s, s)?)?;
        let c = g.matmul(a, b)?;
        g.mark_output(c)?;
        let flops = 2.0 * f64::from(s).powi(3);

        let mut outs: Vec<Vec<f32>> = Vec::new();
        let mut naive: Option<Row> = None;
        for kernel in [MatmulKernel::Naive, MatmulKernel::Tiled] {
            let plan = eng.prepare_with(&g, PlanOptions { matmul: kernel })?;
            let r = time_plan(&mut eng, &plan, &[&av, &bv], &mut out, min, &mut samples)?;
            let speedup = match (&naive, r.gpu, naive.as_ref().and_then(|n| n.gpu)) {
                (Some(_), Some((t, _)), Some((nt, _))) => format!("{:.2}x", nt / t),
                (Some(nr), _, _) => {
                    format!("{:.2}x e2e", nr.e2e.as_secs_f64() / r.e2e.as_secs_f64())
                }
                _ => "-".into(),
            };
            print_row(s, &format!("{kernel:?}"), &r, flops, &speedup);
            outs.push(out.clone());
            if naive.is_none() {
                naive = Some(r);
            }
        }
        let max_diff = outs[0]
            .iter()
            .zip(&outs[1])
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        println!("{:>6} max |naive - tiled| = {max_diff:e}", s);

        for (name, op) in [("add", 0u8), ("mul", 1u8)] {
            let mut g = Graph::new();
            let a = g.input(Shape::matrix(s, s)?)?;
            let b = g.input(Shape::matrix(s, s)?)?;
            let c = if op == 0 { g.add(a, b)? } else { g.mul(a, b)? };
            g.mark_output(c)?;
            let plan = eng.prepare(&g)?;
            let r = time_plan(&mut eng, &plan, &[&av, &bv], &mut out, min, &mut samples)?;
            print_row(s, name, &r, n as f64, "-");
        }
    }
    if eng.gpu_timing() {
        println!(
            "invalid timestamp frames (zero or end < begin): {}",
            eng.invalid_timestamp_frames()
        );
    }
    Ok(())
}
