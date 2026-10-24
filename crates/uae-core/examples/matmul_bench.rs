//! Naive vs tiled matmul timing on square matrices.
//!
//! ```sh
//! cargo run --release -p uae-core --example matmul_bench [sizes...]
//! ```
//!
//! Each timed iteration is one full `GpuEngine::run`: upload of A and B
//! through the ring, one matmul dispatch, readback of C. Upload/readback cost
//! is the same for both kernels, so the difference is kernel time. On Mesa's
//! lavapipe (a CPU rasterizer) the numbers say nothing about real GPUs.

use std::time::{Duration, Instant};

use uae_core::gpu::{ContextOptions, GpuEngine, MatmulKernel, PlanOptions, RingConfig};
use uae_core::{Graph, Shape};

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut sizes: Vec<u32> = std::env::args()
        .skip(1)
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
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
    let mut eng = GpuEngine::new_headless(&ContextOptions::default(), cfg)?;
    let info = eng.context().adapter_info();
    println!(
        "adapter: {} ({:?}), driver: {} {}",
        info.name, info.backend, info.driver, info.driver_info
    );
    println!(
        "{:>6} {:>7} {:>6} {:>12} {:>10} {:>8}",
        "size", "kernel", "iters", "ms/iter", "GFLOP/s", "speedup"
    );

    for &s in &sizes {
        let mut g = Graph::new();
        let a = g.input(Shape::matrix(s, s)?)?;
        let b = g.input(Shape::matrix(s, s)?)?;
        let c = g.matmul(a, b)?;
        g.mark_output(c)?;
        let av = data((s * s) as usize, 1);
        let bv = data((s * s) as usize, 2);
        let flops = 2.0 * f64::from(s).powi(3);

        let mut results: Vec<(MatmulKernel, Duration, Vec<f32>)> = Vec::new();
        for kernel in [MatmulKernel::Naive, MatmulKernel::Tiled] {
            let plan = eng.prepare_with(&g, PlanOptions { matmul: kernel })?;
            let mut out = vec![0.0f32; (s * s) as usize];
            eng.run(&plan, &[&av, &bv], &mut [&mut out])?; // warm-up
                                                           // Repeat until at least ~1 s or 3 iterations, whichever is more.
            let mut iters = 0u32;
            let start = Instant::now();
            while iters < 3 || start.elapsed() < Duration::from_secs(1) {
                eng.run(&plan, &[&av, &bv], &mut [&mut out])?;
                iters += 1;
            }
            let per = start.elapsed() / iters;
            let speedup = results
                .first()
                .map(|(_, naive, _)| format!("{:.2}x", naive.as_secs_f64() / per.as_secs_f64()))
                .unwrap_or_else(|| "-".into());
            println!(
                "{:>6} {:>7} {:>6} {:>12.3} {:>10.2} {:>8}",
                s,
                format!("{kernel:?}"),
                iters,
                per.as_secs_f64() * 1e3,
                flops / per.as_secs_f64() / 1e9,
                speedup
            );
            results.push((kernel, per, out));
        }
        let max_diff = results[0]
            .2
            .iter()
            .zip(&results[1].2)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        println!("{:>6} max |naive - tiled| = {max_diff:e}", s);
    }
    Ok(())
}
