//! Time shader compilation on the selected adapter: the WGSL module, each
//! compute pipeline (auto layout, same entry points as the engine) and two
//! full `GpuEngine::new_with` calls, then the first and second run of each
//! kernel (drivers such as WARP may compile a pipeline lazily at its first
//! dispatch). Used by CI to see where per-engine start-up time goes, e.g.
//! FXC vs DXC on DX12 (`WGPU_DX12_COMPILER`).
//! Always exits 0 unless no adapter is found.
//!
//! `cargo run -p zephyr-ai-core --example shader_probe`

use std::time::Instant;
use zephyr_ai_core::gpu::{
    ContextOptions, EngineOptions, GpuContext, GpuEngine, MatmulKernel, PlanOptions, RingConfig,
    KERNELS_WGSL,
};
use zephyr_ai_core::{Graph, Shape};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    println!(
        "shader_probe: WGPU_DX12_COMPILER={:?} build={}",
        std::env::var("WGPU_DX12_COMPILER").ok(),
        if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        }
    );
    let t = Instant::now();
    let ctx = match GpuContext::new_headless(&ContextOptions::default()) {
        Ok(c) => c,
        Err(e) => {
            println!("shader_probe: no context: {e}");
            std::process::exit(1);
        }
    };
    let info = ctx.adapter_info();
    println!(
        "shader_probe: context {:.1} ms, adapter {} ({:?})",
        ms(t),
        info.name,
        info.backend
    );
    let device = ctx.device();
    let t = Instant::now();
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("probe kernels"),
        source: wgpu::ShaderSource::Wgsl(KERNELS_WGSL.into()),
    });
    println!("shader_probe: shader module {:.1} ms", ms(t));
    for entry in ["add_main", "mul_main", "matmul_main", "matmul_tiled_main"] {
        let t = Instant::now();
        let _p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module: &module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        println!("shader_probe: pipeline {entry} {:.1} ms", ms(t));
    }
    let mut engine = None;
    for i in 0..2 {
        let t = Instant::now();
        match GpuEngine::new_with(ctx.clone(), RingConfig::default(), EngineOptions::default()) {
            Ok(e) => {
                println!("shader_probe: GpuEngine::new_with #{i} {:.1} ms", ms(t));
                engine = Some(e);
            }
            Err(e) => println!("shader_probe: GpuEngine::new_with #{i} failed: {e}"),
        }
    }
    let Some(mut eng) = engine else { return };
    let n = 64u32;
    let a = vec![1.0f32; (n * n) as usize];
    let b = vec![0.5f32; (n * n) as usize];
    let mut out = vec![0.0f32; (n * n) as usize];
    for (name, op) in [
        ("add", 0u8),
        ("mul", 1),
        ("matmul naive", 2),
        ("matmul tiled", 3),
    ] {
        let mut g = Graph::new();
        let x = g.input(Shape::matrix(n, n).expect("shape")).expect("input");
        let y = g.input(Shape::matrix(n, n).expect("shape")).expect("input");
        let z = match op {
            0 => g.add(x, y),
            1 => g.mul(x, y),
            _ => g.matmul(x, y),
        }
        .expect("op");
        g.mark_output(z).expect("output");
        let matmul = if op == 2 {
            MatmulKernel::Naive
        } else {
            MatmulKernel::Tiled
        };
        let plan = match eng.prepare_with(&g, PlanOptions { matmul }) {
            Ok(p) => p,
            Err(e) => {
                println!("shader_probe: {name}: prepare failed: {e}");
                continue;
            }
        };
        for run in ["first", "second"] {
            let t = Instant::now();
            match eng.run(&plan, &[&a, &b], &mut [&mut out]) {
                Ok(()) => println!("shader_probe: {name} {run} run {:.1} ms", ms(t)),
                Err(e) => println!("shader_probe: {name} {run} run failed: {e}"),
            }
        }
    }
}
