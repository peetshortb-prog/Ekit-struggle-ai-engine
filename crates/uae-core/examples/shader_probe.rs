//! Time shader compilation on the selected adapter: the WGSL module, each
//! compute pipeline (auto layout, same entry points as the engine) and two
//! full `GpuEngine::new_with` calls. Used by CI to see where per-engine
//! start-up time goes, e.g. FXC vs DXC on DX12 (`WGPU_DX12_COMPILER`).
//! Always exits 0 unless no adapter is found.
//!
//! `cargo run -p uae-core --example shader_probe`

use std::time::Instant;
use uae_core::gpu::{
    ContextOptions, EngineOptions, GpuContext, GpuEngine, RingConfig, KERNELS_WGSL,
};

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
    for i in 0..2 {
        let t = Instant::now();
        match GpuEngine::new_with(ctx.clone(), RingConfig::default(), EngineOptions::default()) {
            Ok(_) => println!("shader_probe: GpuEngine::new_with #{i} {:.1} ms", ms(t)),
            Err(e) => println!("shader_probe: GpuEngine::new_with #{i} failed: {e}"),
        }
    }
}
