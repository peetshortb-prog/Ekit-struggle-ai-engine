//! Print every adapter wgpu can see on this machine and the one
//! `GpuContext::new_headless` picks (default options plus timestamp queries,
//! honouring `WGPU_BACKEND`), including timestamp-query support. Always exits
//! 0: it reports, it does not judge.
//!
//! `cargo run -p zephyr-ai-core --example adapter_probe`

use zephyr_ai_core::gpu::{ContextOptions, GpuContext};

fn main() {
    let desc = wgpu::InstanceDescriptor::new_without_display_handle_from_env();
    println!(
        "probe: compiled backends {:?}",
        wgpu::Instance::enabled_backend_features()
    );
    println!("probe: instance backends {:?}", desc.backends);
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(wgpu::Backends::all()));
    if adapters.is_empty() {
        println!("probe: no adapters enumerated");
    }
    for a in &adapters {
        let i = a.get_info();
        println!(
            "probe: adapter {:?} backend={:?} type={:?} driver={:?} driver_info={:?} timestamp_query={}",
            i.name,
            i.backend,
            i.device_type,
            i.driver,
            i.driver_info,
            a.features().contains(wgpu::Features::TIMESTAMP_QUERY)
        );
    }
    let opts = ContextOptions {
        timestamp_queries: true,
        ..ContextOptions::default()
    };
    match GpuContext::new_headless(&opts) {
        Ok(ctx) => {
            let i = ctx.adapter_info();
            let l = ctx.limits();
            println!(
                "probe: selected {:?} backend={:?} type={:?} max_storage_buffer_binding_size={} max_buffer_size={}",
                i.name, i.backend, i.device_type, l.max_storage_buffer_binding_size, l.max_buffer_size
            );
            println!(
                "probe: timestamp_query adapter={} enabled={} period_ns={}",
                ctx.adapter_features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY),
                ctx.timestamp_queries(),
                ctx.timestamp_period()
            );
        }
        Err(e) => println!("probe: selected NONE ({e})"),
    }
}
