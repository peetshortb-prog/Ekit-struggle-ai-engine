//! WGSL kernels and pipeline objects. Everything here is created once at
//! engine init.

use bytemuck::{Pod, Zeroable};

use crate::graph::Op;

/// WGSL source of all kernels.
pub const KERNELS_WGSL: &str = include_str!("kernels.wgsl");

/// Workgroup size of the element-wise kernels (must match the WGSL).
pub(crate) const EW_WORKGROUP: u32 = 64;
/// Workgroup edge of the matmul kernel (must match the WGSL).
pub(crate) const MM_WORKGROUP: u32 = 8;

/// Uniform parameter record; layout matches `Params` in the WGSL
/// (8 x u32 = 32 bytes, valid for the uniform address space).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct Params {
    pub a_off: u32,
    pub b_off: u32,
    pub out_off: u32,
    pub len: u32,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub _pad: u32,
}

pub(crate) const PARAMS_SIZE: u64 = std::mem::size_of::<Params>() as u64;

#[derive(Debug)]
pub(crate) struct Kernels {
    pub layout: wgpu::BindGroupLayout,
    add: wgpu::ComputePipeline,
    mul: wgpu::ComputePipeline,
    matmul: wgpu::ComputePipeline,
}

impl Kernels {
    /// `segment_bytes` is the fixed size of the dynamic storage binding.
    pub fn new(device: &wgpu::Device, segment_bytes: u64) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("uae kernels"),
            source: wgpu::ShaderSource::Wgsl(KERNELS_WGSL.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uae arena+params"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(segment_bytes),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: wgpu::BufferSize::new(PARAMS_SIZE),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("uae pipeline layout"),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let make = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            })
        };
        Self {
            add: make("add_main"),
            mul: make("mul_main"),
            matmul: make("matmul_main"),
            layout,
        }
    }

    pub fn pipeline(&self, op: Op) -> &wgpu::ComputePipeline {
        match op {
            Op::Add => &self.add,
            Op::Mul => &self.mul,
            Op::MatMul => &self.matmul,
        }
    }
}
