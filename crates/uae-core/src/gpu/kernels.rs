//! WGSL kernels and pipeline objects. Everything here is created once at
//! engine init.

use bytemuck::{Pod, Zeroable};

use crate::graph::Op;

/// WGSL source of all kernels.
pub const KERNELS_WGSL: &str = include_str!("kernels.wgsl");

/// Workgroup size of the element-wise kernels (must match the WGSL).
pub(crate) const EW_WORKGROUP: u32 = 64;
/// Workgroup edge of the naive matmul kernel (must match the WGSL).
pub(crate) const MM_WORKGROUP: u32 = 8;
/// Output tile edge of `matmul_tiled_main` (`MM_TILE` in the WGSL).
pub(crate) const MM_TILE: u32 = 64;
/// Workgroup edge of `matmul_tiled_main` (`@workgroup_size(16, 16)`).
pub(crate) const MM_TILED_WORKGROUP: u32 = 16;
/// Shared memory used by `matmul_tiled_main`: two 1024-element f32 tiles.
pub(crate) const MM_TILED_SHARED_BYTES: u32 = 2 * 1024 * 4;

/// Which compute kernel a plan uses for [`Op::MatMul`] nodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MatmulKernel {
    /// One invocation per output element, operands read straight from the
    /// storage buffer (8x8 workgroups).
    Naive,
    /// 64x64 output tiles per 16x16 workgroup, 4x4 register block per
    /// invocation, A/B staged through 8 KiB of workgroup memory.
    #[default]
    Tiled,
}

/// The pipeline a dispatch uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kernel {
    Add,
    Mul,
    MatmulNaive,
    MatmulTiled,
}

impl Kernel {
    pub fn for_op(op: Op, matmul: MatmulKernel) -> Self {
        match (op, matmul) {
            (Op::Add, _) => Self::Add,
            (Op::Mul, _) => Self::Mul,
            (Op::MatMul, MatmulKernel::Naive) => Self::MatmulNaive,
            (Op::MatMul, MatmulKernel::Tiled) => Self::MatmulTiled,
        }
    }
}

/// Number of pipelines [`Kernels::new`] creates.
pub(crate) const PIPELINE_COUNT: u64 = 4;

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
    matmul_tiled: wgpu::ComputePipeline,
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
            matmul_tiled: make("matmul_tiled_main"),
            layout,
        }
    }

    pub fn pipeline(&self, kernel: Kernel) -> &wgpu::ComputePipeline {
        match kernel {
            Kernel::Add => &self.add,
            Kernel::Mul => &self.mul,
            Kernel::MatmulNaive => &self.matmul,
            Kernel::MatmulTiled => &self.matmul_tiled,
        }
    }
}
