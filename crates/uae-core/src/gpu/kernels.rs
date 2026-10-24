//! WGSL kernels and pipeline objects. Everything here is created once per
//! device ([`crate::gpu::GpuContext`]), by the first engine created on it,
//! and shared by every engine on that device.

use bytemuck::{Pod, Zeroable};

use crate::error::CoreError;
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
/// K-step of the tiled matmul's inner loop (`MM_TK` in the WGSL).
pub(crate) const MM_TILED_K_STEP: u32 = 16;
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

/// Number of [`Kernel`] variants (size of per-kernel tables).
pub(crate) const KERNEL_COUNT: usize = 4;

impl Kernel {
    /// Dense index in `0..KERNEL_COUNT`.
    pub fn index(self) -> usize {
        match self {
            Self::Add => 0,
            Self::Mul => 1,
            Self::MatmulNaive => 2,
            Self::MatmulTiled => 3,
        }
    }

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
/// (12 x u32 = 48 bytes, valid for the uniform address space).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct Params {
    pub a_off: u32,
    pub b_off: u32,
    pub out_off: u32,
    /// Element-wise: element count. Matmul: row stride of B and the output.
    pub len: u32,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    /// Element-wise kernels: workgroups along x (see [`ew_grid`]).
    pub groups_x: u32,
    /// Matmul: row stride of A (the full K; `k` may be a K-split slice).
    pub ka: u32,
    /// Matmul: 0 = store the block, 1 = add it to the stored value.
    pub accumulate: u32,
    pub pad0: u32,
    pub pad1: u32,
}

/// Dispatch grid for an element-wise op over `len` elements.
///
/// One 64-wide workgroup per 64 elements, laid out as `x` up to `max_dim`
/// columns and as many rows `y` as needed. The WGSL recovers the linear
/// group as `wid.y * groups_x + wid.x` (`groups_x` = returned `x`). For any
/// `len <= u32::MAX` this needs at most 2^26 groups, i.e. `y <= 1025` when
/// `max_dim = 65535`. Errors if `len == 0` or `y` would exceed `max_dim`.
pub(crate) fn ew_grid(len: u32, max_dim: u32) -> Result<[u32; 3], CoreError> {
    if len == 0 || max_dim == 0 {
        return Err(CoreError::CapacityExceeded(
            "element-wise dispatch needs len >= 1",
        ));
    }
    let groups = (len - 1) / EW_WORKGROUP + 1;
    let x = groups.min(max_dim);
    let y = groups.div_ceil(x);
    if y > max_dim {
        return Err(CoreError::CapacityExceeded(
            "dispatch exceeds max_compute_workgroups_per_dimension",
        ));
    }
    Ok([x, y, 1])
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
    /// Three dynamic storage bindings (operand a, operand b, output), each a
    /// window into the same arena buffer, plus the dynamic params uniform.
    /// The windows are all `read_write`: wgpu-core rejects a buffer used as
    /// both read-only and read-write storage in one dispatch
    /// (`invalid_resource_state`), while repeated read-write use merges.
    ///
    /// `min_binding_size` of the windows is one `f32` (the shader's minimum
    /// for a runtime-sized `array<f32>`), not the engine's window size, so
    /// one layout serves engines with different windows. It must stay
    /// `Some`: with `None` wgpu-core treats the binding as late-sized and
    /// re-checks (and records) binding sizes on every dispatch.
    pub fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("uae kernels"),
            source: wgpu::ShaderSource::Wgsl(KERNELS_WGSL.into()),
        });
        let window = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: false },
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(4),
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("uae windows+params"),
            entries: &[
                window(0),
                window(1),
                window(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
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

#[cfg(test)]
mod tests {
    use super::*;

    const MAX: u32 = 65535; // wgpu 30.0.1 default max_compute_workgroups_per_dimension

    #[test]
    fn ew_grid_shapes() {
        assert_eq!(ew_grid(1, MAX), Ok([1, 1, 1]));
        assert_eq!(ew_grid(63, MAX), Ok([1, 1, 1]));
        assert_eq!(ew_grid(64, MAX), Ok([1, 1, 1]));
        assert_eq!(ew_grid(65, MAX), Ok([2, 1, 1]));
        assert_eq!(ew_grid(MAX * 64, MAX), Ok([MAX, 1, 1]));
        assert_eq!(ew_grid(MAX * 64 + 1, MAX), Ok([MAX, 2, 1]));
        assert_eq!(ew_grid(2 * MAX * 64, MAX), Ok([MAX, 2, 1]));
        assert_eq!(ew_grid(2 * MAX * 64 + 1, MAX), Ok([MAX, 3, 1]));
        // 2^26 groups: 65535 * 1025 >= 67108864.
        assert_eq!(ew_grid(u32::MAX, MAX), Ok([MAX, 1025, 1]));
    }

    #[test]
    fn ew_grid_covers_every_element_exactly() {
        for len in [
            1u32,
            63,
            64,
            65,
            4095,
            4097,
            MAX * 64 - 1,
            MAX * 64 + 1,
            u32::MAX,
        ] {
            let [x, y, _] = ew_grid(len, MAX).unwrap();
            let needed = (len - 1) / 64 + 1;
            let launched = u64::from(x) * u64::from(y);
            // Enough groups, and fewer than one extra row of waste.
            assert!(launched >= u64::from(needed), "len {len}");
            assert!(launched - u64::from(needed) < u64::from(x), "len {len}");
            // The last needed group's last element index fits u32.
            assert!(u64::from(needed - 1) * 64 + 63 <= u64::from(u32::MAX));
        }
    }

    #[test]
    fn ew_grid_rejects_cleanly() {
        let err = Err(CoreError::CapacityExceeded(
            "dispatch exceeds max_compute_workgroups_per_dimension",
        ));
        // With a tiny device limit, 4 x 4 groups = 1024 elements max.
        assert_eq!(ew_grid(1024, 4), Ok([4, 4, 1]));
        assert_eq!(ew_grid(1025, 4), err);
        assert!(ew_grid(0, MAX).is_err());
        assert!(ew_grid(1, 0).is_err());
    }
}
