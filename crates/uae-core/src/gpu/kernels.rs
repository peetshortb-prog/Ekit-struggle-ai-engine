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
/// Workgroup size of `reduce_main` (one workgroup per row; must match
/// `RED_WG` in the WGSL). Row ops are costed in units of this many columns.
pub(crate) const RED_WORKGROUP: u32 = 64;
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
    Relu,
    /// `reduce_main`, mode 0 (row sums; also the stages of `SumAll`).
    ReduceSum,
    /// `reduce_main`, mode 1 (row maxima; also softmax pass 1, `MaxAll`).
    ReduceMax,
    /// `reduce_main`, mode 2 (softmax pass 2: row sums of `exp(x - max)`).
    SoftmaxExpSum,
    /// `softmax_norm_main` (softmax pass 3).
    SoftmaxNorm,
}

/// Number of [`Kernel`] variants (size of per-kernel tables).
pub(crate) const KERNEL_COUNT: usize = 9;

impl Kernel {
    /// Dense index in `0..KERNEL_COUNT`.
    pub fn index(self) -> usize {
        match self {
            Self::Add => 0,
            Self::Mul => 1,
            Self::MatmulNaive => 2,
            Self::MatmulTiled => 3,
            Self::Relu => 4,
            Self::ReduceSum => 5,
            Self::ReduceMax => 6,
            Self::SoftmaxExpSum => 7,
            Self::SoftmaxNorm => 8,
        }
    }

    /// Every kernel, in index order.
    pub const ALL: [Kernel; KERNEL_COUNT] = [
        Self::Add,
        Self::Mul,
        Self::MatmulNaive,
        Self::MatmulTiled,
        Self::Relu,
        Self::ReduceSum,
        Self::ReduceMax,
        Self::SoftmaxExpSum,
        Self::SoftmaxNorm,
    ];

    /// `reduce_main` mode of a reduction kernel (`Params::mode`).
    pub fn reduce_mode(self) -> u32 {
        match self {
            Self::ReduceMax => 1,
            Self::SoftmaxExpSum => 2,
            _ => 0,
        }
    }

    /// The kernel of a single-dispatch-kind op (element-wise ops and
    /// matmul). Row ops (softmax, reductions) run several kernels and are
    /// expanded by the engine.
    pub fn for_simple_op(op: Op, matmul: MatmulKernel) -> Option<Self> {
        Some(match (op, matmul) {
            (Op::Add, _) => Self::Add,
            (Op::Mul, _) => Self::Mul,
            (Op::Relu, _) => Self::Relu,
            (Op::MatMul, MatmulKernel::Naive) => Self::MatmulNaive,
            (Op::MatMul, MatmulKernel::Tiled) => Self::MatmulTiled,
            _ => return None,
        })
    }
}

/// Number of pipelines [`Kernels::new`] creates.
pub(crate) const PIPELINE_COUNT: u64 = 7;

/// Uniform parameter record; layout matches `Params` in the WGSL
/// (12 x u32 = 48 bytes, valid for the uniform address space).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub(crate) struct Params {
    pub a_off: u32,
    pub b_off: u32,
    pub out_off: u32,
    /// Element-wise: element count. Matmul: row stride of B and the output.
    /// Reduce: input elements readable from `a_off` (the last row of a
    /// full reduction may be short). Softmax norm: `m * n`.
    pub len: u32,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    /// Element-wise kernels: workgroups along x (see [`ew_grid`]).
    pub groups_x: u32,
    /// Matmul: row stride of A (the full K; `k` may be a K-split slice).
    pub ka: u32,
    /// Matmul / reduce: 0 = store the block, 1 = combine it with the stored
    /// value (add, or max for mode 1).
    pub accumulate: u32,
    /// Reduce: 0 = sum, 1 = max, 2 = sum of `exp(x - out[row])`.
    /// Matmul: 0 = plain matmul, 1 = fused `+ bias + ReLU` on final write.
    pub mode: u32,
    /// Reduce: element stride between the outputs of consecutive rows.
    /// Matmul (`mode == 1`): element offset of the bias vector inside `tc`.
    pub ostride: u32,
}

/// Dispatch grid of `groups` workgroups laid out as `x` up to `max_dim`
/// columns and `y` rows (the WGSL recovers `wid.y * groups_x + wid.x`).
pub(crate) fn grid_2d(groups: u32, max_dim: u32) -> Result<[u32; 3], CoreError> {
    if groups == 0 || max_dim == 0 {
        return Err(CoreError::CapacityExceeded("dispatch needs >= 1 workgroup"));
    }
    let x = groups.min(max_dim);
    let y = groups.div_ceil(x);
    if y > max_dim {
        return Err(CoreError::CapacityExceeded(
            "dispatch exceeds max_compute_workgroups_per_dimension",
        ));
    }
    Ok([x, y, 1])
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
    relu: wgpu::ComputePipeline,
    reduce: wgpu::ComputePipeline,
    softmax_norm: wgpu::ComputePipeline,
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
                window(4),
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
            relu: make("relu_main"),
            reduce: make("reduce_main"),
            softmax_norm: make("softmax_norm_main"),
            layout,
        }
    }

    pub fn pipeline(&self, kernel: Kernel) -> &wgpu::ComputePipeline {
        match kernel {
            Kernel::Add => &self.add,
            Kernel::Mul => &self.mul,
            Kernel::MatmulNaive => &self.matmul,
            Kernel::MatmulTiled => &self.matmul_tiled,
            Kernel::Relu => &self.relu,
            Kernel::ReduceSum | Kernel::ReduceMax | Kernel::SoftmaxExpSum => &self.reduce,
            Kernel::SoftmaxNorm => &self.softmax_norm,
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
    fn kernel_tables_are_dense() {
        for (i, k) in Kernel::ALL.iter().enumerate() {
            assert_eq!(k.index(), i);
        }
        assert_eq!(grid_2d(1, MAX), Ok([1, 1, 1]));
        assert_eq!(grid_2d(MAX + 1, MAX), Ok([MAX, 2, 1]));
        assert!(grid_2d(0, MAX).is_err());
        assert!(grid_2d(5, 2).is_err());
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

    /// WARP (the D3D12 software adapter on GitHub's Windows runners) crashes
    /// with an access violation when a compute entry point returns early and
    /// then reaches `workgroupBarrier()`, even if the whole workgroup returns
    /// together. No entry point with a barrier may `return` before its last
    /// barrier (helpers called after it may).
    #[test]
    fn no_entry_point_returns_before_a_barrier() {
        // Windows checkouts may turn the file's line endings into CRLF.
        let src = KERNELS_WGSL.replace("\r\n", "\n");
        let src = src.as_str();
        let mut checked = 0;
        for (at, _) in src.match_indices("@compute") {
            let rest = &src[at..];
            let open = rest.find('{').expect("entry point body");
            let end = rest.find("\n}\n").expect("entry point end");
            let body = &rest[open..end];
            let name = rest[rest.find("fn ").expect("fn") + 3..]
                .split('(')
                .next()
                .unwrap_or("?");
            if let Some(last) = body.rfind("workgroupBarrier") {
                assert!(
                    !body[..last].contains("return"),
                    "{name}: `return` before its last workgroupBarrier crashes WARP"
                );
                checked += 1;
            }
        }
        assert_eq!(checked, 2, "matmul_tiled_main and reduce_main use barriers");
    }
}
