//! Plain configuration and report types of the GPU side. They have no
//! `wgpu` in them and are compiled with or without the `gpu` feature, so the
//! C ABI, the host protocol and [`crate::Brain::max_batch`] keep one shape
//! whether or not a build can drive a GPU.

use std::time::Duration;

/// Sizes of the fixed ring. All sizes are per frame slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingConfig {
    /// Number of ring slots (frames that may be in flight). Must be >= 1.
    pub frames_in_flight: u32,
    /// Storage arena bytes per slot (inputs, intermediates and outputs).
    pub arena_bytes: u64,
    /// Upload staging bytes per slot for tensor data (params are extra).
    pub upload_bytes: u64,
    /// Readback staging bytes per slot.
    pub readback_bytes: u64,
    /// Maximum kernel dispatches per slot (one uniform record each).
    pub max_dispatches: u32,
}

impl Default for RingConfig {
    fn default() -> Self {
        Self {
            frames_in_flight: 2,
            arena_bytes: 8 << 20,
            upload_bytes: 4 << 20,
            readback_bytes: 4 << 20,
            max_dispatches: 256,
        }
    }
}

/// Observable ring counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RingStats {
    /// Number of `wgpu::Buffer`s ever created by the ring. Constant after init.
    pub buffer_creations: u64,
    /// Number of slot acquisitions (frames) so far.
    pub frames: u64,
}

/// Which compute kernel a plan uses for [`crate::graph::Op::MatMul`] nodes.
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

/// Options for [`GpuEngine::prepare_with`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PlanOptions {
    /// Kernel used for every matmul node (default: tiled).
    pub matmul: MatmulKernel,
}

/// Work caps for [`GpuEngine::prepare_sliced`]: how finely a plan is cut
/// into dispatches so that [`GpuEngine::tick`] can spread it over frames.
///
/// A dispatch is the unit [`GpuEngine::tick`] cannot interrupt, so these
/// bound how far one tick can overshoot its budget. Smaller caps mean finer
/// budgeting but more dispatches (each costs a uniform record, see
/// [`RingConfig::max_dispatches`], and some per-dispatch GPU overhead).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceOptions {
    /// Maximum elements per element-wise dispatch. Rounded down to a whole
    /// number of `min_storage_buffer_offset_alignment / 4` elements (at
    /// least one such unit, so 0 means that minimum).
    pub max_elementwise_elems: u32,
    /// Maximum padded multiply-adds per matmul dispatch: `rows * cols * k`
    /// of the block with rows and columns rounded up to whole output tiles
    /// (64x64 for the tiled kernel, 8x8 for the naive one) and the depth to
    /// whole K-steps (16 tiled, 1 naive). Blocks split rows first, then
    /// columns, then K (see [`GpuEngine::prepare_capped`]); a block is never
    /// smaller than one tile and one K-step (0 means that minimum).
    pub max_matmul_macs: u64,
}

impl Default for SliceOptions {
    /// 65,536 elements and 1,048,576 multiply-adds per dispatch. Measured
    /// in this repo's CI, a full-size tiled matmul dispatch is about 1.5 ms
    /// on Mesa's lavapipe and about 10 ms on WARP (both CPU rasterizers);
    /// use smaller caps there for a 1 ms budget.
    fn default() -> Self {
        Self {
            max_elementwise_elems: 1 << 16,
            max_matmul_macs: 1 << 20,
        }
    }
}

/// Default GPU time budget for one [`GpuEngine::tick`] call.
pub const DEFAULT_TICK_BUDGET: Duration = Duration::from_millis(1);

/// Default per-dispatch time cap of [`GpuEngine::prepare_sliced`] (2 ms).
pub const DEFAULT_DISPATCH_CAP: Duration = Duration::from_millis(2);

/// Largest cap [`GpuEngine::prepare_capped`] accepts (100 ms): a hard
/// ceiling far below the 2 s default GPU timeout (TDR) of Windows.
pub const MAX_DISPATCH_CAP: Duration = Duration::from_millis(100);

/// What one [`GpuEngine::tick`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TickReport {
    /// Dispatches submitted by this tick (0 when idle or waiting).
    pub dispatches: u32,
    /// Predicted GPU time of those dispatches (cost model), nanoseconds.
    pub estimated_gpu_ns: f64,
    /// The previous slice was still running on the GPU, so nothing was
    /// submitted (at most one slice is in flight per engine).
    pub waiting_for_gpu: bool,
    /// Measured GPU time (timestamp queries) of the previous slice, if it
    /// completed during this tick and timing is available.
    pub previous_slice_gpu_ns: Option<f64>,
    /// Dispatches in that previous slice (0 if none completed this tick).
    pub previous_slice_dispatches: u32,
    /// This tick submitted the last dispatches of a job; its ticket becomes
    /// readable when the GPU finishes them.
    pub finished_submitting: bool,
    /// Budgeted jobs that still have dispatches left after this tick.
    pub jobs_pending: u32,
    /// Longest single dispatch of the previous slice, attributed from its
    /// measured GPU time (see [`GpuEngine::cap_overruns`]). Exact when the
    /// slice had one dispatch; `None` when the slice was not timed.
    pub previous_slice_max_dispatch_ns: Option<f64>,
    /// Engine total of dispatches whose attributed GPU time exceeded the
    /// dispatch cap of their plan ([`GpuEngine::cap_overruns`]).
    pub cap_overruns: u64,
    /// Engine-wide longest attributed dispatch time of capped plans so far
    /// ([`GpuEngine::worst_dispatch_ns`]).
    pub worst_dispatch_ns: Option<f64>,
}

/// Number of warmup graphs [`GpuEngine::warmup`] runs; the index of each in
/// [`WarmupReport::first_run_ns`] (`WARMUP_GRAPHS..8` are `0`):
/// 0 add, 1 mul, 2 matmul (naive), 3 matmul (tiled), 4 relu, 5 row sum
/// (`reduce_main`), 6 softmax (row max, exp-sum and normalise). Together they
/// dispatch every kernel pipeline at least once.
pub const WARMUP_GRAPHS: usize = 7;

/// What [`GpuEngine::warmup`] ran, with wall-clock times so a log can show
/// where a first-dispatch hitch went (a driver may compile a pipeline at its
/// first dispatch: on Windows WARP the tiled matmul's first dispatch has
/// taken tens of seconds).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WarmupReport {
    /// Graphs run (`WARMUP_GRAPHS`).
    pub graphs: u32,
    /// Dispatches submitted in total (both runs of every graph).
    pub dispatches: u32,
    /// Wall-clock nanoseconds of the whole warmup.
    pub wall_ns: u64,
    /// Wall-clock nanoseconds of each graph's first synchronous run
    /// (prepare excluded), by [`WARMUP_GRAPHS`] index.
    pub first_run_ns: [u64; 8],
    /// The same graphs run a second time: the steady-state cost. A large
    /// `first_run_ns[i] - second_run_ns[i]` is the hitch the warmup absorbed.
    pub second_run_ns: [u64; 8],
}

/// Batch sizes [`GpuEngine::measure_cutoff`] times, at most.
pub const CUTOFF_SIZES: usize = 8;

/// What [`GpuEngine::measure_cutoff`] measured on this machine, at load.
/// Index `i < sizes_measured` of the arrays is one batch size.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CutoffReport {
    /// Batch sizes timed (`0..=CUTOFF_SIZES`).
    pub sizes_measured: u32,
    /// The smallest measured batch size from which the GPU path was faster
    /// at every larger measured size too; `u32::MAX` if the GPU never won.
    /// Also set on the thinker (`CpuThinker::set_gpu_cutoff_rows`).
    pub cutoff_rows: u32,
    /// Largest batch size the ring fits for this brain (`Brain::max_batch`).
    pub gpu_max_batch: u32,
    /// Timed runs per size per path (the median is kept).
    pub runs: u32,
    /// Wall-clock nanoseconds of the whole measurement.
    pub wall_ns: u64,
    /// The batch sizes timed, ascending.
    pub rows: [u32; CUTOFF_SIZES],
    /// Median nanoseconds of one CPU `think_batch` of `rows[i]` rows.
    pub cpu_ns: [u64; CUTOFF_SIZES],
    /// Median nanoseconds of one [`super::GpuThinker::think_batch`] of
    /// `rows[i]` rows (the layers on the GPU: upload, dispatches, readback;
    /// the CPU decision on the logits), one style present.
    pub gpu_ns: [u64; CUTOFF_SIZES],
    /// Reserved for fields added after the ABI freeze; always written as 0.
    pub reserved_tail: [u32; 8],
}

/// The tick cost model's current estimates (see [`GpuEngine::tick`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TickCostModel {
    /// Element-wise add, ns per element.
    pub add_ns_per_elem: f64,
    /// Element-wise multiply, ns per element.
    pub mul_ns_per_elem: f64,
    /// Naive matmul, ns per multiply-add.
    pub matmul_naive_ns_per_mac: f64,
    /// Tiled matmul, ns per multiply-add.
    pub matmul_tiled_ns_per_mac: f64,
    /// ReLU, ns per element.
    pub relu_ns_per_elem: f64,
    /// Row / full sums, ns per padded unit (a row's columns rounded up to
    /// whole 64-wide workgroups).
    pub reduce_sum_ns_per_unit: f64,
    /// Row / full maxima (also softmax pass 1), ns per padded unit.
    pub reduce_max_ns_per_unit: f64,
    /// Softmax pass 2 (row sums of `exp(x - max)`), ns per padded unit.
    pub softmax_exp_sum_ns_per_unit: f64,
    /// Softmax pass 3 (normalisation), ns per padded unit.
    pub softmax_norm_ns_per_unit: f64,
    /// Number of measured slices folded into the estimates (0: still the
    /// conservative prior, e.g. without timestamp queries).
    pub calibrations: u64,
    /// Conservative (worst-case) ns per unit for add, mul, naive and tiled
    /// matmul, relu, reduce sum, reduce max, softmax exp-sum and softmax
    /// norm, in that order ([`TICK_KERNELS`] entries; padded units, see
    /// [`SliceOptions::max_matmul_macs`]): what
    /// [`GpuEngine::prepare_capped`] sizes dispatches with, on top of
    /// `dispatch_overhead_ns`. The larger of a decaying peak of observed
    /// rates and 1.5x their moving average, both net of the fixed
    /// per-dispatch overhead (so they can be below the mean rates above,
    /// which include it).
    pub conservative_ns_per_unit: [f64; TICK_KERNELS],
    /// Fixed GPU ns per dispatch added to every conservative estimate:
    /// measured at engine creation when GPU timing is on (fastest of a few
    /// one-dispatch frames), else 0.
    pub dispatch_overhead_ns: f64,
}

/// Number of kernels the tick cost model tracks (entries of
/// [`TickCostModel::conservative_ns_per_unit`]).
pub const TICK_KERNELS: usize = 9;

/// Options for [`GpuEngine::new_with`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineOptions {
    /// Measure GPU-only time of each frame's compute pass with timestamp
    /// queries (default `false`). Takes effect only if the context has
    /// `TIMESTAMP_QUERY` enabled (see
    /// [`ContextOptions::timestamp_queries`](crate::gpu::ContextOptions));
    /// otherwise it is silently off and [`GpuEngine::gpu_timing`] is `false`.
    pub gpu_timing: bool,
    /// Cap the size of each storage-binding window (bytes) below the
    /// device's `max_storage_buffer_binding_size` (default `None`: the device
    /// limit). Rounded down to `min_storage_buffer_offset_alignment`. Ops
    /// whose tensors do not fit a window are split into several dispatches,
    /// so a smaller window means more dispatches; it never changes results.
    /// Mainly for tests that exercise chunking without huge tensors.
    pub max_binding_bytes: Option<u64>,
}
