//! GPU graph executor on top of the fixed ring.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::error::{CoreError, Result};
use crate::gpu::chunk::{
    split_elementwise, split_matmul, split_rows, MatmulTiling, Piece, RowTensor, WindowGeom,
};
use crate::gpu::context::{ContextOptions, GpuContext};
use crate::gpu::kernels::{
    ew_grid, grid_2d, Kernel, Kernels, MatmulKernel, Params, EW_WORKGROUP, KERNEL_COUNT, MM_TILE,
    MM_TILED_K_STEP, MM_TILED_SHARED_BYTES, MM_TILED_WORKGROUP, MM_WORKGROUP, PARAMS_SIZE,
    PIPELINE_COUNT, RED_WORKGROUP,
};
use crate::gpu::ring::{GpuRing, RingConfig, RingStats};
use crate::graph::{Graph, Op};

const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_FAILED: u8 = 2;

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
pub const TICK_KERNELS: usize = KERNEL_COUNT;

/// Prior GPU cost per unit (element or multiply-add) for add, mul, naive and
/// tiled matmul, in ns. Rounded up from the slowest adapter in CI, WARP (the
/// DX12 software rasterizer on GitHub's Windows runners: 22 ns/element,
/// 14.6 and 9.4 ns/MAC, measured with large dispatches), so an uncalibrated
/// engine tends to under-fill its budget rather than overshoot it. The model
/// has no fixed per-dispatch term: the overhead of small sliced dispatches
/// is not in the prior and is folded into the per-unit rates by calibration.
///
/// The row-op kernels (ReLU, reduce sum/max, softmax exp-sum and norm) are
/// new and have no CI history yet, so their seeds are cautious: ReLU as add,
/// the reductions and softmax passes 2-2.4x the add rate per padded unit
/// (one 64-wide workgroup per row with a shared-memory tree; `exp` and a
/// division per element in the softmax passes). Calibration replaces them.
const PRIOR_NS_PER_UNIT: [f64; KERNEL_COUNT] =
    [25.0, 25.0, 15.0, 10.0, 25.0, 50.0, 50.0, 60.0, 60.0];
/// Weight of one measurement in the log-space moving average.
const COST_ALPHA: f64 = 0.5;
/// The conservative rate is at least this multiple of the moving average.
const CONSERVATIVE_FACTOR: f64 = 1.5;
/// Per-slice decay of the observed-rate peak of a kernel in the slice.
const PEAK_DECAY: f64 = 0.9;
/// One calibration slice lifts the peak to at most this multiple of the net
/// mean: a single scheduler hiccup (seen on WARP: one slice 14x the mean)
/// must not shrink every later capped plan for dozens of slices. Sustained
/// slowdowns still move the mean, and the watchdog raises the peak with the
/// measured time, uncapped.
const PEAK_SAMPLE_MAX: f64 = 4.0;
/// After an overrun the kernel's peak is raised to the overrunning
/// dispatch's attributed rate times this margin.
const WATCHDOG_MARGIN: f64 = 1.5;
/// Relative slack when comparing an estimate with a cap: `floor(cap / rate)`
/// units times `rate` can exceed `cap` by an ulp.
const CAP_SLACK: f64 = 1e-9;

/// Per-kernel GPU cost estimates, calibrated online from timestamp queries.
#[derive(Clone, Copy, Debug)]
struct CostModel {
    /// Moving average (log space): fills tick budgets.
    ns_per_unit: [f64; KERNEL_COUNT],
    /// Decaying peak of observed rates (starts at the prior): with
    /// `CONSERVATIVE_FACTOR` it bounds dispatch sizes under a cap.
    /// Mean ns per unit net of the fixed per-dispatch overhead (equal to
    /// `ns_per_unit` while the overhead is 0); basis of the cap bound.
    net: [f64; KERNEL_COUNT],
    /// Decaying peak of net rates (watchdog raises land here too).
    peak: [f64; KERNEL_COUNT],
    /// Fixed ns per dispatch (measured at init with GPU timing, else 0);
    /// added to the conservative bound only.
    overhead: f64,
    calibrations: u64,
}

impl CostModel {
    const fn prior() -> Self {
        Self {
            ns_per_unit: PRIOR_NS_PER_UNIT,
            net: PRIOR_NS_PER_UNIT,
            peak: PRIOR_NS_PER_UNIT,
            overhead: 0.0,
            calibrations: 0,
        }
    }

    fn estimate(&self, d: &TickDispatch) -> f64 {
        self.ns_per_unit[d.kernel.index()] * d.units as f64
    }

    /// Conservative ns per unit of `kernel`, net of the fixed overhead.
    fn bound(&self, kernel: Kernel) -> f64 {
        let i = kernel.index();
        self.peak[i].max(self.net[i] * CONSERVATIVE_FACTOR)
    }

    /// Conservative ns of one dispatch: fixed overhead + bound rate x units.
    fn bound_estimate(&self, d: &TickDispatch) -> f64 {
        self.overhead + self.bound(d.kernel) * d.units as f64
    }

    /// Raise `kernel`'s peak to at least `ns_per_unit` (watchdog).
    fn raise(&mut self, kernel: Kernel, ns_per_unit: f64) {
        let p = &mut self.peak[kernel.index()];
        if ns_per_unit.is_finite() && ns_per_unit > *p {
            *p = ns_per_unit;
        }
    }

    /// Fold one measured slice of `dispatches` dispatches into the
    /// estimates. `pred` is the predicted ns per kernel of the slice. Each
    /// kernel's rate moves towards `rate * measured / predicted` by
    /// `COST_ALPHA` times its share of the prediction, in log space (a 1000x
    /// prior error is within 1% after 12 single-kernel slices, see
    /// `cost_model_tests`). The ratio is clamped to [1e-4, 1e4] per step so
    /// one bogus sample cannot wreck the model.
    ///
    /// The mean rates (`ns_per_unit`, used for tick budgets) fold the fixed
    /// per-dispatch overhead in, as before. The net rates and peaks (the cap
    /// bound, which adds the overhead separately) use the measurement minus
    /// `dispatches x overhead`, floored at 1/16 of it; otherwise
    /// smaller dispatches would look slower per unit and the cap bound would
    /// count the overhead twice and keep shrinking dispatches.
    fn update(&mut self, pred: &[f64; KERNEL_COUNT], dispatches: u32, measured_ns: f64) {
        let total: f64 = pred.iter().sum();
        if !(total > 0.0 && measured_ns.is_finite() && measured_ns > 0.0) {
            return;
        }
        let ratio = (measured_ns / total).clamp(1e-4, 1e4);
        let mut net_pred = [0.0; KERNEL_COUNT];
        for i in 0..KERNEL_COUNT {
            if pred[i] > 0.0 {
                net_pred[i] = pred[i] / self.ns_per_unit[i] * self.net[i];
            }
        }
        let net_total: f64 = net_pred.iter().sum();
        let net_measured =
            (measured_ns - self.overhead * f64::from(dispatches)).max(measured_ns / 16.0);
        let net_ratio = (net_measured / net_total).clamp(1e-4, 1e4);
        for i in 0..KERNEL_COUNT {
            if pred[i] > 0.0 {
                // Net rate implied if this kernel alone explained the error.
                self.peak[i] =
                    (self.net[i] * net_ratio.min(PEAK_SAMPLE_MAX)).max(self.peak[i] * PEAK_DECAY);
                self.net[i] *= net_ratio.powf(COST_ALPHA * net_pred[i] / net_total);
                self.ns_per_unit[i] *= ratio.powf(COST_ALPHA * pred[i] / total);
            }
        }
        self.calibrations += 1;
    }
}

/// One dispatch of a plan as [`GpuEngine::tick`] needs it (the params are
/// already in the slot's uniform records).
#[derive(Clone, Copy, Debug)]
struct TickDispatch {
    kernel: Kernel,
    windows: [u32; 4],
    groups: [u32; 3],
    /// Padded cost units: elements rounded up to whole 64-wide workgroups
    /// (element-wise) or multiply-adds rounded up to whole tiles and K-steps
    /// (matmul, see [`MatmulTiling::work`]).
    units: u64,
}

/// Watchdog counters (see [`GpuEngine::cap_overruns`]).
#[derive(Clone, Copy, Debug, Default)]
struct CapStats {
    overruns: u64,
    /// Longest attributed dispatch of a capped plan (0: none yet).
    worst_ns: f64,
}

/// Attribute `measured_ns` (one timed pass over `list`) to its dispatches in
/// proportion to their mean-model estimates; count and react to dispatches
/// over `cap_ns`. Returns the longest attributed dispatch. Allocation-free.
fn watch(
    cost: &mut CostModel,
    stats: &mut CapStats,
    list: &[TickDispatch],
    measured_ns: f64,
    cap_ns: Option<f64>,
) -> Option<f64> {
    let total: f64 = list.iter().map(|d| cost.estimate(d)).sum();
    if !(total > 0.0 && measured_ns.is_finite() && measured_ns > 0.0) {
        return None;
    }
    let mut worst = 0.0f64;
    for d in list {
        // `est / total` is exactly 1 for a one-dispatch pass, so then the
        // attributed time is exactly the measured time.
        let t = measured_ns * (cost.estimate(d) / total);
        worst = worst.max(t);
        if let Some(cap) = cap_ns {
            if t > cap {
                stats.overruns += 1;
                // Time beyond the fixed overhead (at least a quarter of t,
                // in case the overhead itself was underestimated).
                let work = (t - cost.overhead).max(0.25 * t);
                cost.raise(d.kernel, work / d.units.max(1) as f64 * WATCHDOG_MARGIN);
            }
        }
    }
    if cap_ns.is_some() {
        stats.worst_ns = stats.worst_ns.max(worst);
    }
    Some(worst)
}

/// A plan submitted with [`GpuEngine::submit_budgeted`]: its ring slot stays
/// reserved (inputs, uniforms and intermediates persist in it) until the
/// ticket is read or released.
#[derive(Debug)]
struct BudgetJob {
    frame: FrameTicket,
    /// Submission order (oldest job is ticked first).
    seq: u64,
    /// First uniform record of the job's dispatches in its slot.
    first_record: u32,
    /// Next dispatch to submit.
    cursor: u32,
    list: Arc<[TickDispatch]>,
    out_copies: Arc<[[u64; 3]]>,
    /// The plan's dispatch cap (ns), if it was prepared with one.
    cap_ns: Option<f64>,
    /// Predicted ns per kernel of the slice in flight.
    slice_pred: [f64; KERNEL_COUNT],
    /// First dispatch of the slice in flight.
    slice_start: u32,
    slice_dispatches: u32,
    /// Sum of measured slice GPU times.
    gpu_ns: f64,
    slices: u32,
    measured_slices: u32,
}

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

/// Bytes of resolved timestamps per frame: begin + end of the compute pass.
const TS_BYTES: u64 = 2 * wgpu::QUERY_SIZE as u64;

/// Timestamp-query objects, all created once in [`GpuEngine::new_with`].
#[derive(Debug)]
struct GpuTimer {
    /// Two queries (pass begin, pass end) per ring slot.
    query_set: wgpu::QuerySet,
    /// `QUERY_RESOLVE | COPY_SRC`, one `QUERY_RESOLVE_BUFFER_ALIGNMENT`-aligned
    /// record per ring slot. Copied into the slot's readback tail.
    resolve: wgpu::Buffer,
    /// Nanoseconds per tick.
    period_ns: f64,
}

/// Convert a (begin, end) tick pair to nanoseconds. `None` when the pair is
/// unusable: both zero (never written), or `end < begin` (counter wrapped,
/// e.g. Vulkan only guarantees 36 valid bits, or the driver reordered them).
/// The number of valid bits is not exposed by wgpu, so a wrapped pair cannot
/// be unwrapped reliably and is dropped instead of reported as a huge value.
fn ticks_to_ns(begin: u64, end: u64, period_ns: f64) -> Option<f64> {
    if (begin == 0 && end == 0) || end < begin {
        return None;
    }
    Some((end - begin) as f64 * period_ns)
}

/// The (begin, end) ticks stored in a mapped readback buffer's tail.
fn tail_ticks(view: &[u8], tail: Option<u64>) -> Option<(u64, u64)> {
    let start = usize::try_from(tail?).ok()?;
    let bytes = view.get(start..start + TS_BYTES as usize)?;
    let (pair, _) = bytes.as_chunks::<8>();
    Some((u64::from_ne_bytes(pair[0]), u64::from_ne_bytes(pair[1])))
}

/// Full reductions of more than this many elements run in two stages.
const FULL_REDUCE_SINGLE: u64 = 4096;

/// Two-stage plan of a full reduction over `numel` elements: `Some((g, r))`
/// = stage 1 reduces `r` rows of `g` elements (the last may be shorter,
/// never empty) into `r` partials, stage 2 reduces those. `g` is about
/// `sqrt(numel)` (a multiple of the reduce workgroup, at least 1024), so
/// both stages spread over many workgroups and stage 2 stays short. `None`:
/// small enough for one stage.
fn full_reduce_split(numel: u64) -> Option<(u64, u64)> {
    if numel <= FULL_REDUCE_SINGLE {
        return None;
    }
    let unit = u64::from(RED_WORKGROUP);
    let g = (numel.isqrt().div_ceil(unit) * unit).max(1024);
    Some((g, numel.div_ceil(g)))
}

/// One pass of a row op: kernel, its three tensors, rows x columns, and the
/// element stride between rows' outputs.
#[derive(Clone, Copy, Debug)]
struct RowStage {
    kernel: Kernel,
    tensors: [RowTensor; 3],
    rows: u64,
    cols: u64,
    ostride: u32,
}

impl RowStage {
    fn new(kernel: Kernel, tensors: [RowTensor; 3], rows: u64, cols: u64, ostride: u32) -> Self {
        Self {
            kernel,
            tensors,
            rows,
            cols,
            ostride,
        }
    }
}

/// Turns the pieces of one op into dispatches (params, grid, cost units),
/// checking each against the device grid limit and the dispatch cap.
struct Emit<'a> {
    dispatches: &'a mut Vec<Dispatch>,
    groups: &'a mut Vec<[u32; 3]>,
    units: &'a mut Vec<u64>,
    max_groups: u32,
    cap_ns: Option<f64>,
    cost: &'a CostModel,
    geom: &'a WindowGeom,
}

impl Emit<'_> {
    /// `k`, `n`: matmul K and N (row strides of A and B/C). Row ops: `k` is
    /// the input row stride, `ostride` the output stride. `bias_start` is the
    /// arena byte offset of a fused matmul's bias vector (`None` when unfused).
    #[allow(clippy::too_many_arguments)]
    fn pieces(
        &mut self,
        kernel: Kernel,
        pieces: &[Piece],
        k: u32,
        n: u32,
        ostride: u32,
        bias_start: Option<u64>,
        tiling: impl Fn(Kernel) -> MatmulTiling,
    ) -> Result<()> {
        let w = u64::from(EW_WORKGROUP);
        let rw = u64::from(RED_WORKGROUP);
        for pc in pieces {
            let mut windows = [pc.windows[0], pc.windows[1], pc.windows[2], 0];
            let mut p = Params {
                a_off: pc.offsets[0],
                b_off: pc.offsets[1],
                out_off: pc.offsets[2],
                ..Params::default()
            };
            let (grid, units) = match kernel {
                Kernel::Add | Kernel::Mul | Kernel::Relu => {
                    if pc.cols > 0 {
                        p.m = pc.count;
                        p.n = pc.cols;
                        p.ka = k;
                        p.len = pc.count * pc.cols;
                    } else {
                        p.len = pc.count;
                    }
                    let grid = ew_grid(p.len, self.max_groups)?;
                    p.groups_x = grid[0];
                    (grid, u64::from(p.len).div_ceil(w) * w)
                }
                Kernel::MatmulNaive | Kernel::MatmulTiled => {
                    // A block of `count` rows x `cols` columns x `depth`
                    // of K; `len` is the row stride of B and the output,
                    // `ka` the row stride of A.
                    p.m = pc.count;
                    p.k = pc.depth;
                    p.n = pc.cols;
                    p.len = n;
                    p.ka = k;
                    p.accumulate = u32::from(pc.accumulate);
                    if let (Some(bs), true) = (bias_start, pc.last_k) {
                        let (wd, od) = self
                            .geom
                            .place(bs + u64::from(pc.c0) * 4, u64::from(pc.cols) * 4)
                            .ok_or(CoreError::CapacityExceeded(
                                "fused matmul bias slice does not fit a binding window",
                            ))?;
                        windows[3] = wd;
                        p.ostride = od;
                        p.mode = 1;
                    }
                    let t = tiling(kernel);
                    let units = t.work(u64::from(p.m), u64::from(p.n), u64::from(p.k));
                    ([p.n.div_ceil(t.edge), p.m.div_ceil(t.edge), 1], units)
                }
                Kernel::ReduceSum | Kernel::ReduceMax | Kernel::SoftmaxExpSum => {
                    p.m = pc.count;
                    p.n = pc.cols;
                    p.ka = k;
                    p.len = pc.valid;
                    p.mode = kernel.reduce_mode();
                    p.ostride = ostride;
                    p.accumulate = u32::from(pc.accumulate);
                    let grid = grid_2d(p.m, self.max_groups)?;
                    p.groups_x = grid[0];
                    (grid, u64::from(p.m) * u64::from(p.n).div_ceil(rw) * rw)
                }
                Kernel::SoftmaxNorm => {
                    p.m = pc.count;
                    p.n = pc.cols;
                    p.ka = k;
                    // A block is whole rows or a slice of one row, inside
                    // the tensor, so m * n <= numel fits u32.
                    p.len = pc.count * pc.cols;
                    let grid = ew_grid(p.len, self.max_groups)?;
                    p.groups_x = grid[0];
                    (grid, u64::from(p.m) * u64::from(p.n).div_ceil(rw) * rw)
                }
            };
            if grid.iter().any(|&g| g > self.max_groups) {
                return Err(CoreError::CapacityExceeded(
                    "dispatch exceeds max_compute_workgroups_per_dimension",
                ));
            }
            let est = self.cost.overhead + self.cost.bound(kernel) * units as f64;
            if self.cap_ns.is_some_and(|c| est > c * (1.0 + CAP_SLACK)) {
                return Err(CoreError::CapacityExceeded(
                    "op cannot be split under the dispatch cap",
                ));
            }
            self.dispatches.push(Dispatch {
                params: p,
                kernel,
                windows,
            });
            self.groups.push(grid);
            self.units.push(units);
        }
        Ok(())
    }
}

static NEXT_PLAN_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_ENGINE_ID: AtomicU64 = AtomicU64::new(1);

/// A graph compiled for a particular engine's ring sizes. Building a plan
/// allocates CPU memory and must happen outside the hot loop; running it does
/// not create any GPU resources.
#[derive(Debug)]
pub struct GpuPlan {
    id: u64,
    graph: Graph,
    /// Byte offset of every value within the plan's arena range.
    value_offsets: Vec<u64>,
    arena_bytes: u64,
    /// Byte offset of each input within the plan's upload range.
    input_offsets: Vec<u64>,
    input_bytes: u64,
    /// Byte offset of each output within the plan's readback range.
    output_offsets: Vec<u64>,
    output_bytes: u64,
    /// Every dispatch, in execution order. A node whose tensors do not fit
    /// one binding window contributes several (chunks).
    dispatches: Vec<Dispatch>,
    /// Workgroup grid of each dispatch (same order), for `dispatch_grid`.
    groups: Vec<[u32; 3]>,
    /// The dispatches as [`GpuEngine::tick`] submits them (shared with
    /// budgeted jobs without copying).
    tick_list: Arc<[TickDispatch]>,
    /// Output copies `(arena offset, offset in the readback range, bytes)`.
    out_copies: Arc<[[u64; 3]]>,
    /// Per-dispatch time cap (ns) this plan was prepared under.
    cap_ns: Option<f64>,
    /// Matmul ops split along K.
    k_split_ops: u32,
    /// Tiled matmul ops prepared with the naive kernel instead because one
    /// tiled block could not fit the cap.
    tiled_fallbacks: u32,
    /// `MatMul + Bias + ReLU` subgraphs fused into a single matmul kernel pass.
    fused_ops: u32,
}

/// One precomputed dispatch: params (element offsets inside the windows),
/// the pipeline, and the four window offsets (bytes into the slot's arena
/// buffer, the dynamic offsets of bindings 0, 1, 2, 4).
#[derive(Clone, Copy, Debug)]
struct Dispatch {
    params: Params,
    kernel: Kernel,
    windows: [u32; 4],
}

impl GpuPlan {
    /// The graph this plan executes.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Workgroup grid of every dispatch, in execution order. Nodes split
    /// across binding windows contribute one entry per chunk.
    pub fn dispatch_grid(&self) -> &[[u32; 3]] {
        &self.groups
    }

    /// Number of dispatches per frame (>= number of nodes).
    pub fn dispatch_count(&self) -> usize {
        self.dispatches.len()
    }

    /// The per-dispatch time cap this plan was prepared under
    /// ([`GpuEngine::prepare_capped`]), if any.
    pub fn dispatch_cap(&self) -> Option<Duration> {
        self.cap_ns.map(|ns| Duration::from_nanos(ns as u64))
    }

    /// Matmul ops split along K (their results are summed in a different
    /// order than an unsplit dispatch, so they are not bit-identical).
    pub fn k_split_ops(&self) -> usize {
        self.k_split_ops as usize
    }

    /// Tiled matmul ops that use the naive kernel because the smallest tiled
    /// block (64x64 outputs x 16 K) could not fit the dispatch cap.
    pub fn tiled_fallbacks(&self) -> usize {
        self.tiled_fallbacks as usize
    }

    /// `MatMul + Bias + ReLU` subgraphs fused into a single matmul kernel pass.
    pub fn fused_ops(&self) -> usize {
        self.fused_ops as usize
    }
}

/// Handle to a submitted frame whose outputs have not been read back yet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FrameTicket {
    slot: usize,
    generation: u64,
    plan_id: u64,
    readback_offset: u64,
}

/// Handle to a frame submitted with [`GpuEngine::submit_async`].
///
/// Plain data: it can be copied, stored, or round-tripped through C. Every
/// use is validated against the engine's own record of the slot, so a stale,
/// already-read, released, foreign or forged ticket is rejected with
/// [`CoreError::StaleTicket`]; it can never select memory by itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AsyncTicket {
    /// Engine that issued the ticket.
    pub engine_id: u64,
    /// Ring slot generation at submit time.
    pub generation: u64,
    /// Ring slot index.
    pub slot: u32,
}

/// Async state of one ring slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncSlot {
    /// No async frame owns the slot.
    Free,
    /// An unread async frame owns the slot; its readback buffer has a
    /// `map_async` in flight or completed.
    Pending(FrameTicket),
    /// The ticket was released before its GPU work finished; the slot is
    /// reusable once the readback map resolves.
    Draining,
    /// A budgeted job still has dispatches to submit; its record is in
    /// `GpuEngine::jobs`. The slot is skipped by every other submit.
    Budgeted,
}

/// What [`GpuEngine::stage`] prepared in a freshly acquired slot.
struct Staged {
    slot: usize,
    generation: u64,
    readback_offset: u64,
    first_record: u32,
    enc: wgpu::CommandEncoder,
}

/// Owns the fixed ring and its bind groups, and shares the device and its
/// kernels (pipelines) with other engines on the same [`GpuContext`]. All
/// GPU objects are created in [`GpuEngine::new`] (the kernels by the first
/// engine on a context); none are created per frame.
#[derive(Debug)]
pub struct GpuEngine {
    ctx: GpuContext,
    ring: GpuRing,
    /// The device's kernels, shared with every engine on the same context.
    kernels: Arc<Kernels>,
    /// One bind group per ring slot (that slot's arena windows + uniforms).
    bind_groups: Vec<wgpu::BindGroup>,
    geom: WindowGeom,
    readback_states: Vec<Arc<AtomicU8>>,
    async_slots: Vec<AsyncSlot>,
    id: u64,
    resource_creations: u64,
    timer: Option<GpuTimer>,
    /// GPU time of the most recently read frame, if it was measured.
    last_gpu_ns: Option<f64>,
    /// Frames whose timestamp pair was unusable (see `ticks_to_ns`).
    invalid_timestamps: u64,
    /// Budgeted job per ring slot (`Some` while the slot is `Budgeted`, or
    /// `Pending` with a finished job not read yet).
    jobs: Vec<Option<BudgetJob>>,
    /// Slot whose last tick slice has been submitted but not yet collected.
    inflight: Option<usize>,
    next_seq: u64,
    cost: CostModel,
    cap: CapStats,
}

impl GpuEngine {
    /// Create a headless context and engine in one step.
    pub fn new_headless(opts: &ContextOptions, cfg: RingConfig) -> Result<Self> {
        Self::new(GpuContext::new_headless(opts)?, cfg)
    }

    /// Allocate the ring and build all pipelines. This is the only place GPU
    /// resources are created.
    pub fn new(ctx: GpuContext, cfg: RingConfig) -> Result<Self> {
        Self::new_with(ctx, cfg, EngineOptions::default())
    }

    /// Create a headless context and engine with [`EngineOptions`]. GPU
    /// timing also needs `opts.timestamp_queries`.
    pub fn new_headless_with(
        opts: &crate::gpu::ContextOptions,
        cfg: RingConfig,
        engine: EngineOptions,
    ) -> Result<Self> {
        Self::new_with(GpuContext::new_headless(opts)?, cfg, engine)
    }

    /// [`Self::new`] with [`EngineOptions`]. With GPU timing active this also
    /// creates one query set and one resolve buffer, and every readback
    /// buffer gets a 16-byte tail; nothing is created later.
    pub fn new_with(ctx: GpuContext, cfg: RingConfig, opts: EngineOptions) -> Result<Self> {
        // The tiled matmul needs these; they are the WebGPU defaults, but a
        // downlevel device may report less. Fail here, not at dispatch.
        let limits = ctx.limits();
        if limits.max_compute_workgroup_storage_size < MM_TILED_SHARED_BYTES
            || limits.max_compute_invocations_per_workgroup
                < MM_TILED_WORKGROUP * MM_TILED_WORKGROUP
            || limits.max_compute_workgroup_size_x < MM_TILED_WORKGROUP
            || limits.max_compute_workgroup_size_y < MM_TILED_WORKGROUP
        {
            return Err(CoreError::CapacityExceeded(
                "device compute limits below what matmul_tiled_main needs",
            ));
        }
        // Four dynamic storage windows + one dynamic uniform per dispatch.
        if limits.max_dynamic_storage_buffers_per_pipeline_layout < 4
            || limits.max_storage_buffers_per_shader_stage < 4
            || limits.max_dynamic_uniform_buffers_per_pipeline_layout < 1
        {
            return Err(CoreError::CapacityExceeded(
                "device binding limits below 4 dynamic storage + 1 dynamic uniform",
            ));
        }
        let timing = opts.gpu_timing && ctx.timestamp_queries();
        let ring = GpuRing::new(&ctx, cfg, if timing { TS_BYTES } else { 0 })?;
        let align = u64::from(limits.min_storage_buffer_offset_alignment).max(4);
        let cap = opts
            .max_binding_bytes
            .unwrap_or(u64::MAX)
            .min(limits.max_storage_buffer_binding_size)
            .min(ring.arena_segment);
        let window = cap / align * align;
        if window == 0 {
            return Err(CoreError::CapacityExceeded(
                "storage binding window smaller than min_storage_buffer_offset_alignment",
            ));
        }
        let geom = WindowGeom {
            window,
            buffer: ring.arena_segment,
            align,
        };
        let (kernels, created_kernels) = ctx.kernels_or_init();
        let bind_groups = (0..cfg.frames_in_flight as usize)
            .map(|slot| {
                let arena = ring.arena_buffer(slot);
                let win = |binding: u32| wgpu::BindGroupEntry {
                    binding,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: arena,
                        offset: 0,
                        size: wgpu::BufferSize::new(window),
                    }),
                };
                ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("uae slot bind group"),
                    layout: &kernels.layout,
                    entries: &[
                        win(0),
                        win(1),
                        win(2),
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                                buffer: &ring.uniforms,
                                offset: 0,
                                size: wgpu::BufferSize::new(PARAMS_SIZE),
                            }),
                        },
                        win(4),
                    ],
                })
            })
            .collect();
        let timer = if timing {
            let frames = cfg.frames_in_flight;
            let count = frames
                .checked_mul(2)
                .filter(|&c| c <= wgpu::QUERY_SET_MAX_QUERIES)
                .ok_or(CoreError::CapacityExceeded(
                    "frames_in_flight too large for a timestamp query set",
                ))?;
            let query_set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("uae pass timestamps"),
                ty: wgpu::QueryType::Timestamp,
                count,
            });
            let resolve = ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("uae timestamp resolve"),
                size: u64::from(frames) * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            Some(GpuTimer {
                query_set,
                resolve,
                period_ns: f64::from(ctx.timestamp_period()),
            })
        } else {
            None
        };
        ctx.wait(None)?;
        let readback_states = (0..cfg.frames_in_flight)
            .map(|_| Arc::new(AtomicU8::new(MAP_OK)))
            .collect();
        let async_slots = vec![AsyncSlot::Free; cfg.frames_in_flight as usize];
        let jobs = (0..cfg.frames_in_flight).map(|_| None).collect();
        let mut eng = Self {
            ctx,
            ring,
            kernels,
            bind_groups,
            geom,
            readback_states,
            async_slots,
            id: NEXT_ENGINE_ID.fetch_add(1, Ordering::Relaxed),
            // shader module + bind group layout + pipeline layout + pipelines
            // (only if this engine created the device's shared kernels)
            // + one bind group per slot (+ query set when timing)
            resource_creations: if created_kernels {
                3 + PIPELINE_COUNT
            } else {
                0
            } + u64::from(cfg.frames_in_flight)
                + u64::from(timer.is_some()),
            timer,
            last_gpu_ns: None,
            invalid_timestamps: 0,
            jobs,
            inflight: None,
            next_seq: 0,
            cost: CostModel::prior(),
            cap: CapStats::default(),
        };
        if eng.timer.is_some() {
            eng.cost.overhead = eng.measure_dispatch_overhead();
        }
        Ok(eng)
    }

    /// Fixed GPU cost of one dispatch in its own compute pass, measured at
    /// init: one warm-up, then the fastest of a few timed sync frames of a
    /// one-dispatch 64-element add (pass begin/end timestamps, so launch and
    /// pass overhead, not copies). Used only by the dispatch-cap bound. 0 if
    /// the ring is too small for the probe or no sample was usable. Creates
    /// no GPU resources (the probe runs through the ring like any frame).
    fn measure_dispatch_overhead(&mut self) -> f64 {
        const SAMPLES: usize = 7;
        let mut g = Graph::new();
        let built = (|| {
            let x = g.input(crate::Shape::matrix(1, 64)?)?;
            let y = g.add(x, x)?;
            g.mark_output(y)
        })();
        let Ok(plan) = built.and_then(|()| self.prepare_with(&g, PlanOptions::default())) else {
            return 0.0;
        };
        let input = [0.0f32; 64];
        let mut out = [0.0f32; 64];
        let mut samples = [0.0f64; SAMPLES];
        let mut n = 0;
        for i in 0..=SAMPLES {
            if self.run(&plan, &[&input], &mut [&mut out]).is_err() {
                break;
            }
            if let (true, Some(ns)) = (i > 0, self.last_gpu_ns) {
                samples[n] = ns;
                n += 1;
            }
        }
        self.last_gpu_ns = None;
        // The probe's frames do not count as invalid-timestamp frames.
        self.invalid_timestamps = 0;
        if n == 0 {
            return 0.0;
        }
        // The fastest sample: host contention only ever adds time to a
        // fixed cost, and an inflated overhead would make small caps
        // unsatisfiable. Slower-than-estimated dispatches are what the
        // conservative rates and the watchdog are for.
        samples[..n].iter().copied().fold(f64::INFINITY, f64::min)
    }

    /// The device context.
    pub fn context(&self) -> &GpuContext {
        &self.ctx
    }

    /// Ring sizes in effect.
    pub fn ring_config(&self) -> RingConfig {
        self.ring.config()
    }

    /// Ring counters.
    pub fn ring_stats(&self) -> RingStats {
        self.ring.stats()
    }

    /// Number of `wgpu::Buffer`s ever created by this engine. Constant after
    /// [`GpuEngine::new`] returns.
    pub fn buffer_creations(&self) -> u64 {
        self.ring.stats().buffer_creations + u64::from(self.timer.is_some())
    }

    /// Bytes of each storage-binding window: the device's
    /// `max_storage_buffer_binding_size`, capped by
    /// [`EngineOptions::max_binding_bytes`] and the arena size, rounded down
    /// to `min_storage_buffer_offset_alignment`. A tensor (or chunk) must fit
    /// one window; bigger element-wise ops and matmul rows are split.
    pub fn binding_window_bytes(&self) -> u64 {
        self.geom.window
    }

    /// Bytes of each ring slot's arena buffer (the largest graph a plan can
    /// hold, all values together).
    pub fn arena_buffer_bytes(&self) -> u64 {
        self.geom.buffer
    }

    /// Whether frames are GPU-timed (requested and supported).
    pub fn gpu_timing(&self) -> bool {
        self.timer.is_some()
    }

    /// GPU-only time, in nanoseconds, of the compute pass of the frame most
    /// recently read with [`Self::readback`], [`Self::run`] or
    /// [`Self::read_async`]. `None` when timing is off, no frame has been
    /// read, the plan has no outputs, or that frame's timestamps were
    /// unusable (counted by [`Self::invalid_timestamp_frames`]).
    ///
    /// It spans every dispatch of the frame (one compute pass), not the
    /// upload or readback copies.
    pub fn last_gpu_time_ns(&self) -> Option<f64> {
        self.last_gpu_ns
    }

    /// Frames read so far whose timestamp pair was zero or out of order.
    pub fn invalid_timestamp_frames(&self) -> u64 {
        self.invalid_timestamps
    }

    /// Number of non-buffer GPU objects (pipelines, layouts, bind groups,
    /// shader modules) this engine ever created. Constant after init. The
    /// kernels (module, layouts, pipelines) are shared per device and
    /// counted only by the engine that created them.
    pub fn resource_creations(&self) -> u64 {
        self.resource_creations
    }

    /// Compile `graph` against this engine's ring sizes with default
    /// [`PlanOptions`] (tiled matmul).
    pub fn prepare(&self, graph: &Graph) -> Result<GpuPlan> {
        self.prepare_with(graph, PlanOptions::default())
    }

    /// Compile `graph` against this engine's ring sizes. Rejects (with
    /// [`CoreError::CapacityExceeded`]) any node whose dispatch grid would
    /// exceed `max_compute_workgroups_per_dimension`.
    pub fn prepare_with(&self, graph: &Graph, opts: PlanOptions) -> Result<GpuPlan> {
        self.prepare_impl(graph, opts, None, None)
    }

    /// [`Self::prepare_with`], additionally cutting every op into dispatches
    /// no bigger than `slice` (see [`SliceOptions`]), for budgeted execution
    /// with [`Self::submit_budgeted`] and [`Self::tick`], under the default
    /// per-dispatch cap [`DEFAULT_DISPATCH_CAP`]: this is
    /// `prepare_capped(graph, opts, Some(slice), DEFAULT_DISPATCH_CAP)`.
    /// Results are bit-identical to an unsliced plan unless the cap forces a
    /// K-split ([`GpuPlan::k_split_ops`]). All splitting happens here; ticks
    /// only walk the precomputed list.
    pub fn prepare_sliced(
        &self,
        graph: &Graph,
        opts: PlanOptions,
        slice: SliceOptions,
    ) -> Result<GpuPlan> {
        self.prepare_capped(graph, opts, Some(slice), DEFAULT_DISPATCH_CAP)
    }

    /// Compile `graph` so that no single dispatch is *estimated* to run
    /// longer than `cap` on the GPU, optionally also applying the work caps
    /// of `slice`. The plan works with every execution path
    /// ([`Self::run`], [`Self::submit`], [`Self::submit_async`],
    /// [`Self::submit_budgeted`]).
    ///
    /// Each dispatch's duration is estimated as the measured fixed
    /// per-dispatch overhead ([`TickCostModel::dispatch_overhead_ns`]) plus
    /// the cost model's conservative rate
    /// ([`TickCostModel::conservative_ns_per_unit`]) times its padded work;
    /// a cap at or below the overhead rejects every op. Element-wise ops are cut into chunks; matmuls into
    /// row blocks, then one-tile-high column blocks, then K slices of one
    /// output tile (the first slice stores, the rest accumulate into the
    /// output; numerically equivalent but not bit-identical to an unsplit
    /// matmul). A tiled matmul whose smallest block (64x64 outputs x 16 K)
    /// cannot fit uses the naive kernel ([`GpuPlan::tiled_fallbacks`]); an op
    /// that cannot fit even with the smallest dispatch is rejected with
    /// [`CoreError::CapacityExceeded`]. `cap` must be in
    /// `(0, MAX_DISPATCH_CAP]`, otherwise [`CoreError::InvalidId`].
    ///
    /// This is an estimate-based bound, not preemption: a dispatch that runs
    /// slower than estimated (contention, clocks, a cold cache, a bad
    /// calibration) still runs to completion. With GPU timing on, the
    /// watchdog ([`Self::cap_overruns`]) detects such dispatches and raises
    /// the kernel's conservative rate, so plans prepared afterwards are cut
    /// finer; [`Self::plan_within_cap`] tells whether an existing plan should
    /// be re-prepared (outside the hot loop).
    pub fn prepare_capped(
        &self,
        graph: &Graph,
        opts: PlanOptions,
        slice: Option<SliceOptions>,
        cap: Duration,
    ) -> Result<GpuPlan> {
        if cap.is_zero() || cap > MAX_DISPATCH_CAP {
            return Err(CoreError::InvalidId(
                "dispatch cap must be greater than 0 and at most MAX_DISPATCH_CAP",
            ));
        }
        self.prepare_impl(graph, opts, slice, Some(cap.as_secs_f64() * 1e9))
    }

    fn prepare_impl(
        &self,
        graph: &Graph,
        opts: PlanOptions,
        slice: Option<SliceOptions>,
        cap_ns: Option<f64>,
    ) -> Result<GpuPlan> {
        let cfg = self.ring.config();
        let limits = self.ctx.limits();
        let max_groups = limits.max_compute_workgroups_per_dimension;

        let n_vals = graph.num_values();
        let n_nodes = graph.num_nodes();
        let mut is_output = vec![false; n_vals];
        for &v in graph.outputs() {
            is_output[v.0 as usize] = true;
        }
        let mut uses = vec![0u32; n_vals];
        let mut only_consumer = vec![0usize; n_vals];
        for i in 0..n_nodes {
            let (op, a, b, _) = graph.node(i).ok_or(CoreError::InvalidId("node"))?;
            uses[a.0 as usize] += 1;
            only_consumer[a.0 as usize] = i;
            if matches!(op, Op::Add | Op::Mul | Op::MatMul) {
                uses[b.0 as usize] += 1;
                only_consumer[b.0 as usize] = i;
            }
        }
        // Detect single-use `MatMul -> Add(bias) -> Relu` chains and fuse them
        // into the `Relu` node's position (topologically after `a`, `b`, and
        // `bias`), eliding the two intermediate tensors from the arena.
        let mut skip_node = vec![false; n_nodes];
        let mut fused_at_relu = vec![None; n_nodes];
        let mut elided_value = vec![false; n_vals];
        let mut fused_ops = 0u32;
        for i in 0..n_nodes {
            let (op_i, a, b, mm_out) = graph.node(i).ok_or(CoreError::InvalidId("node"))?;
            if op_i != Op::MatMul || is_output[mm_out.0 as usize] || uses[mm_out.0 as usize] != 1 {
                continue;
            }
            let j = only_consumer[mm_out.0 as usize];
            let (op_j, add_a, add_b, add_out) =
                graph.node(j).ok_or(CoreError::InvalidId("node"))?;
            if op_j != Op::Add || is_output[add_out.0 as usize] || uses[add_out.0 as usize] != 1 {
                continue;
            }
            let bias = if add_a == mm_out { add_b } else { add_a };
            if !crate::graph::is_bias_for(graph.value_shape(mm_out)?, graph.value_shape(bias)?) {
                continue;
            }
            let k = only_consumer[add_out.0 as usize];
            let (op_k, _, _, _) = graph.node(k).ok_or(CoreError::InvalidId("node"))?;
            if op_k != Op::Relu {
                continue;
            }
            skip_node[i] = true;
            skip_node[j] = true;
            fused_at_relu[k] = Some((a, b, bias));
            elided_value[mm_out.0 as usize] = true;
            elided_value[add_out.0 as usize] = true;
            fused_ops += 1;
        }

        let mut value_offsets = Vec::with_capacity(n_vals);
        let mut cursor = 0u64;
        for (i, &elided) in elided_value.iter().enumerate() {
            let shape = graph.value_shape(crate::graph::ValueId(i as u32))?;
            value_offsets.push(cursor);
            if !elided {
                cursor += shape.numel() as u64 * 4;
            }
        }
        // Hidden scratch of multi-pass row ops (softmax row statistics,
        // full-reduction partials) after every value: one region reused by
        // each such node, since dispatches run in order.
        let mut scratch_elems = 0u64;
        for i in 0..graph.num_nodes() {
            let (op, a, _, _) = graph.node(i).ok_or(CoreError::InvalidId("node"))?;
            let s = graph.value_shape(a)?;
            let numel = s.numel() as u64;
            let need = match op {
                Op::Softmax => 2 * (numel / u64::from(s.dims()[s.rank() - 1])),
                Op::SumAll | Op::MaxAll => full_reduce_split(numel).map_or(0, |(_, r)| r),
                _ => 0,
            };
            scratch_elems = scratch_elems.max(need);
        }
        let scratch = cursor.div_ceil(256) * 256;
        let arena_bytes = if scratch_elems > 0 {
            scratch + scratch_elems * 4
        } else {
            cursor
        };
        if arena_bytes > self.ring.arena_segment {
            return Err(CoreError::CapacityExceeded(
                "graph does not fit in one arena segment",
            ));
        }

        let mut input_offsets = Vec::with_capacity(graph.inputs().len());
        let mut input_bytes = 0u64;
        for &v in graph.inputs() {
            input_offsets.push(input_bytes);
            input_bytes += graph.value_shape(v)?.numel() as u64 * 4;
        }
        if input_bytes > cfg.upload_bytes {
            return Err(CoreError::CapacityExceeded(
                "graph inputs exceed upload segment",
            ));
        }

        let mut output_offsets = Vec::with_capacity(graph.outputs().len());
        let mut output_bytes = 0u64;
        for &v in graph.outputs() {
            output_offsets.push(output_bytes);
            output_bytes += graph.value_shape(v)?.numel() as u64 * 4;
        }
        if output_bytes > cfg.readback_bytes {
            return Err(CoreError::CapacityExceeded(
                "graph outputs exceed readback segment",
            ));
        }
        let max = cfg.max_dispatches as usize;
        if n_nodes - (fused_ops as usize * 2) > max {
            return Err(CoreError::CapacityExceeded(
                "graph has more nodes than max_dispatches",
            ));
        }

        let mut dispatches = Vec::with_capacity(n_nodes);
        let mut groups_all = Vec::with_capacity(n_nodes);
        let mut units_all: Vec<u64> = Vec::with_capacity(n_nodes);
        let mut pieces: Vec<Piece> = Vec::new();
        let mut k_split_ops = 0u32;
        let mut tiled_fallbacks = 0u32;
        // Largest work per dispatch that the cap allows for `kernel`.
        let cap_units = |kernel: Kernel| {
            cap_ns.map(|c| ((c - self.cost.overhead).max(0.0) / self.cost.bound(kernel)) as u64)
        };
        let min_opt = |a: Option<u64>, b: Option<u64>| match (a, b) {
            (Some(x), Some(y)) => Some(x.min(y)),
            (x, None) => x,
            (None, y) => y,
        };
        let tiling = |kernel: Kernel| match kernel {
            Kernel::MatmulTiled => MatmulTiling {
                edge: MM_TILE,
                k_step: MM_TILED_K_STEP,
            },
            _ => MatmulTiling {
                edge: MM_WORKGROUP,
                k_step: 1,
            },
        };
        let ew_unit = u64::from(EW_WORKGROUP).max(self.geom.align / 4);
        let mut out = Emit {
            dispatches: &mut dispatches,
            groups: &mut groups_all,
            units: &mut units_all,
            max_groups,
            cap_ns,
            cost: &self.cost,
            geom: &self.geom,
        };
        for i in 0..n_nodes {
            if skip_node[i] {
                continue;
            }
            let (op, a, b, out_v, bias_start) = match fused_at_relu[i] {
                Some((mm_a, mm_b, bias)) => {
                    let (_, _, _, out_v) = graph.node(i).ok_or(CoreError::InvalidId("node"))?;
                    (
                        Op::MatMul,
                        mm_a,
                        mm_b,
                        out_v,
                        Some(value_offsets[bias.0 as usize]),
                    )
                }
                None => {
                    let (op, a, b, out_v) = graph.node(i).ok_or(CoreError::InvalidId("node"))?;
                    (op, a, b, out_v, None)
                }
            };
            let a_shape = graph.value_shape(a)?;
            let b_shape = graph.value_shape(b)?;
            let out_shape = graph.value_shape(out_v)?;
            let starts = [a, b, out_v].map(|v| value_offsets[v.0 as usize]);
            let left = max - out.dispatches.len();
            pieces.clear();
            let is_broadcast_add = op == Op::Add && a_shape != b_shape;
            if !is_broadcast_add {
                if let Some(mut kernel) = Kernel::for_simple_op(op, opts.matmul) {
                    let (k, n) = match kernel {
                        Kernel::MatmulNaive | Kernel::MatmulTiled => {
                            let (m, k, n) =
                                (a_shape.dims()[0], a_shape.dims()[1], out_shape.dims()[1]);
                            if kernel == Kernel::MatmulTiled
                                && cap_units(kernel).is_some_and(|c| c < tiling(kernel).min_work())
                            {
                                kernel = Kernel::MatmulNaive;
                                tiled_fallbacks += 1;
                            }
                            let by_cap = cap_units(kernel);
                            let t = tiling(kernel);
                            if by_cap.is_some_and(|c| c < t.min_work()) {
                                return Err(CoreError::CapacityExceeded(
                                    "matmul cannot be split under the dispatch cap",
                                ));
                            }
                            let cap = min_opt(slice.map(|s| s.max_matmul_macs), by_cap);
                            split_matmul(&self.geom, starts, m, k, n, t, cap, left, &mut pieces)?;
                            if pieces.iter().any(|p| p.depth < k) {
                                k_split_ops += 1;
                            }
                            (k, n)
                        }
                        _ => {
                            // Element-wise (equal-shape add, mul, relu). numel fits
                            // u32 by the Shape invariant.
                            let len = out_shape.numel() as u32;
                            let by_cap = cap_units(kernel).map(|u| u / ew_unit * ew_unit);
                            if by_cap.is_some_and(|c| c < u64::from(len).min(ew_unit)) {
                                return Err(CoreError::CapacityExceeded(
                                    "element-wise op cannot be split under the dispatch cap",
                                ));
                            }
                            let cap =
                                min_opt(slice.map(|s| u64::from(s.max_elementwise_elems)), by_cap);
                            split_elementwise(&self.geom, starts, len, cap, left, &mut pieces)?;
                            (0, 0)
                        }
                    };
                    out.pieces(kernel, &pieces, k, n, 0, bias_start, tiling)?;
                    continue;
                }
            }
            // Row ops: one or more row-reduction / normalisation passes.
            let numel = a_shape.numel() as u64;
            let last = u64::from(a_shape.dims()[a_shape.rank() - 1]);
            let rows = numel / last;
            let whole = |start: u64, stride: u64, len: u64| RowTensor {
                start,
                stride,
                width: None,
                len,
            };
            let per_row = |start: u64, stride: u64, w: u64, len: u64| RowTensor {
                start,
                stride,
                width: Some(w),
                len,
            };
            let input = whole(starts[0], last, numel);
            let mut stages: [Option<RowStage>; 3] = [None; 3];
            match op {
                Op::SumLast | Op::MaxLast => {
                    let kernel = if op == Op::SumLast {
                        Kernel::ReduceSum
                    } else {
                        Kernel::ReduceMax
                    };
                    let o = per_row(starts[2], 1, 1, rows);
                    stages[0] = Some(RowStage::new(kernel, [input, o, o], rows, last, 1));
                }
                Op::SumAll | Op::MaxAll => {
                    let kernel = if op == Op::SumAll {
                        Kernel::ReduceSum
                    } else {
                        Kernel::ReduceMax
                    };
                    let o = per_row(starts[2], 1, 1, 1);
                    match full_reduce_split(numel) {
                        None => {
                            let x = whole(starts[0], numel, numel);
                            stages[0] = Some(RowStage::new(kernel, [x, o, o], 1, numel, 1));
                        }
                        Some((g, r)) => {
                            let x = whole(starts[0], g, numel);
                            let part = per_row(scratch, 1, 1, r);
                            stages[0] = Some(RowStage::new(kernel, [x, part, part], r, g, 1));
                            let p2 = whole(scratch, r, r);
                            stages[1] = Some(RowStage::new(kernel, [p2, o, o], 1, r, 1));
                        }
                    }
                }
                Op::Softmax => {
                    let stat_max = per_row(scratch, 2, 1, 2 * rows);
                    let stats = per_row(scratch, 2, 2, 2 * rows);
                    let o = whole(starts[2], last, numel);
                    stages = [
                        Some(RowStage::new(
                            Kernel::ReduceMax,
                            [input, stat_max, stat_max],
                            rows,
                            last,
                            2,
                        )),
                        Some(RowStage::new(
                            Kernel::SoftmaxExpSum,
                            [input, stats, stats],
                            rows,
                            last,
                            2,
                        )),
                        Some(RowStage::new(
                            Kernel::SoftmaxNorm,
                            [input, stats, o],
                            rows,
                            last,
                            0,
                        )),
                    ];
                }
                Op::Add => {
                    let bias_row = whole(starts[1], 0, last);
                    let o = whole(starts[2], last, numel);
                    stages[0] = Some(RowStage::new(
                        Kernel::Add,
                        [input, bias_row, o],
                        rows,
                        last,
                        0,
                    ));
                }
                Op::Mul | Op::MatMul | Op::Relu => {
                    return Err(CoreError::InvalidId("op without a GPU lowering"));
                }
            }
            for st in stages.iter().flatten() {
                let unit = u64::from(RED_WORKGROUP);
                let by_cap = cap_units(st.kernel);
                if by_cap.is_some_and(|c| c < unit) {
                    return Err(CoreError::CapacityExceeded(if st.kernel == Kernel::Add {
                        "element-wise op cannot be split under the dispatch cap"
                    } else {
                        "row op cannot be split under the dispatch cap"
                    }));
                }
                let cap = min_opt(slice.map(|s| u64::from(s.max_elementwise_elems)), by_cap);
                pieces.clear();
                let left = max - out.dispatches.len();
                split_rows(
                    &self.geom,
                    st.tensors,
                    st.rows,
                    st.cols,
                    unit,
                    cap,
                    left,
                    &mut pieces,
                )?;
                // Row strides fit u32: they are at most numel.
                out.pieces(
                    st.kernel,
                    &pieces,
                    st.tensors[0].stride as u32,
                    0,
                    st.ostride,
                    None,
                    tiling,
                )?;
            }
        }

        let tick_list = dispatches
            .iter()
            .zip(&groups_all)
            .zip(&units_all)
            .map(|((d, &groups), &units)| TickDispatch {
                kernel: d.kernel,
                windows: d.windows,
                groups,
                units,
            })
            .collect();
        let mut out_copies = Vec::with_capacity(graph.outputs().len());
        for (&v, &off) in graph.outputs().iter().zip(&output_offsets) {
            let bytes = graph.value_shape(v)?.numel() as u64 * 4;
            out_copies.push([value_offsets[v.0 as usize], off, bytes]);
        }

        Ok(GpuPlan {
            id: NEXT_PLAN_ID.fetch_add(1, Ordering::Relaxed),
            graph: graph.clone(),
            value_offsets,
            arena_bytes,
            input_offsets,
            input_bytes,
            output_offsets,
            output_bytes,
            dispatches,
            groups: groups_all,
            tick_list,
            out_copies: out_copies.into(),
            cap_ns,
            k_split_ops,
            tiled_fallbacks,
            fused_ops,
        })
    }

    /// Upload inputs, record all dispatches and submit them in the next ring
    /// slot. Creates no GPU resources.
    ///
    /// Returns [`CoreError::Busy`] if the slot it needs holds an unread
    /// [`AsyncTicket`]. If that slot holds a released ticket whose GPU work
    /// is still running, this waits for it. Slots reserved by unfinished
    /// budgeted jobs ([`Self::submit_budgeted`]) are skipped; `Busy` if every
    /// slot is reserved.
    pub fn submit(&mut self, plan: &GpuPlan, inputs: &[&[f32]]) -> Result<FrameTicket> {
        plan.graph.check_inputs(inputs)?;
        let next = self.skip_reserved()?;
        match self.async_slots[next] {
            AsyncSlot::Free => {}
            AsyncSlot::Pending(_) | AsyncSlot::Budgeted => return Err(CoreError::Busy),
            AsyncSlot::Draining => {
                self.reclaim(next, true)?;
            }
        }
        let Staged {
            slot,
            generation,
            readback_offset,
            first_record,
            mut enc,
        } = self.stage(plan, inputs)?;

        // --- record dispatches ---
        let stride = self.ring.uniform_stride;
        let arena_buf = self.ring.arena_buffer(slot);
        let uniform_base = self.ring.uniform_base(slot);
        {
            let q = slot as u32 * 2; // < QUERY_SET_MAX_QUERIES: checked in new_with
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("uae graph"),
                timestamp_writes: self
                    .timer
                    .as_ref()
                    .map(|t| wgpu::ComputePassTimestampWrites {
                        query_set: &t.query_set,
                        beginning_of_pass_write_index: Some(q),
                        end_of_pass_write_index: Some(q + 1),
                    }),
            });
            let bind_group = &self.bind_groups[slot];
            for (i, d) in plan.dispatches.iter().enumerate() {
                let uniform_off = uniform_base + u64::from(first_record + i as u32) * stride;
                // Fits u32: checked in GpuRing::new. Window offsets are u32
                // by construction (arena buffer <= u32::MAX bytes).
                let [wa, wb, wc, wd] = d.windows;
                let offsets = [wa, wb, wc, uniform_off as u32, wd];
                pass.set_pipeline(self.kernels.pipeline(d.kernel));
                pass.set_bind_group(0, bind_group, &offsets);
                let [x, y, z] = plan.groups[i];
                pass.dispatch_workgroups(x, y, z);
            }
        }
        let rb_buf = self.ring.readback_buffer(slot);
        if let Some(t) = &self.timer {
            let q = slot as u32 * 2;
            let rec = slot as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
            enc.resolve_query_set(&t.query_set, q..q + 2, &t.resolve, rec);
            enc.copy_buffer_to_buffer(
                &t.resolve,
                rec,
                rb_buf,
                self.ring.readback_tail_offset,
                TS_BYTES,
            );
        }
        for c in plan.out_copies.iter() {
            enc.copy_buffer_to_buffer(arena_buf, c[0], rb_buf, readback_offset + c[1], c[2]);
        }
        let fence = self.ctx.queue.submit(std::iter::once(enc.finish()));
        self.ring.set_fence(slot, fence);
        self.ctx.take_error()?;
        Ok(FrameTicket {
            slot,
            generation,
            plan_id: plan.id,
            readback_offset,
        })
    }

    /// Advance the ring past slots reserved by budgeted jobs (until their
    /// ticket is read or released) and
    /// return the slot the next acquire will use, or `Busy` if all are.
    fn skip_reserved(&mut self) -> Result<usize> {
        for _ in 0..self.async_slots.len() {
            let next = self.ring.next_slot();
            // A budgeted job keeps its slot until its ticket is read or
            // released, also after its last slice was submitted (then the
            // slot is `Pending` but still has a job record).
            if self.async_slots[next] != AsyncSlot::Budgeted && self.jobs[next].is_none() {
                return Ok(next);
            }
            self.ring.skip();
        }
        Err(CoreError::Busy)
    }

    /// Acquire the next ring slot (the caller checked it is usable), write
    /// the plan's uniform records and inputs into its mapped upload buffer,
    /// and start a command encoder with the copies of both into place.
    fn stage(&mut self, plan: &GpuPlan, inputs: &[&[f32]]) -> Result<Staged> {
        let (slot, generation) = self.ring.acquire(&self.ctx)?;

        // --- sub-allocate this frame's ranges from the fixed segments ---
        let arena = self.ring.alloc_arena(slot, plan.arena_bytes.max(4))?;
        let upload = self.ring.alloc_upload(slot, plan.input_bytes)?;
        let readback = self.ring.alloc_readback(slot, plan.output_bytes)?;
        let n_nodes = plan.dispatches.len() as u32;
        let first_record = self.ring.alloc_dispatches(slot, n_nodes)?;
        // Window offsets and params were computed in `prepare` relative to
        // the start of the slot's arena buffer. A frame makes exactly one
        // arena allocation right after `acquire` reset the cursor, so it
        // starts there; anything else would misplace every window.
        if arena.offset != 0 {
            return Err(CoreError::CapacityExceeded(
                "frame arena range does not start at the arena buffer start",
            ));
        }

        // --- CPU writes into the persistently allocated, mapped upload buffer ---
        for (i, d) in plan.dispatches.iter().enumerate() {
            self.ring.write_uniform(
                slot,
                first_record + i as u32,
                bytemuck::bytes_of(&d.params),
            )?;
        }
        if plan.input_bytes > 0 {
            let mut sub = upload;
            for (data, &off) in inputs.iter().zip(&plan.input_offsets) {
                let bytes: &[u8] = bytemuck::cast_slice(data);
                sub.offset = upload.offset + off;
                sub.size = bytes.len() as u64;
                self.ring.write_upload(slot, sub, bytes)?;
            }
        }
        self.ring.unmap_upload(slot);

        // --- record the copies into the uniform ring and the arena ---
        let stride = self.ring.uniform_stride;
        let upload_buf = self.ring.upload_buffer(slot);
        let arena_buf = self.ring.arena_buffer(slot);
        let uniform_base = self.ring.uniform_base(slot);
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("uae frame"),
            });
        if n_nodes > 0 {
            enc.copy_buffer_to_buffer(
                upload_buf,
                u64::from(first_record) * stride,
                &self.ring.uniforms,
                uniform_base + u64::from(first_record) * stride,
                u64::from(n_nodes) * stride,
            );
        }
        for (k, &v) in plan.graph.inputs().iter().enumerate() {
            let size = inputs[k].len() as u64 * 4;
            enc.copy_buffer_to_buffer(
                upload_buf,
                self.ring.uniform_segment + upload.offset + plan.input_offsets[k],
                arena_buf,
                plan.value_offsets[v.0 as usize],
                size,
            );
        }
        Ok(Staged {
            slot,
            generation,
            readback_offset: readback.offset,
            first_record,
            enc,
        })
    }

    /// Wait for a submitted frame and copy its outputs into `outputs`.
    pub fn readback(
        &mut self,
        plan: &GpuPlan,
        ticket: FrameTicket,
        outputs: &mut [&mut [f32]],
    ) -> Result<()> {
        if ticket.plan_id != plan.id {
            return Err(CoreError::InvalidId("ticket belongs to a different plan"));
        }
        if self.ring.generation(ticket.slot) != ticket.generation {
            return Err(CoreError::StaleTicket);
        }
        if self.async_slots[ticket.slot] != AsyncSlot::Free {
            return Err(CoreError::InvalidId(
                "frame was submitted async; use read_async",
            ));
        }
        plan.graph.check_outputs(outputs)?;
        if plan.output_bytes == 0 {
            self.last_gpu_ns = None;
            return self.ctx.wait(self.ring.fence(ticket.slot));
        }
        let buf = self.ring.readback_buffer(ticket.slot).clone();
        let tail = self.timer.as_ref().map(|_| self.ring.readback_tail_offset);
        let state = Arc::clone(&self.readback_states[ticket.slot]);
        state.store(MAP_PENDING, Ordering::Release);
        let cb_state = Arc::clone(&state);
        buf.map_async(wgpu::MapMode::Read, .., move |r| {
            cb_state.store(
                if r.is_ok() { MAP_OK } else { MAP_FAILED },
                Ordering::Release,
            );
        });
        let fence = self.ring.fence(ticket.slot);
        let result = (|| {
            self.ctx.wait_for_map(&state, MAP_PENDING, fence)?;
            if state.load(Ordering::Acquire) != MAP_OK {
                return Err(CoreError::Map("readback map_async failed".into()));
            }
            let view = buf
                .get_mapped_range(..)
                .map_err(|e| CoreError::Map(e.to_string()))?;
            for (dst, &off) in outputs.iter_mut().zip(&plan.output_offsets) {
                let start = usize::try_from(ticket.readback_offset + off)
                    .map_err(|_| CoreError::CapacityExceeded("readback offset"))?;
                let end = start + dst.len() * 4;
                let src = view
                    .get(start..end)
                    .ok_or(CoreError::CapacityExceeded("readback range"))?;
                // Mapped memory has no alignment guarantee for f32; decode bytes.
                let (chunks, _) = src.as_chunks::<4>();
                for (d, c) in dst.iter_mut().zip(chunks) {
                    *d = f32::from_ne_bytes(*c);
                }
            }
            Ok(tail_ticks(&view, tail))
        })();
        // The view (if any) was dropped inside the closure. Unmapping is valid
        // whether the map completed or is still pending (it is then cancelled),
        // so the readback buffer is always returned to the unmapped state.
        buf.unmap();
        self.record_ticks(result)?;
        self.watch_frame(plan);
        Ok(())
    }

    /// Store the GPU time of a frame that was just read.
    fn record_ticks(&mut self, result: Result<Option<(u64, u64)>>) -> Result<()> {
        // A failed read must not leave the previous frame's time behind.
        self.last_gpu_ns = None;
        let ticks = result?;
        self.last_gpu_ns = match (ticks, &self.timer) {
            (Some((b, e)), Some(t)) => {
                let ns = ticks_to_ns(b, e, t.period_ns);
                if ns.is_none() {
                    self.invalid_timestamps += 1;
                }
                ns
            }
            _ => None,
        };
        Ok(())
    }

    /// `submit` + `readback`.
    pub fn run(
        &mut self,
        plan: &GpuPlan,
        inputs: &[&[f32]],
        outputs: &mut [&mut [f32]],
    ) -> Result<()> {
        plan.graph.check_outputs(outputs)?;
        let t = self.submit(plan, inputs)?;
        self.readback(plan, t, outputs)
    }

    // ---------------------------------------------------------------- async

    /// Like [`Self::submit`] but never waits for earlier frames: the readback
    /// copy is recorded and a `map_async` of the slot's readback buffer is
    /// started immediately, and the frame is tracked until it is read with
    /// [`Self::read_async`] or released with [`Self::release_async`].
    ///
    /// Returns [`CoreError::Busy`] (nothing submitted) when the slot it needs
    /// still holds an unread ticket, or a released one whose GPU work is not
    /// finished. With `frames_in_flight = N`, at most N async frames can be
    /// outstanding. Inputs are copied into the ring before this returns.
    pub fn submit_async(&mut self, plan: &GpuPlan, inputs: &[&[f32]]) -> Result<AsyncTicket> {
        plan.graph.check_inputs(inputs)?;
        let next = self.skip_reserved()?;
        match self.async_slots[next] {
            AsyncSlot::Free => {}
            AsyncSlot::Pending(_) | AsyncSlot::Budgeted => return Err(CoreError::Busy),
            AsyncSlot::Draining => {
                if !self.reclaim(next, false)? {
                    return Err(CoreError::Busy);
                }
            }
        }
        let t = self.submit(plan, inputs)?;
        let state = Arc::clone(&self.readback_states[t.slot]);
        state.store(MAP_PENDING, Ordering::Release);
        let cb_state = Arc::clone(&state);
        self.ring
            .readback_buffer(t.slot)
            .map_async(wgpu::MapMode::Read, .., move |r| {
                cb_state.store(
                    if r.is_ok() { MAP_OK } else { MAP_FAILED },
                    Ordering::Release,
                );
            });
        self.async_slots[t.slot] = AsyncSlot::Pending(t);
        self.ctx.take_error()?;
        Ok(AsyncTicket {
            engine_id: self.id,
            generation: t.generation,
            // frames_in_flight is a u32, so the slot index fits.
            slot: t.slot as u32,
        })
    }

    /// The engine's record for `ticket`, or `StaleTicket`.
    fn pending(&self, ticket: AsyncTicket) -> Result<FrameTicket> {
        if ticket.engine_id != self.id {
            return Err(CoreError::StaleTicket);
        }
        match self.async_slots.get(ticket.slot as usize) {
            Some(AsyncSlot::Pending(t)) if t.generation == ticket.generation => Ok(*t),
            _ => Err(CoreError::StaleTicket),
        }
    }

    fn map_state(&self, slot: usize) -> u8 {
        self.readback_states[slot].load(Ordering::Acquire)
    }

    /// Try to return a draining slot to `Free`. Non-blocking unless `block`.
    fn reclaim(&mut self, slot: usize, block: bool) -> Result<bool> {
        if self.map_state(slot) == MAP_PENDING {
            if block {
                self.ctx.wait_for_map(
                    &self.readback_states[slot],
                    MAP_PENDING,
                    self.ring.fence(slot),
                )?;
            } else {
                self.poll_device()?;
            }
        }
        if self.map_state(slot) == MAP_PENDING {
            return Ok(false);
        }
        self.ring.readback_buffer(slot).unmap();
        self.async_slots[slot] = AsyncSlot::Free;
        Ok(true)
    }

    fn poll_device(&self) -> Result<()> {
        self.ctx.poll()
    }

    fn ready_from_state(&self, slot: usize) -> Result<bool> {
        match self.map_state(slot) {
            MAP_PENDING => Ok(false),
            MAP_OK => Ok(true),
            _ => Err(CoreError::Map("readback map_async failed".into())),
        }
    }

    /// Non-blocking: has the frame finished and its outputs become readable?
    pub fn poll_async(&mut self, ticket: AsyncTicket) -> Result<bool> {
        if self.is_unfinished_budgeted(ticket) {
            return Ok(false);
        }
        let t = self.pending(ticket)?;
        if self.map_state(t.slot) == MAP_PENDING {
            self.poll_device()?;
        }
        self.ready_from_state(t.slot)
    }

    /// Block until the frame is readable or `timeout` elapses (`None` = no
    /// limit). Returns whether it is ready; a timeout is `Ok(false)`, not an
    /// error.
    ///
    /// A budgeted job ([`Self::submit_budgeted`]) whose dispatches have not
    /// all been submitted by [`Self::tick`] cannot finish while this waits,
    /// so for it this returns `Ok(false)` immediately.
    pub fn wait_async(&mut self, ticket: AsyncTicket, timeout: Option<Duration>) -> Result<bool> {
        if self.is_unfinished_budgeted(ticket) {
            return Ok(false);
        }
        let t = self.pending(ticket)?;
        if self.map_state(t.slot) == MAP_PENDING {
            let wait = |idx| {
                self.ctx.device.poll(wgpu::PollType::Wait {
                    submission_index: idx,
                    timeout,
                })
            };
            match wait(self.ring.fence(t.slot)) {
                Ok(_) => {
                    // The map callback normally fires inside that poll; if
                    // not, the buffer is idle and one more wait resolves it.
                    if self.map_state(t.slot) == MAP_PENDING {
                        match wait(None) {
                            Ok(_) | Err(wgpu::PollError::Timeout) => {}
                            Err(e) => return Err(CoreError::Map(e.to_string())),
                        }
                    }
                }
                Err(wgpu::PollError::Timeout) => {}
                Err(e) => return Err(CoreError::Map(e.to_string())),
            }
            // Without a timeout the GPU is idle here; if the callback is
            // still pending another thread's poll holds it (see
            // `GpuContext::wait_for_map`). With a timeout this can return
            // `Ok(false)` early in that case; calling again resolves it.
            if timeout.is_none() {
                self.ctx
                    .wait_for_map(&self.readback_states[t.slot], MAP_PENDING, None)?;
            }
            self.ctx.take_error()?;
        }
        self.ready_from_state(t.slot)
    }

    /// Copy a finished async frame's outputs and free its slot. Returns
    /// [`CoreError::NotReady`] (ticket still valid) if the GPU has not
    /// finished, and a shape/length error (ticket still valid) if `outputs`
    /// do not match the plan. After success the ticket is consumed; reusing
    /// it returns [`CoreError::StaleTicket`].
    pub fn read_async(
        &mut self,
        plan: &GpuPlan,
        ticket: AsyncTicket,
        outputs: &mut [&mut [f32]],
    ) -> Result<()> {
        if self.is_unfinished_budgeted(ticket) {
            return Err(CoreError::NotReady);
        }
        let t = self.pending(ticket)?;
        if t.plan_id != plan.id {
            return Err(CoreError::InvalidId("ticket belongs to a different plan"));
        }
        plan.graph.check_outputs(outputs)?;
        if self.map_state(t.slot) == MAP_PENDING {
            self.poll_device()?;
        }
        match self.map_state(t.slot) {
            MAP_PENDING => return Err(CoreError::NotReady),
            MAP_OK => {}
            _ => {
                self.ring.readback_buffer(t.slot).unmap();
                self.async_slots[t.slot] = AsyncSlot::Free;
                self.drop_job(t.slot);
                self.last_gpu_ns = None;
                return Err(CoreError::Map("readback map_async failed".into()));
            }
        }
        // A finished budgeted job: collect its last slice first (its
        // timestamps are in the readback tail), and report the job's summed
        // slice times instead of one frame's tail.
        let budgeted = self.jobs[t.slot].is_some();
        if budgeted && self.inflight == Some(t.slot) {
            self.harvest(t.slot)?;
        }
        let tail = if budgeted {
            None
        } else {
            self.timer.as_ref().map(|_| self.ring.readback_tail_offset)
        };
        let buf = self.ring.readback_buffer(t.slot);
        let result = (|| {
            let view = buf
                .get_mapped_range(..)
                .map_err(|e| CoreError::Map(e.to_string()))?;
            for (dst, &off) in outputs.iter_mut().zip(&plan.output_offsets) {
                let start = usize::try_from(t.readback_offset + off)
                    .map_err(|_| CoreError::CapacityExceeded("readback offset"))?;
                let end = start + dst.len() * 4;
                let src = view
                    .get(start..end)
                    .ok_or(CoreError::CapacityExceeded("readback range"))?;
                let (chunks, _) = src.as_chunks::<4>();
                for (d, c) in dst.iter_mut().zip(chunks) {
                    *d = f32::from_ne_bytes(*c);
                }
            }
            Ok(tail_ticks(&view, tail))
        })();
        buf.unmap();
        self.async_slots[t.slot] = AsyncSlot::Free;
        if let Some(job) = self.jobs[t.slot].take() {
            self.last_gpu_ns = None;
            result?;
            self.last_gpu_ns =
                (job.slices > 0 && job.measured_slices == job.slices).then_some(job.gpu_ns);
            return Ok(());
        }
        self.record_ticks(result)?;
        self.watch_frame(plan);
        Ok(())
    }

    /// Give up on an async frame without reading it. Its slot becomes
    /// reusable once the GPU finishes it (immediately if it already has).
    /// Releasing a stale or already-read ticket returns `StaleTicket`.
    pub fn release_async(&mut self, ticket: AsyncTicket) -> Result<()> {
        if self.is_unfinished_budgeted(ticket) {
            return self.release_budgeted(ticket.slot as usize);
        }
        let t = self.pending(ticket)?;
        self.drop_job(t.slot);
        if self.map_state(t.slot) == MAP_PENDING {
            self.async_slots[t.slot] = AsyncSlot::Draining;
        } else {
            self.ring.readback_buffer(t.slot).unmap();
            self.async_slots[t.slot] = AsyncSlot::Free;
        }
        Ok(())
    }

    /// Number of async frames currently holding a ring slot (unread tickets,
    /// released ones still draining, and budgeted jobs).
    pub fn async_in_flight(&self) -> usize {
        self.async_slots
            .iter()
            .filter(|s| **s != AsyncSlot::Free)
            .count()
    }

    // ------------------------------------------------------------- budgeted

    /// Start a budgeted job: like [`Self::submit_async`], but no dispatch is
    /// submitted yet. The inputs and the plan's uniform records are copied
    /// into a ring slot now (one small copy submission); the dispatches are
    /// submitted later by [`Self::tick`], a few per call, until the plan is
    /// done. Then the ticket behaves like any async ticket:
    /// [`Self::poll_async`] / [`Self::read_async`] / [`Self::release_async`].
    /// Before that, `poll_async` and `wait_async` return `Ok(false)` and
    /// `read_async` returns [`CoreError::NotReady`].
    ///
    /// The job's slot stays reserved (its intermediates persist across
    /// frames) until the ticket is read or released: [`Self::submit`],
    /// [`Self::run`] and [`Self::submit_async`] skip it, and return
    /// [`CoreError::Busy`] only if no other slot is usable. Use a plan from
    /// [`Self::prepare_sliced`] so single dispatches are small; any plan
    /// works, but a dispatch is never split across ticks.
    ///
    /// Returns `Busy` (nothing submitted) when the next usable slot holds an
    /// unread async ticket. Creates no GPU resources and does not allocate:
    /// the job shares the plan's precomputed dispatch list.
    pub fn submit_budgeted(&mut self, plan: &GpuPlan, inputs: &[&[f32]]) -> Result<AsyncTicket> {
        plan.graph.check_inputs(inputs)?;
        let next = self.skip_reserved()?;
        match self.async_slots[next] {
            AsyncSlot::Free => {}
            AsyncSlot::Pending(_) | AsyncSlot::Budgeted => return Err(CoreError::Busy),
            AsyncSlot::Draining => {
                if !self.reclaim(next, false)? {
                    return Err(CoreError::Busy);
                }
            }
        }
        let st = self.stage(plan, inputs)?;
        let fence = self.ctx.queue.submit(std::iter::once(st.enc.finish()));
        self.ring.set_fence(st.slot, fence);
        let frame = FrameTicket {
            slot: st.slot,
            generation: st.generation,
            plan_id: plan.id,
            readback_offset: st.readback_offset,
        };
        self.jobs[st.slot] = Some(BudgetJob {
            frame,
            seq: self.next_seq,
            first_record: st.first_record,
            cursor: 0,
            list: Arc::clone(&plan.tick_list),
            out_copies: Arc::clone(&plan.out_copies),
            cap_ns: plan.cap_ns,
            slice_pred: [0.0; KERNEL_COUNT],
            slice_start: 0,
            slice_dispatches: 0,
            gpu_ns: 0.0,
            slices: 0,
            measured_slices: 0,
        });
        self.next_seq += 1;
        self.async_slots[st.slot] = AsyncSlot::Budgeted;
        self.ctx.take_error()?;
        Ok(AsyncTicket {
            engine_id: self.id,
            generation: st.generation,
            slot: st.slot as u32,
        })
    }

    /// Call once per game frame. Submits as many of the oldest budgeted
    /// job's remaining dispatches as the cost model predicts fit in `budget`
    /// of GPU time (always at least one, since a dispatch cannot be split),
    /// as one compute pass. Never blocks: it only polls the device.
    ///
    /// At most one slice is in flight per engine: if the previous slice has
    /// not finished on the GPU, nothing is submitted
    /// ([`TickReport::waiting_for_gpu`]), so the engine never queues more
    /// than about one budget of work ahead of the game's own GPU work.
    ///
    /// Cost model: per kernel, ns per element (element-wise) or per
    /// multiply-add (matmul), starting from a conservative prior (see
    /// [`Self::tick_cost_model`]). With GPU timing on
    /// ([`EngineOptions::gpu_timing`]) every slice's compute pass is timed
    /// with timestamp queries and the measurement is folded into the
    /// estimates of the kernels in it. Without timestamps the prior is kept.
    ///
    /// The last slice of a job also records the output copies; the ticket
    /// is then readable as soon as the GPU finishes it. Jobs are served
    /// oldest first, one job per tick. Creates no GPU resources and does no
    /// heap allocation in this crate (wgpu allocates internally for the
    /// command encoder and the map callback, as in [`Self::submit_async`]).
    pub fn tick(&mut self, budget: Duration) -> Result<TickReport> {
        let mut rep = TickReport::default();
        if let Some(s) = self.inflight {
            if self.map_state(s) == MAP_PENDING {
                self.poll_device()?;
            }
            match self.map_state(s) {
                MAP_PENDING => {
                    rep.waiting_for_gpu = true;
                    rep.jobs_pending = self.jobs_pending();
                    self.fill_cap_report(&mut rep);
                    return Ok(rep);
                }
                MAP_OK => {
                    let (ns, n, worst) = self.harvest(s)?;
                    rep.previous_slice_gpu_ns = ns;
                    rep.previous_slice_dispatches = n;
                    rep.previous_slice_max_dispatch_ns = worst;
                }
                _ => {
                    // Surface the failure through the ticket: poll/read
                    // report it and free the slot.
                    self.inflight = None;
                    if self.async_slots[s] == AsyncSlot::Budgeted {
                        if let Some(job) = &self.jobs[s] {
                            self.async_slots[s] = AsyncSlot::Pending(job.frame);
                        }
                    }
                    return Err(CoreError::Map(
                        "tick slice: readback map_async failed".into(),
                    ));
                }
            }
        }
        self.fill_cap_report(&mut rep);
        let Some(slot) = self.oldest_budgeted() else {
            return Ok(rep);
        };
        let budget_ns = budget.as_secs_f64() * 1e9;
        let job = self.jobs[slot]
            .as_ref()
            .ok_or(CoreError::InvalidId("budgeted slot without a job"))?;
        let start = job.cursor as usize;
        let mut end = start;
        let mut pred = 0.0;
        let mut per_kernel = [0.0; KERNEL_COUNT];
        while let Some(d) = job.list.get(end) {
            let est = self.cost.estimate(d);
            if end > start && pred + est > budget_ns {
                break;
            }
            pred += est;
            per_kernel[d.kernel.index()] += est;
            end += 1;
        }
        let last = end == job.list.len();

        let stride = self.ring.uniform_stride;
        let uniform_base = self.ring.uniform_base(slot);
        let arena_buf = self.ring.arena_buffer(slot);
        let rb_buf = self.ring.readback_buffer(slot);
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("uae tick"),
            });
        {
            let q = slot as u32 * 2;
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("uae tick slice"),
                timestamp_writes: self
                    .timer
                    .as_ref()
                    .map(|t| wgpu::ComputePassTimestampWrites {
                        query_set: &t.query_set,
                        beginning_of_pass_write_index: Some(q),
                        end_of_pass_write_index: Some(q + 1),
                    }),
            });
            let bind_group = &self.bind_groups[slot];
            for (i, d) in job.list[start..end].iter().enumerate() {
                let record = job.first_record + (start + i) as u32;
                let uniform_off = uniform_base + u64::from(record) * stride;
                let [wa, wb, wc, wd] = d.windows;
                pass.set_pipeline(self.kernels.pipeline(d.kernel));
                pass.set_bind_group(0, bind_group, &[wa, wb, wc, uniform_off as u32, wd]);
                let [x, y, z] = d.groups;
                pass.dispatch_workgroups(x, y, z);
            }
        }
        // The readback buffer's map is the completion signal: the slice's
        // timestamps go to its tail, or (untimed) 4 bytes go to its start,
        // which the last slice's output copies overwrite.
        if let Some(t) = &self.timer {
            let q = slot as u32 * 2;
            let rec = slot as u64 * wgpu::QUERY_RESOLVE_BUFFER_ALIGNMENT;
            enc.resolve_query_set(&t.query_set, q..q + 2, &t.resolve, rec);
            enc.copy_buffer_to_buffer(
                &t.resolve,
                rec,
                rb_buf,
                self.ring.readback_tail_offset,
                TS_BYTES,
            );
        } else if !last || job.out_copies.is_empty() {
            enc.copy_buffer_to_buffer(arena_buf, 0, rb_buf, 0, 4);
        }
        if last {
            let base = job.frame.readback_offset;
            for c in job.out_copies.iter() {
                enc.copy_buffer_to_buffer(arena_buf, c[0], rb_buf, base + c[1], c[2]);
            }
        }
        let frame = job.frame;
        let fence = self.ctx.queue.submit(std::iter::once(enc.finish()));
        self.ring.set_fence(slot, fence);
        let state = Arc::clone(&self.readback_states[slot]);
        state.store(MAP_PENDING, Ordering::Release);
        let cb_state = Arc::clone(&state);
        self.ring
            .readback_buffer(slot)
            .map_async(wgpu::MapMode::Read, .., move |r| {
                cb_state.store(
                    if r.is_ok() { MAP_OK } else { MAP_FAILED },
                    Ordering::Release,
                );
            });
        if let Some(job) = self.jobs[slot].as_mut() {
            job.cursor = end as u32;
            job.slice_pred = per_kernel;
            job.slice_start = start as u32;
            job.slice_dispatches = (end - start) as u32;
        }
        if last {
            self.async_slots[slot] = AsyncSlot::Pending(frame);
        }
        self.inflight = Some(slot);
        rep.dispatches = (end - start) as u32;
        rep.estimated_gpu_ns = pred;
        rep.finished_submitting = last;
        rep.jobs_pending = self.jobs_pending();
        self.ctx.take_error()?;
        Ok(rep)
    }

    /// Run every kernel pipeline once (then once more) on tiny graphs, so the
    /// first [`Self::tick`] or [`Self::run`] of play is not the first dispatch
    /// of any pipeline. Call it at load, after the engine (and the brain) are
    /// created, before play; it blocks until the GPU is done.
    ///
    /// Uses the ring like any plan: it creates no GPU buffers and leaves
    /// nothing behind (the plans are dropped). Allocates host memory for the
    /// plans, so it is not for the hot path. Fails like [`Self::run`] would
    /// (device error, or a ring too small for a 2x64 by 64x8 graph).
    pub fn warmup(&mut self) -> Result<WarmupReport> {
        let t0 = Instant::now();
        let mut rep = WarmupReport {
            graphs: WARMUP_GRAPHS as u32,
            ..WarmupReport::default()
        };
        let a: Vec<f32> = (0..128).map(|i| (i % 13) as f32 * 0.25 - 1.5).collect();
        let b: Vec<f32> = (0..128).map(|i| (i % 7) as f32 * 0.5 - 1.0).collect();
        let w: Vec<f32> = (0..512).map(|i| (i % 11) as f32 * 0.1 - 0.5).collect();
        for g in 0..WARMUP_GRAPHS {
            let mut graph = Graph::new();
            let x = graph.input(crate::Shape::matrix(2, 64)?)?;
            let (opts, inputs): (PlanOptions, Vec<&[f32]>) = match g {
                0 | 1 => {
                    let y = graph.input(crate::Shape::matrix(2, 64)?)?;
                    let v = if g == 0 {
                        graph.add(x, y)?
                    } else {
                        graph.mul(x, y)?
                    };
                    graph.mark_output(v)?;
                    (PlanOptions::default(), vec![&a, &b])
                }
                2 | 3 => {
                    let y = graph.input(crate::Shape::matrix(64, 8)?)?;
                    let v = graph.matmul(x, y)?;
                    graph.mark_output(v)?;
                    let matmul = if g == 2 {
                        MatmulKernel::Naive
                    } else {
                        MatmulKernel::Tiled
                    };
                    (PlanOptions { matmul }, vec![&a, &w])
                }
                4 => {
                    let v = graph.relu(x)?;
                    graph.mark_output(v)?;
                    (PlanOptions::default(), vec![&a])
                }
                5 => {
                    let v = graph.sum_last(x)?;
                    graph.mark_output(v)?;
                    (PlanOptions::default(), vec![&a])
                }
                _ => {
                    let v = graph.softmax(x)?;
                    graph.mark_output(v)?;
                    (PlanOptions::default(), vec![&a])
                }
            };
            let plan = self.prepare_with(&graph, opts)?;
            let out_len = graph.value_shape(graph.outputs()[0])?.numel();
            let mut out = vec![0.0f32; out_len];
            for pass in 0..2 {
                let t = Instant::now();
                self.run(&plan, &inputs, &mut [&mut out])?;
                let ns = t.elapsed().as_nanos().min(u64::MAX as u128) as u64;
                if pass == 0 {
                    rep.first_run_ns[g] = ns;
                } else {
                    rep.second_run_ns[g] = ns;
                }
                rep.dispatches += plan.dispatch_count() as u32;
            }
        }
        rep.wall_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok(rep)
    }

    /// Measure, on this machine, the batch size from which the GPU thinker
    /// (the same three ids) beats `thinker`'s CPU `think_batch`, and set it as the
    /// thinker's GPU cutoff ([`crate::CpuThinker::set_gpu_cutoff_rows`]).
    /// Call it at load, after [`Self::warmup`], before play; it blocks.
    ///
    /// Batch sizes are 64, 128, ... doubling up to `max_rows`, the thinker's
    /// `max_batch` and what the ring fits (`Brain::max_batch`), at most
    /// [`CUTOFF_SIZES`] of them. Each size is timed `runs` times per path
    /// (at least 3, odd) on the same generated rows with every verb legal,
    /// and the median kept. The GPU time is a [`super::GpuThinker`] call (the
    /// layers on the GPU: upload, dispatches, readback; the decision on the
    /// CPU) with one style present, since that is what the game pays for a
    /// GPU decision of a batch of one style (a batch mixing k styles pays k
    /// passes). The cutoff
    /// is the smallest measured size from which the GPU was faster at every
    /// larger measured size as well; if it never was, the cutoff is
    /// `u32::MAX`: every batch stays on the CPU. A ring too small for even 64
    /// rows gives `sizes_measured == 0` and `u32::MAX`.
    ///
    /// Allocates host memory (plans, rows), so it is for load time only. A
    /// software adapter (lavapipe, WARP) normally never wins; that is the
    /// right answer there.
    pub fn measure_cutoff(
        &mut self,
        brain: &crate::Brain,
        thinker: &mut crate::CpuThinker,
        max_rows: u32,
        runs: u32,
    ) -> Result<CutoffReport> {
        use crate::thinker::{Decision, NpcCandidates};
        let t0 = Instant::now();
        let runs = runs.max(3) | 1;
        let gpu_max = brain.max_batch(&self.ring_config());
        let mut rep = CutoffReport {
            cutoff_rows: u32::MAX,
            gpu_max_batch: gpu_max,
            runs,
            ..CutoffReport::default()
        };
        let limit = max_rows.min(thinker.max_batch()).min(gpu_max);
        let f = brain.feature_count() as usize;
        let a = brain.action_count() as usize;
        let mut rows = 64u32;
        let mut n_sizes = 0usize;
        while rows <= limit && n_sizes < CUTOFF_SIZES {
            let b = rows as usize;
            let features: Vec<f32> = (0..b * f).map(|i| (i % 13) as f32 * 0.125 - 0.75).collect();
            let mut cands = vec![NpcCandidates::default(); b];
            for (r, c) in cands.iter_mut().enumerate() {
                c.npc_id = r as u32;
                c.last_verb_id = (r % a) as u32;
                c.target_mask = 1;
                c.target_scores[0] = 0.5;
                let lc = a.min(crate::MAX_LEGAL_VERBS);
                c.legal_count = lc as u32;
                for v in 0..lc {
                    c.legal_verbs[v] = v as u32;
                }
            }
            let mut decisions = vec![Decision::default(); b];
            let mut cpu_t = Vec::with_capacity(runs as usize);
            for _ in 0..runs {
                let t = Instant::now();
                thinker.think_batch(brain, 0, None, &features, 0, &cands, &mut decisions, rows)?;
                cpu_t.push(t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
            }
            // The GPU profile that returns the same three ids: the layers on
            // the GPU, the decision on the CPU (`GpuThinker::think_batch`).
            let mut gt = super::think::GpuThinker::new(self, brain, rows)?;
            let mut gpu_dec = vec![Decision::default(); b];
            let mut gpu_t = Vec::with_capacity(runs as usize);
            for _ in 0..runs {
                let t = Instant::now();
                gt.think_batch(
                    self,
                    brain,
                    thinker,
                    0,
                    None,
                    &features,
                    0,
                    &cands,
                    &mut gpu_dec,
                    rows,
                )?;
                gpu_t.push(t.elapsed().as_nanos().min(u64::MAX as u128) as u64);
            }

            cpu_t.sort_unstable();
            gpu_t.sort_unstable();
            rep.rows[n_sizes] = rows;
            rep.cpu_ns[n_sizes] = cpu_t[cpu_t.len() / 2];
            rep.gpu_ns[n_sizes] = gpu_t[gpu_t.len() / 2];
            n_sizes += 1;
            rows = rows.saturating_mul(2);
        }
        rep.sizes_measured = n_sizes as u32;
        // The smallest size from which the GPU stays ahead.
        let mut cutoff = u32::MAX;
        for i in (0..n_sizes).rev() {
            if rep.gpu_ns[i] < rep.cpu_ns[i] {
                cutoff = rep.rows[i];
            } else {
                break;
            }
        }
        rep.cutoff_rows = cutoff;
        thinker.set_gpu_cutoff_rows(cutoff);
        rep.wall_ns = t0.elapsed().as_nanos().min(u64::MAX as u128) as u64;
        Ok(rep)
    }

    /// The tick cost model's current per-kernel estimates.
    pub fn tick_cost_model(&self) -> TickCostModel {
        let r = self.cost.ns_per_unit;
        TickCostModel {
            add_ns_per_elem: r[Kernel::Add.index()],
            mul_ns_per_elem: r[Kernel::Mul.index()],
            matmul_naive_ns_per_mac: r[Kernel::MatmulNaive.index()],
            matmul_tiled_ns_per_mac: r[Kernel::MatmulTiled.index()],
            relu_ns_per_elem: r[Kernel::Relu.index()],
            reduce_sum_ns_per_unit: r[Kernel::ReduceSum.index()],
            reduce_max_ns_per_unit: r[Kernel::ReduceMax.index()],
            softmax_exp_sum_ns_per_unit: r[Kernel::SoftmaxExpSum.index()],
            softmax_norm_ns_per_unit: r[Kernel::SoftmaxNorm.index()],
            calibrations: self.cost.calibrations,
            conservative_ns_per_unit: Kernel::ALL.map(|k| self.cost.bound(k)),
            dispatch_overhead_ns: self.cost.overhead,
        }
    }

    /// Replace the cost model, e.g. with one saved from an earlier run
    /// ([`Self::tick_cost_model`]) so a new engine starts calibrated. The
    /// moving averages are taken from the named fields, the peaks from
    /// `conservative_ns_per_unit` (or the averages where that is not larger;
    /// the 1.5x floor still applies). Rejects non-finite or non-positive
    /// rates with [`CoreError::InvalidId`]. Affects plans prepared afterwards
    /// and the budgeting of every tick.
    pub fn set_tick_cost_model(&mut self, m: TickCostModel) -> Result<()> {
        let mut mean = [0.0; KERNEL_COUNT];
        mean[Kernel::Add.index()] = m.add_ns_per_elem;
        mean[Kernel::Mul.index()] = m.mul_ns_per_elem;
        mean[Kernel::MatmulNaive.index()] = m.matmul_naive_ns_per_mac;
        mean[Kernel::MatmulTiled.index()] = m.matmul_tiled_ns_per_mac;
        mean[Kernel::Relu.index()] = m.relu_ns_per_elem;
        mean[Kernel::ReduceSum.index()] = m.reduce_sum_ns_per_unit;
        mean[Kernel::ReduceMax.index()] = m.reduce_max_ns_per_unit;
        mean[Kernel::SoftmaxExpSum.index()] = m.softmax_exp_sum_ns_per_unit;
        mean[Kernel::SoftmaxNorm.index()] = m.softmax_norm_ns_per_unit;
        let ok = |x: f64| x.is_finite() && x > 0.0;
        if !mean.iter().all(|&x| ok(x)) || !m.conservative_ns_per_unit.iter().all(|&x| ok(x)) {
            return Err(CoreError::InvalidId(
                "cost model rates must be finite and > 0",
            ));
        }
        if !(m.dispatch_overhead_ns.is_finite() && m.dispatch_overhead_ns >= 0.0) {
            return Err(CoreError::InvalidId(
                "dispatch overhead must be finite and >= 0",
            ));
        }
        let mut peak = mean;
        for (p, &c) in peak.iter_mut().zip(&m.conservative_ns_per_unit) {
            if c > *p {
                *p = c;
            }
        }
        self.cost = CostModel {
            ns_per_unit: mean,
            // Gross means are an upper bound on the net rates.
            net: mean,
            peak,
            overhead: m.dispatch_overhead_ns,
            calibrations: m.calibrations,
        };
        Ok(())
    }

    /// Whether every dispatch of `plan` is still estimated (with the current
    /// conservative rates) to fit the cap it was prepared under. `true` for
    /// uncapped plans. Becomes `false` after the watchdog raised a kernel's
    /// rate (or calibration found it slower); then re-prepare the plan
    /// outside the hot loop to get finer dispatches. Allocation-free.
    pub fn plan_within_cap(&self, plan: &GpuPlan) -> bool {
        plan.cap_ns.is_none_or(|cap| {
            plan.tick_list
                .iter()
                .all(|d| self.cost.bound_estimate(d) <= cap * (1.0 + CAP_SLACK))
        })
    }

    /// Longest conservative per-dispatch estimate of `plan`, in ns (what
    /// [`Self::prepare_capped`] keeps under the cap).
    pub fn estimated_max_dispatch_ns(&self, plan: &GpuPlan) -> f64 {
        plan.tick_list
            .iter()
            .map(|d| self.cost.bound_estimate(d))
            .fold(0.0, f64::max)
    }

    /// Dispatch-cap watchdog: number of dispatches of capped plans whose GPU
    /// time exceeded their plan's cap. Needs GPU timing; counts tick slices
    /// and timed frames of capped plans (sync, `submit`/`read_async`).
    ///
    /// Timestamps are taken per compute pass, not per dispatch, so a pass's
    /// measured time is attributed to its dispatches in proportion to their
    /// estimates: exact for a one-dispatch slice (e.g. [`Self::tick`] with a
    /// zero budget), an approximation otherwise. On an overrun the kernel's
    /// conservative rate is raised to the attributed rate x 1.5, so plans
    /// prepared afterwards are cut finer (see [`Self::plan_within_cap`]).
    /// Existing plans are not re-sliced (that would allocate).
    pub fn cap_overruns(&self) -> u64 {
        self.cap.overruns
    }

    /// Longest attributed dispatch time (ns) of a capped plan seen so far.
    pub fn worst_dispatch_ns(&self) -> Option<f64> {
        (self.cap.worst_ns > 0.0).then_some(self.cap.worst_ns)
    }

    fn fill_cap_report(&self, rep: &mut TickReport) {
        rep.cap_overruns = self.cap.overruns;
        rep.worst_dispatch_ns = self.worst_dispatch_ns();
    }

    /// Run the watchdog over a timed frame of `plan` (no-op if uncapped).
    fn watch_frame(&mut self, plan: &GpuPlan) {
        if let (Some(ns), Some(_)) = (self.last_gpu_ns, plan.cap_ns) {
            watch(
                &mut self.cost,
                &mut self.cap,
                &plan.tick_list,
                ns,
                plan.cap_ns,
            );
        }
    }

    /// Budgeted jobs that still have dispatches to submit.
    pub fn budgeted_jobs_pending(&self) -> usize {
        self.jobs_pending() as usize
    }

    fn jobs_pending(&self) -> u32 {
        self.async_slots
            .iter()
            .filter(|s| **s == AsyncSlot::Budgeted)
            .count() as u32
    }

    fn oldest_budgeted(&self) -> Option<usize> {
        let mut best: Option<(u64, usize)> = None;
        for (i, s) in self.async_slots.iter().enumerate() {
            if *s != AsyncSlot::Budgeted {
                continue;
            }
            if let Some(job) = &self.jobs[i] {
                if best.is_none_or(|(seq, _)| job.seq < seq) {
                    best = Some((job.seq, i));
                }
            }
        }
        best.map(|(_, i)| i)
    }

    /// Whether `ticket` names a budgeted job that is still being ticked.
    fn is_unfinished_budgeted(&self, ticket: AsyncTicket) -> bool {
        let slot = ticket.slot as usize;
        ticket.engine_id == self.id
            && self.async_slots.get(slot) == Some(&AsyncSlot::Budgeted)
            && self.jobs[slot]
                .as_ref()
                .is_some_and(|j| j.frame.generation == ticket.generation)
    }

    /// Collect the finished slice in flight on `slot` (its map completed):
    /// read its timestamps, update the cost model, and unmap the readback
    /// buffer unless the slice was the job's last (then the outputs in it
    /// wait for `read_async`). Returns the slice's GPU time, dispatches and
    /// longest attributed dispatch.
    fn harvest(&mut self, slot: usize) -> Result<(Option<f64>, u32, Option<f64>)> {
        self.inflight = None;
        let rb = self.ring.readback_buffer(slot);
        let ns = match &self.timer {
            Some(t) => {
                let tail = self.ring.readback_tail_offset;
                let ticks = {
                    let view = rb
                        .get_mapped_range(tail..tail + TS_BYTES)
                        .map_err(|e| CoreError::Map(e.to_string()))?;
                    tail_ticks(&view, Some(0))
                };
                let ns = ticks.and_then(|(b, e)| ticks_to_ns(b, e, t.period_ns));
                if ns.is_none() {
                    self.invalid_timestamps += 1;
                }
                ns
            }
            None => None,
        };
        if self.async_slots[slot] == AsyncSlot::Budgeted {
            rb.unmap();
        }
        let Some(job) = self.jobs[slot].as_mut() else {
            return Ok((ns, 0, None));
        };
        job.slices += 1;
        let mut worst = None;
        if let Some(ns) = ns {
            self.cost.update(&job.slice_pred, job.slice_dispatches, ns);
            let start = job.slice_start as usize;
            let end = start + job.slice_dispatches as usize;
            if let Some(list) = job.list.get(start..end) {
                // After the update, so a watchdog raise is not decayed by
                // the same measurement.
                worst = watch(&mut self.cost, &mut self.cap, list, ns, job.cap_ns);
            }
            job.gpu_ns += ns;
            job.measured_slices += 1;
        }
        Ok((ns, job.slice_dispatches, worst))
    }

    /// Forget the budgeted job record of `slot`, if any.
    fn drop_job(&mut self, slot: usize) {
        if self.jobs[slot].take().is_some() && self.inflight == Some(slot) {
            self.inflight = None;
        }
    }

    /// Release an unfinished budgeted job. The slot drains like a released
    /// async frame: it becomes reusable once the GPU has finished every
    /// submission that used it.
    fn release_budgeted(&mut self, slot: usize) -> Result<()> {
        let in_flight = self.inflight == Some(slot);
        self.drop_job(slot);
        if in_flight {
            if self.map_state(slot) == MAP_PENDING {
                self.async_slots[slot] = AsyncSlot::Draining;
                return Ok(());
            }
            self.ring.readback_buffer(slot).unmap();
        }
        // No slice in flight, but the staging copy may be. Make the slot's
        // last use observable with a 4-byte copy into its readback buffer.
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("uae release budgeted"),
            });
        enc.copy_buffer_to_buffer(
            self.ring.arena_buffer(slot),
            0,
            self.ring.readback_buffer(slot),
            0,
            4,
        );
        let fence = self.ctx.queue.submit(std::iter::once(enc.finish()));
        self.ring.set_fence(slot, fence);
        let state = Arc::clone(&self.readback_states[slot]);
        state.store(MAP_PENDING, Ordering::Release);
        let cb_state = Arc::clone(&state);
        self.ring
            .readback_buffer(slot)
            .map_async(wgpu::MapMode::Read, .., move |r| {
                cb_state.store(
                    if r.is_ok() { MAP_OK } else { MAP_FAILED },
                    Ordering::Release,
                );
            });
        self.async_slots[slot] = AsyncSlot::Draining;
        self.ctx.take_error()
    }
}

#[cfg(test)]
mod timing_tests {
    use super::{tail_ticks, ticks_to_ns, TS_BYTES};

    #[test]
    fn ticks_convert_with_period() {
        assert_eq!(ticks_to_ns(100, 350, 1.0), Some(250.0));
        let ns = ticks_to_ns(10, 20, 83.333).unwrap();
        assert!((ns - 833.33).abs() < 1e-9, "{ns}");
        assert_eq!(ticks_to_ns(5, 5, 1.0), Some(0.0));
    }

    #[test]
    fn unusable_tick_pairs_are_dropped() {
        // Never written.
        assert_eq!(ticks_to_ns(0, 0, 1.0), None);
        // Wrapped or reordered: no huge bogus value.
        assert_eq!(ticks_to_ns(u64::MAX - 1, 3, 1.0), None);
        assert_eq!(ticks_to_ns(1_000, 999, 1.0), None);
    }

    #[test]
    fn tail_ticks_reads_two_u64_at_offset() {
        let mut buf = vec![0u8; 24 + TS_BYTES as usize];
        buf[24..32].copy_from_slice(&7u64.to_ne_bytes());
        buf[32..40].copy_from_slice(&19u64.to_ne_bytes());
        assert_eq!(tail_ticks(&buf, Some(24)), Some((7, 19)));
        assert_eq!(tail_ticks(&buf, None), None);
        // Out of range: no panic.
        assert_eq!(tail_ticks(&buf, Some(30)), None);
    }
}

#[cfg(test)]
mod cost_model_tests {
    use super::{
        watch, CapStats, CostModel, TickDispatch, CONSERVATIVE_FACTOR, KERNEL_COUNT, PEAK_DECAY,
        PEAK_SAMPLE_MAX, PRIOR_NS_PER_UNIT, WATCHDOG_MARGIN,
    };
    use crate::gpu::kernels::Kernel;

    fn d(kernel: Kernel, units: u64) -> TickDispatch {
        TickDispatch {
            kernel,
            windows: [0; 4],
            groups: [1; 3],
            units,
        }
    }

    /// Feed `steps` slices whose true cost is `truth` ns/unit per kernel.
    fn run(model: &mut CostModel, slice: &[TickDispatch], truth: &[f64; 4], steps: usize) {
        for _ in 0..steps {
            let mut pred = [0.0; KERNEL_COUNT];
            let mut real = 0.0;
            for x in slice {
                pred[x.kernel.index()] += model.estimate(x);
                real += truth[x.kernel.index()] * x.units as f64;
            }
            model.update(&pred, slice.len() as u32, real);
        }
    }

    #[test]
    fn single_kernel_converges_from_a_1000x_prior() {
        let mut m = CostModel::prior();
        let tiled = Kernel::MatmulTiled.index();
        let truth = [1.0, 1.0, 1.0, PRIOR_NS_PER_UNIT[tiled] / 1000.0];
        run(&mut m, &[d(Kernel::MatmulTiled, 1 << 20)], &truth, 12);
        let r = m.ns_per_unit[tiled] / truth[tiled];
        assert!((r - 1.0).abs() < 0.01, "ratio after 12 slices: {r}");
        // Kernels not in the slice keep their prior.
        assert_eq!(m.ns_per_unit[Kernel::Add.index()], PRIOR_NS_PER_UNIT[0]);
        assert_eq!(m.calibrations, 12);
    }

    #[test]
    fn mixed_slices_converge_and_bad_samples_are_ignored() {
        let mut m = CostModel::prior();
        let truth = [3.0, 2.0, 1.5, 0.5];
        // Alternate slice mixes so each kernel's share varies.
        let a = [d(Kernel::Add, 4096), d(Kernel::MatmulTiled, 1 << 16)];
        let b = [d(Kernel::Mul, 4096), d(Kernel::MatmulTiled, 1 << 14)];
        let c = [d(Kernel::Add, 1 << 14)];
        let e = [d(Kernel::Mul, 1 << 14)];
        for _ in 0..40 {
            run(&mut m, &a, &truth, 1);
            run(&mut m, &b, &truth, 1);
            run(&mut m, &c, &truth, 1);
            run(&mut m, &e, &truth, 1);
        }
        for k in [0, 1, 3] {
            let r = m.ns_per_unit[k] / truth[k];
            assert!((r - 1.0).abs() < 0.05, "kernel {k}: ratio {r}");
        }
        let before = m;
        m.update(&[0.0; KERNEL_COUNT], 1, 5.0);
        let mut one_add = [0.0; KERNEL_COUNT];
        one_add[0] = 1.0;
        m.update(&one_add, 1, f64::NAN);
        m.update(&one_add, 1, 0.0);
        assert_eq!(m.ns_per_unit, before.ns_per_unit);
        // One wild sample moves a rate by at most 1e4^0.5 = 100x.
        m.update(&one_add, 1, 1e30);
        assert!(m.ns_per_unit[0] <= before.ns_per_unit[0] * 100.0 * 1.000_001);
    }

    #[test]
    fn conservative_bound_tracks_peaks_and_decays() {
        let mut m = CostModel::prior();
        let naive = Kernel::MatmulNaive;
        // Uncalibrated: 1.5x the prior.
        assert_eq!(
            m.bound(naive),
            PRIOR_NS_PER_UNIT[naive.index()] * CONSERVATIVE_FACTOR
        );
        // True cost 1 ns/unit: the mean converges, the peak decays towards
        // it, and the bound ends at 1.5x the mean.
        let truth = [1.0; 4];
        run(&mut m, &[d(naive, 4096)], &truth, 200);
        let mean = m.ns_per_unit[naive.index()];
        assert!((mean - 1.0).abs() < 1e-6);
        assert!((m.bound(naive) - CONSERVATIVE_FACTOR).abs() < 1e-6);
        // One slow sample (3x) lifts the peak to the implied rate at once.
        let pred = {
            let mut p = [0.0; KERNEL_COUNT];
            p[naive.index()] = m.estimate(&d(naive, 4096));
            p
        };
        m.update(&pred, 1, 3.0 * 4096.0);
        assert!((m.bound(naive) - 3.0).abs() < 1e-6, "{}", m.bound(naive));
        // ...and decays by PEAK_DECAY per later slice of that kernel.
        let before = m.peak[naive.index()];
        run(&mut m, &[d(naive, 4096)], &truth, 1);
        assert!((m.peak[naive.index()] - before * PEAK_DECAY).abs() < 1e-9);
        // One 50x outlier lifts the peak to at most PEAK_SAMPLE_MAX x mean.
        let mut m2 = CostModel::prior();
        run(&mut m2, &[d(naive, 4096)], &truth, 200);
        let pred = {
            let mut p = [0.0; KERNEL_COUNT];
            p[naive.index()] = m2.estimate(&d(naive, 4096));
            p
        };
        let net_before = m2.net[naive.index()];
        m2.update(&pred, 1, 50.0 * 4096.0);
        assert!((m2.peak[naive.index()] - PEAK_SAMPLE_MAX * net_before).abs() < 1e-6);
    }

    #[test]
    fn watch_attributes_counts_and_raises() {
        let mut m = CostModel::prior();
        let mut st = CapStats::default();
        let add = Kernel::Add;
        let list = [d(add, 1000), d(add, 3000)];
        // Estimates 25 us + 75 us; measured 200 us -> attributed 50 + 150.
        let worst = watch(&mut m, &mut st, &list, 200_000.0, Some(100_000.0)).unwrap();
        assert!((worst - 150_000.0).abs() < 1e-6);
        assert_eq!(st.overruns, 1);
        assert!((st.worst_ns - 150_000.0).abs() < 1e-6);
        assert!((m.peak[add.index()] - 50.0 * WATCHDOG_MARGIN).abs() < 1e-9);
        // Uncapped: reported, not counted.
        let mut st2 = CapStats::default();
        assert!(watch(&mut m, &mut st2, &list, 1e9, None).is_some());
        assert_eq!(st2.overruns, 0);
        // Unusable measurement.
        assert!(watch(&mut m, &mut st2, &list, f64::NAN, Some(1.0)).is_none());
        // One dispatch: attribution is exactly the measurement.
        let one = [d(add, 77)];
        assert_eq!(
            watch(&mut m, &mut st2, &one, 12_345.678, None),
            Some(12_345.678)
        );
    }

    #[test]
    fn net_rates_exclude_overhead_for_any_dispatch_size() {
        // True cost: 50 us per dispatch + 2 ns per unit. With the overhead
        // known, the net rate converges to 2 whether dispatches are big or
        // small (no feedback from shrinking dispatches), while the gross
        // mean rate keeps the overhead folded in.
        let naive = Kernel::MatmulNaive;
        for units in [10_000u64, 100_000] {
            let mut m = CostModel::prior();
            m.overhead = 50_000.0;
            for _ in 0..60 {
                let mut pred = [0.0; KERNEL_COUNT];
                pred[naive.index()] = m.estimate(&d(naive, units));
                m.update(&pred, 1, 50_000.0 + 2.0 * units as f64);
            }
            let net = m.net[naive.index()];
            assert!((net - 2.0).abs() < 0.02, "units {units}: net {net}");
            let gross = m.ns_per_unit[naive.index()];
            let want = (50_000.0 + 2.0 * units as f64) / units as f64;
            assert!((gross / want - 1.0).abs() < 0.01, "gross {gross} vs {want}");
            assert!((m.bound(naive) - 3.0).abs() < 0.05, "{}", m.bound(naive));
        }
    }

    #[test]
    fn overhead_enters_bound_and_watchdog_raise() {
        let mut m = CostModel::prior();
        m.overhead = 40_000.0;
        let add = Kernel::Add;
        let one = [d(add, 1000)];
        let bound0 = m.bound(add);
        assert!((m.bound_estimate(&one[0]) - (40_000.0 + bound0 * 1000.0)).abs() < 1e-6);
        // 100 us measured against a 50 us cap: 60 us beyond the overhead.
        let mut st = CapStats::default();
        watch(&mut m, &mut st, &one, 100_000.0, Some(50_000.0)).unwrap();
        assert_eq!(st.overruns, 1);
        assert!((m.peak[add.index()] - 60.0 * WATCHDOG_MARGIN).abs() < 1e-9);
        assert!((m.bound_estimate(&one[0]) - (40_000.0 + 90.0 * 1000.0)).abs() < 1e-6);
        // Overhead overestimated (t below it): a quarter of t still counts.
        let mut m2 = CostModel::prior();
        m2.overhead = 1e9;
        watch(&mut m2, &mut st, &one, 100_000.0, Some(50_000.0)).unwrap();
        assert!(m2.peak[add.index()] >= 25.0 * WATCHDOG_MARGIN - 1e-9);
    }
}
