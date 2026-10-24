//! GPU graph executor on top of the fixed ring.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::error::{CoreError, Result};
use crate::gpu::chunk::{split_elementwise, split_matmul, Piece, WindowGeom};
use crate::gpu::context::{ContextOptions, GpuContext};
use crate::gpu::kernels::{
    ew_grid, Kernel, Kernels, MatmulKernel, Params, KERNEL_COUNT, MM_TILE, MM_TILED_SHARED_BYTES,
    MM_TILED_WORKGROUP, MM_WORKGROUP, PARAMS_SIZE, PIPELINE_COUNT,
};
use crate::gpu::ring::{GpuRing, RingConfig, RingStats};
use crate::graph::Graph;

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
    /// Maximum multiply-adds (`rows * cols * k`) per matmul dispatch. Blocks
    /// are whole output tiles (64x64 for the tiled kernel, 8x8 for the
    /// naive one), so a block can exceed this when one tile row/column
    /// already does (0 means one tile per block).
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
    /// Number of measured slices folded into the estimates (0: still the
    /// conservative prior, e.g. without timestamp queries).
    pub calibrations: u64,
}

/// Prior GPU cost per unit (element or multiply-add) for add, mul, naive and
/// tiled matmul, in ns. Rounded up from the slowest adapter in CI, WARP (the
/// DX12 software rasterizer on GitHub's Windows runners: 22 ns/element,
/// 14.6 and 9.4 ns/MAC, measured with large dispatches), so an uncalibrated
/// engine tends to under-fill its budget rather than overshoot it. The model
/// has no fixed per-dispatch term: the overhead of small sliced dispatches
/// is not in the prior and is folded into the per-unit rates by calibration.
const PRIOR_NS_PER_UNIT: [f64; KERNEL_COUNT] = [25.0, 25.0, 15.0, 10.0];
/// Weight of one measurement in the log-space moving average.
const COST_ALPHA: f64 = 0.5;

/// Per-kernel GPU cost estimates, calibrated online from timestamp queries.
#[derive(Clone, Copy, Debug)]
struct CostModel {
    ns_per_unit: [f64; KERNEL_COUNT],
    calibrations: u64,
}

impl CostModel {
    const fn prior() -> Self {
        Self {
            ns_per_unit: PRIOR_NS_PER_UNIT,
            calibrations: 0,
        }
    }

    fn estimate(&self, d: &TickDispatch) -> f64 {
        self.ns_per_unit[d.kernel.index()] * d.units as f64
    }

    /// Fold one measured slice into the estimates. `pred` is the predicted
    /// ns per kernel of the slice. Each kernel's rate moves towards
    /// `rate * measured / predicted` by `COST_ALPHA` times its share of the
    /// prediction, in log space (a 1000x prior error is within 1% after 12
    /// single-kernel slices, see `cost_model_tests`). The ratio is clamped to
    /// [1e-4, 1e4] per step so one bogus sample cannot wreck the model.
    fn update(&mut self, pred: &[f64; KERNEL_COUNT], measured_ns: f64) {
        let total: f64 = pred.iter().sum();
        if !(total > 0.0 && measured_ns.is_finite() && measured_ns > 0.0) {
            return;
        }
        let ratio = (measured_ns / total).clamp(1e-4, 1e4);
        for (rate, &p) in self.ns_per_unit.iter_mut().zip(pred) {
            if p > 0.0 {
                *rate *= ratio.powf(COST_ALPHA * p / total);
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
    windows: [u32; 3],
    groups: [u32; 3],
    /// Elements (element-wise) or multiply-adds (matmul).
    units: u64,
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
    /// Predicted ns per kernel of the slice in flight.
    slice_pred: [f64; KERNEL_COUNT],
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
}

/// One precomputed dispatch: params (element offsets inside the windows),
/// the pipeline, and the three window offsets (bytes into the slot's arena
/// buffer, the dynamic offsets of bindings 0..=2).
#[derive(Clone, Copy, Debug)]
struct Dispatch {
    params: Params,
    kernel: Kernel,
    windows: [u32; 3],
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
        // Three dynamic storage windows + one dynamic uniform per dispatch.
        if limits.max_dynamic_storage_buffers_per_pipeline_layout < 3
            || limits.max_storage_buffers_per_shader_stage < 3
            || limits.max_dynamic_uniform_buffers_per_pipeline_layout < 1
        {
            return Err(CoreError::CapacityExceeded(
                "device binding limits below 3 dynamic storage + 1 dynamic uniform",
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
        Ok(Self {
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
        })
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
        self.prepare_impl(graph, opts, None)
    }

    /// [`Self::prepare_with`], additionally cutting every op into dispatches
    /// no bigger than `slice` (see [`SliceOptions`]), for budgeted execution
    /// with [`Self::submit_budgeted`] and [`Self::tick`]. Results are
    /// bit-identical to an unsliced plan. All splitting happens here; ticks
    /// only walk the precomputed list.
    pub fn prepare_sliced(
        &self,
        graph: &Graph,
        opts: PlanOptions,
        slice: SliceOptions,
    ) -> Result<GpuPlan> {
        self.prepare_impl(graph, opts, Some(slice))
    }

    fn prepare_impl(
        &self,
        graph: &Graph,
        opts: PlanOptions,
        slice: Option<SliceOptions>,
    ) -> Result<GpuPlan> {
        let cfg = self.ring.config();
        let limits = self.ctx.limits();
        let max_groups = limits.max_compute_workgroups_per_dimension;

        let mut value_offsets = Vec::with_capacity(graph.num_values());
        let mut cursor = 0u64;
        for i in 0..graph.num_values() {
            let shape = graph.value_shape(crate::graph::ValueId(i as u32))?;
            value_offsets.push(cursor);
            cursor += shape.numel() as u64 * 4;
        }
        let arena_bytes = cursor;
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
        if graph.num_nodes() > max {
            return Err(CoreError::CapacityExceeded(
                "graph has more nodes than max_dispatches",
            ));
        }

        let mut dispatches = Vec::with_capacity(graph.num_nodes());
        let mut groups_all = Vec::with_capacity(graph.num_nodes());
        let mut pieces: Vec<Piece> = Vec::new();
        for i in 0..graph.num_nodes() {
            let (op, a, b, out) = graph.node(i).ok_or(CoreError::InvalidId("node"))?;
            let a_shape = graph.value_shape(a)?;
            let out_shape = graph.value_shape(out)?;
            let starts = [a, b, out].map(|v| value_offsets[v.0 as usize]);
            let kernel = Kernel::for_op(op, opts.matmul);
            let left = max - dispatches.len();
            pieces.clear();
            let (k, n) = match kernel {
                Kernel::Add | Kernel::Mul => {
                    // numel fits u32 by Shape invariant.
                    let len = out_shape.numel() as u32;
                    let cap = slice.map(|s| u64::from(s.max_elementwise_elems));
                    split_elementwise(&self.geom, starts, len, cap, left, &mut pieces)?;
                    (0, 0)
                }
                Kernel::MatmulNaive | Kernel::MatmulTiled => {
                    let (m, k, n) = (a_shape.dims()[0], a_shape.dims()[1], out_shape.dims()[1]);
                    let rows = if kernel == Kernel::MatmulTiled {
                        MM_TILE
                    } else {
                        MM_WORKGROUP
                    };
                    let cap = slice.map(|s| s.max_matmul_macs);
                    split_matmul(&self.geom, starts, m, k, n, rows, cap, left, &mut pieces)?;
                    (k, n)
                }
            };
            for pc in &pieces {
                let mut p = Params {
                    a_off: pc.offsets[0],
                    b_off: pc.offsets[1],
                    out_off: pc.offsets[2],
                    ..Params::default()
                };
                let grid = match kernel {
                    Kernel::Add | Kernel::Mul => {
                        p.len = pc.count;
                        let grid = ew_grid(p.len, max_groups)?;
                        p.groups_x = grid[0];
                        grid
                    }
                    Kernel::MatmulNaive | Kernel::MatmulTiled => {
                        // A block of `count` rows x `cols` columns; `len` is
                        // the row stride of B and the output.
                        p.m = pc.count;
                        p.k = k;
                        p.n = pc.cols;
                        p.len = n;
                        let edge = if kernel == Kernel::MatmulTiled {
                            MM_TILE
                        } else {
                            MM_WORKGROUP
                        };
                        [p.n.div_ceil(edge), p.m.div_ceil(edge), 1]
                    }
                };
                if grid.iter().any(|&g| g > max_groups) {
                    return Err(CoreError::CapacityExceeded(
                        "dispatch exceeds max_compute_workgroups_per_dimension",
                    ));
                }
                dispatches.push(Dispatch {
                    params: p,
                    kernel,
                    windows: pc.windows,
                });
                groups_all.push(grid);
            }
        }

        let tick_list = dispatches
            .iter()
            .zip(&groups_all)
            .map(|(d, &groups)| TickDispatch {
                kernel: d.kernel,
                windows: d.windows,
                groups,
                units: match d.kernel {
                    Kernel::Add | Kernel::Mul => u64::from(d.params.len),
                    Kernel::MatmulNaive | Kernel::MatmulTiled => {
                        u64::from(d.params.m) * u64::from(d.params.k) * u64::from(d.params.n)
                    }
                },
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
                let [wa, wb, wc] = d.windows;
                let offsets = [wa, wb, wc, uniform_off as u32];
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
        self.record_ticks(result)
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
        self.record_ticks(result)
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
            slice_pred: [0.0; KERNEL_COUNT],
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
                    return Ok(rep);
                }
                MAP_OK => {
                    let (ns, n) = self.harvest(s)?;
                    rep.previous_slice_gpu_ns = ns;
                    rep.previous_slice_dispatches = n;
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
                let [wa, wb, wc] = d.windows;
                pass.set_pipeline(self.kernels.pipeline(d.kernel));
                pass.set_bind_group(0, bind_group, &[wa, wb, wc, uniform_off as u32]);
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

    /// The tick cost model's current per-kernel estimates.
    pub fn tick_cost_model(&self) -> TickCostModel {
        let r = self.cost.ns_per_unit;
        TickCostModel {
            add_ns_per_elem: r[Kernel::Add.index()],
            mul_ns_per_elem: r[Kernel::Mul.index()],
            matmul_naive_ns_per_mac: r[Kernel::MatmulNaive.index()],
            matmul_tiled_ns_per_mac: r[Kernel::MatmulTiled.index()],
            calibrations: self.cost.calibrations,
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
    /// wait for `read_async`). Returns the slice's GPU time and dispatches.
    fn harvest(&mut self, slot: usize) -> Result<(Option<f64>, u32)> {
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
            return Ok((ns, 0));
        };
        job.slices += 1;
        if let Some(ns) = ns {
            self.cost.update(&job.slice_pred, ns);
            job.gpu_ns += ns;
            job.measured_slices += 1;
        }
        Ok((ns, job.slice_dispatches))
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
    use super::{CostModel, TickDispatch, KERNEL_COUNT, PRIOR_NS_PER_UNIT};
    use crate::gpu::kernels::Kernel;

    fn d(kernel: Kernel, units: u64) -> TickDispatch {
        TickDispatch {
            kernel,
            windows: [0; 3],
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
            model.update(&pred, real);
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
        m.update(&[0.0; KERNEL_COUNT], 5.0);
        m.update(&[1.0, 0.0, 0.0, 0.0], f64::NAN);
        m.update(&[1.0, 0.0, 0.0, 0.0], 0.0);
        assert_eq!(m.ns_per_unit, before.ns_per_unit);
        // One wild sample moves a rate by at most 1e4^0.5 = 100x.
        m.update(&[1.0, 0.0, 0.0, 0.0], 1e30);
        assert!(m.ns_per_unit[0] <= before.ns_per_unit[0] * 100.0 * 1.000_001);
    }
}
