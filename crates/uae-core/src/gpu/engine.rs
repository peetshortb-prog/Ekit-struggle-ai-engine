//! GPU graph executor on top of the fixed ring.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::error::{CoreError, Result};
use crate::gpu::chunk::{split_elementwise, split_matmul, Piece, WindowGeom};
use crate::gpu::context::{ContextOptions, GpuContext};
use crate::gpu::kernels::{
    ew_grid, Kernel, Kernels, MatmulKernel, Params, MM_TILE, MM_TILED_SHARED_BYTES,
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
                    split_elementwise(&self.geom, starts, len, left, &mut pieces)?;
                    (0, 0)
                }
                Kernel::MatmulNaive | Kernel::MatmulTiled => {
                    let (m, k, n) = (a_shape.dims()[0], a_shape.dims()[1], out_shape.dims()[1]);
                    let rows = if kernel == Kernel::MatmulTiled {
                        MM_TILE
                    } else {
                        MM_WORKGROUP
                    };
                    split_matmul(&self.geom, starts, m, k, n, rows, left, &mut pieces)?;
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
                        p.m = pc.count;
                        p.k = k;
                        p.n = n;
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
        })
    }

    /// Upload inputs, record all dispatches and submit them in the next ring
    /// slot. Creates no GPU resources.
    ///
    /// Returns [`CoreError::Busy`] if the slot it needs holds an unread
    /// [`AsyncTicket`]. If that slot holds a released ticket whose GPU work
    /// is still running, this waits for it.
    pub fn submit(&mut self, plan: &GpuPlan, inputs: &[&[f32]]) -> Result<FrameTicket> {
        plan.graph.check_inputs(inputs)?;
        let next = self.ring.next_slot();
        match self.async_slots[next] {
            AsyncSlot::Free => {}
            AsyncSlot::Pending(_) => return Err(CoreError::Busy),
            AsyncSlot::Draining => {
                self.reclaim(next, true)?;
            }
        }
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

        // --- record copies + dispatches ---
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
        for (k, &v) in plan.graph.outputs().iter().enumerate() {
            let size = plan.graph.value_shape(v)?.numel() as u64 * 4;
            enc.copy_buffer_to_buffer(
                arena_buf,
                plan.value_offsets[v.0 as usize],
                rb_buf,
                readback.offset + plan.output_offsets[k],
                size,
            );
        }
        let fence = self.ctx.queue.submit(std::iter::once(enc.finish()));
        self.ring.set_fence(slot, fence);
        self.ctx.take_error()?;
        Ok(FrameTicket {
            slot,
            generation,
            plan_id: plan.id,
            readback_offset: readback.offset,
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
        let next = self.ring.next_slot();
        match self.async_slots[next] {
            AsyncSlot::Free => {}
            AsyncSlot::Pending(_) => return Err(CoreError::Busy),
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
        let t = self.pending(ticket)?;
        if self.map_state(t.slot) == MAP_PENDING {
            self.poll_device()?;
        }
        self.ready_from_state(t.slot)
    }

    /// Block until the frame is readable or `timeout` elapses (`None` = no
    /// limit). Returns whether it is ready; a timeout is `Ok(false)`, not an
    /// error.
    pub fn wait_async(&mut self, ticket: AsyncTicket, timeout: Option<Duration>) -> Result<bool> {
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
                self.last_gpu_ns = None;
                return Err(CoreError::Map("readback map_async failed".into()));
            }
        }
        let tail = self.timer.as_ref().map(|_| self.ring.readback_tail_offset);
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
        self.record_ticks(result)
    }

    /// Give up on an async frame without reading it. Its slot becomes
    /// reusable once the GPU finishes it (immediately if it already has).
    /// Releasing a stale or already-read ticket returns `StaleTicket`.
    pub fn release_async(&mut self, ticket: AsyncTicket) -> Result<()> {
        let t = self.pending(ticket)?;
        if self.map_state(t.slot) == MAP_PENDING {
            self.async_slots[t.slot] = AsyncSlot::Draining;
        } else {
            self.ring.readback_buffer(t.slot).unmap();
            self.async_slots[t.slot] = AsyncSlot::Free;
        }
        Ok(())
    }

    /// Number of async frames currently holding a ring slot (unread tickets
    /// plus released ones still draining).
    pub fn async_in_flight(&self) -> usize {
        self.async_slots
            .iter()
            .filter(|s| **s != AsyncSlot::Free)
            .count()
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
