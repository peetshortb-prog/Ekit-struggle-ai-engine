//! GPU graph executor on top of the fixed ring.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::error::{CoreError, Result};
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
    /// Per-node params with element offsets relative to the plan's arena range.
    node_params: Vec<Params>,
    node_groups: Vec<[u32; 3]>,
    node_kernels: Vec<Kernel>,
}

impl GpuPlan {
    /// The graph this plan executes.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Workgroup grid of every dispatch, in node order.
    pub fn dispatch_grid(&self) -> &[[u32; 3]] {
        &self.node_groups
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

/// Owns the device, the fixed ring and every pipeline. All GPU objects are
/// created in [`GpuEngine::new`].
#[derive(Debug)]
pub struct GpuEngine {
    ctx: GpuContext,
    ring: GpuRing,
    kernels: Kernels,
    bind_group: wgpu::BindGroup,
    readback_states: Vec<Arc<AtomicU8>>,
    async_slots: Vec<AsyncSlot>,
    id: u64,
    resource_creations: u64,
}

impl GpuEngine {
    /// Create a headless context and engine in one step.
    pub fn new_headless(opts: &ContextOptions, cfg: RingConfig) -> Result<Self> {
        Self::new(GpuContext::new_headless(opts)?, cfg)
    }

    /// Allocate the ring and build all pipelines. This is the only place GPU
    /// resources are created.
    pub fn new(ctx: GpuContext, cfg: RingConfig) -> Result<Self> {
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
        let ring = GpuRing::new(&ctx, cfg)?;
        let kernels = Kernels::new(&ctx.device, ring.arena_segment);
        let bind_group = ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("uae ring bind group"),
            layout: &kernels.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ring.arena,
                        offset: 0,
                        size: wgpu::BufferSize::new(ring.arena_segment),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &ring.uniforms,
                        offset: 0,
                        size: wgpu::BufferSize::new(PARAMS_SIZE),
                    }),
                },
            ],
        });
        ctx.wait(None)?;
        let readback_states = (0..cfg.frames_in_flight)
            .map(|_| Arc::new(AtomicU8::new(MAP_OK)))
            .collect();
        let async_slots = vec![AsyncSlot::Free; cfg.frames_in_flight as usize];
        Ok(Self {
            ctx,
            ring,
            kernels,
            bind_group,
            readback_states,
            async_slots,
            id: NEXT_ENGINE_ID.fetch_add(1, Ordering::Relaxed),
            // shader module + bind group layout + pipeline layout + pipelines + bind group
            resource_creations: 4 + PIPELINE_COUNT,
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
        self.ring.stats().buffer_creations
    }

    /// Number of non-buffer GPU objects (pipelines, layouts, bind groups,
    /// shader modules) ever created. Constant after init.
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
        if graph.num_nodes() > cfg.max_dispatches as usize {
            return Err(CoreError::CapacityExceeded(
                "graph has more nodes than max_dispatches",
            ));
        }

        let elem = |v: crate::graph::ValueId| -> Result<u32> {
            u32::try_from(value_offsets[v.0 as usize] / 4)
                .map_err(|_| CoreError::CapacityExceeded("element offset exceeds u32"))
        };
        let mut node_params = Vec::with_capacity(graph.num_nodes());
        let mut node_groups = Vec::with_capacity(graph.num_nodes());
        let mut node_kernels = Vec::with_capacity(graph.num_nodes());
        for i in 0..graph.num_nodes() {
            let (op, a, b, out) = graph.node(i).ok_or(CoreError::InvalidId("node"))?;
            let a_shape = graph.value_shape(a)?;
            let out_shape = graph.value_shape(out)?;
            let mut p = Params {
                a_off: elem(a)?,
                b_off: elem(b)?,
                out_off: elem(out)?,
                ..Params::default()
            };
            let kernel = Kernel::for_op(op, opts.matmul);
            let groups = match kernel {
                Kernel::Add | Kernel::Mul => {
                    // numel fits u32 by Shape invariant.
                    p.len = out_shape.numel() as u32;
                    let grid = ew_grid(p.len, max_groups)?;
                    p.groups_x = grid[0];
                    grid
                }
                Kernel::MatmulNaive | Kernel::MatmulTiled => {
                    p.m = a_shape.dims()[0];
                    p.k = a_shape.dims()[1];
                    p.n = out_shape.dims()[1];
                    let edge = if kernel == Kernel::MatmulTiled {
                        MM_TILE
                    } else {
                        MM_WORKGROUP
                    };
                    [p.n.div_ceil(edge), p.m.div_ceil(edge), 1]
                }
            };
            if groups.iter().any(|&g| g > max_groups) {
                return Err(CoreError::CapacityExceeded(
                    "dispatch exceeds max_compute_workgroups_per_dimension",
                ));
            }
            node_params.push(p);
            node_groups.push(groups);
            node_kernels.push(kernel);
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
            node_params,
            node_groups,
            node_kernels,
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
        let n_nodes = plan.node_params.len() as u32;
        let first_record = self.ring.alloc_dispatches(slot, n_nodes)?;
        let base_elem = u32::try_from(arena.offset / 4)
            .map_err(|_| CoreError::CapacityExceeded("arena offset"))?;

        // --- CPU writes into the persistently allocated, mapped upload buffer ---
        for (i, p) in plan.node_params.iter().enumerate() {
            let mut p = *p;
            p.a_off += base_elem;
            p.b_off += base_elem;
            p.out_off += base_elem;
            self.ring
                .write_uniform(slot, first_record + i as u32, bytemuck::bytes_of(&p))?;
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
        let arena_base = self.ring.arena_base(slot);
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
                &self.ring.arena,
                arena_base + arena.offset + plan.value_offsets[v.0 as usize],
                size,
            );
        }
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("uae graph"),
                timestamp_writes: None,
            });
            for i in 0..plan.node_params.len() {
                let uniform_off = uniform_base + u64::from(first_record + i as u32) * stride;
                // Both fit in u32: checked in GpuRing::new.
                let offsets = [arena_base as u32, uniform_off as u32];
                pass.set_pipeline(self.kernels.pipeline(plan.node_kernels[i]));
                pass.set_bind_group(0, &self.bind_group, &offsets);
                let [x, y, z] = plan.node_groups[i];
                pass.dispatch_workgroups(x, y, z);
            }
        }
        let rb_buf = self.ring.readback_buffer(slot);
        for (k, &v) in plan.graph.outputs().iter().enumerate() {
            let size = plan.graph.value_shape(v)?.numel() as u64 * 4;
            enc.copy_buffer_to_buffer(
                &self.ring.arena,
                arena_base + arena.offset + plan.value_offsets[v.0 as usize],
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
            return self.ctx.wait(self.ring.fence(ticket.slot));
        }
        let buf = self.ring.readback_buffer(ticket.slot).clone();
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
            self.ctx.wait(fence)?;
            if state.load(Ordering::Acquire) == MAP_PENDING {
                self.ctx.wait(None)?;
            }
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
            Ok(())
        })();
        // The view (if any) was dropped inside the closure. Unmapping is valid
        // whether the map completed or is still pending (it is then cancelled),
        // so the readback buffer is always returned to the unmapped state.
        buf.unmap();
        result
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
                self.ctx.wait(self.ring.fence(slot))?;
                if self.map_state(slot) == MAP_PENDING {
                    self.ctx.wait(None)?;
                }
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
                return Err(CoreError::Map("readback map_async failed".into()));
            }
        }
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
            Ok(())
        })();
        buf.unmap();
        self.async_slots[t.slot] = AsyncSlot::Free;
        result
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
