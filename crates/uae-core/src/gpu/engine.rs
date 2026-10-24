//! GPU graph executor on top of the fixed ring.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};
use std::sync::Arc;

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

/// Owns the device, the fixed ring and every pipeline. All GPU objects are
/// created in [`GpuEngine::new`].
#[derive(Debug)]
pub struct GpuEngine {
    ctx: GpuContext,
    ring: GpuRing,
    kernels: Kernels,
    bind_group: wgpu::BindGroup,
    readback_states: Vec<Arc<AtomicU8>>,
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
        Ok(Self {
            ctx,
            ring,
            kernels,
            bind_group,
            readback_states,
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
    pub fn submit(&mut self, plan: &GpuPlan, inputs: &[&[f32]]) -> Result<FrameTicket> {
        plan.graph.check_inputs(inputs)?;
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
}
