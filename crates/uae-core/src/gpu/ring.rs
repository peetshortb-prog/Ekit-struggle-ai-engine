//! Fixed GPU ring buffer.
//!
//! All GPU memory is allocated once in [`GpuRing::new`]:
//!
//! | buffer            | usage                         | size                          |
//! |-------------------|-------------------------------|-------------------------------|
//! | `arena[f]`        | STORAGE, COPY_DST, COPY_SRC   | `arena_segment`               |
//! | `uniforms`        | UNIFORM, COPY_DST             | `frames * uniform_segment`    |
//! | `upload[f]`       | MAP_WRITE, COPY_SRC           | `uniform_segment + upload`    |
//! | `readback[f]`     | MAP_READ, COPY_DST            | `readback` (+ timing tail)    |
//!
//! With GPU timing enabled each readback buffer gets a fixed tail (after the
//! `readback` bytes) that receives the frame's resolved timestamps, so they
//! come back through the same `map_async` as the outputs.
//!
//! Each slot has its own arena buffer, so one slot's arena can use the whole
//! `max_buffer_size` (256 MiB by default) rather than sharing it with the
//! other slots. Kernels never bind a whole arena: they bind fixed-size
//! windows of it (at most `max_storage_buffer_binding_size`) with dynamic
//! offsets, so an arena may be larger than one binding.
//!
//! The ring has `frames_in_flight` slots. Acquiring a slot waits for that
//! slot's previous submission (its fence), re-maps its upload buffer and resets
//! its bump cursors. Work inside a frame only sub-allocates byte ranges from the
//! slot's segments. Nothing is ever created or destroyed after `new`; the
//! [`RingStats::buffer_creations`] counter proves it.

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;

use crate::error::{CoreError, Result};
use crate::gpu::context::GpuContext;
use crate::gpu::kernels::PARAMS_SIZE;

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

const MAP_PENDING: u8 = 0;
const MAP_OK: u8 = 1;
const MAP_FAILED: u8 = 2;

const fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

#[derive(Debug)]
struct Slot {
    arena: wgpu::Buffer,
    upload: wgpu::Buffer,
    readback: wgpu::Buffer,
    /// Mapped view of `upload` while the CPU owns it.
    upload_view: Option<wgpu::BufferViewMut>,
    /// Submission that last used this slot.
    fence: Option<wgpu::SubmissionIndex>,
    map_state: Arc<AtomicU8>,
    generation: u64,
    arena_cursor: u64,
    upload_cursor: u64,
    readback_cursor: u64,
    dispatch_cursor: u32,
}

/// A sub-allocated range: `offset` is relative to the start of the slot's
/// segment in the corresponding buffer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Range {
    pub offset: u64,
    pub size: u64,
}

#[derive(Debug)]
pub(crate) struct GpuRing {
    cfg: RingConfig,
    pub uniforms: wgpu::Buffer,
    slots: Vec<Slot>,
    /// Aligned size of every slot's arena buffer.
    pub arena_segment: u64,
    /// Stride between uniform records (min_uniform_buffer_offset_alignment).
    pub uniform_stride: u64,
    /// Bytes per slot reserved for uniform records (in uniforms and upload).
    pub uniform_segment: u64,
    /// Byte offset of the fixed tail in every readback buffer (equal to the
    /// buffer size when there is no tail).
    pub readback_tail_offset: u64,
    current: usize,
    stats: RingStats,
}

impl GpuRing {
    /// `readback_tail` extra bytes are reserved at the end of every readback
    /// buffer, outside the range [`Self::alloc_readback`] hands out.
    pub fn new(ctx: &GpuContext, cfg: RingConfig, readback_tail: u64) -> Result<Self> {
        let limits = ctx.limits();
        if cfg.frames_in_flight == 0 || cfg.max_dispatches == 0 {
            return Err(CoreError::CapacityExceeded(
                "frames_in_flight and max_dispatches must be >= 1",
            ));
        }
        if cfg.arena_bytes == 0 || cfg.readback_bytes == 0 {
            return Err(CoreError::CapacityExceeded(
                "arena and readback sizes must be > 0",
            ));
        }
        let frames = u64::from(cfg.frames_in_flight);
        let storage_align = u64::from(limits.min_storage_buffer_offset_alignment);
        let uniform_align = u64::from(limits.min_uniform_buffer_offset_alignment);
        let arena_segment = align_up(
            cfg.arena_bytes,
            storage_align.max(wgpu::COPY_BUFFER_ALIGNMENT),
        );
        let uniform_stride = align_up(PARAMS_SIZE, uniform_align);
        let uniform_segment = uniform_stride * u64::from(cfg.max_dispatches);
        let upload_size = align_up(uniform_segment + cfg.upload_bytes, wgpu::MAP_ALIGNMENT);
        let readback_tail_offset = align_up(cfg.readback_bytes, wgpu::MAP_ALIGNMENT);
        let readback_size = align_up(
            readback_tail_offset
                .checked_add(readback_tail)
                .ok_or(CoreError::CapacityExceeded("readback size overflow"))?,
            wgpu::MAP_ALIGNMENT,
        );
        let uniform_total = uniform_segment
            .checked_mul(frames)
            .ok_or(CoreError::CapacityExceeded("uniform size overflow"))?;
        // Dynamic offsets are u32: every arena window start and every
        // uniform record must be addressable.
        if arena_segment > u64::from(u32::MAX)
            || (frames - 1) * uniform_segment + uniform_segment > u64::from(u32::MAX)
        {
            return Err(CoreError::CapacityExceeded("ring offsets must fit in u32"));
        }
        for size in [arena_segment, uniform_total, upload_size, readback_size] {
            if size > limits.max_buffer_size {
                return Err(CoreError::CapacityExceeded(
                    "ring buffer exceeds max_buffer_size",
                ));
            }
        }

        let mut creations = 0u64;
        let mut create = |label: &str, size: u64, usage: wgpu::BufferUsages, mapped: bool| {
            creations += 1;
            ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage,
                mapped_at_creation: mapped,
            })
        };
        let uniforms = create(
            "uae ring uniforms",
            uniform_total,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            false,
        );
        let mut slots = Vec::with_capacity(cfg.frames_in_flight as usize);
        for _ in 0..cfg.frames_in_flight {
            let arena = create(
                "uae ring arena",
                arena_segment,
                wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                false,
            );
            let upload = create(
                "uae ring upload",
                upload_size,
                wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                true,
            );
            let readback = create(
                "uae ring readback",
                readback_size,
                wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                false,
            );
            let upload_view = Some(
                upload
                    .get_mapped_range_mut(..)
                    .map_err(|e| CoreError::Map(e.to_string()))?,
            );
            slots.push(Slot {
                arena,
                upload,
                readback,
                upload_view,
                fence: None,
                map_state: Arc::new(AtomicU8::new(MAP_OK)),
                generation: 0,
                arena_cursor: 0,
                upload_cursor: 0,
                readback_cursor: 0,
                dispatch_cursor: 0,
            });
        }
        ctx.take_error()?;
        Ok(Self {
            cfg,
            uniforms,
            slots,
            arena_segment,
            uniform_stride,
            uniform_segment,
            readback_tail_offset,
            // First `acquire` advances to slot 0.
            current: cfg.frames_in_flight as usize - 1,
            stats: RingStats {
                buffer_creations: creations,
                frames: 0,
            },
        })
    }

    pub fn config(&self) -> RingConfig {
        self.cfg
    }

    /// The slot the next [`Self::acquire`] will use.
    pub fn next_slot(&self) -> usize {
        (self.current + 1) % self.slots.len()
    }

    pub fn stats(&self) -> RingStats {
        self.stats
    }

    /// Pass over the next slot without acquiring it (it is reserved by a
    /// budgeted job); the following [`Self::acquire`] uses the one after.
    pub fn skip(&mut self) {
        self.current = (self.current + 1) % self.slots.len();
    }

    /// Advance to the next slot, wait for its previous GPU work, re-map its
    /// upload buffer and reset its cursors. Returns `(slot, generation)`.
    pub fn acquire(&mut self, ctx: &GpuContext) -> Result<(usize, u64)> {
        let next = (self.current + 1) % self.slots.len();
        let slot = &mut self.slots[next];
        let fence = slot.fence.take();
        if let Some(f) = &fence {
            // Recycle point: the slot's previous GPU work must be finished.
            ctx.wait(Some(f.clone()))?;
        }
        if slot.upload_view.is_none() {
            slot.map_state.store(MAP_PENDING, Ordering::Release);
            let state = Arc::clone(&slot.map_state);
            slot.upload.map_async(wgpu::MapMode::Write, .., move |r| {
                state.store(
                    if r.is_ok() { MAP_OK } else { MAP_FAILED },
                    Ordering::Release,
                );
            });
            // The buffer is idle (its last fence was waited above), so a
            // non-blocking poll normally resolves the map. Only fall back to
            // blocking waits if it did not; `wait(None)` would otherwise also
            // wait for frames still in flight on other slots.
            ctx.poll()?;
            ctx.wait_for_map(&slot.map_state, MAP_PENDING, fence)?;
            if slot.map_state.load(Ordering::Acquire) != MAP_OK {
                return Err(CoreError::Map("upload buffer map_async failed".into()));
            }
            slot.upload_view = Some(
                slot.upload
                    .get_mapped_range_mut(..)
                    .map_err(|e| CoreError::Map(e.to_string()))?,
            );
        }
        slot.generation += 1;
        slot.arena_cursor = 0;
        slot.upload_cursor = 0;
        slot.readback_cursor = 0;
        slot.dispatch_cursor = 0;
        self.current = next;
        self.stats.frames += 1;
        Ok((next, slot.generation))
    }

    fn bump(
        cursor: &mut u64,
        size: u64,
        align: u64,
        cap: u64,
        what: &'static str,
    ) -> Result<Range> {
        let offset = align_up(*cursor, align);
        let end = offset
            .checked_add(size)
            .ok_or(CoreError::CapacityExceeded(what))?;
        if end > cap {
            return Err(CoreError::CapacityExceeded(what));
        }
        *cursor = end;
        Ok(Range { offset, size })
    }

    /// Sub-allocate `size` bytes of arena in `slot` (offset relative to segment).
    pub fn alloc_arena(&mut self, slot: usize, size: u64) -> Result<Range> {
        let cap = self.arena_segment;
        let s = &mut self.slots[slot];
        Self::bump(
            &mut s.arena_cursor,
            size,
            wgpu::COPY_BUFFER_ALIGNMENT,
            cap,
            "arena segment",
        )
    }

    /// Sub-allocate upload staging for tensor data. Offset is relative to the
    /// data region (which starts after the uniform region in the upload buffer).
    pub fn alloc_upload(&mut self, slot: usize, size: u64) -> Result<Range> {
        let cap = self.cfg.upload_bytes;
        let s = &mut self.slots[slot];
        Self::bump(
            &mut s.upload_cursor,
            size,
            wgpu::COPY_BUFFER_ALIGNMENT,
            cap,
            "upload segment",
        )
    }

    /// Sub-allocate readback staging.
    pub fn alloc_readback(&mut self, slot: usize, size: u64) -> Result<Range> {
        let cap = self.cfg.readback_bytes;
        let s = &mut self.slots[slot];
        Self::bump(
            &mut s.readback_cursor,
            size,
            wgpu::COPY_BUFFER_ALIGNMENT,
            cap,
            "readback segment",
        )
    }

    /// Reserve `n` consecutive uniform records; returns the first record index.
    pub fn alloc_dispatches(&mut self, slot: usize, n: u32) -> Result<u32> {
        let s = &mut self.slots[slot];
        let end = s
            .dispatch_cursor
            .checked_add(n)
            .ok_or(CoreError::CapacityExceeded("dispatch slots"))?;
        if end > self.cfg.max_dispatches {
            return Err(CoreError::CapacityExceeded("dispatch slots"));
        }
        let first = s.dispatch_cursor;
        s.dispatch_cursor = end;
        Ok(first)
    }

    /// Write bytes into the mapped upload buffer of `slot` at an absolute offset.
    fn write_upload_abs(&mut self, slot: usize, offset: u64, bytes: &[u8]) -> Result<()> {
        let view = self.slots[slot]
            .upload_view
            .as_mut()
            .ok_or(CoreError::Map("upload buffer not mapped".into()))?;
        let start = usize::try_from(offset).map_err(|_| CoreError::CapacityExceeded("offset"))?;
        let end = start
            .checked_add(bytes.len())
            .filter(|&e| e <= view.len())
            .ok_or(CoreError::CapacityExceeded("upload write out of range"))?;
        view.slice(start..end).copy_from_slice(bytes);
        Ok(())
    }

    /// Write a uniform record (record index from [`Self::alloc_dispatches`]).
    pub fn write_uniform(&mut self, slot: usize, record: u32, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 > self.uniform_stride || record >= self.cfg.max_dispatches {
            return Err(CoreError::CapacityExceeded("uniform record"));
        }
        let off = u64::from(record) * self.uniform_stride;
        self.write_upload_abs(slot, off, bytes)
    }

    /// Write tensor data into an upload range from [`Self::alloc_upload`].
    pub fn write_upload(&mut self, slot: usize, range: Range, bytes: &[u8]) -> Result<()> {
        if bytes.len() as u64 != range.size {
            return Err(CoreError::LengthMismatch {
                expected: range.size as usize,
                got: bytes.len(),
            });
        }
        self.write_upload_abs(slot, self.uniform_segment + range.offset, bytes)
    }

    /// Hand the upload buffer of `slot` to the GPU (drops the view, unmaps).
    pub fn unmap_upload(&mut self, slot: usize) {
        let s = &mut self.slots[slot];
        if let Some(view) = s.upload_view.take() {
            drop(view);
            s.upload.unmap();
        }
    }

    pub fn upload_buffer(&self, slot: usize) -> &wgpu::Buffer {
        &self.slots[slot].upload
    }

    pub fn readback_buffer(&self, slot: usize) -> &wgpu::Buffer {
        &self.slots[slot].readback
    }

    /// The slot's arena buffer (`arena_segment` bytes).
    pub fn arena_buffer(&self, slot: usize) -> &wgpu::Buffer {
        &self.slots[slot].arena
    }

    /// Absolute byte offset of the slot's uniform segment in `uniforms`.
    pub fn uniform_base(&self, slot: usize) -> u64 {
        slot as u64 * self.uniform_segment
    }

    pub fn set_fence(&mut self, slot: usize, fence: wgpu::SubmissionIndex) {
        self.slots[slot].fence = Some(fence);
    }

    pub fn fence(&self, slot: usize) -> Option<wgpu::SubmissionIndex> {
        self.slots[slot].fence.clone()
    }

    pub fn generation(&self, slot: usize) -> u64 {
        self.slots[slot].generation
    }
}
